//! The "Export Game…" wizard: a modal window that walks through game settings, destination,
//! review and the export run, driving [`crate::export::spawn_export`].
//!
//! The exporter reads *saved* scene files, so the wizard never exports unsaved edits: when
//! an included scene is dirty it asks the host for a save ([`Event::Save`]) and only starts
//! the run once the host reports a clean, titled scene on the next frame.
//!
//! Host contract (see `docs/export.md`): call [`ExportWizard::open`] from the menu command,
//! then every frame call [`ExportWizard::show`] with a fresh [`Input`] and act on the
//! returned [`Event`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::thread::JoinHandle;

use eframe::egui::{self, Color32, RichText};

use crate::export::{self, ExportProgress, ExportReport, ExportRequest, GameManifest};
use crate::graphics::Quality;
use crate::ui::theme;

const MAX_DIMENSION: u32 = 16384;
const SCAN_DEPTH: usize = 8;
const SCAN_LIMIT: usize = 500;

// Validation and formatting: pure logic, unit tested below.

/// Name rules identical to the exporter's (letters, digits, spaces, `_`, `-`, at most 100
/// bytes, no edge whitespace, no reserved Windows device names).
pub fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        Err("Enter a game name.".into())
    } else if name.len() > 100 {
        Err("The name is longer than 100 bytes.".into())
    } else if name.trim() != name {
        Err("The name cannot start or end with a space.".into())
    } else if !export::safe_name(name) {
        Err("Use only letters, numbers, spaces, underscores and hyphens, and avoid reserved device names such as CON or COM1.".into())
    } else {
        Ok(())
    }
}

pub fn validate_version(version: &str) -> Result<(), String> {
    if version.trim().is_empty() {
        Err("Enter a version.".into())
    } else {
        Ok(())
    }
}

pub fn validate_window(width: u32, height: u32) -> Result<(), String> {
    if (1..=MAX_DIMENSION).contains(&width) && (1..=MAX_DIMENSION).contains(&height) {
        Ok(())
    } else {
        Err(format!(
            "Window width and height must be between 1 and {MAX_DIMENSION}."
        ))
    }
}

/// Turns a scene name into a valid game name, or "Game" when nothing usable remains.
pub fn sanitize_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || " _-".contains(c) {
                c
            } else {
                ' '
            }
        })
        .collect();
    let mut name: String = cleaned.trim().to_owned();
    while name.len() > 100 {
        name.pop();
    }
    let name = name.trim().to_owned();
    if validate_name(&name).is_ok() {
        name
    } else {
        "Game".into()
    }
}

/// `1.5 MB` style size.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// Finds scene files under `root` as `/`-separated relative paths, skipping hidden folders
/// and build output.
pub fn list_scenes(root: &Path) -> Vec<String> {
    fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if out.len() >= SCAN_LIMIT {
                return;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if name.starts_with('.') || kind.is_symlink() {
                continue;
            }
            let relative = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            if kind.is_dir() {
                if depth < SCAN_DEPTH && name != "target" && name != "node_modules" {
                    walk(&entry.path(), &relative, depth + 1, out);
                }
            } else if kind.is_file() {
                let extension = Path::new(&name)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase);
                if matches!(extension.as_deref(), Some("fw3d" | "mosswood")) {
                    out.push(relative);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(root, "", 0, &mut out);
    out
}

/// The scene path relative to the project root with `/` separators, if it is inside it.
pub fn relative_scene(root: &Path, scene: &Path) -> Option<String> {
    let relative = scene.strip_prefix(root).ok()?;
    let parts: Vec<_> = relative
        .components()
        .map(|c| c.as_os_str().to_str())
        .collect::<Option<_>>()?;
    (!parts.is_empty()).then(|| parts.join("/"))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub name: String,
    pub version: String,
    pub start_scene: String,
    pub additional: BTreeSet<String>,
    pub fullscreen: bool,
    pub width: u32,
    pub height: u32,
    pub graphics: Quality,
    pub frame_generation: crate::export::FrameGeneration,
    pub latency: crate::latency::Settings,
    /// Folder that will contain the game's output folder.
    pub parent: String,
}

impl Form {
    pub fn new(name: String, start_scene: String) -> Self {
        Self {
            name,
            version: "1.0".into(),
            start_scene,
            additional: BTreeSet::new(),
            fullscreen: false,
            width: 1280,
            height: 720,
            graphics: Quality::High,
            frame_generation: crate::export::FrameGeneration::Off,
            latency: Default::default(),
            parent: String::new(),
        }
    }

    /// The folder the export creates: `<parent>/<name>`.
    pub fn destination(&self) -> PathBuf {
        Path::new(self.parent.trim()).join(&self.name)
    }

    /// Additional scenes without the start scene, in stable order.
    pub fn extra_scenes(&self) -> Vec<String> {
        self.additional
            .iter()
            .filter(|s| **s != self.start_scene)
            .cloned()
            .collect()
    }

    /// Scenes the export reads, start scene first.
    pub fn included_scenes(&self) -> Vec<String> {
        std::iter::once(self.start_scene.clone())
            .chain(self.extra_scenes())
            .collect()
    }

    pub fn validate_game(&self) -> Result<(), String> {
        validate_name(&self.name)?;
        validate_version(&self.version)?;
        if self.start_scene.is_empty() {
            return Err("Choose a start scene.".into());
        }
        if !self.fullscreen {
            validate_window(self.width, self.height)?;
        }
        Ok(())
    }

    /// Checks the destination folder. The exporter never overwrites, so an existing output
    /// folder is an error; a missing parent is fine (the exporter creates it).
    pub fn validate_destination(&self, project_root: &Path) -> Result<(), String> {
        if self.parent.trim().is_empty() {
            return Err("Choose a destination folder.".into());
        }
        let destination = self.destination();
        if destination.exists() {
            return Err(format!(
                "{} already exists. The export never overwrites or merges into an existing folder; choose another folder or rename the game.",
                destination.display()
            ));
        }
        if destination.starts_with(project_root) {
            return Err("The destination is inside the project folder. Choose a folder outside the project.".into());
        }
        Ok(())
    }

    pub fn summary(&self) -> Vec<(&'static str, String)> {
        let extra = self.extra_scenes();
        vec![
            ("Game", format!("{} (version {})", self.name, self.version)),
            ("Start scene", self.start_scene.clone()),
            (
                "Additional scenes",
                if extra.is_empty() {
                    "None".into()
                } else {
                    extra.join(", ")
                },
            ),
            (
                "Window",
                if self.fullscreen {
                    "Fullscreen".into()
                } else {
                    format!("Windowed, {} x {}", self.width, self.height)
                },
            ),
            ("Graphics", self.graphics.label().to_owned()),
            ("Destination", self.destination().display().to_string()),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Game,
    Destination,
    Review,
    Running,
    Result,
}

impl Step {
    pub fn next(self) -> Self {
        match self {
            Self::Game => Self::Destination,
            Self::Destination => Self::Review,
            Self::Review => Self::Running,
            Self::Running | Self::Result => Self::Result,
        }
    }

    /// Back is only available before the run starts.
    pub fn back(self) -> Self {
        match self {
            Self::Destination => Self::Game,
            Self::Review => Self::Destination,
            other => other,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Game => "1  Game",
            Self::Destination => "2  Destination",
            Self::Review => "3  Review",
            Self::Running | Self::Result => "4  Export",
        }
    }

    #[cfg(test)]
    pub fn editable(self) -> bool {
        !matches!(self, Self::Running | Self::Result)
    }
}

/// What the wizard needs the host to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Save the current scene (Save As when it has no path), then keep calling `show`.
    Save,
}

/// Editor state read every frame.
pub struct Input<'a> {
    /// Folder containing the scene; `scripting::project_root(scene_path)`.
    pub project_root: &'a Path,
    pub scene_path: Option<&'a Path>,
    pub scene_name: &'a str,
    pub dirty: bool,
    pub library_root: Option<&'a Path>,
}

struct Job {
    progress: Receiver<ExportProgress>,
    handle: JoinHandle<export::Result<ExportReport>>,
    latest: Option<ExportProgress>,
}

enum Outcome {
    Done(ExportReport),
    Failed(String),
}

#[derive(Clone, Default)]
struct Remembered {
    name: String,
    version: String,
    parent: String,
}

struct Session {
    root: PathBuf,
    scenes: Vec<String>,
    form: Form,
    step: Step,
    awaiting_save: bool,
    notice: Option<String>,
    job: Option<Job>,
    outcome: Option<Outcome>,
}

#[derive(Default)]
pub struct ExportWizard {
    session: Option<Session>,
}

fn memory_id() -> egui::Id {
    egui::Id::new("export_wizard_remembered")
}

impl ExportWizard {
    pub fn is_open(&self) -> bool {
        self.session.is_some()
    }

    /// True while the exporter thread runs; hosts should not quit mid-export.
    pub fn is_running(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.job.is_some())
    }

    pub fn open(&mut self, ctx: &egui::Context, input: &Input) {
        if self.session.is_none() {
            self.session = Some(Self::start(ctx, input));
        }
    }

    fn start(ctx: &egui::Context, input: &Input) -> Session {
        let scenes = list_scenes(input.project_root);
        let current = input
            .scene_path
            .and_then(|p| relative_scene(input.project_root, p));
        let start = current
            .clone()
            .or_else(|| scenes.first().cloned())
            .unwrap_or_default();
        let mut form = Form::new(sanitize_name(input.scene_name), start);
        let saved: BTreeMap<String, Remembered> =
            ctx.data(|d| d.get_temp(memory_id())).unwrap_or_default();
        if let Some(r) = saved.get(&input.project_root.to_string_lossy().into_owned()) {
            if validate_name(&r.name).is_ok() {
                form.name = r.name.clone();
            }
            if !r.version.is_empty() {
                form.version = r.version.clone();
            }
            form.parent = r.parent.clone();
        }
        Session {
            root: input.project_root.to_owned(),
            scenes,
            form,
            step: Step::Game,
            awaiting_save: false,
            notice: None,
            job: None,
            outcome: None,
        }
    }

    fn remember(ctx: &egui::Context, root: &Path, form: &Form) {
        let key = root.to_string_lossy().into_owned();
        let entry = Remembered {
            name: form.name.clone(),
            version: form.version.clone(),
            parent: form.parent.clone(),
        };
        ctx.data_mut(|d| {
            let map: &mut BTreeMap<String, Remembered> = d.get_temp_mut_or_default(memory_id());
            map.insert(key, entry);
        });
    }

    /// Draws the wizard if open. Returns an event for the host to handle this frame.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        input: &Input,
    ) -> Option<Event> {
        let session = self.session.as_mut()?;
        // A different project (for example after Save As elsewhere) restarts the wizard.
        if session.job.is_none() && session.outcome.is_none() && session.root != input.project_root
        {
            *session = Self::start(ctx, input);
        }
        let mut event = None;
        let mut close = false;
        poll_job(ctx, session);
        resume_after_save(ctx, session, input);

        let current = input
            .scene_path
            .and_then(|p| relative_scene(&session.root, p));
        let modal = egui::Modal::new(egui::Id::new("export_wizard")).show(ctx, |ui| {
            ui.set_width(560.0);
            ui.heading("Export Game");
            ui.add_space(theme::SPACE_S);
            steps_bar(ui, session.step);
            ui.separator();
            ui.add_space(theme::SPACE_S);
            match session.step {
                Step::Game => game_page(ui, session, input),
                Step::Destination => destination_page(ui, frame, session),
                Step::Review => review_page(ui, session),
                Step::Running => running_page(ui, session),
                Step::Result => result_page(ui, session),
            }
            if let Some(notice) = &session.notice {
                ui.add_space(theme::SPACE_S);
                ui.colored_label(theme::WARNING, notice);
            }
            ui.add_space(theme::SPACE_M);
            ui.separator();
            footer(
                ui,
                session,
                input,
                current.as_deref(),
                &mut event,
                &mut close,
            )
        });
        if matches!(session.step, Step::Running) {
            ctx.request_repaint();
        } else if modal.should_close() {
            close = true;
        }
        if close && session.job.is_none() {
            self.session = None;
        }
        event
    }
}

/// Is a save needed before exporting? Untitled scenes always need one.
pub fn needs_save(form: &Form, current: Option<&str>, titled: bool, dirty: bool) -> bool {
    if !titled {
        return true;
    }
    dirty && current.is_some_and(|c| form.included_scenes().iter().any(|s| s == c))
}

fn resume_after_save(ctx: &egui::Context, session: &mut Session, input: &Input) {
    if !session.awaiting_save {
        return;
    }
    session.awaiting_save = false;
    let current = input
        .scene_path
        .and_then(|p| relative_scene(&session.root, p));
    if needs_save(
        &session.form,
        current.as_deref(),
        input.scene_path.is_some(),
        input.dirty,
    ) {
        session.notice = Some("The scene was not saved, so nothing was exported.".into());
    } else {
        session.notice = None;
        begin(ctx, session, input);
    }
}

fn begin(ctx: &egui::Context, session: &mut Session, input: &Input) {
    let form = &session.form;
    ExportWizard::remember(ctx, &session.root, form);
    let request = ExportRequest {
        project_root: session.root.clone(),
        library_root: input.library_root.map(Path::to_path_buf),
        destination: form.destination(),
        manifest: GameManifest {
            name: form.name.clone(),
            start_scene: PathBuf::from(&form.start_scene),
            window_size: [form.width, form.height],
            fullscreen: form.fullscreen,
            graphics: form.graphics,
            frame_generation: form.frame_generation,
            latency: form.latency,
            version: form.version.trim().to_owned(),
        },
        additional_scenes: form.extra_scenes().into_iter().map(PathBuf::from).collect(),
    };
    let (tx, rx) = channel();
    let repaint = ctx.clone();
    let handle = export::spawn_export(request, move |p| {
        let _ = tx.send(p);
        repaint.request_repaint();
    });
    session.job = Some(Job {
        progress: rx,
        handle,
        latest: None,
    });
    session.outcome = None;
    session.step = Step::Running;
}

fn poll_job(ctx: &egui::Context, session: &mut Session) {
    let Some(job) = session.job.as_mut() else {
        return;
    };
    while let Ok(p) = job.progress.try_recv() {
        job.latest = Some(p);
    }
    if !job.handle.is_finished() {
        return;
    }
    let job = session.job.take().expect("job present");
    session.outcome = Some(match job.handle.join() {
        Ok(Ok(report)) => Outcome::Done(report),
        Ok(Err(e)) => Outcome::Failed(e.to_string()),
        Err(_) => Outcome::Failed("The export thread stopped unexpectedly.".into()),
    });
    session.step = Step::Result;
    ctx.request_repaint();
}

fn steps_bar(ui: &mut egui::Ui, current: Step) {
    ui.horizontal(|ui| {
        for step in [Step::Game, Step::Destination, Step::Review, Step::Running] {
            let active = step.title() == current.title();
            let color = if active {
                theme::ACCENT
            } else {
                theme::TEXT_FAINT
            };
            ui.label(RichText::new(step.title()).color(color).strong());
            ui.add_space(theme::SPACE_M);
        }
    });
}

fn field_error(ui: &mut egui::Ui, error: Option<String>) {
    if let Some(error) = error {
        ui.colored_label(theme::ERROR, error);
    }
}

fn game_page(ui: &mut egui::Ui, session: &mut Session, input: &Input) {
    if input.scene_path.is_none() {
        ui.colored_label(
            theme::WARNING,
            "This scene has not been saved. Export reads saved scene files, so save it into your project folder first (the Save button below).",
        );
        ui.add_space(theme::SPACE_S);
    }
    let scenes = session.scenes.clone();
    let form = &mut session.form;
    egui::Grid::new("export_game")
        .num_columns(2)
        .spacing([theme::SPACE_M, theme::SPACE_S])
        .show(ui, |ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut form.name);
            ui.end_row();
            ui.label("");
            field_error(ui, validate_name(&form.name).err());
            ui.end_row();

            ui.label("Version");
            ui.text_edit_singleline(&mut form.version);
            ui.end_row();
            ui.label("");
            field_error(ui, validate_version(&form.version).err());
            ui.end_row();

            ui.label("Start scene");
            egui::ComboBox::from_id_salt("export_start")
                .selected_text(if form.start_scene.is_empty() {
                    "No scenes found"
                } else {
                    &form.start_scene
                })
                .width(300.0)
                .show_ui(ui, |ui| {
                    for scene in &scenes {
                        ui.selectable_value(&mut form.start_scene, scene.clone(), scene);
                    }
                });
            ui.end_row();

            ui.label("Window");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut form.fullscreen, false, "Windowed");
                ui.selectable_value(&mut form.fullscreen, true, "Fullscreen");
            });
            ui.end_row();

            if !form.fullscreen {
                ui.label("Size");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut form.width).range(1..=MAX_DIMENSION));
                    ui.label("x");
                    ui.add(egui::DragValue::new(&mut form.height).range(1..=MAX_DIMENSION));
                });
                ui.end_row();
            }

            ui.label("Graphics");
            egui::ComboBox::from_id_salt("export_graphics")
                .selected_text(form.graphics.label())
                .show_ui(ui, |ui| {
                    for q in Quality::ALL {
                        ui.selectable_value(&mut form.graphics, q, q.label());
                    }
                });
            ui.end_row();
        });
    super::preferences::latency_ui(ui, &mut form.latency);
    use crate::export::FrameGeneration;
    let modes = crate::render::fsr3::generation_modes();
    let [legacy, ml] = modes.unwrap_or_default();
    let available = [
        (FrameGeneration::Off, "Off", true),
        (FrameGeneration::Fsr3, "FSR 3.1", legacy),
        (FrameGeneration::Fsr4, "FSR 4", ml),
    ];
    if !available
        .iter()
        .any(|&(mode, _, ok)| ok && mode == form.frame_generation)
    {
        form.frame_generation = FrameGeneration::Off;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Frame generation");
        if modes.is_none() {
            ui.spinner();
            ui.weak("Checking GPU support");
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(250));
        }
        for (mode, label, ok) in available {
            if ok {
                ui.selectable_value(&mut form.frame_generation, mode, label);
            }
        }
    });
    ui.add_space(theme::SPACE_S);
    ui.label(RichText::new("Additional scenes").color(theme::TEXT_MUTED));
    let others: Vec<_> = scenes
        .iter()
        .filter(|s| **s != form.start_scene)
        .cloned()
        .collect();
    if others.is_empty() {
        ui.label(RichText::new("No other scenes in the project folder.").color(theme::TEXT_FAINT));
    } else {
        egui::ScrollArea::vertical()
            .id_salt("export_extra")
            .max_height(110.0)
            .show(ui, |ui| {
                for scene in others {
                    let mut on = form.additional.contains(&scene);
                    if ui.checkbox(&mut on, &scene).changed() {
                        if on {
                            form.additional.insert(scene);
                        } else {
                            form.additional.remove(&scene);
                        }
                    }
                }
            });
    }
}

fn destination_page(ui: &mut egui::Ui, frame: &eframe::Frame, session: &mut Session) {
    let root = session.root.clone();
    let form = &mut session.form;
    ui.label(
        "The game is written to a new folder named after the game, inside the folder you choose.",
    );
    ui.add_space(theme::SPACE_S);
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(&mut form.parent).desired_width(380.0));
        if ui.button("Browse…").clicked() {
            let mut dialog = rfd::FileDialog::new()
                .set_parent(frame)
                .set_title("Choose Export Folder");
            if !form.parent.trim().is_empty() {
                dialog = dialog.set_directory(form.parent.trim());
            }
            if let Some(folder) = dialog.pick_folder() {
                form.parent = folder.to_string_lossy().into_owned();
            }
        }
    });
    ui.add_space(theme::SPACE_S);
    if !form.parent.trim().is_empty() {
        ui.label(
            RichText::new(format!("Output folder: {}", form.destination().display()))
                .color(theme::TEXT_MUTED),
        );
        if !Path::new(form.parent.trim()).exists() {
            ui.label(
                RichText::new("The chosen folder does not exist yet and will be created.")
                    .color(theme::TEXT_MUTED),
            );
        }
    }
    field_error(ui, form.validate_destination(&root).err());
    ui.add_space(theme::SPACE_S);
    ui.label(
        RichText::new(
            "Files are first written to a temporary folder next to the output and moved into place only when everything succeeds, so a failed export leaves nothing behind.",
        )
        .color(theme::TEXT_FAINT)
        .size(theme::SIZE_SMALL),
    );
}

fn review_page(ui: &mut egui::Ui, session: &Session) {
    egui::Grid::new("export_review")
        .num_columns(2)
        .spacing([theme::SPACE_M, theme::SPACE_XS])
        .show(ui, |ui| {
            for (label, value) in session.form.summary() {
                ui.label(RichText::new(label).color(theme::TEXT_MUTED));
                ui.label(value);
                ui.end_row();
            }
        });
    ui.add_space(theme::SPACE_S);
    ui.label(
        RichText::new("Only saved scene files are exported. The running editor is not modified.")
            .color(theme::TEXT_FAINT)
            .size(theme::SIZE_SMALL),
    );
}

fn running_page(ui: &mut egui::Ui, session: &Session) {
    let latest = session.job.as_ref().and_then(|j| j.latest.as_ref());
    let (fraction, text) = match latest {
        Some(p) if p.total > 0 => (
            p.completed as f32 / p.total as f32,
            format!("{} / {} files", p.completed, p.total),
        ),
        _ => (0.0, "Preparing…".into()),
    };
    ui.add(egui::ProgressBar::new(fraction).text(text));
    if let Some(p) = latest {
        ui.add_space(theme::SPACE_XS);
        ui.label(
            RichText::new(p.path.display().to_string())
                .font(theme::mono())
                .color(theme::TEXT_MUTED),
        );
    }
    ui.add_space(theme::SPACE_S);
    ui.label(RichText::new("Exporting cannot be cancelled once started.").color(theme::TEXT_FAINT));
}

fn result_page(ui: &mut egui::Ui, session: &Session) {
    match &session.outcome {
        Some(Outcome::Done(report)) => {
            ui.colored_label(Color32::from_rgb(130, 196, 140), "Export complete");
            ui.add_space(theme::SPACE_S);
            ui.label(format!(
                "{} files, {}",
                report.sizes.len(),
                format_bytes(report.total_bytes)
            ));
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(report.destination.display().to_string()).font(theme::mono()),
                );
                if ui.button("Copy path").clicked() {
                    ui.ctx().copy_text(report.destination.display().to_string());
                }
            });
            if report.warnings.is_empty() {
                ui.label(RichText::new("No warnings.").color(theme::TEXT_MUTED));
            } else {
                ui.add_space(theme::SPACE_S);
                ui.colored_label(
                    theme::WARNING,
                    format!(
                        "{} warning(s). Review these before distributing:",
                        report.warnings.len()
                    ),
                );
                egui::ScrollArea::vertical()
                    .id_salt("export_warnings")
                    .max_height(140.0)
                    .show(ui, |ui| {
                        for w in &report.warnings {
                            ui.label(RichText::new(w).color(theme::WARNING));
                        }
                    });
            }
        }
        Some(Outcome::Failed(error)) => {
            ui.colored_label(theme::ERROR, "Export failed");
            ui.add_space(theme::SPACE_S);
            ui.label(error);
        }
        None => {}
    }
}

fn footer(
    ui: &mut egui::Ui,
    session: &mut Session,
    input: &Input,
    current: Option<&str>,
    event: &mut Option<Event>,
    close: &mut bool,
) {
    ui.horizontal(|ui| match session.step {
        Step::Game => {
            if input.scene_path.is_none() && ui.button("Save Scene As…").clicked() {
                *event = Some(Event::Save);
            }
            let valid = input.scene_path.is_some() && session.form.validate_game().is_ok();
            if ui.add_enabled(valid, egui::Button::new("Next")).clicked() {
                session.notice = None;
                session.step = session.step.next();
            }
            if ui.button("Cancel").clicked() {
                *close = true;
            }
        }
        Step::Destination => {
            let valid = session.form.validate_destination(&session.root).is_ok();
            if ui.add_enabled(valid, egui::Button::new("Next")).clicked() {
                session.step = session.step.next();
            }
            if ui.button("Back").clicked() {
                session.step = session.step.back();
            }
            if ui.button("Cancel").clicked() {
                *close = true;
            }
        }
        Step::Review => {
            let titled = input.scene_path.is_some();
            let save = needs_save(&session.form, current, titled, input.dirty);
            let label = if save { "Save and Export" } else { "Export" };
            if ui.button(label).clicked() {
                session.notice = None;
                if save {
                    session.awaiting_save = true;
                    *event = Some(Event::Save);
                } else {
                    begin(ui.ctx(), session, input);
                }
            }
            if ui.button("Back").clicked() {
                session.step = session.step.back();
            }
            if ui.button("Cancel").clicked() {
                *close = true;
            }
        }
        Step::Running => {
            ui.add_enabled(false, egui::Button::new("Exporting…"));
        }
        Step::Result => {
            if matches!(session.outcome, Some(Outcome::Failed(_))) && ui.button("Retry").clicked() {
                session.outcome = None;
                session.step = Step::Review;
            }
            if ui.button("Close").clicked() {
                *close = true;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_exporter_rules() {
        assert!(validate_name("Pine Trail").is_ok());
        for bad in ["", " lead", "trail ", "a/b", "CON", "com1", "a.b"] {
            assert!(validate_name(bad).is_err(), "{bad:?}");
        }
        assert!(validate_name(&"a".repeat(101)).is_err());
        assert!(validate_name(&"a".repeat(100)).is_ok());
    }

    #[test]
    fn version_and_window_limits() {
        assert!(validate_version("1.0").is_ok());
        assert!(validate_version("  ").is_err());
        assert!(validate_window(1, 16384).is_ok());
        assert!(validate_window(0, 720).is_err());
        assert!(validate_window(1280, 16385).is_err());
    }

    #[test]
    fn sanitize_always_yields_valid_name() {
        assert_eq!(sanitize_name("Level: 1/2"), "Level  1 2");
        assert_eq!(sanitize_name("***"), "Game");
        assert_eq!(sanitize_name("Untitled"), "Untitled");
        assert!(validate_name(&sanitize_name(&"é".repeat(80))).is_ok());
    }

    #[test]
    fn byte_formatting() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MB");
    }

    #[test]
    fn steps_walk_forward_and_back() {
        assert_eq!(Step::Game.next(), Step::Destination);
        assert_eq!(Step::Destination.next(), Step::Review);
        assert_eq!(Step::Review.next(), Step::Running);
        assert_eq!(Step::Running.next(), Step::Result);
        assert_eq!(Step::Review.back(), Step::Destination);
        assert_eq!(Step::Destination.back(), Step::Game);
        assert_eq!(Step::Game.back(), Step::Game);
        assert_eq!(Step::Running.back(), Step::Running);
        assert_eq!(Step::Result.back(), Step::Result);
        assert!(Step::Game.editable() && !Step::Running.editable());
    }

    fn form() -> Form {
        let mut f = Form::new("Pine Trail".into(), "scenes/start.fw3d".into());
        f.parent = "out".into();
        f
    }

    #[test]
    fn game_validation_and_scene_lists() {
        let mut f = form();
        assert!(f.validate_game().is_ok());
        f.start_scene.clear();
        assert!(f.validate_game().is_err());
        f.start_scene = "a.fw3d".into();
        f.additional = ["a.fw3d".to_owned(), "b.fw3d".to_owned()].into();
        assert_eq!(f.extra_scenes(), vec!["b.fw3d"]);
        assert_eq!(f.included_scenes(), vec!["a.fw3d", "b.fw3d"]);
        f.fullscreen = false;
        f.width = 0;
        assert!(f.validate_game().is_err());
        f.fullscreen = true;
        assert!(f.validate_game().is_ok());
    }

    #[test]
    fn destination_checks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        let out = dir.path().join("out");
        std::fs::create_dir_all(&root).unwrap();
        let mut f = form();
        f.parent = String::new();
        assert!(f.validate_destination(&root).is_err());
        f.parent = out.to_string_lossy().into_owned();
        assert!(f.validate_destination(&root).is_ok());
        std::fs::create_dir_all(out.join("Pine Trail")).unwrap();
        assert!(f.validate_destination(&root).is_err());
        f.parent = root.to_string_lossy().into_owned();
        assert!(f.validate_destination(&root).is_err());
    }

    #[test]
    fn summary_lists_choices() {
        let mut f = form();
        f.additional.insert("b.fw3d".into());
        let s: BTreeMap<_, _> = f.summary().into_iter().collect();
        assert_eq!(s["Window"], "Windowed, 1280 x 720");
        assert_eq!(s["Graphics"], "High");
        assert_eq!(s["Additional scenes"], "b.fw3d");
        f.fullscreen = true;
        let s: BTreeMap<_, _> = f.summary().into_iter().collect();
        assert_eq!(s["Window"], "Fullscreen");
        assert!(s["Destination"].ends_with("Pine Trail"));
    }

    #[test]
    fn save_is_needed_for_dirty_included_or_untitled_scenes() {
        let f = form();
        assert!(needs_save(&f, None, false, false));
        assert!(needs_save(&f, Some("scenes/start.fw3d"), true, true));
        assert!(!needs_save(&f, Some("scenes/start.fw3d"), true, false));
        assert!(!needs_save(&f, Some("other.fw3d"), true, true));
    }

    #[test]
    fn scene_listing_and_relative_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        std::fs::create_dir_all(root.join(".hidden")).unwrap();
        std::fs::write(root.join("scenes/a.fw3d"), "").unwrap();
        std::fs::write(root.join("old.mosswood"), "").unwrap();
        std::fs::write(root.join("notes.txt"), "").unwrap();
        std::fs::write(root.join(".hidden/x.fw3d"), "").unwrap();
        assert_eq!(list_scenes(root), vec!["old.mosswood", "scenes/a.fw3d"]);
        assert_eq!(
            relative_scene(root, &root.join("scenes").join("a.fw3d")).as_deref(),
            Some("scenes/a.fw3d")
        );
        assert_eq!(relative_scene(root, Path::new("elsewhere/a.fw3d")), None);
    }
}
