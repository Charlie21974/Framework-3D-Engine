//! The Script Editor panel: browse, create, edit, save and revert the `.rhai` files in the
//! project's scripts folder, or edit the inline source of the selected entity's script.
//!
//! File access is confined to [`ScriptRoot::scripts_dir`]. Names are relative to that
//! folder ("door.rhai", "ai/guard.rhai"); a component refers to the same file as
//! "scripts/door.rhai".

use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use eframe::egui::{self, RichText, Ui};

use super::{
    INLINE_TEMPLATE, MAX_SOURCE_BYTES, SCRIPT, SCRIPTS_DIR, Script, ScriptRoot, check_relative,
    read_source, resolve_inside, script_editor_ui,
};
use crate::{
    scene::Scene,
    ui::{
        icons::{self, Icon},
        theme,
    },
};

const MAX_FILES: usize = 500;
const MAX_DEPTH: usize = 6;
const RESCAN: Duration = Duration::from_secs(2);
const MAX_LOG: usize = 200;

/// Every `.rhai` file under `dir`, as sorted "a/b.rhai" names. Symbolic links are skipped.
pub fn list_scripts(dir: &Path) -> Vec<String> {
    fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if out.len() >= MAX_FILES {
                return;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if kind.is_symlink() {
                continue;
            }
            let relative = format!("{prefix}{name}");
            if kind.is_dir() {
                if depth < MAX_DEPTH {
                    walk(&entry.path(), &format!("{relative}/"), depth + 1, out);
                }
            } else if kind.is_file() && name.ends_with(".rhai") {
                out.push(relative);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, "", 0, &mut out);
    out.sort();
    out
}

/// Turn what the user typed into a script name: backslashes become slashes, a leading
/// "scripts/" is dropped and ".rhai" is added when missing.
pub fn normalize_name(input: &str) -> Result<String, String> {
    let mut name = input.trim().replace('\\', "/");
    if let Some(rest) = name.strip_prefix("scripts/") {
        name = rest.to_owned();
    }
    if name.is_empty() {
        return Err("enter a file name".into());
    }
    if !name.ends_with(".rhai") {
        name.push_str(".rhai");
    }
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/');
    if !name.chars().all(allowed) {
        return Err("use letters, digits, _ - . and / in file names".into());
    }
    if name
        .split('/')
        .any(|part| part.is_empty() || part.starts_with('.'))
    {
        return Err(format!("\"{name}\" is not a valid file name"));
    }
    check_relative(&name, true)?;
    Ok(name)
}

/// Read `name` from `dir`, refusing anything that resolves outside it or is too large.
pub fn read_script(dir: &Path, name: &str) -> Result<String, String> {
    let path = resolve_inside(dir, name)?;
    read_source(&path, name)
}

/// Write `name` under `dir`, creating subfolders. With `create_only` an existing file is an
/// error. The real target (after symbolic links) must stay inside `dir`.
pub fn write_script(dir: &Path, name: &str, text: &str, create_only: bool) -> Result<(), String> {
    if text.len() > MAX_SOURCE_BYTES {
        return Err(format!("{name} is over {MAX_SOURCE_BYTES} bytes"));
    }
    check_relative(name, true)?;
    fs::create_dir_all(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let real_dir = dir
        .canonicalize()
        .map_err(|error| format!("{}: {error}", dir.display()))?;
    let target = dir.join(name);
    let parent = target.parent().unwrap_or(dir);
    // Check the deepest existing ancestor before creating anything below it.
    let existing = parent
        .ancestors()
        .find(|ancestor| ancestor.exists())
        .unwrap_or(dir);
    let real_existing = existing
        .canonicalize()
        .map_err(|error| format!("{}: {error}", existing.display()))?;
    if !real_existing.starts_with(&real_dir) {
        return Err(format!("{name} is outside the scripts folder"));
    }
    fs::create_dir_all(parent).map_err(|error| format!("{name}: {error}"))?;
    let file_name = target
        .file_name()
        .ok_or_else(|| format!("{name} is not a file name"))?;
    let real_target = parent
        .canonicalize()
        .map_err(|error| format!("{name}: {error}"))?
        .join(file_name);
    if !real_target.starts_with(&real_dir) {
        return Err(format!("{name} is outside the scripts folder"));
    }
    if real_target.exists() {
        if create_only {
            return Err(format!("{name} already exists"));
        }
        let real = real_target
            .canonicalize()
            .map_err(|error| format!("{name}: {error}"))?;
        if !real.starts_with(&real_dir) || !real.is_file() {
            return Err(format!(
                "{name} is not a script file inside the scripts folder"
            ));
        }
    }
    fs::write(&real_target, text).map_err(|error| format!("{name}: {error}"))
}

/// The file being edited and the last text known to be on disk.
struct OpenFile {
    dir: PathBuf,
    name: String,
    saved: String,
}

#[derive(Clone, Debug, PartialEq)]
enum Action {
    Open(String),
    New(String),
    Close,
}

#[derive(Default)]
pub struct ScriptPanel {
    files: Vec<String>,
    scanned: Option<(PathBuf, Instant)>,
    open: Option<OpenFile>,
    buffer: String,
    new_name: String,
    /// Entity whose inline source is being edited instead of a file.
    inline: Option<u32>,
    pending: Option<Action>,
    status: Option<(bool, String)>,
    log: Vec<String>,
}

impl ScriptPanel {
    /// Keep a runtime log line so errors for the open script show under the editor.
    pub fn record_log(&mut self, line: &str) {
        if line.contains(": error: ") {
            self.log.push(line.to_owned());
            if self.log.len() > MAX_LOG {
                self.log.drain(..MAX_LOG / 2);
            }
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.open
            .as_ref()
            .is_some_and(|file| file.saved != self.buffer)
    }

    fn fail(&mut self, error: impl Into<String>) {
        self.status = Some((true, error.into()));
    }

    fn note(&mut self, message: impl Into<String>) {
        self.status = Some((false, message.into()));
    }

    fn rescan(&mut self, dir: &Path) {
        self.files = list_scripts(dir);
        self.scanned = Some((dir.to_path_buf(), Instant::now()));
    }

    fn open_file(&mut self, dir: &Path, name: &str) {
        match read_script(dir, name) {
            Ok(text) => {
                self.buffer.clone_from(&text);
                self.open = Some(OpenFile {
                    dir: dir.to_path_buf(),
                    name: name.to_owned(),
                    saved: text,
                });
                self.inline = None;
                self.status = None;
            }
            Err(error) => self.fail(error),
        }
    }

    fn save(&mut self) -> bool {
        let Some(file) = &mut self.open else {
            return false;
        };
        match write_script(&file.dir, &file.name, &self.buffer, false) {
            Ok(()) => {
                file.saved.clone_from(&self.buffer);
                let message = format!("Saved {}", file.name);
                self.note(message);
                true
            }
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn revert(&mut self) {
        if let Some(file) = &self.open {
            self.buffer.clone_from(&file.saved);
            self.status = None;
        }
    }

    fn perform(&mut self, dir: &Path, action: Action) {
        match action {
            Action::Open(name) => self.open_file(dir, &name),
            Action::New(name) => match write_script(dir, &name, INLINE_TEMPLATE, true) {
                Ok(()) => {
                    self.rescan(dir);
                    self.open_file(dir, &name);
                    self.new_name.clear();
                }
                Err(error) => self.fail(error),
            },
            Action::Close => {
                self.open = None;
                self.buffer.clear();
                self.status = None;
            }
        }
    }

    /// Run `action`, or ask first when it would discard unsaved changes.
    fn request(&mut self, dir: &Path, action: Action) {
        if self.is_dirty() {
            self.pending = Some(action);
        } else {
            self.perform(dir, action);
        }
    }

    /// Draw the panel. Returns true when an entity's inline source changed.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        root: &ScriptRoot,
        scene: &mut Scene,
        selected: Option<u32>,
    ) -> bool {
        let dir = root.scripts_dir();
        let stale = self
            .scanned
            .as_ref()
            .is_none_or(|(scanned, at)| *scanned != dir || at.elapsed() > RESCAN);
        if stale {
            self.rescan(&dir);
        }
        ui.ctx().request_repaint_after(RESCAN);
        let script = selected.and_then(|id| selected_script(scene, id));
        if self.inline.is_some()
            && !script
                .as_ref()
                .is_some_and(|(id, _, script)| Some(*id) == self.inline && script.path.is_empty())
        {
            self.inline = None;
        }

        let mut changed = false;
        egui::ScrollArea::vertical()
            .id_salt("script_editor_panel")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(theme::SPACE_XS);
                if let Some((id, name, script)) = &script {
                    self.selection_ui(ui, &dir, *id, name, script);
                    ui.separator();
                }
                self.files_ui(ui, &dir);
                self.confirm_ui(ui, &dir);
                ui.separator();
                if let Some(id) = self.inline {
                    changed = self.inline_ui(ui, scene, id);
                } else if self.open.is_some() {
                    self.file_ui(ui);
                } else {
                    ui.add_space(theme::SPACE_S);
                    ui.label(
                        RichText::new(
                            "Open a script from the list, create one with New, or select an \
                             entity with a Script component.",
                        )
                        .color(theme::TEXT_MUTED),
                    );
                }
                if let Some((error, message)) = &self.status {
                    ui.add_space(theme::SPACE_XS);
                    let color = if *error {
                        theme::ERROR
                    } else {
                        theme::TEXT_MUTED
                    };
                    ui.label(RichText::new(message).font(theme::small()).color(color));
                }
            });
        changed
    }

    fn selection_ui(&mut self, ui: &mut Ui, dir: &Path, id: u32, name: &str, script: &Script) {
        ui.horizontal_wrapped(|ui| {
            icons::paint(ui, Icon::Mesh, theme::TEXT_MUTED);
            ui.label(RichText::new(name).color(theme::TEXT));
            ui.label(RichText::new("has a script").color(theme::TEXT_FAINT));
            if script.path.is_empty() {
                let editing = self.inline == Some(id);
                if ui
                    .selectable_label(editing, "Edit inline source")
                    .on_hover_text("Edit the source stored in the scene; this is undoable")
                    .clicked()
                {
                    self.inline = if editing { None } else { Some(id) };
                }
            } else if let Some(file) = script.path.strip_prefix("scripts/") {
                let editing = self.open.as_ref().is_some_and(|open| open.name == file)
                    && self.inline.is_none();
                if ui
                    .add_enabled(!editing, egui::Button::new(format!("Edit {}", script.path)))
                    .clicked()
                {
                    self.inline = None;
                    self.request(dir, Action::Open(file.to_owned()));
                }
            } else {
                ui.label(
                    RichText::new(format!("{} is outside scripts/", script.path))
                        .color(theme::WARNING),
                );
            }
        });
    }

    fn files_ui(&mut self, ui: &mut Ui, dir: &Path) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{SCRIPTS_DIR}/")).color(theme::TEXT_MUTED));
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.new_name)
                    .hint_text("new_script.rhai")
                    .desired_width((ui.available_width() - 130.0).max(60.0)),
            );
            let enter =
                response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            let create = ui
                .add_enabled(!self.new_name.trim().is_empty(), egui::Button::new("New"))
                .clicked();
            if create || enter {
                match normalize_name(&self.new_name) {
                    Ok(name) => self.request(dir, Action::New(name)),
                    Err(error) => self.fail(error),
                }
            }
            if ui.button("Refresh").clicked() {
                self.rescan(dir);
            }
        });
        ui.add_space(theme::SPACE_XS);
        let current = self.open.as_ref().map(|file| file.name.clone());
        let mut open = None;
        egui::Frame::new()
            .fill(theme::FIELD)
            .corner_radius(theme::RADIUS)
            .inner_margin(theme::SPACE_XS)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::ScrollArea::vertical()
                    .id_salt("script_files")
                    .max_height(110.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if self.files.is_empty() {
                            ui.label(RichText::new("No .rhai files yet").color(theme::TEXT_FAINT));
                        }
                        for name in &self.files {
                            let selected = current.as_deref() == Some(name.as_str());
                            if ui.selectable_label(selected, name).clicked() && !selected {
                                open = Some(name.clone());
                            }
                        }
                    });
            });
        if let Some(name) = open {
            self.inline = None;
            self.request(dir, Action::Open(name));
        }
    }

    fn confirm_ui(&mut self, ui: &mut Ui, dir: &Path) {
        let Some(action) = self.pending.clone() else {
            return;
        };
        let name = self
            .open
            .as_ref()
            .map_or("this file", |file| file.name.as_str());
        let mut choice = None;
        egui::Frame::new()
            .fill(theme::SELECTED)
            .stroke(egui::Stroke::new(1.0_f32, theme::WARNING))
            .corner_radius(theme::RADIUS)
            .inner_margin(theme::SPACE_S)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new(format!("{name} has unsaved changes.")).color(theme::WARNING),
                );
                ui.horizontal(|ui| {
                    if ui.button("Save and continue").clicked() {
                        choice = Some(true);
                    }
                    if ui.button("Discard changes").clicked() {
                        choice = Some(false);
                    }
                    if ui.button("Cancel").clicked() {
                        self.pending = None;
                    }
                });
            });
        match choice {
            Some(true) if self.save() => {
                self.pending = None;
                self.perform(dir, action);
            }
            Some(false) => {
                self.pending = None;
                self.revert();
                self.perform(dir, action);
            }
            _ => {}
        }
    }

    fn file_ui(&mut self, ui: &mut Ui) {
        let Some(file) = &self.open else {
            return;
        };
        let dirty = self.buffer != file.saved;
        let label = format!("{SCRIPTS_DIR}/{}", file.name);
        let too_big = self.buffer.len() > MAX_SOURCE_BYTES;
        let mut close = false;
        let mut save = false;
        let mut revert = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(&label).color(theme::TEXT));
            if dirty {
                ui.label(
                    RichText::new("● unsaved")
                        .font(theme::small())
                        .color(theme::WARNING),
                )
                .on_hover_text("This file has changes that are not saved to disk");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui.button("Close").clicked();
                revert = ui
                    .add_enabled(dirty, egui::Button::new("Revert"))
                    .on_hover_text("Reload the file from disk, dropping changes")
                    .clicked();
                save = ui
                    .add_enabled(dirty && !too_big, egui::Button::new("Save"))
                    .on_hover_text("Write the file")
                    .clicked();
            });
        });
        if too_big {
            ui.label(
                RichText::new(format!(
                    "Over the {MAX_SOURCE_BYTES} byte limit; it cannot be saved."
                ))
                .color(theme::ERROR),
            );
        }
        script_editor_ui(ui, &label, &mut self.buffer, &self.log);
        if save {
            self.save();
        }
        if revert {
            self.revert();
        }
        if close {
            self.pending = dirty.then_some(Action::Close);
            if !dirty {
                self.open = None;
                self.buffer.clear();
            }
        }
    }

    fn inline_ui(&mut self, ui: &mut Ui, scene: &mut Scene, id: u32) -> bool {
        let Some(entity) = scene.entities.iter_mut().find(|entity| entity.id == id) else {
            return false;
        };
        let Some(Ok(mut script)) = entity.component::<Script>(SCRIPT) else {
            return false;
        };
        let label = format!("inline:{}", entity.name);
        ui.horizontal(|ui| {
            ui.label(RichText::new(&label).color(theme::TEXT));
            ui.label(
                RichText::new("stored in the scene")
                    .font(theme::small())
                    .color(theme::TEXT_FAINT),
            );
        });
        let mut text = script.source.clone();
        script_editor_ui(ui, &label, &mut text, &self.log);
        if text == script.source {
            return false;
        }
        if text.len() > MAX_SOURCE_BYTES {
            self.fail(format!("inline source is over {MAX_SOURCE_BYTES} bytes"));
            return false;
        }
        script.source = text;
        entity.set_component(SCRIPT, &script).is_ok()
    }
}

/// The selected entity's script component: (id, entity name, data).
fn selected_script(scene: &Scene, id: u32) -> Option<(u32, String, Script)> {
    let entity = scene.entity(id)?;
    let script = entity.component::<Script>(SCRIPT)?.ok()?;
    Some((id, entity.name.clone(), script))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "framework3d_panel_{tag}_{}_{}",
                std::process::id(),
                Instant::now().elapsed().as_nanos()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn lists_only_rhai_files_sorted_including_subfolders() {
        let temp = Temp::new("list");
        fs::create_dir_all(temp.0.join("ai")).unwrap();
        fs::write(temp.0.join("b.rhai"), "").unwrap();
        fs::write(temp.0.join("a.rhai"), "").unwrap();
        fs::write(temp.0.join("notes.txt"), "").unwrap();
        fs::write(temp.0.join("ai/guard.rhai"), "").unwrap();
        assert_eq!(list_scripts(&temp.0), ["a.rhai", "ai/guard.rhai", "b.rhai"]);
        assert!(list_scripts(&temp.0.join("missing")).is_empty());
    }

    #[test]
    fn names_are_normalized_and_confined() {
        assert_eq!(normalize_name(" door ").unwrap(), "door.rhai");
        assert_eq!(
            normalize_name("scripts/ai\\guard").unwrap(),
            "ai/guard.rhai"
        );
        for bad in [
            "", "../x", "a/../b", "/abs", "C:/x", "a//b", ".hidden", "sp ace", "x/.rhai",
        ] {
            assert!(normalize_name(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn save_and_read_round_trip_and_reject_escapes() {
        let temp = Temp::new("save");
        write_script(&temp.0, "ai/guard.rhai", "fn start() {}", true).unwrap();
        assert_eq!(
            read_script(&temp.0, "ai/guard.rhai").unwrap(),
            "fn start() {}"
        );
        // Overwrite is fine unless create_only is set.
        write_script(&temp.0, "ai/guard.rhai", "fn stop() {}", false).unwrap();
        assert!(write_script(&temp.0, "ai/guard.rhai", "", true).is_err());
        for bad in [
            "../evil.rhai",
            "a/../../evil.rhai",
            "/tmp/evil.rhai",
            "evil.txt",
        ] {
            assert!(write_script(&temp.0, bad, "x", false).is_err(), "{bad}");
            assert!(read_script(&temp.0, bad).is_err(), "{bad}");
        }
        assert!(!temp.0.parent().unwrap().join("evil.rhai").exists());
    }

    #[test]
    fn size_limit_applies_to_saves_and_loads() {
        let temp = Temp::new("size");
        let big = "x".repeat(MAX_SOURCE_BYTES + 1);
        assert!(write_script(&temp.0, "big.rhai", &big, false).is_err());
        assert!(!temp.0.join("big.rhai").exists());
        fs::write(temp.0.join("big.rhai"), &big).unwrap();
        assert!(read_script(&temp.0, "big.rhai").is_err());
        let exact = "x".repeat(MAX_SOURCE_BYTES);
        write_script(&temp.0, "ok.rhai", &exact, false).unwrap();
        assert_eq!(
            read_script(&temp.0, "ok.rhai").unwrap().len(),
            MAX_SOURCE_BYTES
        );
    }

    #[test]
    fn dirty_flag_follows_edits_save_and_revert() {
        let temp = Temp::new("dirty");
        write_script(&temp.0, "a.rhai", "one", true).unwrap();
        let mut panel = ScriptPanel::default();
        assert!(!panel.is_dirty());
        panel.open_file(&temp.0, "a.rhai");
        assert!(!panel.is_dirty());
        panel.buffer.push_str(" two");
        assert!(panel.is_dirty());
        panel.revert();
        assert_eq!(panel.buffer, "one");
        assert!(!panel.is_dirty());
        panel.buffer = "three".into();
        assert!(panel.save());
        assert!(!panel.is_dirty());
        assert_eq!(read_script(&temp.0, "a.rhai").unwrap(), "three");
    }

    #[test]
    fn unsaved_changes_block_open_until_confirmed() {
        let temp = Temp::new("pending");
        write_script(&temp.0, "a.rhai", "A", true).unwrap();
        write_script(&temp.0, "b.rhai", "B", true).unwrap();
        let mut panel = ScriptPanel::default();
        panel.open_file(&temp.0, "a.rhai");
        panel.request(&temp.0, Action::Open("b.rhai".into()));
        assert!(panel.pending.is_none(), "clean files switch immediately");
        assert_eq!(panel.buffer, "B");
        panel.buffer.push('!');
        panel.request(&temp.0, Action::Open("a.rhai".into()));
        assert_eq!(panel.pending, Some(Action::Open("a.rhai".into())));
        assert_eq!(
            panel.buffer, "B!",
            "nothing is discarded before confirmation"
        );
    }

    #[test]
    fn new_script_uses_the_template_and_refuses_overwrite() {
        let temp = Temp::new("new");
        let mut panel = ScriptPanel::default();
        panel.perform(&temp.0, Action::New("fresh.rhai".into()));
        assert_eq!(panel.buffer, INLINE_TEMPLATE);
        assert!(panel.files.contains(&"fresh.rhai".to_owned()));
        panel.perform(&temp.0, Action::New("fresh.rhai".into()));
        assert!(panel.status.as_ref().is_some_and(|(error, _)| *error));
    }

    #[test]
    fn only_error_lines_are_kept_in_the_log() {
        let mut panel = ScriptPanel::default();
        panel.record_log("scripts/a.rhai:2: error: boom");
        panel.record_log("scripts/a.rhai: reloaded");
        assert_eq!(panel.log.len(), 1);
    }

    #[test]
    fn panel_draws_for_files_inline_scripts_and_no_selection() {
        let temp = Temp::new("draw");
        write_script(&temp.0.join(SCRIPTS_DIR), "a.rhai", "fn start() {}", true).unwrap();
        let root = ScriptRoot::new(temp.0.clone());
        let mut scene = Scene::empty();
        let mut entity = crate::scene::Entity {
            id: 1,
            name: "Door".into(),
            ..Default::default()
        };
        entity.set_component(SCRIPT, &Script::default()).unwrap();
        scene.entities.push(entity);
        let mut panel = ScriptPanel::default();
        panel.open_file(&temp.0.join(SCRIPTS_DIR), "a.rhai");
        panel.buffer.push_str("// edit");
        panel.pending = Some(Action::Close);
        let ctx = egui::Context::default();
        for (selected, inline) in [(None, None), (Some(1), Some(1))] {
            panel.inline = inline;
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    assert!(!panel.ui(ui, &root, &mut scene, selected));
                });
            });
        }
        assert_eq!(panel.files, ["a.rhai"]);
    }

    #[cfg(unix)]
    #[test]
    fn symbolic_links_cannot_escape() {
        let temp = Temp::new("link");
        let outside = Temp::new("outside");
        std::os::unix::fs::symlink(&outside.0, temp.0.join("out")).unwrap();
        assert!(write_script(&temp.0, "out/x.rhai", "x", false).is_err());
        assert!(list_scripts(&temp.0).is_empty());
    }
}
