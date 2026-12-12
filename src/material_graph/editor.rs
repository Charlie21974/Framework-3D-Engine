//! The Material Editor panel: state, file handling, undo and the live preview.
//!
//! Graphs live in `<project>/materials/*.fwmat`. Every file access is confined to that
//! folder (relative names, no `..`, no links that leave it) and file sizes are capped.
//! Undo and redo are a capped stack of whole-graph snapshots, separate from the scene
//! history, because graph edits are file edits.

use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

use eframe::{
    egui::{self, RichText, Ui},
    egui_wgpu::RenderState,
};

use super::{
    canvas::{Canvas, Diagnostics, auto_layout},
    compile::{CompileError, CompileOptions, CompiledMaterial, compile},
    component,
    graph::{EXTENSION, Endpoint, MaterialGraph, NodeId, NodeKind},
    preview::{MaterialPreview, PREVIEW_MATERIAL_GROUP},
    samples,
};
use crate::scene::Scene;
use crate::ui::{
    icons::{self, Icon},
    theme,
};

/// Folder under the project that holds material graphs.
pub const MATERIALS_DIR: &str = "materials";
/// Largest `.fwmat` file the editor reads or writes.
pub const MAX_FILE_BYTES: usize = 1024 * 1024;
const MAX_FILES: usize = 500;
const MAX_DEPTH: usize = 4;
const MAX_UNDO: usize = 64;
const RESCAN: Duration = Duration::from_secs(2);
/// Shortest gap between preview pipeline rebuilds while a value is being dragged.
const REBUILD_GAP: Duration = Duration::from_millis(60);

// ---------------------------------------------------------------------------------------
// File handling, confined to the materials folder
// ---------------------------------------------------------------------------------------

/// Turn what the user typed into a file name: backslashes become slashes, a leading
/// "materials/" is dropped and ".fwmat" is added when missing.
pub fn normalize_name(input: &str) -> Result<String, String> {
    let mut name = input.trim().replace('\\', "/");
    if let Some(rest) = name.strip_prefix("materials/") {
        name = rest.to_owned();
    }
    if name.is_empty() {
        return Err("Enter a file name.".into());
    }
    if !name.ends_with(&format!(".{EXTENSION}")) {
        name.push_str(&format!(".{EXTENSION}"));
    }
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ' ');
    if !name.chars().all(allowed) {
        return Err("Use letters, digits, spaces and _ - . / in file names.".into());
    }
    if name
        .split('/')
        .any(|part| part.is_empty() || part.starts_with('.'))
    {
        return Err(format!("\"{name}\" is not a valid file name."));
    }
    check_relative(&name)?;
    Ok(name)
}

/// A name must be a relative path of plain components ending in `.fwmat`.
pub fn check_relative(name: &str) -> Result<(), String> {
    let candidate = Path::new(name);
    if name.is_empty() || name.contains(':') {
        return Err(format!("\"{name}\" is not a materials-relative path."));
    }
    if !candidate
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "\"{name}\" must stay inside the materials folder (no absolute paths or \"..\")."
        ));
    }
    if candidate.extension().and_then(|ext| ext.to_str()) != Some(EXTENSION) {
        return Err(format!("\"{name}\" is not a .{EXTENSION} file."));
    }
    Ok(())
}

/// Join a checked name to `dir` and make sure the real file stays inside it.
pub fn resolve_inside(dir: &Path, name: &str) -> Result<PathBuf, String> {
    check_relative(name)?;
    let real = dir
        .join(name)
        .canonicalize()
        .map_err(|_| format!("{name} was not found."))?;
    let real_dir = dir
        .canonicalize()
        .map_err(|_| format!("{} was not found.", dir.display()))?;
    if !real.starts_with(&real_dir) {
        return Err(format!("{name} is outside the materials folder."));
    }
    Ok(real)
}

/// Every `.fwmat` file under `dir` as sorted "a/b.fwmat" names. Links are skipped.
pub fn list_materials(dir: &Path) -> Vec<String> {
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
            } else if kind.is_file() && name.ends_with(&format!(".{EXTENSION}")) {
                out.push(relative);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, "", 0, &mut out);
    out.sort();
    out
}

/// Read and parse `name` from `dir`, refusing anything outside it or over the size cap.
pub fn read_material(dir: &Path, name: &str) -> Result<MaterialGraph, String> {
    use std::io::Read;
    let path = resolve_inside(dir, name)?;
    let metadata = fs::metadata(&path).map_err(|error| format!("{name}: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{name} is not a regular file."));
    }
    let mut text = String::new();
    fs::File::open(&path)
        .and_then(|file| {
            file.take(MAX_FILE_BYTES as u64 + 1)
                .read_to_string(&mut text)
        })
        .map_err(|error| format!("{name}: {error}"))?;
    if text.len() > MAX_FILE_BYTES {
        return Err(format!("{name} is over {MAX_FILE_BYTES} bytes."));
    }
    MaterialGraph::from_json(&text).map_err(|error| format!("{name}: {error}"))
}

/// Write `graph` as `name` under `dir`, creating subfolders. With `create_only` an existing
/// file is an error. The real target (after links) must stay inside `dir`.
pub fn write_material(
    dir: &Path,
    name: &str,
    graph: &MaterialGraph,
    create_only: bool,
) -> Result<(), String> {
    let text = graph.to_json()?;
    if text.len() > MAX_FILE_BYTES {
        return Err(format!("{name} would be over {MAX_FILE_BYTES} bytes."));
    }
    check_relative(name)?;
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
        return Err(format!("{name} is outside the materials folder."));
    }
    fs::create_dir_all(parent).map_err(|error| format!("{name}: {error}"))?;
    let file_name = target
        .file_name()
        .ok_or_else(|| format!("{name} is not a file name."))?;
    let real_target = parent
        .canonicalize()
        .map_err(|error| format!("{name}: {error}"))?
        .join(file_name);
    if !real_target.starts_with(&real_dir) {
        return Err(format!("{name} is outside the materials folder."));
    }
    if real_target.exists() {
        if create_only {
            return Err(format!("{name} already exists."));
        }
        let real = real_target
            .canonicalize()
            .map_err(|error| format!("{name}: {error}"))?;
        if !real.starts_with(&real_dir) || !real.is_file() {
            return Err(format!(
                "{name} is not a material file inside the materials folder."
            ));
        }
    }
    fs::write(&real_target, text).map_err(|error| format!("{name}: {error}"))
}

// ---------------------------------------------------------------------------------------
// Editor state
// ---------------------------------------------------------------------------------------

/// The starting points offered by New.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample {
    Starter,
    LayeredGround,
    AnimatedRim,
}

impl Sample {
    pub const ALL: [Sample; 3] = [Sample::Starter, Sample::LayeredGround, Sample::AnimatedRim];

    pub fn label(self) -> &'static str {
        match self {
            Sample::Starter => "Starter",
            Sample::LayeredGround => "Layered ground",
            Sample::AnimatedRim => "Animated rim",
        }
    }

    /// The sample graph, laid out in columns.
    pub fn graph(self) -> MaterialGraph {
        let mut graph = match self {
            Sample::Starter => samples::starter(),
            Sample::LayeredGround => samples::layered_ground(),
            Sample::AnimatedRim => samples::animated_rim(),
        };
        auto_layout(&mut graph);
        graph
    }
}

/// Something that replaces the open graph; it asks first when that would lose edits.
#[derive(Clone, Debug, PartialEq)]
enum Action {
    Open(String),
    New(Sample),
    Revert,
}

/// Whether two graphs differ in anything but node positions (so the shader is unchanged).
fn same_logic(a: &MaterialGraph, b: &MaterialGraph) -> bool {
    a.links == b.links
        && a.nodes.len() == b.nodes.len()
        && a.nodes
            .iter()
            .zip(&b.nodes)
            .all(|(x, y)| x.id == y.id && x.kind == y.kind && x.values == y.values)
}

pub struct MaterialEditor {
    graph: MaterialGraph,
    /// The graph as last loaded or saved; the dirty flag compares against it.
    saved: MaterialGraph,
    /// The open file relative to the materials folder; `None` for an unsaved graph.
    name: Option<String>,
    /// The project folder the materials folder lives in.
    project: Option<PathBuf>,
    path: Option<PathBuf>,
    files: Vec<String>,
    scanned: Option<Instant>,
    name_input: String,
    undo: Vec<MaterialGraph>,
    redo: Vec<MaterialGraph>,
    /// An edit gesture (a drag, typing) is in progress and already has its snapshot.
    gesture: bool,
    compiled: Option<CompiledMaterial>,
    /// The same graph compiled for the preview's bind group.
    preview_compiled: Option<CompiledMaterial>,
    errors: Vec<CompileError>,
    warnings: Vec<String>,
    preview_error: Option<String>,
    diagnostics: Diagnostics,
    preview: Option<MaterialPreview>,
    /// The compiled material has not been given to the preview yet.
    preview_stale: bool,
    last_build: Option<Instant>,
    started: Instant,
    pending: Option<Action>,
    status: Option<(bool, String)>,
    canvas: Canvas,
}

impl MaterialEditor {
    /// With no GPU context (headless tests) the preview is off and everything else works.
    pub fn new(render_state: Option<&RenderState>) -> Self {
        let graph = samples::starter();
        let mut editor = Self {
            saved: graph.clone(),
            graph,
            name: None,
            project: None,
            path: None,
            files: Vec::new(),
            scanned: None,
            name_input: String::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            gesture: false,
            compiled: None,
            preview_compiled: None,
            errors: Vec::new(),
            warnings: Vec::new(),
            preview_error: None,
            diagnostics: Diagnostics::default(),
            preview: render_state.map(MaterialPreview::new),
            preview_stale: true,
            last_build: None,
            started: Instant::now(),
            pending: None,
            status: None,
            canvas: Canvas::default(),
        };
        editor.recompile();
        editor.canvas.request_fit();
        editor
    }

    // -- Engine-facing API ------------------------------------------------------------

    /// The open file, when the graph has been saved or opened from disk.
    pub fn current_path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The current graph compiled for the engine, when it is valid.
    pub fn compiled(&self) -> Option<&CompiledMaterial> {
        self.compiled.as_ref()
    }

    // -- Queries ----------------------------------------------------------------------

    pub fn graph(&self) -> &MaterialGraph {
        &self.graph
    }

    pub fn is_dirty(&self) -> bool {
        self.graph != self.saved
    }

    pub fn file_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub fn errors(&self) -> &[CompileError] {
        &self.errors
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Why the preview could not build the current material, if it could not.
    pub fn preview_error(&self) -> Option<&str> {
        self.preview_error.as_deref()
    }

    pub fn has_preview(&self) -> bool {
        self.preview.is_some()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// The last message for the user: (is_error, text).
    pub fn status(&self) -> Option<(bool, &str)> {
        self.status
            .as_ref()
            .map(|(error, text)| (*error, text.as_str()))
    }

    pub fn materials_dir(&self) -> Option<PathBuf> {
        self.project
            .as_ref()
            .map(|project| project.join(MATERIALS_DIR))
    }

    // -- Editing ----------------------------------------------------------------------

    fn push_undo(&mut self, snapshot: MaterialGraph) {
        self.undo.push(snapshot);
        if self.undo.len() > MAX_UNDO {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Apply a programmatic edit as one undo step. The compiled material and the
    /// diagnostics follow it.
    pub fn edit<R>(&mut self, edit: impl FnOnce(&mut MaterialGraph) -> R) -> R {
        let before = self.graph.clone();
        let result = edit(&mut self.graph);
        self.commit(before, false);
        result
    }

    /// Record the effect of an edit made to `self.graph` since `before` was cloned.
    /// With `continuing`, a change extends the open gesture instead of adding an undo step.
    fn commit(&mut self, before: MaterialGraph, continuing: bool) {
        if self.graph == before {
            return;
        }
        if !(continuing && self.gesture) {
            self.push_undo(before.clone());
        }
        self.gesture = continuing;
        if !same_logic(&self.graph, &before) {
            self.recompile();
        }
    }

    pub fn add_node(&mut self, kind: NodeKind, position: [f32; 2]) -> NodeId {
        self.edit(|graph| graph.add_node(kind, position))
    }

    pub fn remove_node(&mut self, id: NodeId) -> bool {
        if self.graph.output_node() == Some(id) {
            return false;
        }
        self.edit(|graph| graph.remove_node(id))
    }

    pub fn connect(&mut self, from: Endpoint, to: Endpoint) -> Result<(), String> {
        let before = self.graph.clone();
        let result = self.graph.connect(from, to);
        self.commit(before, false);
        result
    }

    pub fn disconnect(&mut self, to: &Endpoint) -> bool {
        self.edit(|graph| graph.disconnect(to))
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.undo.pop() else {
            return false;
        };
        let current = std::mem::replace(&mut self.graph, previous);
        self.redo.push(current);
        self.after_swap();
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        let current = std::mem::replace(&mut self.graph, next);
        self.undo.push(current);
        self.after_swap();
        true
    }

    fn after_swap(&mut self) {
        self.gesture = false;
        self.canvas.forget_missing(&self.graph);
        self.recompile();
    }

    // -- Compile and preview ----------------------------------------------------------

    fn recompile(&mut self) {
        match compile(&self.graph, &CompileOptions::default()) {
            Ok(compiled) => {
                self.errors.clear();
                self.compiled = Some(compiled);
                self.preview_compiled = self
                    .preview
                    .is_some()
                    .then(|| {
                        compile(
                            &self.graph,
                            &CompileOptions {
                                bind_group: PREVIEW_MATERIAL_GROUP,
                            },
                        )
                        .ok()
                    })
                    .flatten();
                self.preview_stale = true;
            }
            Err(errors) => {
                self.errors = errors;
                self.compiled = None;
                self.preview_compiled = None;
            }
        }
        self.rebuild_diagnostics();
    }

    fn rebuild_diagnostics(&mut self) {
        let mut diagnostics = Diagnostics::default();
        for error in &self.errors {
            let text = match error.node.and_then(|id| self.graph.node(id)) {
                Some(node) => format!("{} (#{}): {}", node.kind.title(), node.id, error.message),
                None => error.message.clone(),
            };
            if let Some(id) = error.node {
                diagnostics
                    .node_errors
                    .entry(id)
                    .or_insert_with(|| error.message.clone());
            }
            diagnostics.lines.push((true, text));
        }
        if let Some(error) = &self.preview_error {
            diagnostics.lines.push((true, error.clone()));
        }
        for warning in &self.warnings {
            diagnostics.lines.push((false, warning.clone()));
        }
        self.diagnostics = diagnostics;
    }

    /// Hand the compiled material to the preview, at most every [`REBUILD_GAP`], then draw it.
    fn update_preview(&mut self, ctx: &egui::Context) {
        if self.preview.is_none() {
            return;
        }
        if self.preview_stale && self.preview_compiled.is_some() {
            let wait = self
                .last_build
                .map(|at| REBUILD_GAP.saturating_sub(at.elapsed()))
                .unwrap_or_default();
            if wait.is_zero() {
                self.preview_stale = false;
                self.last_build = Some(Instant::now());
                let result = match (&mut self.preview, &self.preview_compiled) {
                    (Some(preview), Some(compiled)) => {
                        preview.set_material(compiled, self.project.as_deref())
                    }
                    _ => Ok(Vec::new()),
                };
                match result {
                    Ok(warnings) => {
                        self.preview_error = None;
                        self.warnings = warnings;
                    }
                    Err(error) => {
                        self.preview_error = Some(error);
                        self.warnings.clear();
                    }
                }
                self.rebuild_diagnostics();
            } else {
                ctx.request_repaint_after(wait);
            }
        }
        let time = self.started.elapsed().as_secs_f32();
        if let Some(preview) = &mut self.preview {
            preview.render(time);
        }
        if self.compiled.as_ref().is_some_and(|c| c.uses_time) {
            ctx.request_repaint();
        }
    }
    // -- Files ------------------------------------------------------------------------

    fn set_graph(&mut self, graph: MaterialGraph, name: Option<String>) {
        self.saved = graph.clone();
        self.graph = graph;
        self.undo.clear();
        self.redo.clear();
        self.gesture = false;
        self.path = match (&name, self.materials_dir()) {
            (Some(name), Some(dir)) => Some(dir.join(name)),
            _ => None,
        };
        self.name_input = name
            .clone()
            .unwrap_or_else(|| default_file_name(&self.graph.name));
        self.name = name;
        self.canvas.reset();
        self.canvas.request_fit();
        self.preview_error = None;
        self.warnings.clear();
        self.recompile();
    }

    fn fail(&mut self, error: impl Into<String>) {
        self.status = Some((true, error.into()));
    }

    fn note(&mut self, message: impl Into<String>) {
        self.status = Some((false, message.into()));
    }

    fn rescan(&mut self) {
        self.files = self
            .materials_dir()
            .map(|dir| list_materials(&dir))
            .unwrap_or_default();
        self.scanned = Some(Instant::now());
    }

    /// Open `name` from the materials folder, replacing the graph.
    pub fn open(&mut self, name: &str) -> Result<(), String> {
        let dir = self.materials_dir().ok_or("There is no project folder.")?;
        let graph = read_material(&dir, name)?;
        self.set_graph(graph, Some(name.to_owned()));
        self.status = None;
        Ok(())
    }

    /// Start from a sample, unsaved.
    pub fn new_from(&mut self, sample: Sample) {
        self.set_graph(sample.graph(), None);
        self.status = None;
    }

    /// Write the graph to the open file.
    pub fn save(&mut self) -> Result<(), String> {
        match self.name.clone() {
            Some(name) => self.save_to(&name, false),
            None => {
                let name = normalize_name(&self.name_input)?;
                self.save_to(&name, true)
            }
        }
    }

    /// Write the graph under a new name; an existing file is never overwritten.
    pub fn save_as(&mut self, input: &str) -> Result<(), String> {
        let name = normalize_name(input)?;
        self.save_to(&name, true)
    }

    fn save_to(&mut self, name: &str, create_only: bool) -> Result<(), String> {
        let dir = self.materials_dir().ok_or("There is no project folder.")?;
        write_material(&dir, name, &self.graph, create_only)?;
        self.saved = self.graph.clone();
        self.path = Some(dir.join(name));
        self.name = Some(name.to_owned());
        self.name_input = name.to_owned();
        self.rescan();
        self.note(format!("Saved {name}"));
        Ok(())
    }

    /// Reload the open file, discarding edits. Without a file it restores the last
    /// loaded or sampled graph.
    pub fn revert(&mut self) -> Result<(), String> {
        match self.name.clone() {
            Some(name) => self.open(&name),
            None => {
                let saved = self.saved.clone();
                self.set_graph(saved, None);
                Ok(())
            }
        }
    }

    fn perform(&mut self, action: Action) {
        let result = match action {
            Action::Open(name) => self.open(&name),
            Action::New(sample) => {
                self.new_from(sample);
                Ok(())
            }
            Action::Revert => self.revert(),
        };
        if let Err(error) = result {
            self.fail(error);
        }
    }

    /// Run `action`, or ask first when it would discard unsaved changes.
    fn request(&mut self, action: Action) {
        if self.is_dirty() {
            self.pending = Some(action);
        } else {
            self.perform(action);
        }
    }

    fn sync_project(&mut self, project: &Path) {
        if self.project.as_deref() == Some(project) {
            return;
        }
        self.project = Some(project.to_path_buf());
        // The open file belonged to the old project: keep the graph, but it is unsaved now.
        self.name = None;
        self.path = None;
        self.preview_stale = true;
        self.rescan();
    }

    // -- UI ---------------------------------------------------------------------------

    /// Draw the panel. `project` is the project folder; graphs live in its `materials/`.
    /// Returns true when the scene changed (Assign to selection or Clear), so the caller
    /// records one undo step.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        project: &Path,
        scene: &mut Scene,
        selected: Option<u32>,
    ) -> bool {
        self.sync_project(project);
        if self.scanned.is_none_or(|at| at.elapsed() > RESCAN) {
            self.rescan();
        }
        ui.ctx().request_repaint_after(RESCAN);
        self.toolbar_ui(ui);
        let scene_changed = self.assign_ui(ui, scene, selected);
        self.confirm_ui(ui);
        ui.add_space(theme::SPACE_XS);

        let full = ui.available_rect_before_wrap();
        let side_width = if full.width() > 560.0 { 232.0 } else { 176.0 };
        let (side_rect, canvas_rect) = {
            let (side, rest) = full.split_left_right_at_x(full.left() + side_width);
            (side, rest.shrink2(egui::vec2(theme::SPACE_XS, 0.0)))
        };
        ui.allocate_rect(full, egui::Sense::hover());

        let mut side = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(side_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        side.set_clip_rect(side_rect.intersect(ui.clip_rect()));
        self.sidebar_ui(&mut side);

        let before = self.graph.clone();
        self.canvas
            .show(ui, canvas_rect, &mut self.graph, &self.diagnostics);
        // A gesture continues while the pointer or a text field is held.
        let held = ui.input(|input| input.pointer.any_down())
            || ui.ctx().memory(|memory| memory.focused().is_some());
        let continuing = self.gesture || held;
        self.commit(before, continuing && held);
        if !held {
            self.gesture = false;
        }
        self.update_preview(ui.ctx());
        scene_changed
    }

    /// The project-relative path ("materials/a/b.fwmat") that Assign would store, or why
    /// it cannot be assigned right now.
    pub fn assignable_path(&self) -> Result<String, &'static str> {
        match (&self.name, &self.path, &self.project) {
            (Some(name), Some(_), Some(_)) if !self.is_dirty() => {
                Ok(format!("{MATERIALS_DIR}/{}", name.replace('\\', "/")))
            }
            _ => Err("Save the graph first"),
        }
    }

    /// Why `selected` cannot take a graph material, if it cannot.
    fn selection_problem(scene: &Scene, selected: Option<u32>) -> Result<u32, &'static str> {
        let id = selected
            .filter(|id| scene.entity(*id).is_some_and(|e| e.mesh.is_some()))
            .ok_or("Select a mesh")?;
        if scene.is_locked(id) {
            return Err("Selection is locked");
        }
        Ok(id)
    }

    /// Why Assign to selection is unavailable, or the path it would store.
    pub fn assign_check(
        &self,
        scene: &Scene,
        selected: Option<u32>,
    ) -> Result<(u32, String), &'static str> {
        let path = self.assignable_path()?;
        let id = Self::selection_problem(scene, selected)?;
        Ok((id, path))
    }

    /// Set the open, saved graph as the selected mesh's graph material.
    pub fn assign_to_selection(
        &self,
        scene: &mut Scene,
        selected: Option<u32>,
    ) -> Result<(), &'static str> {
        let (id, path) = self.assign_check(scene, selected)?;
        let entity = scene.entity_mut(id).ok_or("Select a mesh")?;
        entity.components.insert(
            component::KEY.to_owned(),
            serde_json::json!({ "path": path }),
        );
        Ok(())
    }

    /// Remove the selection's graph material. True when something was removed.
    pub fn clear_selection(scene: &mut Scene, selected: Option<u32>) -> bool {
        let Ok(id) = Self::selection_problem(scene, selected) else {
            return false;
        };
        scene
            .entity_mut(id)
            .is_some_and(|entity| entity.components.remove(component::KEY).is_some())
    }

    /// The graph path the selected entity currently uses, if any.
    pub fn selection_graph(scene: &Scene, selected: Option<u32>) -> Option<String> {
        let entity = scene.entity(selected?)?;
        let data = entity
            .component::<component::GraphMaterial>(component::KEY)?
            .ok()?;
        (!data.path.is_empty()).then_some(data.path)
    }

    fn assign_ui(&mut self, ui: &mut Ui, scene: &mut Scene, selected: Option<u32>) -> bool {
        let mut changed = false;
        let check = self.assign_check(scene, selected);
        ui.horizontal_wrapped(|ui| {
            let button = ui
                .add_enabled(check.is_ok(), egui::Button::new("Assign to selection"))
                .on_hover_text("Use the open graph as the selected mesh's material")
                .on_disabled_hover_text(check.as_ref().err().copied().unwrap_or(""));
            if button.clicked() && self.assign_to_selection(scene, selected).is_ok() {
                changed = true;
            }
            if let Some(path) = Self::selection_graph(scene, selected) {
                ui.label(
                    RichText::new(format!("Selection uses {path}"))
                        .font(theme::small())
                        .color(theme::TEXT_MUTED),
                );
                if ui.small_button("Open").clicked() {
                    match component::graph_name(&path) {
                        Ok(name) => self.request(Action::Open(name.to_owned())),
                        Err(error) => self.fail(error),
                    }
                }
                let clearable = Self::selection_problem(scene, selected).is_ok();
                if ui
                    .add_enabled(clearable, egui::Button::new("Clear").small())
                    .on_hover_text("Restore the mesh's normal material")
                    .on_disabled_hover_text("Selection is locked")
                    .clicked()
                    && Self::clear_selection(scene, selected)
                {
                    changed = true;
                }
            }
        });
        changed
    }

    fn toolbar_ui(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.menu_button("New", |ui| {
                for sample in Sample::ALL {
                    if ui.button(sample.label()).clicked() {
                        self.request(Action::New(sample));
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text("Start a new material from a sample");
            let can_save = self.project.is_some() && (self.is_dirty() || self.name.is_none());
            if ui
                .add_enabled(can_save, egui::Button::new("Save"))
                .on_hover_text("Write the material to its .fwmat file")
                .clicked()
            {
                match self.save() {
                    Ok(()) => {}
                    Err(error) => self.fail(error),
                }
            }
            if ui
                .add_enabled(self.is_dirty(), egui::Button::new("Revert"))
                .on_hover_text("Discard changes and reload the saved material")
                .clicked()
            {
                self.request(Action::Revert);
            }
            ui.separator();
            if ui
                .add_enabled(self.can_undo(), egui::Button::new("Undo"))
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(self.can_redo(), egui::Button::new("Redo"))
                .clicked()
            {
                self.redo();
            }
            ui.separator();
            if ui
                .add_enabled(
                    self.canvas.has_selection(),
                    egui::Button::new("Delete selected"),
                )
                .on_hover_text("Delete the selected nodes (the output node stays)")
                .clicked()
            {
                let ids = self.canvas.selection();
                let before = self.graph.clone();
                let output = self.graph.output_node();
                for id in ids.into_iter().filter(|id| Some(*id) != output) {
                    self.graph.remove_node(id);
                }
                self.canvas.forget_missing(&self.graph);
                self.commit(before, false);
            }
            if ui
                .button("Arrange")
                .on_hover_text("Lay the nodes out in columns by their distance to the output")
                .clicked()
            {
                self.edit(auto_layout);
                self.canvas.request_fit();
            }
            if ui.button("Fit view").clicked() {
                self.canvas.request_fit();
            }
        });
        ui.horizontal(|ui| {
            icons::paint(ui, Icon::Mesh, theme::TEXT_MUTED);
            let title = self
                .name
                .clone()
                .unwrap_or_else(|| format!("{} (unsaved)", self.graph.name));
            ui.label(RichText::new(title).color(theme::TEXT));
            if self.is_dirty() {
                ui.label(RichText::new("modified").color(theme::WARNING))
                    .on_hover_text("There are unsaved changes");
            }
            if let Some((error, message)) = &self.status {
                let color = if *error {
                    theme::ERROR
                } else {
                    theme::TEXT_MUTED
                };
                ui.label(RichText::new(message).font(theme::small()).color(color));
            }
        });
    }

    fn confirm_ui(&mut self, ui: &mut Ui) {
        let Some(action) = self.pending.clone() else {
            return;
        };
        let name = self
            .name
            .clone()
            .unwrap_or_else(|| "This material".to_owned());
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
            Some(true) => match self.save() {
                Ok(()) => {
                    self.pending = None;
                    self.perform(action);
                }
                Err(error) => self.fail(error),
            },
            Some(false) => {
                self.pending = None;
                // Mark the graph clean so the action does not ask again.
                self.graph = self.saved.clone();
                self.perform(action);
            }
            None => {}
        }
    }

    fn sidebar_ui(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical()
            .id_salt("material_editor_side")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.files_ui(ui);
                ui.add_space(theme::SPACE_S);
                self.preview_ui(ui);
            });
    }

    fn files_ui(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            icons::paint(ui, Icon::Folder, theme::TEXT_MUTED);
            ui.label(RichText::new(format!("{MATERIALS_DIR}/")).color(theme::TEXT_MUTED));
        });
        let current = self.name.clone();
        let dirty = self.is_dirty();
        let mut open = None;
        egui::Frame::new()
            .fill(theme::FIELD)
            .corner_radius(theme::RADIUS)
            .inner_margin(theme::SPACE_XS)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::ScrollArea::vertical()
                    .id_salt("material_files")
                    .max_height(120.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if self.files.is_empty() {
                            ui.label(RichText::new("No .fwmat files yet").color(theme::TEXT_FAINT));
                        }
                        for name in &self.files {
                            let selected = current.as_deref() == Some(name.as_str());
                            let label = if selected && dirty {
                                format!("{name} *")
                            } else {
                                name.clone()
                            };
                            if ui.selectable_label(selected, label).clicked() && !selected {
                                open = Some(name.clone());
                            }
                        }
                    });
            });
        if let Some(name) = open {
            self.request(Action::Open(name));
        }
        ui.add_space(theme::SPACE_XS);
        ui.add(
            egui::TextEdit::singleline(&mut self.name_input)
                .hint_text("name.fwmat")
                .desired_width(ui.available_width()),
        );
        ui.horizontal(|ui| {
            let enabled = self.project.is_some() && !self.name_input.trim().is_empty();
            if ui
                .add_enabled(enabled, egui::Button::new("Save As"))
                .on_hover_text("Save a copy under this name (never overwrites a file)")
                .clicked()
            {
                let input = self.name_input.clone();
                if let Err(error) = self.save_as(&input) {
                    self.fail(error);
                }
            }
            if ui.button("Refresh").clicked() {
                self.rescan();
            }
        });
    }

    fn preview_ui(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Preview")
                .font(theme::small())
                .color(theme::TEXT_MUTED),
        );
        let side = ui.available_width().clamp(64.0, 360.0);
        match &self.preview {
            Some(preview) => {
                let image = egui::Image::new(egui::load::SizedTexture::new(
                    preview.texture_id(),
                    egui::vec2(side, side),
                ))
                .corner_radius(theme::RADIUS);
                ui.add(image);
            }
            None => {
                ui.label(
                    RichText::new("Live preview needs a GPU context and is off.")
                        .color(theme::TEXT_FAINT),
                );
            }
        }
        if self.compiled.is_none() && !self.errors.is_empty() {
            ui.label(
                RichText::new("Showing the last valid material; fix the errors to update it.")
                    .font(theme::small())
                    .color(theme::WARNING),
            );
        }
    }
}

fn default_file_name(graph_name: &str) -> String {
    let stem: String = graph_name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let stem = stem.trim_matches('_');
    format!(
        "{}.{EXTENSION}",
        if stem.is_empty() { "material" } else { stem }
    )
}
