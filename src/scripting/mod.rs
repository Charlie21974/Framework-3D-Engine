//! Rhai scripting. A `script` component attaches a `.rhai` file from the project (or inline
//! source) to an entity; [`system::ScriptSystem`] runs it in play mode inside a sandboxed engine.
//!
//! A script may define any of these functions. `this` is the instance's state map, which
//! starts with the component's parameters and survives hot reloads.
//!
//! ```rhai
//! fn start() { this.base = position(); }
//! fn update(dt) { set_position(this.base + vec3(0.0, sin(time()), 0.0)); }
//! fn on_event(event) { if event.type == "trigger_entered" { log("hello"); } }
//! fn stop() { }
//! fn on_reload() { }  // after a hot reload, instead of start()
//! ```
//!
//! Paths in the component are relative to the project root (the folder of the saved scene,
//! see [`project_root`]); `import` is resolved only from its `scripts` folder.

mod api;
mod engine;
mod panel;
mod system;
#[cfg(test)]
mod tests;

use std::{
    cell::RefCell,
    path::{Component, Path, PathBuf},
    rc::Rc,
};

use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::components::ComponentInfo;

pub use panel::ScriptPanel;
pub use system::systems;

pub const SCRIPT: &str = "script";
/// The folder under the project root that holds scripts and importable modules.
pub const SCRIPTS_DIR: &str = "scripts";
/// Largest script file or inline source that is loaded, in bytes.
pub const MAX_SOURCE_BYTES: usize = 256 * 1024;

pub const COMPONENTS: &[ComponentInfo] = &[ComponentInfo {
    key: SCRIPT,
    label: "Script",
    description: "Runs a Rhai script while playing: start(), update(dt), on_event(event) and \
                  stop(). Use a .rhai file from the project's scripts folder or inline source; \
                  parameters become fields of `this`.",
    default: script_default,
    validate: script_validate,
    inspector: Some(script_inspector),
}];

/// The data of a `script` component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Script {
    /// A `.rhai` file relative to the project root, e.g. "scripts/door.rhai". Wins over `source`.
    pub path: String,
    /// Inline source, used when `path` is empty.
    pub source: String,
    pub enabled: bool,
    /// Exposed parameters, copied into `this` when the script starts.
    pub params: Map<String, Value>,
}

pub const INLINE_TEMPLATE: &str = "fn start() {\n}\n\nfn update(dt) {\n}\n";

impl Default for Script {
    fn default() -> Self {
        Self {
            path: String::new(),
            source: INLINE_TEMPLATE.into(),
            enabled: true,
            params: Map::new(),
        }
    }
}

impl Script {
    pub fn checked(self) -> Result<Self, String> {
        if self.path.is_empty() {
            if self.source.trim().is_empty() {
                return Err("set a script path or inline source".into());
            }
        } else {
            check_relative(&self.path, true)?;
        }
        if self.source.len() > MAX_SOURCE_BYTES {
            return Err(format!("inline source is over {MAX_SOURCE_BYTES} bytes"));
        }
        Ok(self)
    }
}

fn script_default() -> Value {
    serde_json::to_value(Script::default()).unwrap_or(Value::Null)
}

fn script_validate(value: &Value) -> Result<(), String> {
    Script::deserialize(value)
        .map_err(|error| error.to_string())?
        .checked()
        .map(drop)
}

/// Accept only plain relative paths: no root, drive, `..` or `.` parts.
pub(crate) fn check_relative(path: &str, rhai_file: bool) -> Result<(), String> {
    let candidate = Path::new(path);
    if path.is_empty() || path.contains(':') {
        return Err(format!("\"{path}\" is not a project-relative path"));
    }
    if !candidate
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "\"{path}\" must stay inside the project (no absolute paths or \"..\")"
        ));
    }
    if rhai_file && candidate.extension().and_then(|ext| ext.to_str()) != Some("rhai") {
        return Err(format!("\"{path}\" is not a .rhai file"));
    }
    Ok(())
}

/// Join a checked relative path to `base` and make sure the real file stays inside it,
/// following symbolic links.
pub(crate) fn resolve_inside(base: &Path, relative: &str) -> Result<PathBuf, String> {
    check_relative(relative, true)?;
    let joined = base.join(relative);
    let real = joined
        .canonicalize()
        .map_err(|_| format!("{relative} was not found"))?;
    let real_base = base
        .canonicalize()
        .map_err(|_| format!("{} was not found", base.display()))?;
    if !real.starts_with(&real_base) {
        return Err(format!("{relative} is outside {}", base.display()));
    }
    Ok(real)
}

pub(crate) fn read_source(path: &Path, label: &str) -> Result<String, String> {
    use std::io::Read;
    let metadata = std::fs::metadata(path).map_err(|error| format!("{label}: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{label}: expected a regular file"));
    }
    let mut source = String::new();
    std::fs::File::open(path)
        .and_then(|file| {
            file.take(MAX_SOURCE_BYTES as u64 + 1)
                .read_to_string(&mut source)
        })
        .map_err(|error| format!("{label}: {error}"))?;
    if source.len() > MAX_SOURCE_BYTES {
        return Err(format!("{label}: file is over {MAX_SOURCE_BYTES} bytes"));
    }
    Ok(source)
}

/// The folder script paths are relative to: the saved scene's folder, or for an unsaved
/// scene the engine's `assets` folder (which holds the example scripts), else the
/// working directory.
pub fn project_root(scene_path: Option<&Path>) -> PathBuf {
    if let Some(folder) = scene_path.and_then(Path::parent) {
        return folder.to_path_buf();
    }
    let exe = std::env::current_exe().ok();
    exe.iter()
        .flat_map(|exe| exe.ancestors().skip(1))
        .chain(std::iter::once(Path::new(".")))
        .map(|folder| folder.join("assets"))
        .find(|assets| assets.join(SCRIPTS_DIR).is_dir())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The project root, shared between the app (which sets it before Play) and the script
/// system (which reads it when loading scripts and resolving imports).
#[derive(Clone, Debug)]
pub struct ScriptRoot(Rc<RefCell<PathBuf>>);

impl ScriptRoot {
    pub fn new(root: PathBuf) -> Self {
        Self(Rc::new(RefCell::new(root)))
    }

    pub fn set(&self, root: PathBuf) {
        *self.0.borrow_mut() = root;
    }

    pub fn get(&self) -> PathBuf {
        self.0.borrow().clone()
    }

    pub fn scripts_dir(&self) -> PathBuf {
        self.get().join(SCRIPTS_DIR)
    }
}

/// Edit a caller-owned buffer. Checking compiles without executing user code.
/// Pass runtime log lines to show errors for this source alongside syntax errors.
pub fn script_editor_ui(ui: &mut Ui, label: &str, source: &mut String, log: &[String]) -> bool {
    let id = ui.make_persistent_id(("rhai_check", label));
    let changed = ui
        .add(
            egui::TextEdit::multiline(source)
                .code_editor()
                .desired_rows(10)
                .desired_width(f32::INFINITY),
        )
        .changed();
    if changed {
        ui.data_mut(|data| data.remove::<Result<(), String>>(id));
    }
    ui.horizontal(|ui| {
        if ui.button("Check syntax").clicked() {
            let result = if source.len() > MAX_SOURCE_BYTES {
                Err(format!("{label} exceeds {MAX_SOURCE_BYTES} bytes"))
            } else {
                engine::checker()
                    .compile(source.as_str())
                    .map(drop)
                    .map_err(|error| engine::Diagnostic::parse(&error, label).render())
            };
            ui.data_mut(|data| data.insert_temp(id, result));
        }
        ui.weak(format!("{} lines", source.lines().count()));
    });
    let color = ui.visuals().error_fg_color;
    match ui.data_mut(|data| data.get_temp::<Result<(), String>>(id)) {
        Some(Ok(())) => {
            ui.label("Syntax OK");
        }
        Some(Err(message)) => {
            ui.colored_label(color, message);
        }
        None => {}
    }
    for error in log
        .iter()
        .filter_map(|line| engine::Diagnostic::from_log(line))
        .filter(|error| error.source == label)
    {
        ui.colored_label(color, error.render());
    }
    changed
}

fn script_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    let Ok(mut script) = Script::deserialize(&*value) else {
        ui.label(RichText::new("This script's data is invalid.").weak());
        return false;
    };
    let before = script.clone();
    ui.checkbox(&mut script.enabled, "Enabled");
    ui.horizontal(|ui| {
        ui.label("File");
        ui.add(
            egui::TextEdit::singleline(&mut script.path)
                .hint_text("scripts/name.rhai (empty: inline)")
                .desired_width(f32::INFINITY),
        );
    });
    if let Err(error) = check_relative(&script.path, true)
        && !script.path.is_empty()
    {
        ui.label(RichText::new(error).color(ui.visuals().error_fg_color));
    }
    if script.path.is_empty() {
        ui.label("Inline source");
        script_editor_ui(ui, "inline", &mut script.source, &[]);
    }
    ui.label("Parameters");
    params_ui(ui, &mut script.params);
    if script == before {
        return false;
    }
    match serde_json::to_value(script) {
        Ok(new) => {
            *value = new;
            true
        }
        Err(_) => false,
    }
}

fn params_ui(ui: &mut Ui, params: &mut Map<String, Value>) {
    let mut remove = None;
    for (key, value) in params.iter_mut() {
        ui.horizontal(|ui| {
            ui.label(key);
            match value {
                Value::Bool(flag) => {
                    ui.checkbox(flag, "");
                }
                Value::Number(number) => {
                    let mut float = number.as_f64().unwrap_or(0.0);
                    if ui
                        .add(egui::DragValue::new(&mut float).speed(0.05))
                        .changed()
                        && let Some(new) = serde_json::Number::from_f64(float)
                    {
                        *number = new;
                    }
                }
                Value::String(text) => {
                    ui.text_edit_singleline(text);
                }
                other => {
                    ui.label(RichText::new(other.to_string()).weak().monospace());
                }
            }
            if ui.small_button("✕").on_hover_text("Remove").clicked() {
                remove = Some(key.clone());
            }
        });
    }
    if let Some(key) = remove {
        params.remove(&key);
    }
    let id = ui.id().with("script_new_param");
    let mut name: String = ui.data_mut(|data| data.get_temp(id).unwrap_or_default());
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut name)
                .hint_text("new parameter")
                .desired_width(110.0),
        );
        let valid = !name.is_empty()
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && !params.contains_key(&name);
        for (label, value) in [
            ("+ Number", Value::from(0.0)),
            ("+ Bool", Value::Bool(false)),
            ("+ Text", Value::String(String::new())),
        ] {
            if ui.add_enabled(valid, egui::Button::new(label)).clicked() {
                params.insert(std::mem::take(&mut name), value);
            }
        }
    });
    ui.data_mut(|data| data.insert_temp(id, name));
}
