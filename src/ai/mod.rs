//! The AI core: a provider-agnostic tool layer that gives AI agents legitimate access to the
//! engine. Every interface (CLI, MCP stdio server, live editor bridge) goes through
//! [`dispatch`], which enforces permissions and confirmation, validates input against the
//! tool's JSON Schema, records scene edits in [`History`] as `"AI: <tool>"`, redacts
//! secrets and appends the call to the project's operation log.
//!
//! See `docs/ai/architecture.md` for the full picture.

pub mod bridge;
pub mod cli;
pub mod docs;
pub mod mcp;
pub mod panel;
mod process;
pub mod schema;
pub mod security;
pub mod session;
pub mod tools;

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use serde_json::Value;

pub use bridge::Live;
#[allow(unused_imports, reason = "re-exported for the editor-ui dock")]
pub use panel::{AiPanel, ai_ui};
pub use tools::{Handler, Kind, Tool, registry};

use crate::{
    assets::Asset, camera::Camera, geometry::Geometry, graphics::Settings, history::History,
    runtime::Runtime, scene::Scene,
};

/// Where a call came from, for the operation log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Cli,
    Mcp,
    Bridge,
    #[cfg_attr(not(test), allow(dead_code, reason = "used by unit tests"))]
    Test,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Mcp => "mcp",
            Self::Bridge => "bridge",
            Self::Test => "test",
        }
    }

    pub fn parse(text: &str) -> Self {
        match text {
            "cli" => Self::Cli,
            "mcp" => Self::Mcp,
            _ => Self::Bridge,
        }
    }
}

/// Something the host application has to do after a tool call that it cannot do through
/// the borrowed state alone (GPU resources, timers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// The scene and its assets were replaced (new or opened file). Re-register meshes,
    /// reset selection, camera and editor state.
    SceneReplaced,
    /// Play mode started; reset the frame timer.
    PlayStarted,
    /// Atmosphere settings changed; load the HDR panorama if it is now enabled.
    AtmosphereChanged,
}

/// Captures the live viewport as RGBA pixels.
pub type CaptureFn<'a> = &'a mut dyn FnMut() -> Result<image::RgbaImage, String>;

/// Everything a tool may read or change, borrowed from the editor or a headless session.
pub struct EngineContext<'a> {
    pub scene: &'a mut Scene,
    pub assets: &'a mut Vec<Asset>,
    pub history: &'a mut History,
    /// The scene as of the last recorded edit (the editor's "before" state for the next one).
    pub baseline: &'a mut Scene,
    /// Graphics settings exist only in a running editor.
    pub graphics: Option<&'a mut Settings>,
    pub runtime: &'a mut Runtime,
    pub geometry: &'a Geometry,
    pub camera: &'a mut Camera,
    /// The editor camera from before Play, restored on Stop.
    pub play_camera: &'a mut Option<Camera>,
    pub scene_path: &'a mut Option<PathBuf>,
    pub dirty: &'a mut bool,
    /// Project root. Every path a tool touches is confined to it.
    pub root: PathBuf,
    /// True inside the running editor.
    pub live: bool,
    /// Live viewport readback (the last presented frame).
    pub capture: Option<CaptureFn<'a>>,
    /// Whether the GPU can hold an asset (live only).
    pub asset_check: Option<&'a dyn Fn(&Asset) -> bool>,
    /// Filled by tools; the host applies them after the call.
    pub effects: Vec<Effect>,
    /// Set by [`dispatch`]: the caller confirmed, or the permission file allows the tool.
    pub authorized: bool,
}

/// Context for tools that only need the project directory (docs, build, inspection).
pub struct ProjectContext {
    pub root: PathBuf,
    #[allow(dead_code, reason = "kept for project tools with conditional confirmation")]
    pub authorized: bool,
}

pub type Outcome = Result<Value, String>;

/// Run a tool against engine state, with every security check and the operation log.
pub fn dispatch(ctx: &mut EngineContext<'_>, name: &str, input: Value, source: Source) -> Outcome {
    let root = ctx.root.clone();
    run(&root, name, input, source, |tool, input, authorized| {
        match tool.handler {
            Handler::Engine(handler) => engine_call(ctx, tool, handler, input, authorized),
            Handler::Project(handler) => handler(
                &ProjectContext {
                    root: root.clone(),
                    authorized,
                },
                input,
            ),
        }
    })
}

/// Run a tool that needs no scene. Engine tools are refused.
pub fn dispatch_project(root: &Path, name: &str, input: Value, source: Source) -> Outcome {
    run(root, name, input, source, |tool, input, authorized| {
        match tool.handler {
            Handler::Project(handler) => handler(
                &ProjectContext {
                    root: root.to_path_buf(),
                    authorized,
                },
                input,
            ),
            Handler::Engine(_) => Err(format!("{} needs an open scene", tool.name)),
        }
    })
}

/// Tools that run without engine state, so the bridge can answer them off the UI thread.
pub fn is_project_tool(name: &str) -> bool {
    tools::find(name).is_some_and(|tool| matches!(tool.handler, Handler::Project(_)))
}

fn run(
    root: &Path,
    name: &str,
    input: Value,
    source: Source,
    execute: impl FnOnce(&Tool, &Value, bool) -> Outcome,
) -> Outcome {
    let started = Instant::now();
    let input = if input.is_null() {
        Value::Object(Default::default())
    } else {
        input
    };
    let outcome = (|| {
        let tool = tools::find(name).ok_or_else(|| {
            format!("Unknown tool '{name}'. Run `framework3d tools` for the list.")
        })?;
        let permissions = security::Permissions::load(root)?;
        if permissions.denies(tool) {
            return Err(format!(
                "{name} is denied by .framework3d/permissions.json"
            ));
        }
        schema::validate(&tool.input_schema(), &input)?;
        let confirmed = input.get("confirm") == Some(&Value::Bool(true));
        let authorized = confirmed || permissions.allows(tool);
        if tool.destructive && !authorized {
            return Err(format!(
                "{name} is destructive. Pass \"confirm\": true after checking with the user, \
                 or allow it in .framework3d/permissions.json"
            ));
        }
        execute(tool, &input, authorized)
    })();
    let outcome = match outcome {
        Ok(value) => Ok(security::redact_value(value)),
        Err(error) => Err(security::redact(&error)),
    };
    if let Err(error) = security::log_call(root, source, name, &input, &outcome, started.elapsed())
    {
        eprintln!("framework3d: could not write the AI operation log: {error}");
    }
    outcome
}

fn engine_call(
    ctx: &mut EngineContext<'_>,
    tool: &Tool,
    handler: fn(&mut EngineContext<'_>, &Value) -> Outcome,
    input: &Value,
    authorized: bool,
) -> Outcome {
    ctx.authorized = authorized;
    if tool.kind != Kind::Edit {
        return handler(ctx, input);
    }
    if ctx.runtime.is_running() {
        return Err("Stop play mode (play_stop) before editing the scene".into());
    }
    let before = ctx.scene.clone();
    match handler(ctx, input) {
        Ok(value) => {
            if !same_scene(&before, ctx.scene) {
                ctx.history
                    .record(format!("AI: {}", tool.name), None, before, Instant::now());
                *ctx.baseline = ctx.scene.clone();
                *ctx.dirty = true;
            }
            Ok(value)
        }
        Err(error) => {
            // Edits are all-or-nothing.
            *ctx.scene = before;
            Err(error)
        }
    }
}

pub fn same_scene(a: &Scene, b: &Scene) -> bool {
    a.name == b.name && a.entities == b.entities && a.sun == b.sun && a.atmosphere == b.atmosphere
}

/// The project root for a starting directory: the nearest ancestor with a
/// `.framework3d` directory or a `Cargo.toml`, else the directory itself.
pub fn find_root(start: &Path) -> PathBuf {
    let start = start.canonicalize().unwrap_or_else(|_| start.to_path_buf());
    start
        .ancestors()
        .find(|dir| dir.join(".framework3d").is_dir() || dir.join("Cargo.toml").is_file())
        .unwrap_or(&start)
        .to_path_buf()
}
