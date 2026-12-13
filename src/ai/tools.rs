//! The tool registry. Each tool has a name, a description, a JSON Schema for its input,
//! a destructive flag and a handler. Scene edits use the operations in `edit.rs`; the
//! dispatcher in `ai/mod.rs` records them in History as `"AI: <tool>"`.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::{
    Effect, EngineContext, Outcome, ProjectContext, docs, process,
    schema::merge_patch,
    security::{self, confine, display},
};
use crate::{
    components,
    edit::NewEntity,
    geometry::MeshKind,
    graphics::Settings,
    runtime::{Input, PlayState, World},
    scene::{Atmosphere, Entity, Material, Scene, Sun, UNTITLED_NAME},
    storage,
    vegetation::tool::{TerrainRequest, TerrainSync, TerrainTool, ToolMode},
};

/// How a tool touches engine state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Reads only.
    Read,
    /// Changes the scene. Recorded in History as one undo step; refused during play.
    Edit,
    /// Changes something else (files, play state, settings, history).
    Action,
}

pub type EngineHandler = fn(&mut EngineContext<'_>, &Value) -> Outcome;
pub type ProjectHandler = fn(&ProjectContext, &Value) -> Outcome;

#[derive(Clone, Copy)]
pub enum Handler {
    /// Needs the scene and the rest of the engine state.
    Engine(EngineHandler),
    /// Needs only the project directory, so it can run off the editor's UI thread.
    Project(ProjectHandler),
}

pub struct Tool {
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub kind: Kind,
    /// Always needs `"confirm": true` or a permission-file allow entry.
    pub destructive: bool,
    /// Needs confirmation only in this situation.
    pub confirm_when: Option<&'static str>,
    schema: fn() -> Value,
    pub handler: Handler,
}

impl Tool {
    pub fn needs_confirm(&self) -> bool {
        self.destructive || self.confirm_when.is_some()
    }

    /// The input schema, with the `confirm` field for tools that may need it.
    pub fn input_schema(&self) -> Value {
        let mut schema = (self.schema)();
        if self.needs_confirm() {
            schema["properties"]["confirm"] = json!({
                "type": "boolean",
                "description": "Set to true only after the user agreed to this destructive action."
            });
        }
        schema
    }

    pub fn read_only(&self) -> bool {
        self.kind == Kind::Read
    }

    pub fn describe(&self) -> Value {
        json!({
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "destructive": self.destructive,
            "confirm_when": self.confirm_when,
            "read_only": self.read_only(),
            "input_schema": self.input_schema(),
        })
    }
}

pub fn registry() -> &'static [Tool] {
    TOOLS
}

pub fn find(name: &str) -> Option<&'static Tool> {
    TOOLS.iter().find(|tool| tool.name == name)
}

// ---------------------------------------------------------------------------------------
// Schemas

fn object(properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn vec3(description: &str) -> Value {
    json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": description})
}

fn id_property() -> Value {
    json!({"type": "integer", "minimum": 1, "description": "Entity ID."})
}

fn transform_schema() -> Value {
    json!({
        "type": "object",
        "description": "Local transform relative to the parent. Omitted fields keep their value.",
        "properties": {
            "position": vec3("Position in metres."),
            "rotation": vec3("XYZ Euler angles in degrees."),
            "scale": vec3("Scale per axis; every value must be above zero."),
        },
        "additionalProperties": false,
    })
}

fn material_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "color": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 3, "maxItems": 3, "description": "sRGB base color, 0..1 per channel."},
            "metallic": {"type": "number", "minimum": 0, "maximum": 1},
            "roughness": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "additionalProperties": false,
    })
}

fn mesh_schema() -> Value {
    json!({
        "type": ["string", "object", "null"],
        "description": "A built-in mesh (\"Cube\", \"Cylinder\", \"Cone\", \"Sphere\", \"Torus\", \"Rock\", \"IslandSurface\", \"IslandCore\"), an imported part {\"Imported\": {\"asset\": 1, \"part\": 0}}, or null for an empty group.",
    })
}

fn entity_fields() -> Value {
    json!({
        "name": {"type": "string", "maxLength": 200},
        "transform": transform_schema(),
        "material": material_schema(),
        "mesh": mesh_schema(),
        "components": {"type": ["object", "null"], "description": "Components by type key (see component_types). null removes a component."},
        "hidden": {"type": "boolean"},
        "locked": {"type": "boolean"},
    })
}

fn empty() -> Value {
    object(json!({}), &[])
}

fn id_only() -> Value {
    object(json!({"id": id_property()}), &["id"])
}

fn path_only(description: &str) -> Value {
    object(
        json!({"path": {"type": "string", "description": description}}),
        &["path"],
    )
}

// ---------------------------------------------------------------------------------------
// Registry

macro_rules! tool {
    ($name:literal, $category:literal, $kind:ident, $destructive:literal, $confirm:expr, $schema:expr, $handler:expr, $description:literal) => {
        Tool {
            name: $name,
            category: $category,
            description: $description,
            kind: Kind::$kind,
            destructive: $destructive,
            confirm_when: $confirm,
            schema: $schema,
            handler: $handler,
        }
    };
}

use Handler::{Engine, Project};

static TOOLS: &[Tool] = &[
    tool!(
        "scene_info",
        "scene",
        Read,
        false,
        None,
        empty,
        Engine(scene_info),
        "Summary of the open scene: name, file, unsaved changes, entity and asset counts, sun, atmosphere, play state and undo history."
    ),
    tool!(
        "scene_list_entities",
        "scene",
        Read,
        false,
        None,
        list_schema,
        Engine(scene_list_entities),
        "List entities (id, parent, name, mesh, component keys, hidden, locked) in scene order. Filter by parent (null for roots) and page with offset and limit."
    ),
    tool!(
        "scene_get_entity",
        "scene",
        Read,
        false,
        None,
        id_only,
        Engine(scene_get_entity),
        "Everything about one entity: local transform, material, mesh, components, flags, world position, effective visibility and lock, and child IDs."
    ),
    tool!(
        "scene_find",
        "scene",
        Read,
        false,
        None,
        find_schema,
        Engine(scene_find),
        "Find entities by case-insensitive name substring, component key and/or mesh kind. All given filters must match."
    ),
    tool!(
        "entity_create",
        "entity",
        Edit,
        false,
        None,
        create_schema,
        Engine(entity_create),
        "Create an entity, optionally under a parent, with a mesh, transform, material, components and flags. Returns the new ID."
    ),
    tool!(
        "entity_update",
        "entity",
        Edit,
        false,
        Some("removing components"),
        update_schema,
        Engine(entity_update),
        "Change an entity with a JSON merge patch (RFC 7396) over name, transform, material, mesh, components, hidden and locked. Objects merge, null removes a component. Moving a locked entity needs \"locked\": false in the same patch."
    ),
    tool!(
        "entity_delete",
        "entity",
        Edit,
        true,
        None,
        id_only,
        Engine(entity_delete),
        "Delete an entity and all of its descendants. Destructive: needs confirmation. Undo restores it."
    ),
    tool!(
        "entity_duplicate",
        "entity",
        Edit,
        false,
        None,
        id_only,
        Engine(entity_duplicate),
        "Copy an entity and its descendants next to the original with fresh IDs. Returns the copy's root ID."
    ),
    tool!(
        "entity_reparent",
        "entity",
        Edit,
        false,
        None,
        reparent_schema,
        Engine(entity_reparent),
        "Move an entity under another parent, or to the root with parent null. keep_world (default true) keeps its world placement."
    ),
    tool!(
        "component_types",
        "component",
        Read,
        false,
        None,
        empty,
        Project(component_types),
        "Every registered component type with its key, label, description and default data."
    ),
    tool!(
        "component_set",
        "component",
        Edit,
        false,
        None,
        component_set_schema,
        Engine(component_set),
        "Add or replace a component on an entity. Without data the type's default is used. With merge true, data is merge-patched over the current value. Data is validated by the owning subsystem."
    ),
    tool!(
        "component_remove",
        "component",
        Edit,
        true,
        None,
        component_key_schema,
        Engine(component_remove),
        "Remove a component from an entity."
    ),
    tool!(
        "lighting_get",
        "lighting",
        Read,
        false,
        None,
        || object(
            json!({"x":{"type":"number"},"z":{"type":"number"},"time":{"type":"number"}}),
            &[]
        ),
        Engine(lighting_get),
        "Read sun, atmosphere, physical sky, time of day, clouds, wind and terrain. Sample height, normal and wind velocity at optional x, z and time."
    ),
    tool!(
        "lighting_set",
        "lighting",
        Edit,
        false,
        None,
        lighting_schema,
        Engine(lighting_set),
        "Edit the scene environment. Use generate.operation=create for a 64 m grass terrain (amplitude 0 for flat), noise or erosion. Stroke points are world [x,z] in order. Flatten samples the first point. Paint uses a zero-based channel. Patch vegetation.wind or vegetation.grass, set grass to null to disable it, or replace scatter layers. Enable sky.enabled to override the panorama and drive sun direction from local solar time. Omitted fields keep their value."
    ),
    tool!(
        "graphics_get",
        "graphics",
        Read,
        false,
        None,
        empty,
        Engine(graphics_get),
        "The editor's graphics settings (anti-aliasing, shadows, culling, LOD, resolution scale). Outside the editor this returns the defaults."
    ),
    tool!(
        "graphics_set",
        "graphics",
        Action,
        false,
        None,
        graphics_schema,
        Engine(graphics_set),
        "Change graphics settings in the running editor (use --live). Omitted fields keep their value. Not part of the scene or its undo history."
    ),
    tool!(
        "file_new",
        "file",
        Action,
        false,
        Some("the scene has unsaved changes"),
        new_schema,
        Engine(file_new),
        "Replace the open scene with an empty one. Needs confirmation when there are unsaved changes. Clears the undo history."
    ),
    tool!(
        "file_open",
        "file",
        Action,
        false,
        Some("the scene has unsaved changes"),
        open_schema,
        Engine(file_open),
        "Open a .fw3d (or legacy .mosswood) scene inside the project. Needs confirmation when there are unsaved changes. Clears the undo history."
    ),
    tool!(
        "file_save",
        "file",
        Action,
        false,
        None,
        empty,
        Engine(file_save),
        "Save the scene to its current file. During play the edited scene from before Play is saved."
    ),
    tool!(
        "file_save_as",
        "file",
        Action,
        false,
        Some("the target file exists and is not the open scene"),
        save_as_schema,
        Engine(file_save_as),
        "Save the scene to a new .fw3d path inside the project and make it the current file. Needs confirmation to overwrite another existing file."
    ),
    tool!(
        "history_undo",
        "history",
        Action,
        false,
        None,
        empty,
        Engine(history_undo),
        "Undo the most recent scene edit (the user's or an AI tool's)."
    ),
    tool!(
        "history_redo",
        "history",
        Action,
        false,
        None,
        empty,
        Engine(history_redo),
        "Redo the most recently undone edit."
    ),
    tool!(
        "history_list",
        "history",
        Read,
        false,
        None,
        empty,
        Engine(history_list),
        "Undo step labels, most recent first, and the next redo label. AI edits are labelled \"AI: <tool>\"."
    ),
    tool!(
        "play_start",
        "play",
        Action,
        false,
        None,
        play_schema,
        Engine(play_start),
        "Start play mode: gameplay systems run on a copy of the scene and Stop restores it. Headless, seconds simulates that much time at 60 steps per second."
    ),
    tool!(
        "save_game",
        "play",
        Action,
        false,
        None,
        slot_schema,
        Engine(save_game),
        "Save the current Play state to a named slot, replacing any previous save in that slot. Works in a live or headless Play session."
    ),
    tool!(
        "load_game",
        "play",
        Action,
        false,
        None,
        slot_schema,
        Engine(load_game),
        "Restore a slot into the current Play session. The saved scene name must match. Stop still restores the original editor scene."
    ),
    tool!(
        "play_stop",
        "play",
        Action,
        false,
        None,
        empty,
        Engine(play_stop),
        "Stop play mode and restore the scene and camera from before Play."
    ),
    tool!(
        "assets_list",
        "assets",
        Read,
        false,
        None,
        assets_schema,
        Engine(assets_list),
        "Models embedded in the scene (ID, name, format, parts, triangles, placements). With files true, also model and texture files under the project's assets directory."
    ),
    tool!(
        "docs_search",
        "docs",
        Read,
        false,
        None,
        docs_schema,
        Project(docs_search),
        "Keyword search over the project's docs (docs/**/*.md, README.md, AGENTS.md). Returns ranked sections with path, heading, line and a snippet."
    ),
    tool!(
        "project_inspect",
        "project",
        Read,
        false,
        None,
        inspect_schema,
        Project(project_inspect),
        "Package name and version, Rust modules with line counts and their first doc line, and a size-annotated file tree (target and hidden directories skipped)."
    ),
    tool!(
        "log_read",
        "project",
        Read,
        false,
        None,
        log_schema,
        Project(log_read),
        "The most recent entries of the AI operation log (.framework3d/ai-log.jsonl)."
    ),
    tool!(
        "viewport_capture",
        "viewport",
        Action,
        false,
        Some("overwriting a PNG"),
        capture_schema,
        Engine(viewport_capture),
        "Save a PNG of the viewport inside the project. Live: the last presented editor frame. Headless: renders the scene by running the engine with --capture (opens a window briefly)."
    ),
    tool!(
        "build_run",
        "build",
        Action,
        true,
        None,
        build_schema,
        Project(build_run),
        "Run `cargo build --locked` in the project and return a summary (status, errors, warning count, output tail). Runs build scripts, so it needs confirmation."
    ),
    tool!(
        "test_run",
        "build",
        Action,
        true,
        None,
        test_schema,
        Project(test_run),
        "Run `cargo test --locked` (optionally filtered) in the project and return a summary (status, test results, failures, output tail). Runs project code, so it needs confirmation."
    ),
];

fn list_schema() -> Value {
    object(
        json!({
            "parent": {"type": ["integer", "null"], "description": "Only children of this entity; null for root entities. Omit for all."},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 2000, "description": "Default 200."},
        }),
        &[],
    )
}

fn find_schema() -> Value {
    object(
        json!({
            "name": {"type": "string", "description": "Case-insensitive substring of the name."},
            "component": {"type": "string", "description": "Component key the entity must have."},
            "mesh": {"type": "string", "description": "Mesh kind such as \"Cube\" or \"Imported\"; \"none\" for groups."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 2000},
        }),
        &[],
    )
}

fn create_schema() -> Value {
    let mut properties = entity_fields();
    properties["parent"] = json!({"type": ["integer", "null"], "description": "Parent entity ID; omit or null for the root."});
    object(properties, &["name"])
}

fn update_schema() -> Value {
    let mut patch = object(entity_fields(), &[]);
    patch["description"] = json!("JSON merge patch over the entity.");
    object(
        json!({"id": id_property(), "patch": patch}),
        &["id", "patch"],
    )
}

fn reparent_schema() -> Value {
    object(
        json!({
            "id": id_property(),
            "parent": {"type": ["integer", "null"], "description": "New parent ID, or null for the root."},
            "keep_world": {"type": "boolean", "description": "Keep the world placement (default true)."},
        }),
        &["id", "parent"],
    )
}

fn component_set_schema() -> Value {
    object(
        json!({
            "id": id_property(),
            "key": {"type": "string", "description": "Component type key from component_types."},
            "data": {"description": "Component data. Omit for the default."},
            "merge": {"type": "boolean", "description": "Merge-patch data over the current value (default false)."},
        }),
        &["id", "key"],
    )
}

fn component_key_schema() -> Value {
    object(
        json!({"id": id_property(), "key": {"type": "string"}}),
        &["id", "key"],
    )
}

fn sky_schema() -> Value {
    let range = |min: f32, max: f32| json!({"type":"number","minimum":min,"maximum":max});
    let time = object(
        json!({
        "hour": range(0.,24.),
        "day_of_year":{"type":"integer","minimum":1,"maximum":365},
        "latitude":range(-89.,89.),
        "north":range(-180.,180.),
        "playing":{"type":"boolean"},
        "speed":{"type":"number","minimum":-24,"maximum":24,"description":"Simulated hours per second."}
        }),
        &[],
    );
    let clouds = object(
        json!({
        "enabled":{"type":"boolean"},
        "coverage":range(0.,1.),
        "density":range(0.,4.),
        "altitude":range(200.,8000.),
        "thickness":range(200.,6000.),
        "wind_direction":range(0.,360.),
        "wind_speed":range(0.,200.),
        "shadows":{"type":"boolean"},
        "quality":{"enum":["Performance","Quality"]}
        }),
        &[],
    );
    object(
        json!({
        "enabled":{"type":"boolean"},
        "time_of_day":time,
        "clouds":clouds,
        "haze":range(0.,10.),
        "night_sky":range(0.,10.),
        "fog_density":range(0.,0.2),
        "fog_falloff":range(0.,2.)
        }),
        &[],
    )
}

fn lighting_schema() -> Value {
    object(
        json!({
                   "sun": {
                       "type": "object",
                       "properties": {
                           "azimuth": {"type": "number", "minimum": -180, "maximum": 180, "description": "Degrees."},
                           "elevation": {"type": "number", "minimum": 5, "maximum": 85, "description": "Degrees above the horizon."},
                           "intensity": {"type": "number", "minimum": 0, "maximum": 8},
                       },
                       "additionalProperties": false,
                   },
                   "generate":generate_schema(), "stroke":stroke_schema(), "vegetation":vegetation_schema(),
        "sky":sky_schema(),
                   "atmosphere": {
                       "type": "object",
                       "properties": {
                           "fog_density": {"type": "number", "minimum": 0, "maximum": 0.1},
                           "haze": {"type": "number", "minimum": 1, "maximum": 8},
                           "environment": {"type": "boolean", "description": "Use the Forest Slope HDR panorama when the asset pack is present."},
                           "environment_rotation": {"type": "number", "minimum": -180, "maximum": 180},
                       },
                       "additionalProperties": false,
                   },
               }),
        &[],
    )
}

fn graphics_schema() -> Value {
    object(
        json!({
            "aa": {"enum": ["Off", "Fxaa", "Msaa", "Hybrid", "Taa"]},
            "upscaler": {"enum": ["Off", "FsrNativeAa", "FsrQuality", "FsrBalanced", "FsrPerformance", "Fsr3NativeAa", "Fsr3Quality", "Fsr3Balanced", "Fsr3Performance", "Fsr3UltraPerformance"]},
            "fsr_sharpness": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "shadows": {"type": "boolean"},
            "shadow_size": {"enum": [1024, 2048, 4096]},
            "shadow_softness": {"type": "number", "minimum": 0.6, "maximum": 3.0},
            "culling": {"type": "boolean"},
            "lod": {"type": "boolean"},
            "adaptive": {"type": "boolean", "description": "Adaptive resolution."},
            "resolution": {"type": "number", "minimum": 0.5, "maximum": 1.0, "description": "Render scale (maximum scale when adaptive)."},
            "target_fps": {"type": "number", "minimum": 30, "maximum": 360},
        }),
        &[],
    )
}

fn new_schema() -> Value {
    object(
        json!({"name": {"type": "string", "maxLength": 200, "description": "Scene name (default \"Untitled Scene\")."}}),
        &[],
    )
}

fn open_schema() -> Value {
    path_only("Scene file inside the project, relative to the project root.")
}

fn save_as_schema() -> Value {
    path_only("Target .fw3d file inside the project; .fw3d is added when there is no extension.")
}

fn play_schema() -> Value {
    object(
        json!({"seconds": {"type": "number", "minimum": 0, "maximum": 60, "description": "Headless only: simulate this many seconds right away."}}),
        &[],
    )
}

fn slot_schema() -> Value {
    object(
        json!({"slot":{"type":"string","minLength":1,"maxLength":64,"description":"Slot name without extension, up to 64 UTF-8 bytes. Use letters, numbers, underscores and hyphens."}}),
        &["slot"],
    )
}

fn assets_schema() -> Value {
    object(
        json!({"files": {"type": "boolean", "description": "Also list model and texture files under assets/."}}),
        &[],
    )
}

fn docs_schema() -> Value {
    object(
        json!({
            "query": {"type": "string", "maxLength": 500},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        }),
        &["query"],
    )
}

fn inspect_schema() -> Value {
    object(
        json!({
            "path": {"type": "string", "description": "Subdirectory for the file tree (default the root)."},
            "depth": {"type": "integer", "minimum": 0, "maximum": 6, "description": "Tree depth (default 2)."},
        }),
        &[],
    )
}

fn log_schema() -> Value {
    object(
        json!({"limit": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "Default 50."}}),
        &[],
    )
}

fn capture_schema() -> Value {
    object(
        json!({
            "path": {"type": "string", "description": "PNG path inside the project (default .framework3d/captures/<time>.png)."},
            "width": {"type": "integer", "minimum": 16, "maximum": 8192, "description": "Headless only (default 1280)."},
            "height": {"type": "integer", "minimum": 16, "maximum": 8192, "description": "Headless only (default 720)."},
            "frames": {"type": "integer", "minimum": 1, "maximum": 600, "description": "Headless only: frames to render first (default 30)."},
            "view": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6, "description": "Headless only: eye x,y,z then target x,y,z."},
        }),
        &[],
    )
}

fn build_schema() -> Value {
    object(
        json!({
            "release": {"type": "boolean"},
            "timeout_secs": {"type": "integer", "minimum": 10, "maximum": 3600, "description": "Default 900."},
        }),
        &[],
    )
}

fn test_schema() -> Value {
    object(
        json!({
            "filter": {"type": "string", "maxLength": 200, "description": "Only tests whose name contains this."},
            "release": {"type": "boolean"},
            "timeout_secs": {"type": "integer", "minimum": 10, "maximum": 3600, "description": "Default 900."},
        }),
        &[],
    )
}

// ---------------------------------------------------------------------------------------
// Helpers

fn field<T: DeserializeOwned>(input: &Value, key: &str) -> Result<Option<T>, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => T::deserialize(value)
            .map(Some)
            .map_err(|error| format!("{key}: {error}")),
    }
}

fn entity_id(input: &Value) -> Result<u32, String> {
    field::<u32>(input, "id")?.ok_or_else(|| "id is required".into())
}

fn get_entity(scene: &Scene, id: u32) -> Result<&Entity, String> {
    scene
        .entity(id)
        .ok_or_else(|| format!("Entity {id} does not exist"))
}

fn to_json<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

fn mesh_name(mesh: Option<MeshKind>) -> &'static str {
    match mesh {
        None => "none",
        Some(MeshKind::Cube) => "Cube",
        Some(MeshKind::Cylinder) => "Cylinder",
        Some(MeshKind::Cone) => "Cone",
        Some(MeshKind::Sphere) => "Sphere",
        Some(MeshKind::Torus) => "Torus",
        Some(MeshKind::Rock) => "Rock",
        Some(MeshKind::IslandSurface) => "IslandSurface",
        Some(MeshKind::IslandCore) => "IslandCore",
        Some(MeshKind::Imported { .. }) => "Imported",
    }
}

fn summary(entity: &Entity) -> Value {
    json!({
        "id": entity.id,
        "parent": entity.parent,
        "name": entity.name,
        "mesh": to_json(&entity.mesh),
        "components": entity.components.keys().collect::<Vec<_>>(),
        "hidden": entity.hidden,
        "locked": entity.locked,
    })
}

fn details(scene: &Scene, entity: &Entity) -> Value {
    let mut value = to_json(entity);
    value["hidden"] = json!(entity.hidden);
    value["locked"] = json!(entity.locked);
    value["components"] = json!(entity.components);
    let world = scene
        .world_matrix(entity.id)
        .transform_point3(glam::Vec3::ZERO);
    value["world_position"] = json!([world.x, world.y, world.z]);
    value["visible"] = json!(scene.is_visible(entity.id));
    value["effectively_locked"] = json!(scene.is_locked(entity.id));
    value["children"] = json!(
        scene
            .entities
            .iter()
            .filter(|child| child.parent == Some(entity.id))
            .map(|child| child.id)
            .collect::<Vec<_>>()
    );
    value
}

fn valid_material(material: &Material) -> bool {
    material
        .color
        .into_iter()
        .chain([material.metallic, material.roughness])
        .all(|value| (0.0..=1.0).contains(&value))
}

fn check_entity(ctx: &EngineContext<'_>, entity: &Entity) -> Result<(), String> {
    if entity.name.trim().is_empty() {
        return Err("name must not be empty".into());
    }
    if !entity.transform.is_valid() {
        return Err(crate::edit::EditError::InvalidTransform.to_string());
    }
    if !valid_material(&entity.material) {
        return Err("material values must be between 0 and 1".into());
    }
    if let Some(MeshKind::Imported { asset, part }) = entity.mesh
        && !ctx
            .assets
            .iter()
            .any(|a| a.id == asset && (part as usize) < a.parts.len())
    {
        return Err(format!(
            "Imported mesh asset {asset}, part {part} is not in this scene (see assets_list)"
        ));
    }
    for key in entity.components.keys() {
        if components::info(key).is_none()
            && ctx
                .scene
                .entity(entity.id)
                .and_then(|old| old.components.get(key))
                != entity.components.get(key)
        {
            return Err(unknown_component(key));
        }
    }
    components::validate(entity)
}

fn unknown_component(key: &str) -> String {
    let known: Vec<&str> = components::registry().map(|info| info.key).collect();
    format!(
        "Unknown component type '{key}'. Registered types: {}",
        known.join(", ")
    )
}

/// Merge-patch an entity, validating the result. Keys outside the editable set are refused.
fn patch_entity(ctx: &mut EngineContext<'_>, id: u32, patch: &Value) -> Result<(), String> {
    let entity = get_entity(ctx.scene, id)?;
    let unlocks = patch.get("locked") == Some(&Value::Bool(false));
    if patch.get("transform").is_some() && ctx.scene.is_locked(id) {
        let own = entity.locked;
        let ancestor_locked = entity
            .parent
            .is_some_and(|parent| ctx.scene.is_locked(parent));
        if ancestor_locked || (own && !unlocks) {
            return Err(format!(
                "Entity {id} is locked{}. Unlock it first, or add \"locked\": false to the patch",
                if ancestor_locked {
                    " by an ancestor"
                } else {
                    ""
                }
            ));
        }
    }
    let mut document = to_json(entity);
    merge_patch(&mut document, patch);
    let updated: Entity =
        serde_json::from_value(document).map_err(|error| format!("Invalid patch: {error}"))?;
    if updated.id != id || updated.parent != entity.parent {
        return Err("Use entity_reparent to change the parent".into());
    }
    if entity
        .components
        .keys()
        .any(|key| !updated.components.contains_key(key))
    {
        require_confirm(ctx, "the patch removes components")?;
    }
    check_entity(ctx, &updated)?;
    *ctx.scene
        .entity_mut(id)
        .ok_or_else(|| format!("Entity {id} does not exist"))? = updated;
    Ok(())
}

fn now_stamp() -> String {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "{}-{:09}",
        security::iso_time(time.as_secs()).replace([':', '-'], ""),
        time.subsec_nanos()
    )
}

fn scene_file_path(root: &Path, path: &str) -> Result<PathBuf, String> {
    if path.trim().is_empty() {
        return Err("The path is empty".into());
    }
    let mut resolved = PathBuf::from(path);
    if resolved.extension().is_none() {
        resolved.set_extension(crate::project::SCENE_EXTENSION);
    }
    confine(root, &resolved.to_string_lossy())
}

fn stop_play(ctx: &mut EngineContext<'_>) {
    if ctx.runtime.is_running() {
        ctx.runtime.stop(ctx.scene);
        if let Some(camera) = ctx.play_camera.take() {
            *ctx.camera = camera;
        }
    }
}

fn replace_scene(
    ctx: &mut EngineContext<'_>,
    scene: Scene,
    assets: Vec<crate::assets::Asset>,
    path: Option<PathBuf>,
) {
    if ctx.runtime.halt().is_some()
        && let Some(camera) = ctx.play_camera.take()
    {
        *ctx.camera = camera;
    }
    *ctx.scene = scene;
    *ctx.assets = assets;
    *ctx.scene_path = path;
    ctx.history.clear();
    *ctx.baseline = ctx.scene.clone();
    *ctx.dirty = false;
    ctx.effects.push(Effect::SceneReplaced);
    if ctx.scene.atmosphere.environment {
        ctx.effects.push(Effect::AtmosphereChanged);
    }
}

fn require_confirm(ctx: &EngineContext<'_>, situation: &str) -> Result<(), String> {
    if ctx.authorized {
        Ok(())
    } else {
        Err(format!(
            "Confirmation needed: {situation}. Pass \"confirm\": true after checking with the user"
        ))
    }
}

// ---------------------------------------------------------------------------------------
// Scene

fn scene_info(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    let scene = &*ctx.scene;
    Ok(json!({
        "name": scene.name,
        "path": ctx.scene_path.as_deref().map(|path| display(&ctx.root, path)),
        "unsaved_changes": *ctx.dirty,
        "entities": scene.entities.len(),
        "root_entities": scene.entities.iter().filter(|e| e.parent.is_none()).count(),
        "assets": ctx.assets.len(),
        "sun": to_json(&scene.sun),
        "atmosphere": to_json(&scene.atmosphere),
        "play": {
            "state": play_state(ctx.runtime.state()),
            "time": ctx.runtime.time(),
        },
        "history": {
            "undo_steps": ctx.history.labels().count(),
            "next_undo": ctx.history.undo_label(),
            "next_redo": ctx.history.redo_label(),
        },
        "live": ctx.live,
    }))
}

fn play_state(state: PlayState) -> &'static str {
    match state {
        PlayState::Editing => "editing",
        PlayState::Playing => "playing",
        PlayState::Paused => "paused",
    }
}

fn scene_list_entities(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let offset = field::<usize>(input, "offset")?.unwrap_or(0);
    let limit = field::<usize>(input, "limit")?.unwrap_or(200);
    let parent_filter = input
        .get("parent")
        .map(|_| field::<u32>(input, "parent"))
        .transpose()?;
    let matching: Vec<&Entity> = ctx
        .scene
        .entities
        .iter()
        .filter(|entity| parent_filter.is_none_or(|parent| entity.parent == parent))
        .collect();
    Ok(json!({
        "total": matching.len(),
        "offset": offset,
        "entities": matching.iter().skip(offset).take(limit).map(|e| summary(e)).collect::<Vec<_>>(),
    }))
}

fn scene_get_entity(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let entity = get_entity(ctx.scene, entity_id(input)?)?;
    Ok(details(ctx.scene, entity))
}

fn scene_find(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let name = field::<String>(input, "name")?.map(|name| name.to_lowercase());
    let component = field::<String>(input, "component")?;
    let mesh = field::<String>(input, "mesh")?;
    let limit = field::<usize>(input, "limit")?.unwrap_or(200);
    if name.is_none() && component.is_none() && mesh.is_none() {
        return Err("Give at least one of name, component or mesh".into());
    }
    let found: Vec<Value> = ctx
        .scene
        .entities
        .iter()
        .filter(|entity| {
            name.as_ref()
                .is_none_or(|name| entity.name.to_lowercase().contains(name))
                && component
                    .as_ref()
                    .is_none_or(|key| entity.has_component(key))
                && mesh
                    .as_ref()
                    .is_none_or(|kind| mesh_name(entity.mesh).eq_ignore_ascii_case(kind))
        })
        .map(summary)
        .collect();
    Ok(json!({
        "count": found.len(),
        "entities": found.into_iter().take(limit).collect::<Vec<_>>(),
    }))
}

// ---------------------------------------------------------------------------------------
// Entities

fn entity_create(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let name = field::<String>(input, "name")?.unwrap_or_default();
    let parent = field::<u32>(input, "parent")?;
    let id = ctx
        .scene
        .add_entity(NewEntity {
            parent,
            name,
            transform: Default::default(),
            mesh: None,
            material: Material::default(),
        })
        .map_err(|error| error.to_string())?;
    let mut patch = input.clone();
    if let Some(map) = patch.as_object_mut() {
        map.retain(|key, _| {
            matches!(
                key.as_str(),
                "transform" | "material" | "mesh" | "components" | "hidden" | "locked" | "name"
            )
        });
        // Creating "locked" must not block its own initial transform.
        let locked = map.remove("locked");
        patch_entity(ctx, id, &Value::Object(map.clone()))?;
        if let Some(locked) = locked {
            patch_entity(ctx, id, &json!({"locked": locked}))?;
        }
    }
    let entity = get_entity(ctx.scene, id)?;
    Ok(json!({"id": id, "entity": details(ctx.scene, entity)}))
}

fn entity_update(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let id = entity_id(input)?;
    let patch = input.get("patch").cloned().unwrap_or(Value::Null);
    patch_entity(ctx, id, &patch)?;
    let entity = get_entity(ctx.scene, id)?;
    Ok(json!({"id": id, "entity": details(ctx.scene, entity)}))
}

fn entity_delete(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let removed = ctx
        .scene
        .remove_subtree(entity_id(input)?)
        .map_err(|error| error.to_string())?;
    Ok(json!({
        "deleted": removed.iter().map(|e| e.id).collect::<Vec<_>>(),
        "name": removed.first().map(|e| e.name.clone()),
    }))
}

fn entity_duplicate(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let copy = ctx
        .scene
        .duplicate_subtree(entity_id(input)?)
        .map_err(|error| error.to_string())?;
    let count = ctx.scene.subtree(copy).len();
    let name = get_entity(ctx.scene, copy)?.name.clone();
    Ok(json!({"id": copy, "name": name, "entities": count}))
}

fn entity_reparent(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let id = entity_id(input)?;
    let parent = field::<u32>(input, "parent")?;
    let keep_world = field::<bool>(input, "keep_world")?.unwrap_or(true);
    ctx.scene
        .reparent(id, parent, keep_world)
        .map_err(|error| error.to_string())?;
    let entity = get_entity(ctx.scene, id)?;
    Ok(json!({"id": id, "entity": details(ctx.scene, entity)}))
}

// ---------------------------------------------------------------------------------------
// Components

fn component_types(_: &ProjectContext, _: &Value) -> Outcome {
    Ok(json!({
        "types": components::registry().map(|info| json!({
            "key": info.key,
            "label": info.label,
            "description": info.description,
            "default": (info.default)(),
        })).collect::<Vec<_>>(),
    }))
}

fn component_set(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let id = entity_id(input)?;
    let key = field::<String>(input, "key")?.unwrap_or_default();
    let info = components::info(&key).ok_or_else(|| unknown_component(&key))?;
    let merge = field::<bool>(input, "merge")?.unwrap_or(false);
    let entity = get_entity(ctx.scene, id)?;
    let data = match input.get("data") {
        None | Some(Value::Null) => (info.default)(),
        Some(data) if merge => {
            let mut current = entity
                .components
                .get(&key)
                .cloned()
                .unwrap_or_else(info.default);
            merge_patch(&mut current, data);
            current
        }
        Some(data) => data.clone(),
    };
    (info.validate)(&data).map_err(|error| format!("{}: {error}", info.label))?;
    let entity = ctx
        .scene
        .entity_mut(id)
        .ok_or_else(|| format!("Entity {id} does not exist"))?;
    entity.components.insert(key.clone(), data.clone());
    Ok(json!({"id": id, "key": key, "data": data}))
}

fn component_remove(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let id = entity_id(input)?;
    let key = field::<String>(input, "key")?.unwrap_or_default();
    let entity = ctx
        .scene
        .entity_mut(id)
        .ok_or_else(|| format!("Entity {id} does not exist"))?;
    let removed = entity
        .components
        .remove(&key)
        .ok_or_else(|| format!("Entity {id} has no '{key}' component"))?;
    Ok(json!({"id": id, "key": key, "removed": removed}))
}

// ---------------------------------------------------------------------------------------
// Lighting and graphics

fn generate_schema() -> Value {
    object(
        json!({
        "operation":{"enum":["create","noise","thermal","hydraulic"]},
        "seed":{"type":"integer","minimum":0},
        "scale":{"type":"number","minimum":0.1,"maximum":1000},
        "amplitude":{"type":"number","minimum":0,"maximum":100},
        "octaves":{"type":"integer","minimum":1,"maximum":12},
        "ridged":{"type":"boolean"},
        "iterations":{"type":"integer","minimum":1,"maximum":100},
        "talus_degrees":{"type":"number","minimum":1,"maximum":89},
        "droplets":{"type":"integer","minimum":1,"maximum":200000}
        }),
        &["operation"],
    )
}
fn stroke_schema() -> Value {
    object(
        json!({
        "mode":{"enum":["raise","lower","smooth","flatten","noise","paint"]},
        "points":{"type":"array","minItems":1,"maxItems":512,"items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number","minimum":-100000,"maximum":100000}}},
        "radius":{"type":"number","minimum":0.25,"maximum":20},
        "strength":{"type":"number","minimum":0.02,"maximum":4},
        "falloff":{"type":"number","minimum":0,"maximum":1},
        "channel":{"type":"integer","minimum":0},
        "erase":{"type":"boolean"},
        "seed":{"type":"integer","minimum":0}
        }),
        &["mode", "points"],
    )
}
fn vegetation_schema() -> Value {
    object(
        json!({
        "wind":object(json!({"speed":{"type":"number"},"direction_deg":{"type":"number"},"gustiness":{"type":"number"},"turbulence":{"type":"number"}}),&[]),
        "grass":{"type":["object","null"],"description":"Partial GrassStyle, including placement.density, height [min,max], width, stiffness and colors."},
        "scatter":{"type":"array","maxItems":3,"items":{"type":"object","required":["kind"],"properties":{"kind":{"enum":["Fern","Flower","Bush"]},"name":{"type":"string"},"placement":{"type":"object"},"scale":{"type":"array"},"models":{"description":"Omit or null for kind defaults, [] for procedural shapes, or list plant library IDs.","type":["array","null"],"maxItems":8,"items":{"type":"string","pattern":"^[a-z0-9_]+$"}},"tint":{"description":"Linear model albedo multiplier, default white","type":"array","minItems":3,"maxItems":3,"items":{"type":"number","minimum":0}},"color":{"type":"array"},"stiffness":{"type":"number"}},"additionalProperties":false}}
        }),
        &[],
    )
}

fn lighting_get(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let x = field(input, "x")?.unwrap_or(0.0);
    let z = field(input, "z")?.unwrap_or(0.0);
    let time = field(input, "time")?.unwrap_or(0.0);
    Ok(json!({
       "sun":ctx.scene.sun, "sky":ctx.scene.sky, "atmosphere":ctx.scene.atmosphere,
       "wind":ctx.scene.wind,
       "velocity":ctx.scene.wind.velocity(glam::Vec3::new(x,0.0,z),time),
       "terrain":ctx.scene.terrain.as_ref().map(|t|json!({
          "height":t.height(x,z), "normal":t.normal(x,z), "origin":t.field.origin,
          "size":t.field.size, "resolution":t.field.resolution,
          "channels":t.paint.iter().map(|p|&p.name).collect::<Vec<_>>(),
          "weights":(0..t.paint.len()).map(|i|t.paint_weight(i,x,z)).collect::<Vec<_>>(),
          "vegetation":t.vegetation
       }))
    }))
}

// The dispatcher compares entities, sun and atmosphere only. Record field-only
// changes here until same_scene includes terrain and wind. Creation adds entities
// and is therefore already recorded by the dispatcher.
fn finish_terrain_edit(ctx: &mut EngineContext<'_>, before: Scene) {
    if before.wind == ctx.scene.wind && before.terrain == ctx.scene.terrain {
        return;
    }
    if !ctx.live {
        let mut sync = TerrainSync::default();
        sync.reset(&before);
        sync.update(ctx.scene, ctx.assets);
    }
    if super::same_scene(&before, ctx.scene) {
        ctx.history
            .record("AI: lighting_set", None, before, std::time::Instant::now());
        *ctx.baseline = ctx.scene.clone();
        *ctx.dirty = true;
    }
}

fn terrain_generate(ctx: &mut EngineContext<'_>, input: &Value) -> Result<(), String> {
    let mut tool = TerrainTool::default();
    let mut generator = to_json(&tool.generator);
    merge_patch(&mut generator, input);
    tool.generator = serde_json::from_value(generator).map_err(|e| e.to_string())?;
    tool.thermal_iterations = field(input, "iterations")?.unwrap_or(tool.thermal_iterations);
    tool.talus_degrees = field(input, "talus_degrees")?.unwrap_or(tool.talus_degrees);
    tool.droplets = field(input, "droplets")?.unwrap_or(tool.droplets);
    tool.request = Some(match input["operation"].as_str() {
        Some("create") => TerrainRequest::Create,
        Some("noise") => TerrainRequest::AddNoise,
        Some("thermal") => TerrainRequest::Thermal,
        _ => TerrainRequest::Hydraulic,
    });
    tool.apply_request(ctx.scene, ctx.assets)
        .expect("request set")?;
    Ok(())
}

fn terrain_stroke(ctx: &mut EngineContext<'_>, input: &Value) -> Result<(), String> {
    let mut tool = TerrainTool::default();
    tool.mode = ToolMode::ALL
        .into_iter()
        .find(|mode| {
            mode.label()
                .eq_ignore_ascii_case(input["mode"].as_str().unwrap_or_default())
        })
        .ok_or("Unknown mode")?;
    tool.radius = field(input, "radius")?.unwrap_or(tool.radius);
    tool.strength = field(input, "strength")?.unwrap_or(tool.strength);
    tool.falloff = field(input, "falloff")?.unwrap_or(tool.falloff);
    tool.generator.seed = field(input, "seed")?.unwrap_or(tool.generator.seed);
    tool.paint_channel = field(input, "channel")?.unwrap_or(0);
    tool.erase = field(input, "erase")?.unwrap_or(false);
    let mut hit = false;
    for [x, z] in field::<Vec<[f32; 2]>>(input, "points")?.ok_or("Missing points")? {
        let y = ctx
            .scene
            .terrain
            .as_ref()
            .ok_or("Create terrain first")?
            .height(x, z);
        hit |= tool.stroke(
            ctx.scene,
            glam::Vec3::new(x, y + 1.0, z),
            glam::Vec3::NEG_Y,
            0.1,
        );
    }
    if !hit {
        return Err("Stroke missed the terrain or paint channel".into());
    }
    Ok(())
}

fn vegetation_set(ctx: &mut EngineContext<'_>, input: &Value) -> Result<(), String> {
    use crate::vegetation::{ScatterKind, ScatterLayer};
    if let Some(patch) = input.get("wind") {
        let mut value = to_json(&ctx.scene.wind);
        merge_patch(&mut value, patch);
        ctx.scene.wind = serde_json::from_value(value).map_err(|e| e.to_string())?;
        ctx.scene.wind.validate()?;
    }
    if input.get("grass").is_some() || input.get("scatter").is_some() {
        let terrain =
            std::sync::Arc::make_mut(ctx.scene.terrain.as_mut().ok_or("Create terrain first")?);
        let mut vegetation = to_json(&terrain.vegetation);
        if let Some(grass) = input.get("grass") {
            if grass.is_null() {
                vegetation["grass"] = Value::Null;
            } else {
                merge_patch(&mut vegetation["grass"], grass);
            }
        }
        if let Some(layers) = input["scatter"].as_array() {
            // New layers avoid the same paint channel as the grass unless the patch says otherwise.
            let exclude =
                crate::vegetation::default_exclude(&terrain.vegetation, terrain.paint.len());
            let mut scatter = Vec::new();
            for patch in layers {
                let kind: ScatterKind = field(patch, "kind")?.ok_or("Missing kind")?;
                let mut layer = ScatterLayer::new(kind.label(), kind);
                layer.placement.exclude = exclude;
                let mut layer = to_json(&layer);
                merge_patch(&mut layer, patch);
                scatter.push(layer);
            }
            vegetation["scatter"] = Value::Array(scatter);
        }
        terrain.vegetation = serde_json::from_value(vegetation).map_err(|e| e.to_string())?;
        terrain.vegetation.validate(terrain.paint.len())?;
    }
    Ok(())
}

fn lighting_set(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let before = ctx.scene.clone();

    if let Some(patch) = input.get("sun") {
        let mut sun = to_json(&ctx.scene.sun);
        merge_patch(&mut sun, patch);
        let sun: Sun = serde_json::from_value(sun).map_err(|error| format!("sun: {error}"))?;
        ctx.scene.sun = sun;
    }
    if let Some(patch) = input.get("atmosphere") {
        let before = ctx.scene.atmosphere;
        let mut atmosphere = to_json(&before);
        merge_patch(&mut atmosphere, patch);
        let atmosphere: Atmosphere =
            serde_json::from_value(atmosphere).map_err(|error| format!("atmosphere: {error}"))?;
        if atmosphere != before {
            ctx.effects.push(Effect::AtmosphereChanged);
        }
        ctx.scene.atmosphere = atmosphere;
    }
    if let Some(patch) = input.get("sky") {
        let mut sky = to_json(&ctx.scene.sky);
        merge_patch(&mut sky, patch);
        ctx.scene.sky = serde_json::from_value(sky).map_err(|error| format!("sky: {error}"))?;
    }
    let count = ctx.assets.len();
    let mut apply = || -> Result<(), String> {
        if let Some(generate) = input.get("generate") {
            terrain_generate(ctx, generate)?;
        }
        if let Some(stroke) = input.get("stroke") {
            terrain_stroke(ctx, stroke)?;
        }
        if let Some(settings) = input.get("vegetation") {
            vegetation_set(ctx, settings)?;
        }
        Ok(())
    };
    if let Err(error) = apply() {
        ctx.assets.truncate(count);
        return Err(error);
    }
    finish_terrain_edit(ctx, before);
    lighting_get(ctx, input)
}

fn graphics_get(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    match ctx.graphics.as_deref() {
        Some(settings) => Ok(json!({"settings": to_json(settings), "source": "editor"})),
        None => Ok(json!({
            "settings": to_json(&Settings::default()),
            "source": "defaults (no editor attached; use --live for the running editor)",
        })),
    }
}

fn graphics_set(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let Some(settings) = ctx.graphics.as_deref_mut() else {
        return Err("Graphics settings belong to a running editor. Use `--live` (CLI) or `framework3d mcp --live`.".into());
    };
    let mut document = to_json(&*settings);
    merge_patch(&mut document, input);
    *settings =
        serde_json::from_value(document).map_err(|error| format!("Invalid settings: {error}"))?;
    Ok(json!({"settings": to_json(&*settings), "source": "editor"}))
}

// ---------------------------------------------------------------------------------------
// Files

fn file_new(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    if *ctx.dirty {
        require_confirm(ctx, "the scene has unsaved changes that would be lost")?;
    }
    let name = field::<String>(input, "name")?.unwrap_or_else(|| UNTITLED_NAME.into());
    let scene = Scene {
        name,
        ..Scene::empty()
    };
    replace_scene(ctx, scene, Vec::new(), None);
    Ok(json!({"name": ctx.scene.name, "path": null}))
}

fn file_open(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let text = field::<String>(input, "path")?.unwrap_or_default();
    let path = confine(&ctx.root, &text)?;
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(extension.as_deref(), Some("fw3d" | "mosswood")) {
        return Err("Only .fw3d and .mosswood scene files can be opened".into());
    }
    if !path.is_file() {
        return Err(format!("{text} does not exist"));
    }
    if *ctx.dirty {
        require_confirm(ctx, "the scene has unsaved changes that would be lost")?;
    }
    let (scene, assets) =
        storage::load(&path).map_err(|error| format!("Could not open {text}: {error}"))?;
    if let Some(check) = ctx.asset_check
        && !assets.iter().all(check)
    {
        return Err("An embedded model exceeds this GPU's buffer limit".into());
    }
    replace_scene(ctx, scene, assets, Some(path.clone()));
    Ok(json!({
        "name": ctx.scene.name,
        "path": display(&ctx.root, &path),
        "entities": ctx.scene.entities.len(),
        "assets": ctx.assets.len(),
    }))
}

fn save_to(ctx: &mut EngineContext<'_>, path: PathBuf) -> Outcome {
    // During play, save the edited scene, not the simulation.
    let mut scene = ctx.runtime.snapshot().unwrap_or(ctx.scene).clone();
    if ctx.scene_path.is_none()
        && scene.name == UNTITLED_NAME
        && let Some(stem) = path.file_stem().and_then(|stem| stem.to_str())
    {
        scene.name = stem.to_owned();
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    storage::save(&path, &scene, ctx.assets)
        .map_err(|error| format!("Could not save scene: {error}"))?;
    if !ctx.runtime.is_running() {
        ctx.scene.name = scene.name.clone();
        *ctx.baseline = ctx.scene.clone();
    }
    *ctx.dirty = false;
    *ctx.scene_path = Some(path.clone());
    Ok(
        json!({"path": display(&ctx.root, &path), "name": scene.name, "entities": scene.entities.len()}),
    )
}

fn file_save(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    let path = ctx
        .scene_path
        .clone()
        .ok_or("The scene has no file yet. Use file_save_as with a path")?;
    // The file may have been opened from outside before the root was known.
    let path = confine(&ctx.root, &path.to_string_lossy())?;
    save_to(ctx, path)
}

fn file_save_as(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let text = field::<String>(input, "path")?.unwrap_or_default();
    let path = scene_file_path(&ctx.root, &text)?;
    if path.extension().and_then(|e| e.to_str()) != Some(crate::project::SCENE_EXTENSION) {
        return Err("Scenes are saved as .fw3d files".into());
    }
    let current = ctx
        .scene_path
        .as_ref()
        .and_then(|current| current.canonicalize().ok());
    if path.exists() && path.canonicalize().ok() != current {
        require_confirm(ctx, &format!("{text} exists and would be overwritten"))?;
    }
    save_to(ctx, path)
}

// ---------------------------------------------------------------------------------------
// History and play

fn history_step(ctx: &mut EngineContext<'_>, redo: bool) -> Outcome {
    if ctx.runtime.is_running() {
        return Err("Stop play mode (play_stop) before undoing or redoing".into());
    }
    let atmosphere = ctx.scene.atmosphere;
    let label = if redo {
        ctx.history.redo(ctx.scene)
    } else {
        ctx.history.undo(ctx.scene)
    };
    match label {
        Some(label) => {
            if !ctx.live && ctx.scene.terrain.is_some() {
                TerrainSync::default().update(ctx.scene, ctx.assets);
            }
            if ctx.scene.atmosphere != atmosphere {
                ctx.effects.push(Effect::AtmosphereChanged);
            }
            *ctx.baseline = ctx.scene.clone();
            *ctx.dirty = true;
            Ok(
                json!({"label": label, "next_undo": ctx.history.undo_label(), "next_redo": ctx.history.redo_label()}),
            )
        }
        None => Err(format!("Nothing to {}", if redo { "redo" } else { "undo" })),
    }
}

fn history_undo(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    history_step(ctx, false)
}

fn history_redo(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    history_step(ctx, true)
}

fn history_list(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    Ok(json!({
        "undo": ctx.history.labels().collect::<Vec<_>>(),
        "next_redo": ctx.history.redo_label(),
    }))
}

fn play_start(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let seconds = field::<f32>(input, "seconds")?.unwrap_or(0.0);
    if seconds > 0.0 && ctx.live {
        return Err("seconds is for headless sessions; the editor simulates in real time".into());
    }
    let input_state = Input::default();
    if ctx.runtime.state() == PlayState::Paused {
        ctx.runtime.toggle_pause();
        ctx.effects.push(Effect::PlayStarted);
    }
    if !ctx.runtime.is_running() {
        let camera = *ctx.camera;
        crate::terrain::full_detail(ctx.scene);
        ctx.runtime.play(World {
            scene: ctx.scene,
            assets: ctx.assets,
            geometry: ctx.geometry,
            camera: ctx.camera,
            input: &input_state,
        })?;
        *ctx.play_camera = Some(camera);
        ctx.effects.push(Effect::PlayStarted);
    }
    let steps = (seconds * 60.0).round() as u32;
    for _ in 0..steps {
        ctx.runtime.update(
            World {
                scene: ctx.scene,
                assets: ctx.assets,
                geometry: ctx.geometry,
                camera: ctx.camera,
                input: &input_state,
            },
            1.0 / 60.0,
        );
    }
    Ok(json!({
        "state": play_state(ctx.runtime.state()),
        "time": ctx.runtime.time(),
        "log": ctx.runtime.take_log(),
    }))
}

fn save_game(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let slot = field::<String>(input, "slot")?.ok_or("slot is required")?;
    ctx.runtime.save_game(&slot)?;
    ctx.runtime
        .apply_pending_game(ctx.scene, ctx.geometry, ctx.camera)
        .map_err(|e| e.to_string())?;
    Ok(json!({"saved":slot,"time":ctx.runtime.time()}))
}

fn load_game(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let slot = field::<String>(input, "slot")?.ok_or("slot is required")?;
    ctx.runtime.load_game(&slot)?;
    ctx.runtime
        .apply_pending_game(ctx.scene, ctx.geometry, ctx.camera)
        .map_err(|e| e.to_string())?;
    Ok(json!({"loaded":slot,"time":ctx.runtime.time()}))
}

fn play_stop(ctx: &mut EngineContext<'_>, _: &Value) -> Outcome {
    let was_running = ctx.runtime.is_running();
    stop_play(ctx);
    Ok(json!({"stopped": was_running, "state": play_state(ctx.runtime.state())}))
}

// ---------------------------------------------------------------------------------------
// Assets, docs and project

fn assets_list(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let embedded: Vec<Value> = ctx
        .assets
        .iter()
        .map(|asset| {
            let placements = ctx
                .scene
                .entities
                .iter()
                .filter(|e| matches!(e.mesh, Some(MeshKind::Imported { asset: id, .. }) if id == asset.id))
                .count();
            json!({
                "id": asset.id,
                "name": asset.name,
                "format": asset.format,
                "parts": asset.parts.len(),
                "vertices": asset.parts.iter().map(|p| p.mesh.vertices.len()).sum::<usize>(),
                "triangles": asset.parts.iter().map(|p| p.mesh.indices.len() / 3).sum::<usize>(),
                "placed_parts": placements,
            })
        })
        .collect();
    let mut result = json!({"embedded": embedded});
    if field::<bool>(input, "files")?.unwrap_or(false) {
        let mut files = Vec::new();
        collect_files(
            &ctx.root,
            &confine(&ctx.root, "assets")?,
            &mut files,
            &["gltf", "glb", "obj", "hdr", "png", "jpg", "jpeg"],
            6,
        );
        let total = files.len();
        files.truncate(500);
        result["files"] = json!(files);
        result["files_total"] = json!(total);
    }
    Ok(result)
}

fn hidden_or_skipped(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "node_modules") || secret_file(name)
}

fn secret_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with(".env")
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
        || lower.ends_with(".pfx")
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_ed25519")
        || lower.contains("credentials")
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<Value>, extensions: &[&str], depth: u32) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        if hidden_or_skipped(&name) || out.len() > 5000 {
            continue;
        }
        let path = entry.path();
        if security::is_link(&entry.path()) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() && depth > 0 {
            collect_files(root, &path, out, extensions, depth - 1);
        } else if kind.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| extensions.contains(&e.to_ascii_lowercase().as_str()))
        {
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            out.push(json!({"path": display(root, &path), "bytes": size}));
        }
    }
}

fn docs_search(ctx: &ProjectContext, input: &Value) -> Outcome {
    let query = field::<String>(input, "query")?.unwrap_or_default();
    let limit = field::<usize>(input, "limit")?.unwrap_or(5);
    let results = docs::search(&ctx.root, &query, limit);
    Ok(json!({"query": query, "results": results}))
}

fn tree(root: &Path, dir: &Path, depth: u32) -> (Value, u64, u64) {
    let mut children = Vec::new();
    let (mut bytes, mut files) = (0, 0);
    let Ok(entries) = fs::read_dir(dir) else {
        return (json!([]), 0, 0);
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        if hidden_or_skipped(&name) {
            continue;
        }
        if security::is_link(&entry.path()) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            let (sub, sub_bytes, sub_files) = tree(root, &entry.path(), depth.saturating_sub(1));
            bytes += sub_bytes;
            files += sub_files;
            let mut node =
                json!({"name": format!("{name}/"), "bytes": sub_bytes, "files": sub_files});
            if depth > 0 {
                node["children"] = sub;
            }
            children.push(node);
        } else if kind.is_file() {
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            bytes += size;
            files += 1;
            if depth > 0 || dir == root {
                children.push(json!({"name": name, "bytes": size}));
            }
        }
    }
    (json!(children), bytes, files)
}

fn project_inspect(ctx: &ProjectContext, input: &Value) -> Outcome {
    let depth = field::<u32>(input, "depth")?.unwrap_or(2);
    let base = match field::<String>(input, "path")? {
        Some(path) => confine(&ctx.root, &path)?,
        None => ctx.root.clone(),
    };
    if !base.is_dir() {
        return Err("path must be a directory inside the project".into());
    }
    let manifest = fs::read_to_string(confine(&ctx.root, "Cargo.toml")?).unwrap_or_default();
    let package_field = |key: &str| {
        manifest.lines().find_map(|line| {
            let (name, value) = line.split_once('=')?;
            (name.trim() == key).then(|| value.trim().trim_matches('"').to_owned())
        })
    };
    let mut modules = Vec::new();
    let mut sources = Vec::new();
    collect_files(
        &ctx.root,
        &confine(&ctx.root, "src")?,
        &mut sources,
        &["rs", "wgsl"],
        6,
    );
    for source in sources {
        let Some(path) = source["path"].as_str() else {
            continue;
        };
        let text = fs::read_to_string(confine(&ctx.root, path)?).unwrap_or_default();
        let doc = text
            .lines()
            .find_map(|line| line.trim_start().strip_prefix("//!").map(str::trim))
            .unwrap_or("");
        modules.push(json!({
            "path": path,
            "lines": text.lines().count(),
            "bytes": source["bytes"],
            "doc": doc,
        }));
    }
    let (children, bytes, files) = tree(&base, &base, depth);
    Ok(json!({
        "root": display(&ctx.root, &ctx.root),
        "package": {"name": package_field("name"), "version": package_field("version"), "edition": package_field("edition")},
        "modules": modules,
        "tree": {"path": display(&ctx.root, &base), "bytes": bytes, "files": files, "children": children},
    }))
}

fn log_read(ctx: &ProjectContext, input: &Value) -> Outcome {
    let limit = field::<usize>(input, "limit")?.unwrap_or(50);
    Ok(json!({"entries": security::read_log(&ctx.root, limit)}))
}

// ---------------------------------------------------------------------------------------
// Viewport, build and test

fn viewport_capture(ctx: &mut EngineContext<'_>, input: &Value) -> Outcome {
    let requested = field::<String>(input, "path")?
        .unwrap_or_else(|| format!(".framework3d/captures/capture-{}.png", now_stamp()));
    let path = confine(&ctx.root, &requested)?;
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
        != Some("png")
    {
        return Err("Captures are saved as .png files".into());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    if path.exists() {
        require_confirm(ctx, "the PNG already exists")?;
    }
    // Publish only complete images. Never follow a hard link or mistake a stale PNG for a new frame.
    let output = tempfile::Builder::new()
        .suffix(".png")
        .tempfile_in(path.parent().ok_or("Missing capture directory")?)
        .map_err(|error| error.to_string())?
        .into_temp_path();
    let overwrite = ctx.authorized;
    let publish = |output: tempfile::TempPath| {
        if overwrite {
            output.persist(&path)
        } else {
            output.persist_noclobber(&path)
        }
        .map_err(|error| error.to_string())
    };
    if let Some(capture) = ctx.capture.as_mut() {
        let image = capture()?;
        image.save(&output).map_err(|error| error.to_string())?;
        publish(output)?;
        return Ok(json!({
            "path": display(&ctx.root, &path),
            "width": image.width(),
            "height": image.height(),
            "mode": "live",
        }));
    }
    // Headless: write the current scene to a scratch file and render it with --capture.
    let width = field::<u32>(input, "width")?.unwrap_or(1280);
    let height = field::<u32>(input, "height")?.unwrap_or(720);
    let frames = field::<u32>(input, "frames")?.unwrap_or(30);
    let view = field::<Vec<f32>>(input, "view")?;
    let scratch = confine(&ctx.root, ".framework3d/tmp")?;
    fs::create_dir_all(&scratch).map_err(|error| error.to_string())?;
    let temp = tempfile::tempdir_in(scratch).map_err(|error| error.to_string())?;
    let scene_file = temp.path().join("capture-scene.fw3d");
    let scene = &*ctx.scene;
    storage::save(&scene_file, scene, ctx.assets).map_err(|error| error.to_string())?;
    let mut args = vec![
        "--scene".to_owned(),
        scene_file.to_string_lossy().into_owned(),
        "--capture".to_owned(),
        output.to_string_lossy().into_owned(),
        "--capture-size".to_owned(),
        format!("{width}x{height}"),
        "--frames".to_owned(),
        frames.to_string(),
    ];
    if let Some(view) = view {
        args.push("--view".into());
        args.push(
            view.iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    let exe = std::env::current_exe().map_err(|error| error.to_string())?;
    let run = process::run(&exe, &args, &ctx.root, 180);
    drop(temp);
    let run = run?;
    if !run.success || !output.is_file() {
        return Err(format!(
            "Capture failed ({}): {}",
            run.status,
            process::tail(&run.output, 15)
        ));
    }
    let (w, h) = image::image_dimensions(&output).map_err(|error| error.to_string())?;
    publish(output)?;
    Ok(json!({
        "path": display(&ctx.root, &path),
        "width": w,
        "height": h,
        "mode": "headless",
    }))
}

fn cargo(ctx: &ProjectContext, input: &Value, test: bool) -> Outcome {
    if !confine(&ctx.root, "Cargo.toml")?.is_file() {
        return Err("The project root has no Cargo.toml".into());
    }
    let mut args = vec![
        if test { "test" } else { "build" }.to_owned(),
        "--locked".to_owned(),
        "--message-format=short".to_owned(),
    ];
    if field::<bool>(input, "release")?.unwrap_or(false) {
        args.push("--release".into());
    }
    if test && let Some(filter) = field::<String>(input, "filter")? {
        args.push("--".into());
        if filter.starts_with('-') {
            return Err("Test filter must not start with a dash".into());
        }
        args.push(filter);
    }
    let timeout = field::<u64>(input, "timeout_secs")?.unwrap_or(900);
    let run = process::run(Path::new("cargo"), &args, &ctx.root, timeout)?;
    Ok(process::summarize_cargo(&args, &run, test))
}

fn build_run(ctx: &ProjectContext, input: &Value) -> Outcome {
    cargo(ctx, input, false)
}

fn test_run(ctx: &ProjectContext, input: &Value) -> Outcome {
    cargo(ctx, input, true)
}

#[cfg(test)]
mod terrain_tests {
    use crate::ai::{Source, session::Session};
    use serde_json::json;

    #[test]
    fn terrain_strokes_are_atomic_and_round_trip() -> Result<(), String> {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::open(dir.path(), Some("terrain.fw3d"))?;
        session.call(
            "lighting_set",
            json!({"generate":{"operation":"create","amplitude":0}}),
            Source::Test,
        )?;
        let flat = session.scene.terrain.clone();
        session.call(
            "lighting_set",
            json!({"stroke":{"mode":"raise","points":[[0,0],[0.5,0],[1,0]]}}),
            Source::Test,
        )?;
        let raised = session.scene.terrain.clone();
        assert!(raised.as_ref().unwrap().height(0.0, 0.0) > 0.0);
        assert_eq!(
            session.call("history_undo", json!({}), Source::Test)?["label"],
            "AI: lighting_set"
        );
        assert_eq!(session.scene.terrain, flat);
        session.call("history_redo", json!({}), Source::Test)?;
        assert_eq!(session.scene.terrain, raised);
        session.call(
            "lighting_set",
            json!({"stroke":{"mode":"paint","strength":4,"points":[[0,0]]}}),
            Source::Test,
        )?;
        let painted = session.scene.terrain.clone();
        assert_eq!(painted.as_ref().unwrap().paint_weight(0, 0.0, 0.0), 1.0);
        session.call("history_undo", json!({}), Source::Test)?;
        assert_eq!(session.scene.terrain, raised);
        session.call("history_redo", json!({}), Source::Test)?;
        assert_eq!(session.scene.terrain, painted);
        session.call("lighting_set",json!({"vegetation":{"wind":{"speed":9},"grass":{"width":0.012},"scatter":[{"kind":"Fern"},{"kind":"Flower"},{"kind":"Bush"}]}}),Source::Test)?;
        session.save_if_dirty()?;
        let reopened = Session::open(dir.path(), Some("terrain.fw3d"))?;
        assert_eq!(reopened.scene.wind.speed, 9.0);
        assert_eq!(reopened.scene.terrain, session.scene.terrain);
        assert!(reopened.assets[0].parts.iter().any(|part| {
            part.mesh
                .vertices
                .iter()
                .any(|v| v.uv[0] > 0.7 && v.position[1] > 0.0)
        }));
        Ok(())
    }
}
