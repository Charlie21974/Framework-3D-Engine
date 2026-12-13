//! The `animator` component and the play-mode system that runs it.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use eframe::egui::{self, RichText, Ui};
use glam::{EulerRot, Quat, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    controller::{Controller, ControllerDef, ParameterKind},
    gltf::{self, CharacterModel},
    locomotion::{Config, Input, Locomotion},
};
use crate::{
    components::ComponentInfo,
    geometry::{Mesh, MeshKind},
    runtime::{Event, Frame, Request, System},
    scene::Transform,
};

pub const ANIMATOR: &str = "animator";

pub static COMPONENTS: &[ComponentInfo] = &[ComponentInfo {
    key: ANIMATOR,
    label: "Animator",
    description: "Attach to a placed glTF model root. Set model to its source file and clip to a clip or base state name (empty uses the controller default or first clip).",
    default: animator_default,
    validate: animator_validate,
    inspector: Some(animator_inspector),
}];

#[cfg(test)]
pub const DEFAULT_MODEL: &str = "assets/characters/quaternius-robot/RobotExpressive.glb";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Animator {
    /// A .glb or .gltf file, absolute or relative to the working folder or the engine folder.
    /// Empty: use the model this entity was placed from (its Asset Library character).
    pub model: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub libraries: Vec<String>,
    pub clip: String,
    #[serde(skip_serializing_if = "Config::is_default")]
    pub locomotion: Config,
    pub controller: ControllerDef,
    /// Starting parameter values; requests change them while playing.
    pub parameters: BTreeMap<String, f32>,
    /// Playback rate for the whole controller.
    pub speed: f32,
}

impl Default for Animator {
    fn default() -> Self {
        Self {
            model: String::new(),
            libraries: Vec::new(),
            clip: String::new(),
            locomotion: Config::default(),
            controller: ControllerDef::default(),
            parameters: BTreeMap::new(),
            speed: 1.0,
        }
    }
}

impl Animator {
    fn checked(self) -> Result<Self, String> {
        if !self.speed.is_finite() || self.speed < 0.0 {
            return Err("speed must be finite and nonnegative".into());
        }
        self.controller.validate()?;
        if self.libraries.iter().any(|path| path.trim().is_empty()) {
            return Err("animation library paths must not be empty".into());
        }
        self.locomotion.validate()?;
        for (name, value) in &self.parameters {
            if !self.controller.parameters.contains_key(name) {
                return Err(format!("parameter {name} is not defined by the controller"));
            }
            if !value.is_finite() {
                return Err(format!("parameter {name} must be finite"));
            }
        }
        Ok(self)
    }
}

/// Where a model path points: as given if absolute or present, else under the engine folder.
pub fn resolve_model(path: &str) -> PathBuf {
    let path = Path::new(path);
    if path.is_absolute() || path.exists() {
        return path.to_owned();
    }
    // A downloaded engine keeps its assets beside the executable.
    std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(path)))
        .filter(|beside| beside.exists())
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
}

fn animator_default() -> Value {
    serde_json::to_value(Animator::default()).unwrap_or(Value::Null)
}

fn animator_validate(value: &Value) -> Result<(), String> {
    Animator::deserialize(value)
        .map_err(|error| error.to_string())?
        .checked()
        .map(drop)
}

fn animator_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    let Ok(mut animator) = Animator::deserialize(&*value) else {
        ui.label(RichText::new("This animator's data is invalid.").weak());
        return false;
    };
    let before = animator.clone();
    ui.horizontal(|ui| {
        ui.label("Model");
        ui.add(
            egui::TextEdit::singleline(&mut animator.model)
                .hint_text("This entity's model (automatic)"),
        );
    });
    egui::ComboBox::from_label("Clip or state")
        .selected_text(if animator.clip.is_empty() {
            "Default"
        } else {
            &animator.clip
        })
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut animator.clip, String::new(), "Default");
            if let Some(layer) = animator.controller.layers.first() {
                for state in &layer.states {
                    ui.selectable_value(&mut animator.clip, state.name.clone(), &state.name);
                }
            }
            let path = resolve_model(&animator.model);
            let key = ui.id().with(&path);
            let names = ui.data_mut(|d| d.get_temp::<Vec<String>>(key)).or_else(|| {
                let doc = ::gltf::Gltf::open(path).ok()?;
                let names: Vec<_> = doc
                    .animations()
                    .map(|a| {
                        a.name()
                            .map_or_else(|| format!("Animation {}", a.index() + 1), str::to_owned)
                    })
                    .collect();
                ui.data_mut(|d| d.insert_temp(key, names.clone()));
                Some(names)
            });
            if let Some(names) = names {
                for name in names {
                    ui.selectable_value(&mut animator.clip, name.clone(), name);
                }
            } else {
                ui.label("Cannot open model");
            }
        });
    ui.horizontal(|ui| {
        ui.label("Speed");
        ui.add(
            egui::DragValue::new(&mut animator.speed)
                .speed(0.01)
                .range(0.0..=4.0),
        );
    });
    let definitions: Vec<_> = animator
        .controller
        .parameters
        .iter()
        .map(|(name, def)| (name.clone(), *def))
        .collect();
    for (name, def) in definitions {
        let initial = match def {
            super::controller::ParameterDef::Float { default } => default,
            super::controller::ParameterDef::Bool { default } => f32::from(u8::from(default)),
            super::controller::ParameterDef::Trigger => continue,
        };
        let mut current = animator.parameters.get(&name).copied().unwrap_or(initial);
        ui.horizontal(|ui| {
            ui.label(&name);
            if def.kind() == ParameterKind::Bool {
                let mut on = current != 0.0;
                ui.checkbox(&mut on, "");
                current = f32::from(u8::from(on));
            } else {
                ui.add(egui::DragValue::new(&mut current).speed(0.01));
            }
        });
        if current != initial || animator.parameters.contains_key(&name) {
            animator.parameters.insert(name, current);
        }
    }
    let states: usize = animator
        .controller
        .layers
        .iter()
        .map(|layer| layer.states.len())
        .sum();
    ui.label(
        RichText::new(format!(
            "{} layer(s), {states} state(s), {} parameter(s)",
            animator.controller.layers.len(),
            animator.controller.parameters.len()
        ))
        .weak(),
    );
    // The controller is edited as JSON; changes apply once the text is a valid controller.
    let id = ui.make_persistent_id("animator_controller_json");
    let mut text = ui
        .data_mut(|data| data.get_temp::<String>(id))
        .unwrap_or_else(|| serde_json::to_string_pretty(&animator.controller).unwrap_or_default());
    egui::CollapsingHeader::new("Controller JSON").show(ui, |ui| {
        if ui
            .add(
                egui::TextEdit::multiline(&mut text)
                    .code_editor()
                    .desired_rows(8),
            )
            .changed()
        {
            match serde_json::from_str::<ControllerDef>(&text)
                .map_err(|error| error.to_string())
                .and_then(|def| def.validate().map(|()| def))
            {
                Ok(def) => animator.controller = def,
                Err(error) => {
                    ui.label(RichText::new(error).color(ui.visuals().error_fg_color));
                }
            }
        }
    });
    ui.data_mut(|data| data.insert_temp(id, text));
    animator
        .parameters
        .retain(|name, _| animator.controller.parameters.contains_key(name));
    if animator == before {
        return false;
    }
    match serde_json::to_value(animator) {
        Ok(new) => {
            *value = new;
            true
        }
        Err(_) => false,
    }
}

pub struct SkinnedPart {
    pub entity: u32,
    pub kind: MeshKind,
    pub mesh: Arc<Mesh>,
    pub bounds: Option<crate::visibility::Bounds>,
}

/// None leaves the last frame on screen during Pause. An empty frame clears it.
pub type SharedOutput = Rc<RefCell<Option<Vec<SkinnedPart>>>>;

struct Binding {
    entity: u32,
    kind: MeshKind,
    original: Arc<Mesh>,
    mesh: Arc<Mesh>,
}

/// The Asset Library model file this entity (or its imported parts) was placed from, as a
/// library-relative path that `Animation::resolve` finds through the installed library.
pub fn entity_model(
    scene: &crate::scene::Scene,
    assets: &[crate::assets::Asset],
    id: u32,
) -> Option<String> {
    let library = crate::library::installed()?;
    scene
        .entities
        .iter()
        .filter(|e| e.id == id || e.parent == Some(id))
        .find_map(|e| match e.mesh {
            Some(MeshKind::Imported { asset, .. }) => {
                let source = assets.iter().find(|a| a.id == asset)?.source.as_ref()?;
                let entry = library.entry(&source.id)?;
                entry.files.get(&source.resolution)?.model.clone()
            }
            _ => None,
        })
}

/// An animator bound to an entity: the animator actually used, its model, the bound parts
/// and a note when the configured Model was replaced by the entity's own.
type Bound = (Animator, Arc<CharacterModel>, Vec<Binding>, Option<String>);

// Both glTF loaders visit nodes parent-first and emit triangles in primitive order.
// The static importer reverses winding under mirrored transforms.
fn bind_parts(
    scene: &crate::scene::Scene,
    assets: &[crate::assets::Asset],
    id: u32,
    model: &CharacterModel,
) -> Result<Vec<Binding>, String> {
    let mut parts = Vec::new();
    for child in &scene.entities {
        if child.id != id && (child.parent != Some(id) || child.has_component(ANIMATOR)) {
            continue;
        }
        let Some(kind @ MeshKind::Imported { asset, part }) = child.mesh else {
            continue;
        };
        let Some(source) = assets.iter().find(|a| a.id == asset) else {
            continue;
        };
        let index = part as usize;
        if source.parts.len() != model.meshes.len() {
            continue;
        }
        let Some(original) = source.parts.get(index).map(|p| &p.mesh) else {
            continue;
        };
        let skin = &model.meshes[index];
        if original.vertices.len() != skin.vertices.len()
            || original.indices.len() != skin.indices.len()
        {
            continue;
        }
        if original.indices == skin.indices
            || original
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .zip(skin.indices.as_chunks::<3>().0)
                .all(|(tri, &[a, b, c])| *tri == [a, c, b])
        {
            parts.push(Binding {
                entity: child.id,
                kind,
                original: original.clone(),
                mesh: Arc::default(),
            });
        }
    }
    if parts.is_empty() {
        return Err(format!(
            "no matching imported parts for {}. Attach Animator to the placed model root and check Model",
            model.path.display()
        ));
    }
    Ok(parts)
}

struct Instance {
    locomotion: Option<Locomotion>,
    parts: Vec<Binding>,
    controller: Controller,
    speed: f32,
    batch: Vec<SkinnedPart>,
}

struct Job<'a> {
    id: u32,
    instance: &'a mut Instance,
    output: super::controller::Output,
}

impl<'a> Job<'a> {
    fn sample(
        (id, instance): (u32, &'a mut Instance),
        dt: f32,
        scene: &crate::scene::Scene,
        character: &impl Fn(u32) -> Option<Input>,
        ground: &impl Fn(u32, Vec3) -> Option<(f32, Vec3)>,
    ) -> Self {
        let dt = dt * instance.speed;
        let output = if let Some(driver) = &mut instance.locomotion
            && let Some(input) = character(id)
        {
            driver.update(
                instance.controller.model(),
                input,
                scene.world_matrix(id),
                dt,
                |point| ground(id, point),
            )
        } else {
            instance.controller.update(dt)
        };
        Self {
            id,
            instance,
            output,
        }
    }

    fn skin(&mut self, scene: &crate::scene::Scene) {
        if !scene.is_visible(self.id) {
            return;
        }
        let model = self.instance.controller.model();
        let joints = model.skeleton.model_matrices(&self.output.pose);
        for binding in &mut self.instance.parts {
            let MeshKind::Imported { part, .. } = binding.kind else {
                continue;
            };
            if !scene.is_visible(binding.entity) {
                continue;
            }
            let skin = &model.meshes[part as usize];
            // Reuse storage after upload. A consumer retaining an earlier
            // output must still see that frame's original vertices.
            if Arc::strong_count(&binding.mesh) != 1 {
                binding.mesh = Arc::default();
            }
            let mesh = Arc::get_mut(&mut binding.mesh).unwrap();
            super::skinning::skin_into(
                &skin.vertices,
                &skin.skin_matrices(&joints),
                &mut mesh.vertices,
            );
            for (vertex, source) in mesh.vertices.iter_mut().zip(&binding.original.vertices) {
                vertex.uv = source.uv;
            }
            self.instance.batch.push(SkinnedPart {
                entity: binding.entity,
                kind: binding.kind,
                bounds: crate::visibility::Bounds::from_mesh(mesh),
                mesh: binding.mesh.clone(),
            });
        }
    }
}

/// Runs every `animator` component while playing.
#[derive(Default)]
pub struct Animation {
    pub project_root: Option<crate::scripting::ScriptRoot>,
    cache: HashMap<(PathBuf, Vec<PathBuf>), Arc<CharacterModel>>,
    pub(super) libraries: HashMap<PathBuf, CharacterModel>,
    instances: BTreeMap<u32, Instance>,
    output: SharedOutput,
    #[cfg(test)]
    force_serial: bool,
}

impl Animation {
    /// A handle the renderer can read each frame.
    pub fn output(&self) -> SharedOutput {
        self.output.clone()
    }

    fn resolve(&self, path: &str, model_dir: Option<&Path>) -> PathBuf {
        let file = Path::new(path);
        if file.is_absolute() {
            return file.to_owned();
        }
        if let Some(root) = &self.project_root {
            let candidate = root.get().join(file);
            if candidate.is_file() {
                return candidate;
            }
        }
        if let Some(dir) = model_dir {
            let candidate = dir.join(file);
            if candidate.is_file() {
                return candidate;
            }
        }
        let candidate = resolve_model(path);
        if !candidate.is_file()
            && let Some(library) = crate::library::installed()
        {
            return library.path(path);
        }
        candidate
    }

    /// Load the animator's model and bind it to the entity's imported parts. An empty Model,
    /// or one whose meshes do not match the entity, falls back to the Asset Library model the
    /// entity was placed from. Returns the animator with the model actually used, and a note
    /// when a mismatched Model was replaced.
    fn bind(
        &mut self,
        scene: &crate::scene::Scene,
        assets: &[crate::assets::Asset],
        id: u32,
        mut animator: Animator,
    ) -> Result<Bound, String> {
        let own = entity_model(scene, assets, id);
        if animator.model.trim().is_empty() {
            animator.model = own.clone().ok_or(
                "Model is empty and this entity was not placed from the Asset Library: set Model to its .glb or .gltf file",
            )?;
        }
        let first = self
            .model(&animator)
            .and_then(|model| Ok((bind_parts(scene, assets, id, &model)?, model)));
        match (first, own) {
            (Ok((parts, model)), _) => Ok((animator, model, parts, None)),
            (Err(error), Some(own)) if own != animator.model => {
                let note = format!(
                    "Model {} does not match this character ({error}); using its own model {own}",
                    animator.model
                );
                animator.model = own;
                let model = self.model(&animator)?;
                let parts = bind_parts(scene, assets, id, &model)?;
                Ok((animator, model, parts, Some(note)))
            }
            (Err(error), _) => Err(error),
        }
    }

    pub(super) fn model(&mut self, animator: &Animator) -> Result<Arc<CharacterModel>, String> {
        let path = self.resolve(&animator.model, None);
        let libraries: Vec<_> = animator
            .libraries
            .iter()
            .map(|name| self.resolve(name, path.parent()))
            .collect();
        let key = (path, libraries);
        if let Some(model) = self.cache.get(&key) {
            return Ok(Arc::clone(model));
        }
        let mut model = gltf::load(&key.0)?;
        for path in &key.1 {
            let source = match self.libraries.entry(path.clone()) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(gltf::load_library(path)?)
                }
            };
            super::retarget::append(&mut model, source);
        }
        let model = Arc::new(model);
        self.cache.insert(key, Arc::clone(&model));
        Ok(model)
    }
}

/// Editor-time preview of one animator entity. It loads the model exactly as Play does and
/// skins it to a caller-chosen pose. It never touches the scene: the caller hands the returned
/// parts to the renderer (the same channel as [`Animation::output`]) and clears them to restore
/// the bind pose.
pub struct Preview {
    pub entity: u32,
    pub model: Arc<CharacterModel>,
    /// Where each clip of `model` comes from: "Embedded" or the library file name.
    pub sources: Vec<String>,
    locomotion: Option<Locomotion>,
    parts: Vec<Binding>,
}

impl Animation {
    /// Build a preview for `id`, which must carry a valid `animator` component.
    pub fn preview(
        &mut self,
        scene: &crate::scene::Scene,
        assets: &[crate::assets::Asset],
        id: u32,
    ) -> Result<Preview, String> {
        let animator = scene
            .entity(id)
            .and_then(|e| e.component::<Animator>(ANIMATOR))
            .ok_or("the entity has no animator")??
            .checked()?;
        let (animator, model, parts, _) = self.bind(scene, assets, id, animator)?;
        let locomotion = Locomotion::new(&model, &animator.locomotion);
        // Embedded clips come first, then library clips in library order (see `model`).
        let embedded = if animator.libraries.is_empty() {
            model.clips.len()
        } else {
            let base = Animator {
                libraries: Vec::new(),
                ..animator.clone()
            };
            self.model(&base)?.clips.len()
        };
        let model_dir = self.resolve(&animator.model, None);
        let library_files: Vec<_> = animator
            .libraries
            .iter()
            .map(|name| (name, self.resolve(name, model_dir.parent())))
            .collect();
        let sources = model
            .clips
            .iter()
            .enumerate()
            .map(|(i, clip)| {
                if i < embedded {
                    return "Embedded".to_owned();
                }
                library_files
                    .iter()
                    .find(|(_, path)| {
                        self.libraries.get(path).is_some_and(|library| {
                            library
                                .clips
                                .iter()
                                .any(|c| c.name.eq_ignore_ascii_case(&clip.name))
                        })
                    })
                    .map_or_else(|| "Library".to_owned(), |(name, _)| file_label(name))
            })
            .collect();
        Ok(Preview {
            entity: id,
            model,
            sources,
            locomotion,
            parts,
        })
    }
}

fn file_label(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned())
}

impl Preview {
    /// Whether the automatic locomotion driver could be built (idle and a gait found).
    pub fn has_locomotion(&self) -> bool {
        self.locomotion.is_some()
    }

    /// Advance the locomotion driver by `dt` with no physics (flat ground at the entity's
    /// origin height) and return its pose.
    pub fn locomotion_pose(
        &mut self,
        scene: &crate::scene::Scene,
        input: Input,
        dt: f32,
    ) -> Option<super::pose::Pose> {
        let world = scene.world_matrix(self.entity);
        let floor = world.w_axis.y;
        let driver = self.locomotion.as_mut()?;
        Some(
            driver
                .update(&self.model, input, world, dt, |_| Some((floor, Vec3::Y)))
                .pose,
        )
    }

    /// Skin every bound part to `pose` (the skeleton's rest pose restores the bind shape).
    pub fn skin(&mut self, pose: &super::pose::Pose) -> Vec<SkinnedPart> {
        let joints = self.model.skeleton.model_matrices(pose);
        let mut out = Vec::with_capacity(self.parts.len());
        for binding in &mut self.parts {
            let MeshKind::Imported { part, .. } = binding.kind else {
                continue;
            };
            let skin = &self.model.meshes[part as usize];
            if Arc::strong_count(&binding.mesh) != 1 {
                binding.mesh = Arc::default();
            }
            let mesh = Arc::get_mut(&mut binding.mesh).unwrap();
            super::skinning::skin_into(
                &skin.vertices,
                &skin.skin_matrices(&joints),
                &mut mesh.vertices,
            );
            for (vertex, source) in mesh.vertices.iter_mut().zip(&binding.original.vertices) {
                vertex.uv = source.uv;
            }
            out.push(SkinnedPart {
                entity: binding.entity,
                kind: binding.kind,
                bounds: crate::visibility::Bounds::from_mesh(mesh),
                mesh: binding.mesh.clone(),
            });
        }
        out
    }
}

/// Move and turn a transform by root motion given in the entity's model space.
fn apply_motion(transform: &mut Transform, motion: super::clip::Motion) {
    if motion.translation == Vec3::ZERO && motion.yaw == 0.0 {
        return;
    }
    let angles = transform.rotation * (std::f32::consts::PI / 180.0);
    let rotation = Quat::from_euler(EulerRot::XYZ, angles.x, angles.y, angles.z);
    transform.position += rotation * (transform.scale * motion.translation);
    if motion.yaw != 0.0 {
        let turned = (rotation * Quat::from_rotation_y(motion.yaw)).normalize();
        let (x, y, z) = turned.to_euler(EulerRot::XYZ);
        transform.rotation = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
    }
}

impl System for Animation {
    fn name(&self) -> &'static str {
        "Animation"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.instances.clear();
        *self.output.borrow_mut() = Some(Vec::new());
        self.cache.clear();
        self.libraries.clear();
        let animated: Vec<_> = frame
            .scene
            .entities
            .iter()
            .filter_map(|entity| {
                entity
                    .component::<Animator>(ANIMATOR)
                    .map(|data| (entity.id, entity.name.clone(), data))
            })
            .collect();
        for (id, name, data) in animated {
            let mut note = None;
            let built = data.and_then(Animator::checked).and_then(|animator| {
                let (animator, model, parts, fallback) =
                    self.bind(frame.scene, frame.assets, id, animator)?;
                note = fallback;
                let mut controller = Controller::new(model, &animator.controller)?;
                if !animator.clip.is_empty() {
                    controller.play(&animator.clip, 0.0)?;
                }
                for (parameter, value) in &animator.parameters {
                    controller.set_parameter(parameter, *value)?;
                }
                let locomotion = if animator.clip.is_empty()
                    && animator.controller.layers.is_empty()
                    && animator.controller.root_motion.is_none()
                    && frame
                        .scene
                        .entity(id)
                        .is_some_and(|e| e.has_component(crate::physics::components::CHARACTER))
                {
                    Locomotion::new(controller.model(), &animator.locomotion)
                } else {
                    None
                };
                Ok(Instance {
                    locomotion,
                    parts,
                    controller,
                    speed: animator.speed,
                    batch: Vec::new(),
                })
            });
            if let Some(note) = note {
                frame.log.push(format!("Animator on {name}: {note}"));
            }
            match built {
                Ok(instance) => {
                    self.instances.insert(id, instance);
                }
                Err(error) => frame
                    .log
                    .push(format!("Animator on {name} is ignored: {error}")),
            }
        }
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        self.update_with_characters(frame, |_| None, |_, _| None);
    }

    fn stop(&mut self) {
        self.instances.clear();
        *self.output.borrow_mut() = Some(Vec::new());
        self.cache.clear();
        self.libraries.clear();
    }
}

impl Animation {
    /// Sample after physics write-back. Ground probes receive an entity ID and
    /// world position at the capsule base under each animated ankle. Return
    /// world height and normal, ignoring sensors and the character itself.
    pub fn update_with_characters(
        &mut self,
        frame: &mut Frame<'_>,
        character: impl Fn(u32) -> Option<Input> + Sync,
        ground: impl Fn(u32, Vec3) -> Option<(f32, Vec3)> + Sync,
    ) {
        let instances = &mut self.instances;
        let log = &mut *frame.log;
        frame.requests.retain(|request| match request {
            Request::PlayAnimation {
                entity,
                clip,
                blend_seconds,
            } => match instances.get_mut(entity) {
                Some(instance) => {
                    if let Err(error) = instance.controller.play(clip, *blend_seconds) {
                        log.push(format!("PlayAnimation on entity {entity}: {error}"));
                    } else {
                        instance.locomotion = None;
                    }
                    false
                }
                None => true,
            },
            Request::SetAnimationParameter {
                entity,
                name,
                value,
            } => match instances.get_mut(entity) {
                Some(instance) => {
                    if let Err(error) = instance.controller.set_parameter(name, *value) {
                        log.push(format!("SetAnimationParameter on entity {entity}: {error}"));
                    }
                    false
                }
                None => true,
            },
            _ => true,
        });

        if self.instances.is_empty() {
            return;
        }
        // Keep controller order for root motion, notifications and draw order.
        let scene = &*frame.scene;
        let dt = frame.dt;
        let visible = Rc::strong_count(&self.output) > 1;
        let parallel = self.instances.len() > 1;
        #[cfg(test)]
        let parallel = parallel && !self.force_serial;
        let active: Vec<_> = self
            .instances
            .iter_mut()
            .filter(|(id, _)| scene.entity(**id).is_some())
            .map(|(&id, instance)| (id, instance))
            .collect();
        let mut jobs: Vec<_> = if parallel {
            active
                .into_par_iter()
                .map(|item| Job::sample(item, dt, scene, &character, &ground))
                .collect()
        } else {
            active
                .into_iter()
                .map(|item| Job::sample(item, dt, scene, &character, &ground))
                .collect()
        };
        if visible {
            let skin_start = std::time::Instant::now();
            if parallel {
                jobs.par_iter_mut().for_each(|job| job.skin(scene));
            } else {
                jobs.iter_mut().for_each(|job| job.skin(scene));
            }
            crate::performance::record(crate::performance::Stage::Skinning, skin_start.elapsed());
        }
        let mut parts = Vec::with_capacity(jobs.iter().map(|j| j.instance.batch.len()).sum());
        for Job {
            id,
            instance,
            output,
        } in jobs
        {
            apply_motion(
                &mut frame.scene.entity_mut(id).unwrap().transform,
                output.motion,
            );
            for name in output.events {
                frame
                    .events
                    .push(Event::AnimationNotify { entity: id, name });
            }
            parts.append(&mut instance.batch);
        }
        *self.output.borrow_mut() = Some(parts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        camera::Camera,
        components,
        geometry::Geometry,
        runtime::{Input, Runtime, World},
        scene::Scene,
    };
    use serde_json::json;

    #[test]
    fn the_default_animator_is_valid_and_bad_data_is_rejected() {
        assert!(animator_default().get("libraries").is_none());
        let paths = json!({"libraries":["first.glb","second.gltf"]});
        let data = Animator::deserialize(&paths).unwrap();
        assert_eq!(
            serde_json::to_value(data).unwrap()["libraries"],
            paths["libraries"]
        );
        assert!(animator_default().get("locomotion").is_none());
        let configured = Animator::deserialize(json!({"locomotion":{"run":"Dash"}})).unwrap();
        assert_eq!(
            serde_json::to_value(configured).unwrap()["locomotion"]["run"],
            "Dash"
        );
        assert_eq!(
            Animator::deserialize(json!({})).unwrap(),
            Animator::default()
        );
        let mut entity = Scene::demo().entities.remove(0);
        entity
            .components
            .insert(ANIMATOR.into(), animator_default());
        assert!(components::validate(&entity).is_ok());
        for bad in [
            json!({"libraries":[" "]}),
            json!({"speed": "fast"}),
            json!({"locomotion":{"walk_stride":0.0}}),
            json!({"parameters": {"nope": 1.0}}),
            json!({"controller": {"layers": [{"states": []}]}}),
            json!({"colour": 1}),
        ] {
            entity.components.insert(ANIMATOR.into(), bad.clone());
            assert!(components::validate(&entity).is_err(), "{bad}");
        }
    }

    #[test]
    fn preview_skins_a_pose_without_touching_the_scene() {
        let asset = crate::assets::import(&resolve_model(DEFAULT_MODEL), 42).unwrap();
        let mut scene = Scene::empty();
        let id = scene.place_model(&asset).unwrap();
        scene
            .entity_mut(id)
            .unwrap()
            .set_component(ANIMATOR, &json!({"model": DEFAULT_MODEL}))
            .unwrap();
        let before = scene.clone();
        let mut preview = Animation::default()
            .preview(&scene, std::slice::from_ref(&asset), id)
            .unwrap();
        assert_eq!(preview.sources.len(), preview.model.clips.len());
        assert!(preview.sources.iter().all(|s| s == "Embedded"));
        let clip = &preview.model.clips[0];
        let pose = clip.pose_at(&preview.model.skeleton, clip.duration * 0.5);
        let bind = preview.skin(&preview.model.skeleton.rest_pose());
        let moved = preview.skin(&pose);
        assert_eq!(moved.len(), asset.parts.len());
        assert!(
            bind.iter()
                .zip(&moved)
                .any(|(a, b)| bytemuck::cast_slice::<_, u8>(&a.mesh.vertices)
                    != bytemuck::cast_slice::<_, u8>(&b.mesh.vertices))
        );
        assert_eq!(scene.entities.len(), before.entities.len());
        assert_eq!(
            scene.entity(id).unwrap().transform,
            before.entity(id).unwrap().transform
        );
    }

    #[test]
    fn parallel_robot_frames_match_serial() {
        let asset = crate::assets::import(&resolve_model(DEFAULT_MODEL), 42).unwrap();
        let mut scene = Scene::empty();
        for speed in [0.6, 1.0, 1.4, 2.0] {
            let id = scene.place_model(&asset).unwrap();
            scene
                .entity_mut(id)
                .unwrap()
                .set_component(
                    ANIMATOR,
                    &json!({"model": DEFAULT_MODEL, "clip":"Dance","speed":speed}),
                )
                .unwrap();
        }
        let run = |force_serial| {
            let mut scene = scene.clone();
            let animation = Animation {
                force_serial,
                ..Default::default()
            };
            let output = animation.output();
            let mut runtime = Runtime::default();
            runtime.register(Box::new(animation));
            let mut camera = Camera::default();
            let geometry = Geometry::new();
            let input = Input::default();
            let mut frames = Vec::new();
            for tick in 0..5 {
                let world = World {
                    scene: &mut scene,
                    assets: std::slice::from_ref(&asset),
                    geometry: &geometry,
                    camera: &mut camera,
                    input: &input,
                };
                if tick == 0 {
                    runtime.play(world).unwrap();
                    continue;
                }
                runtime.update(world, 0.05);
                let parts = output.borrow_mut().take().unwrap();
                assert_eq!(parts.len(), asset.parts.len() * 4);
                for part in parts {
                    frames.push((
                        part.entity,
                        part.kind,
                        part.bounds,
                        bytemuck::cast_slice::<_, u8>(&part.mesh.vertices).to_vec(),
                    ));
                }
            }
            (serde_json::to_value(scene).unwrap(), frames)
        };
        assert_eq!(run(true), run(false));
    }

    #[test]
    fn robot_play_pause_stop_and_scene_roundtrip() {
        let asset = crate::assets::import(&resolve_model(DEFAULT_MODEL), 42).unwrap();
        let mut scene = Scene::empty();
        let id = scene.place_model(&asset).unwrap();
        let other = scene.place_model(&asset).unwrap();
        scene.entity_mut(other).unwrap().transform.position.x = 8.0;
        scene
            .entity_mut(id)
            .unwrap()
            .set_component(ANIMATOR, &json!({"model": DEFAULT_MODEL, "clip":"Dance"}))
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("robot.fw3d");
        crate::storage::save(&path, &scene, &[asset]).unwrap();
        let (mut scene, assets) = crate::storage::load(&path).unwrap();
        let before = serde_json::to_value(&scene).unwrap();
        let animation = Animation::default();
        let output = animation.output();
        let mut runtime = Runtime::default();
        runtime.register(Box::new(animation));
        let geometry = Geometry::new();
        let mut camera = Camera::default();
        let input = Input::default();
        let mut tick = |runtime: &mut Runtime, dt: Option<f32>| {
            let world = World {
                scene: &mut scene,
                assets: &assets,
                geometry: &geometry,
                camera: &mut camera,
                input: &input,
            };
            if let Some(dt) = dt {
                runtime.update(world, dt);
            } else {
                runtime.play(world).unwrap();
            }
        };
        tick(&mut runtime, None);
        tick(&mut runtime, Some(0.0));
        let first = output.borrow_mut().take().unwrap();
        assert_eq!(
            first.len(),
            assets[0].parts.len(),
            "{:?}",
            runtime.take_log()
        );
        assert!(first.iter().all(|p| p.entity < other));
        tick(&mut runtime, Some(0.1));
        let second = output.borrow_mut().take().unwrap();
        assert!(
            first
                .iter()
                .zip(second)
                .any(|(a, b)| a.mesh.vertices[0].position != b.mesh.vertices[0].position)
        );
        runtime.toggle_pause();
        tick(&mut runtime, Some(0.1));
        assert!(output.borrow().is_none());
        scene.entity_mut(id).unwrap().transform.position.y = 5.0;
        runtime.stop(&mut scene);
        assert!(output.borrow().as_ref().unwrap().is_empty());
        assert_eq!(before, serde_json::to_value(scene).unwrap());
    }
}
