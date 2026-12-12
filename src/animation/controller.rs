//! Animation controllers: a JSON definition of parameters and layered state machines, and
//! the runtime that plays it.
//!
//! ```json
//! {
//!   "parameters": {"speed": {"type": "float"}, "jump": {"type": "trigger"}},
//!   "layers": [{
//!     "name": "base", "default_state": "move",
//!     "states": [
//!       {"name": "move", "motion": {"blend1d": {"parameter": "speed",
//!                                   "points": [[0, "idle"], [1, "walk"], [3, "sprint"]]}}},
//!       {"name": "jump", "motion": {"clip": "jump"}, "loop": false}
//!     ],
//!     "transitions": [
//!       {"from": "*", "to": "jump", "conditions": [{"parameter": "jump", "op": "trigger"}],
//!        "duration": 0.1},
//!       {"from": "jump", "to": "move", "exit_time": 0.9, "duration": 0.2}
//!     ]
//!   }],
//!   "root_motion": {"joint": "root"},
//!   "markers": [{"clip": "walk", "time": 0.1, "name": "step"}]
//! }
//! ```
//!
//! Every layer crossfades between its states. Layers after the first are blended on top,
//! either replacing (`"blend": "override"`) or adding to (`"additive"`, relative to the rest
//! pose) the joints under their `mask`. Root motion and events come from the first layer.

use std::{collections::BTreeMap, sync::Arc};

use glam::Vec2;
use serde::{Deserialize, Serialize};

use super::{
    blend_space,
    clip::{Clip, Marker, Motion, RootMotion},
    gltf::CharacterModel,
    pose::{Pose, blend_additive, blend_masked, blend_weighted},
};

fn one() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

fn default_fade() -> f32 {
    0.2
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControllerDef {
    pub parameters: BTreeMap<String, ParameterDef>,
    /// Empty: play the model's first clip, and whatever `PlayAnimation` asks for.
    pub layers: Vec<LayerDef>,
    pub root_motion: Option<RootMotionDef>,
    /// Extra clip markers on top of the model's `.markers.json`.
    pub markers: Vec<MarkerDef>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParameterDef {
    Float {
        #[serde(default)]
        default: f32,
    },
    Bool {
        #[serde(default)]
        default: bool,
    },
    /// Set by a request, cleared when a transition uses it.
    Trigger,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerBlend {
    #[default]
    Override,
    Additive,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LayerDef {
    pub name: String,
    pub weight: f32,
    /// Joints (with their descendants) this layer affects; empty means all.
    pub mask: Vec<String>,
    pub blend: LayerBlend,
    pub default_state: String,
    pub states: Vec<StateDef>,
    pub transitions: Vec<TransitionDef>,
}

impl Default for LayerDef {
    fn default() -> Self {
        Self {
            name: "base".into(),
            weight: 1.0,
            mask: Vec::new(),
            blend: LayerBlend::Override,
            default_state: String::new(),
            states: Vec::new(),
            transitions: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateDef {
    pub name: String,
    pub motion: MotionDef,
    #[serde(default = "one")]
    pub speed: f32,
    #[serde(default = "yes", rename = "loop")]
    pub looping: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionDef {
    Clip(String),
    Blend1d {
        parameter: String,
        points: Vec<(f32, String)>,
    },
    Blend2d {
        x: String,
        y: String,
        points: Vec<([f32; 2], String)>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionDef {
    /// A state name, or `"*"` for any state.
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub conditions: Vec<ConditionDef>,
    /// Normalized time (1 = one full play of the state) the source must reach first.
    #[serde(default)]
    pub exit_time: Option<f32>,
    /// Crossfade length in seconds.
    #[serde(default = "default_fade")]
    pub duration: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionDef {
    pub parameter: String,
    pub op: Op,
    #[serde(default)]
    pub value: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    Greater,
    Less,
    Equals,
    NotEquals,
    True,
    False,
    Trigger,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RootMotionDef {
    pub joint: String,
    #[serde(default = "yes")]
    pub translation: bool,
    #[serde(default)]
    pub rotation: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerDef {
    pub clip: String,
    pub time: f32,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterKind {
    Float,
    Bool,
    Trigger,
}

impl ParameterDef {
    pub fn kind(self) -> ParameterKind {
        match self {
            Self::Float { .. } => ParameterKind::Float,
            Self::Bool { .. } => ParameterKind::Bool,
            Self::Trigger => ParameterKind::Trigger,
        }
    }

    fn initial(self) -> f32 {
        match self {
            Self::Float { default } => default,
            Self::Bool { default } => f32::from(u8::from(default)),
            Self::Trigger => 0.0,
        }
    }
}

impl ControllerDef {
    /// Structural checks that need no model. Clip and joint names are checked by
    /// [`Controller::new`].
    pub fn validate(&self) -> Result<(), String> {
        let kind = |name: &str| {
            self.parameters
                .get(name)
                .map(|def| def.kind())
                .ok_or_else(|| format!("unknown parameter {name}"))
        };
        for (name, def) in &self.parameters {
            if name.trim().is_empty() {
                return Err("parameter names must not be empty".into());
            }
            if let ParameterDef::Float { default } = def
                && !default.is_finite()
            {
                return Err(format!("parameter {name} needs a finite default"));
            }
        }
        for layer in &self.layers {
            let at = |error: String| format!("layer {}: {error}", layer.name);
            if !(0.0..=1.0).contains(&layer.weight) {
                return Err(at("weight must be between 0 and 1".into()));
            }
            if layer.states.is_empty() {
                return Err(at("has no states".into()));
            }
            let mut names = std::collections::HashSet::new();
            for state in &layer.states {
                if state.name.trim().is_empty() || state.name == "*" {
                    return Err(at("state names must not be empty or \"*\"".into()));
                }
                if !names.insert(state.name.as_str()) {
                    return Err(at(format!("state {} is defined twice", state.name)));
                }
                if !state.speed.is_finite() {
                    return Err(at(format!("state {} needs a finite speed", state.name)));
                }
                let float = |name: &str| match kind(name).map_err(&at)? {
                    ParameterKind::Float => Ok(()),
                    _ => Err(at(format!("blend parameter {name} must be a float"))),
                };
                match &state.motion {
                    MotionDef::Clip(_) => {}
                    MotionDef::Blend1d { parameter, points } => {
                        float(parameter)?;
                        if points.is_empty() || points.iter().any(|(x, _)| !x.is_finite()) {
                            return Err(at(format!(
                                "state {} needs finite blend points",
                                state.name
                            )));
                        }
                    }
                    MotionDef::Blend2d { x, y, points } => {
                        float(x)?;
                        float(y)?;
                        if points.is_empty()
                            || points.iter().any(|(p, _)| !Vec2::from(*p).is_finite())
                        {
                            return Err(at(format!(
                                "state {} needs finite blend points",
                                state.name
                            )));
                        }
                    }
                }
            }
            if !names.contains(layer.default_state.as_str()) {
                return Err(at(format!(
                    "default state {:?} does not exist",
                    layer.default_state
                )));
            }
            for transition in &layer.transitions {
                if transition.from != "*" && !names.contains(transition.from.as_str()) {
                    return Err(at(format!(
                        "transition from unknown state {}",
                        transition.from
                    )));
                }
                if !names.contains(transition.to.as_str()) {
                    return Err(at(format!("transition to unknown state {}", transition.to)));
                }
                if !transition.duration.is_finite() || transition.duration < 0.0 {
                    return Err(at(
                        "transition durations must be zero or more seconds".into()
                    ));
                }
                if transition
                    .exit_time
                    .is_some_and(|exit| !exit.is_finite() || exit < 0.0)
                {
                    return Err(at("exit times must be zero or more".into()));
                }
                for condition in &transition.conditions {
                    let expected = match condition.op {
                        Op::Greater | Op::Less | Op::Equals | Op::NotEquals => ParameterKind::Float,
                        Op::True | Op::False => ParameterKind::Bool,
                        Op::Trigger => ParameterKind::Trigger,
                    };
                    let actual = kind(&condition.parameter).map_err(&at)?;
                    if actual != expected {
                        return Err(at(format!(
                            "{:?} does not apply to {:?} parameter {}",
                            condition.op, actual, condition.parameter
                        )));
                    }
                    if !condition.value.is_finite() {
                        return Err(at("condition values must be finite".into()));
                    }
                }
            }
        }
        for marker in &self.markers {
            if !marker.time.is_finite() || marker.time < 0.0 || marker.name.is_empty() {
                return Err(format!(
                    "marker {:?} on {} is invalid",
                    marker.name, marker.clip
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parameters {
    values: BTreeMap<String, (ParameterKind, f32)>,
}

impl Parameters {
    pub fn new(defs: &BTreeMap<String, ParameterDef>) -> Self {
        Self {
            values: defs
                .iter()
                .map(|(name, def)| (name.clone(), (def.kind(), def.initial())))
                .collect(),
        }
    }

    /// Bools and triggers are set by any non-zero value.
    pub fn set(&mut self, name: &str, value: f32) -> Result<(), String> {
        let (kind, stored) = self
            .values
            .get_mut(name)
            .ok_or_else(|| format!("unknown animation parameter {name}"))?;
        if !value.is_finite() {
            return Err(format!("{name} must be a finite number"));
        }
        *stored = match kind {
            ParameterKind::Float => value,
            ParameterKind::Bool | ParameterKind::Trigger => f32::from(u8::from(value != 0.0)),
        };
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<f32> {
        self.values.get(name).map(|&(_, value)| value)
    }

    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = (&str, ParameterKind, f32)> {
        self.values
            .iter()
            .map(|(name, &(kind, value))| (name.as_str(), kind, value))
    }

    fn holds(&self, condition: &ConditionDef) -> bool {
        let value = self.get(&condition.parameter).unwrap_or(0.0);
        match condition.op {
            Op::Greater => value > condition.value,
            Op::Less => value < condition.value,
            Op::Equals => (value - condition.value).abs() <= 1e-6,
            Op::NotEquals => (value - condition.value).abs() > 1e-6,
            Op::True | Op::Trigger => value != 0.0,
            Op::False => value == 0.0,
        }
    }
}

#[derive(Clone, Debug)]
enum StateMotion {
    Clip(usize),
    Blend1d {
        parameter: String,
        points: Vec<f32>,
        clips: Vec<usize>,
    },
    Blend2d {
        x: String,
        y: String,
        points: Vec<Vec2>,
        clips: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
struct State {
    name: String,
    motion: StateMotion,
    speed: f32,
    looping: bool,
}

#[derive(Clone, Debug)]
struct Transition {
    from: Option<usize>,
    to: usize,
    conditions: Vec<ConditionDef>,
    exit_time: Option<f32>,
    duration: f32,
}

#[derive(Clone, Copy, Debug)]
struct Active {
    state: usize,
    /// Plays of the state so far (unbounded for looping states).
    phase: f32,
    previous: f32,
    /// Weight when the latest crossfade began.
    start_weight: f32,
    /// Markers at the very start still have to fire.
    fresh: bool,
}

#[derive(Clone, Debug)]
struct Layer {
    #[cfg(test)]
    name: String,
    weight: f32,
    mask: Option<Vec<f32>>,
    additive: bool,
    states: Vec<State>,
    transitions: Vec<Transition>,
    /// Oldest first; the last entry is the current state.
    active: Vec<Active>,
    fade: f32,
    elapsed: f32,
}

impl Layer {
    fn weight_of(&self, index: usize) -> f32 {
        if self.active.len() == 1 {
            return 1.0;
        }
        let progress = if self.fade > 0.0 {
            (self.elapsed / self.fade).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if index + 1 == self.active.len() {
            progress
        } else {
            self.active[index].start_weight * (1.0 - progress)
        }
    }

    fn start(&mut self, to: usize, duration: f32) {
        for index in 0..self.active.len() {
            self.active[index].start_weight = self.weight_of(index);
        }
        self.active.retain(|active| active.start_weight > 1e-4);
        self.active.push(Active {
            state: to,
            phase: 0.0,
            previous: 0.0,
            start_weight: 0.0,
            fresh: true,
        });
        self.fade = duration;
        self.elapsed = 0.0;
        if duration <= 0.0 {
            self.active.drain(..self.active.len() - 1);
        }
    }

    fn current(&self) -> &Active {
        // Layers always keep at least one active state.
        &self.active[self.active.len() - 1]
    }
}

/// The result of one controller update.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub pose: Pose,
    pub motion: Motion,
    /// Marker names crossed this update, in order.
    pub events: Vec<String>,
}

/// A summary of one playing state, for tools.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveState {
    pub name: String,
    pub weight: f32,
    pub normalized_time: f32,
}

#[derive(Clone, Debug)]
pub struct Controller {
    model: Arc<CharacterModel>,
    clips: Vec<Clip>,
    parameters: Parameters,
    layers: Vec<Layer>,
    root: Option<RootMotion>,
}

impl Controller {
    pub fn new(model: Arc<CharacterModel>, def: &ControllerDef) -> Result<Self, String> {
        def.validate()?;
        let mut clips = model.clips.clone();
        for marker in &def.markers {
            let clip = clips
                .iter_mut()
                .find(|clip| clip.name == marker.clip)
                .ok_or_else(|| format!("marker {}: no clip named {}", marker.name, marker.clip))?;
            clip.add_marker(Marker {
                time: marker.time,
                name: marker.name.clone(),
            })?;
        }
        let clip_index = |name: &str| {
            model
                .clip(name)
                .ok_or_else(|| format!("{} has no clip named {name}", model.name))
        };
        let mut layers = Vec::new();
        for layer in &def.layers {
            let mut states = Vec::new();
            for state in &layer.states {
                let motion = match &state.motion {
                    MotionDef::Clip(name) => StateMotion::Clip(clip_index(name)?),
                    MotionDef::Blend1d { parameter, points } => StateMotion::Blend1d {
                        parameter: parameter.clone(),
                        points: points.iter().map(|(x, _)| *x).collect(),
                        clips: points
                            .iter()
                            .map(|(_, name)| clip_index(name))
                            .collect::<Result<_, _>>()?,
                    },
                    MotionDef::Blend2d { x, y, points } => StateMotion::Blend2d {
                        x: x.clone(),
                        y: y.clone(),
                        points: points.iter().map(|(p, _)| Vec2::from(*p)).collect(),
                        clips: points
                            .iter()
                            .map(|(_, name)| clip_index(name))
                            .collect::<Result<_, _>>()?,
                    },
                };
                states.push(State {
                    name: state.name.clone(),
                    motion,
                    speed: state.speed,
                    looping: state.looping,
                });
            }
            let state_index = |name: &str| states.iter().position(|state| state.name == name);
            let transitions = layer
                .transitions
                .iter()
                .map(|transition| Transition {
                    from: state_index(&transition.from),
                    to: state_index(&transition.to).unwrap_or_default(),
                    conditions: transition.conditions.clone(),
                    exit_time: transition.exit_time,
                    duration: transition.duration,
                })
                .collect();
            let mask = if layer.mask.is_empty() {
                None
            } else {
                Some(
                    model
                        .skeleton
                        .mask(&layer.mask)
                        .map_err(|error| format!("layer {}: {error}", layer.name))?,
                )
            };
            let default = state_index(&layer.default_state).unwrap_or_default();
            layers.push(Layer {
                #[cfg(test)]
                name: layer.name.clone(),
                weight: layer.weight,
                mask,
                additive: layer.blend == LayerBlend::Additive,
                states,
                transitions,
                active: vec![Active {
                    state: default,
                    phase: 0.0,
                    previous: 0.0,
                    start_weight: 1.0,
                    fresh: true,
                }],
                fade: 0.0,
                elapsed: 0.0,
            });
        }
        if layers.is_empty() {
            let states = clips
                .first()
                .map(|clip| State {
                    name: clip.name.clone(),
                    motion: StateMotion::Clip(0),
                    speed: 1.0,
                    looping: true,
                })
                .into_iter()
                .collect::<Vec<_>>();
            if states.is_empty() {
                return Err(format!("{} has no animation clips", model.name));
            }
            layers.push(Layer {
                #[cfg(test)]
                name: "base".into(),
                weight: 1.0,
                mask: None,
                additive: false,
                states,
                transitions: Vec::new(),
                active: vec![Active {
                    state: 0,
                    phase: 0.0,
                    previous: 0.0,
                    start_weight: 1.0,
                    fresh: true,
                }],
                fade: 0.0,
                elapsed: 0.0,
            });
        }
        let root = match &def.root_motion {
            Some(root) => {
                let joint = model
                    .skeleton
                    .find(&root.joint)
                    .ok_or_else(|| format!("root motion: no joint named {}", root.joint))?;
                Some(RootMotion::new(
                    &model.skeleton,
                    joint,
                    root.translation,
                    root.rotation,
                ))
            }
            None => None,
        };
        Ok(Self {
            parameters: Parameters::new(&def.parameters),
            model,
            clips,
            layers,
            root,
        })
    }

    pub fn model(&self) -> &Arc<CharacterModel> {
        &self.model
    }

    #[cfg(test)]
    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }

    pub fn set_parameter(&mut self, name: &str, value: f32) -> Result<(), String> {
        self.parameters.set(name, value)
    }

    /// Crossfade the first layer to a state, or to a clip by name (added as a looping state).
    pub fn play(&mut self, name: &str, blend_seconds: f32) -> Result<(), String> {
        let duration = if blend_seconds.is_finite() {
            blend_seconds.max(0.0)
        } else {
            0.0
        };
        let layer = &mut self.layers[0];
        let state = match layer.states.iter().position(|state| state.name == name) {
            Some(state) => state,
            None => {
                let clip = self
                    .clips
                    .iter()
                    .position(|clip| clip.name == name)
                    .ok_or_else(|| format!("no state or clip named {name}"))?;
                layer.states.push(State {
                    name: name.to_owned(),
                    motion: StateMotion::Clip(clip),
                    speed: 1.0,
                    looping: true,
                });
                layer.states.len() - 1
            }
        };
        if layer.current().state != state || layer.active.len() > 1 {
            layer.start(state, duration);
        }
        Ok(())
    }

    /// Playing states of a layer, oldest first; the last one is current.
    #[cfg(test)]
    pub fn active_states(&self, layer: usize) -> Vec<ActiveState> {
        let Some(layer) = self.layers.get(layer) else {
            return Vec::new();
        };
        layer
            .active
            .iter()
            .enumerate()
            .map(|(index, active)| ActiveState {
                name: layer.states[active.state].name.clone(),
                weight: layer.weight_of(index),
                normalized_time: active.phase,
            })
            .collect()
    }

    #[cfg(test)]
    pub fn layer_names(&self) -> Vec<&str> {
        self.layers
            .iter()
            .map(|layer| layer.name.as_str())
            .collect()
    }

    /// (clip, weight) pairs a state currently blends.
    fn clip_weights(&self, state: &State) -> Vec<(usize, f32)> {
        let value = |name: &str| self.parameters.get(name).unwrap_or(0.0);
        match &state.motion {
            StateMotion::Clip(clip) => vec![(*clip, 1.0)],
            StateMotion::Blend1d {
                parameter,
                points,
                clips,
            } => clips
                .iter()
                .copied()
                .zip(blend_space::weights_1d(points, value(parameter)))
                .filter(|(_, weight)| *weight > 0.0)
                .collect(),
            StateMotion::Blend2d {
                x,
                y,
                points,
                clips,
            } => clips
                .iter()
                .copied()
                .zip(blend_space::weights_2d(
                    points,
                    Vec2::new(value(x), value(y)),
                ))
                .filter(|(_, weight)| *weight > 0.0)
                .collect(),
        }
    }

    /// Length of one play of a state: blended clips share a normalized time.
    fn state_duration(&self, state: &State) -> f32 {
        self.clip_weights(state)
            .iter()
            .map(|&(clip, weight)| self.clips[clip].duration * weight)
            .sum::<f32>()
            .max(1e-4)
    }

    fn transition_ready(&self, layer: &Layer, transition: &Transition) -> bool {
        let current = layer.current();
        if transition.from.is_some_and(|from| from != current.state)
            || (transition.from.is_none() && transition.to == current.state)
        {
            return false;
        }
        if let Some(exit) = transition.exit_time {
            let looping = layer.states[current.state].looping;
            let reached = if looping {
                (current.phase - exit).floor() > (current.previous - exit).floor()
                    || (current.fresh && exit == 0.0)
            } else {
                current.phase >= exit
            };
            if !reached {
                return false;
            }
        }
        transition
            .conditions
            .iter()
            .all(|condition| self.parameters.holds(condition))
    }

    /// Advance by `dt` seconds and evaluate the blended pose.
    pub fn update(&mut self, dt: f32) -> Output {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let skeleton = &self.model.skeleton;
        let rest = skeleton.rest_pose();
        let mut final_pose = rest.clone();
        let mut motion = Motion::default();
        let mut events = Vec::new();

        for layer_index in 0..self.layers.len() {
            // Advance every playing state.
            for index in 0..self.layers[layer_index].active.len() {
                let active = self.layers[layer_index].active[index];
                let state = &self.layers[layer_index].states[active.state];
                let step = dt * state.speed / self.state_duration(state);
                let looping = state.looping;
                let entry = &mut self.layers[layer_index].active[index];
                entry.previous = entry.phase;
                entry.phase += step;
                if !looping {
                    entry.phase = entry.phase.clamp(0.0, 1.0);
                }
            }
            let layer = &mut self.layers[layer_index];
            if layer.active.len() > 1 {
                layer.elapsed += dt;
                if layer.elapsed >= layer.fade {
                    layer.active.drain(..layer.active.len() - 1);
                }
            }

            // At most one transition per layer per update.
            let layer = &self.layers[layer_index];
            let fired = layer
                .transitions
                .iter()
                .find(|transition| self.transition_ready(layer, transition))
                .cloned();

            // Sample before switching, so this update shows the time that just played.
            let layer = &self.layers[layer_index];
            let mut poses = Vec::new();
            let mut loudest: Option<(f32, usize, f32, f32, bool, bool)> = None;
            for (index, active) in layer.active.iter().enumerate() {
                let state_weight = layer.weight_of(index);
                if state_weight <= 0.0 {
                    continue;
                }
                let state = &layer.states[active.state];
                let mut clip_poses = Vec::new();
                for (clip_index, clip_weight) in self.clip_weights(state) {
                    let clip = &self.clips[clip_index];
                    let to = active.phase * clip.duration;
                    let from = active.previous * clip.duration;
                    let mut pose = clip.pose_at(skeleton, clip.local_time(to, state.looping));
                    if layer_index == 0
                        && let Some(root) = &self.root
                    {
                        root.remove(clip, &mut pose);
                        motion.add(
                            root.delta(clip, from, to, state.looping)
                                .scaled(state_weight * clip_weight),
                        );
                    }
                    let weight = state_weight * clip_weight;
                    if loudest.is_none_or(|(best, ..)| weight > best) {
                        loudest = Some((weight, clip_index, from, to, state.looping, active.fresh));
                    }
                    clip_poses.push((pose, clip_weight));
                }
                let refs: Vec<_> = clip_poses.iter().map(|(pose, w)| (pose, *w)).collect();
                if let Some(pose) = blend_weighted(&refs) {
                    poses.push((pose, state_weight));
                }
            }
            if let Some((_, clip, from, to, looping, fresh)) = loudest
                && to >= from
            {
                events.extend(
                    self.clips[clip]
                        .markers_between(from, to, looping, fresh)
                        .into_iter()
                        .map(str::to_owned),
                );
            }
            let refs: Vec<_> = poses.iter().map(|(pose, w)| (pose, *w)).collect();
            let layer_pose = blend_weighted(&refs).unwrap_or_else(|| rest.clone());
            if layer_index == 0 {
                final_pose = layer_pose;
            } else if layer.additive {
                blend_additive(
                    &mut final_pose,
                    &layer_pose,
                    &rest,
                    layer.weight,
                    layer.mask.as_deref(),
                );
            } else {
                blend_masked(
                    &mut final_pose,
                    &layer_pose,
                    layer.weight,
                    layer.mask.as_deref(),
                );
            }

            let layer = &mut self.layers[layer_index];
            for active in &mut layer.active {
                active.fresh = false;
            }
            if let Some(transition) = fired {
                for condition in &transition.conditions {
                    if condition.op == Op::Trigger {
                        let _ = self.parameters.set(&condition.parameter, 0.0);
                    }
                }
                self.layers[layer_index].start(transition.to, transition.duration);
            }
        }
        Output {
            pose: final_pose,
            motion,
            events,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use glam::{Quat, Vec3, Vec4};
    use serde_json::json;

    use super::*;
    use crate::animation::{
        clip::{Interpolation, Property, Track},
        pose::tests::chain,
    };

    /// Clips on the three-joint chain: "idle" holds still, "walk" travels +Z, "wave" bends
    /// the tip joint, "jump" lifts the root once.
    pub(crate) fn test_model() -> Arc<CharacterModel> {
        let constant = |joint, property, value: Vec4, seconds: f32| {
            Track::new(
                joint,
                property,
                Interpolation::Linear,
                vec![0.0, seconds],
                vec![value, value],
            )
            .unwrap()
        };
        let idle = Clip::new(
            "idle",
            vec![constant(0, Property::Translation, Vec4::ZERO, 2.0)],
        );
        let mut walk = crate::animation::clip::tests::walk_clip();
        walk.name = "walk".into();
        let run = Clip::new(
            "run",
            vec![
                Track::new(
                    0,
                    Property::Translation,
                    Interpolation::Linear,
                    vec![0.0, 0.5],
                    vec![Vec4::ZERO, Vec4::new(0.0, 0.0, 3.0, 0.0)],
                )
                .unwrap(),
            ],
        );
        let wave = Clip::new(
            "wave",
            vec![constant(
                2,
                Property::Rotation,
                Vec4::from(Quat::from_rotation_x(1.0)),
                1.0,
            )],
        );
        let jump = Clip::new(
            "jump",
            vec![
                Track::new(
                    0,
                    Property::Translation,
                    Interpolation::Linear,
                    vec![0.0, 0.5, 1.0],
                    vec![Vec4::ZERO, Vec4::Y, Vec4::ZERO],
                )
                .unwrap(),
            ],
        );
        Arc::new(CharacterModel {
            name: "chain".into(),
            path: PathBuf::new(),
            skeleton: chain(),
            meshes: Vec::new(),
            clips: vec![idle, walk, run, wave, jump],
        })
    }

    pub(crate) fn locomotion() -> ControllerDef {
        serde_json::from_value(json!({
            "parameters": {
                "speed": {"type": "float"},
                "grounded": {"type": "bool", "default": true},
                "jump": {"type": "trigger"}
            },
            "layers": [{
                "name": "base",
                "default_state": "idle",
                "states": [
                    {"name": "idle", "motion": {"clip": "idle"}},
                    {"name": "move", "motion": {"blend1d": {"parameter": "speed",
                        "points": [[0.0, "idle"], [2.0, "walk"], [6.0, "run"]]}}},
                    {"name": "jump", "motion": {"clip": "jump"}, "loop": false}
                ],
                "transitions": [
                    {"from": "idle", "to": "move", "duration": 0.5, "conditions": [
                        {"parameter": "speed", "op": "greater", "value": 0.1}]},
                    {"from": "move", "to": "idle", "duration": 0.5, "conditions": [
                        {"parameter": "speed", "op": "less", "value": 0.1}]},
                    {"from": "*", "to": "jump", "duration": 0.0, "conditions": [
                        {"parameter": "jump", "op": "trigger"},
                        {"parameter": "grounded", "op": "true"}]},
                    {"from": "jump", "to": "idle", "exit_time": 1.0, "duration": 0.0}
                ]
            }]
        }))
        .unwrap()
    }

    fn current(controller: &Controller) -> String {
        controller.active_states(0).last().unwrap().name.clone()
    }

    #[test]
    fn crossfade_samples_walk_and_skins_a_vertex_at_the_mid_joint() {
        use crate::animation::skinning::{SkinVertex, SkinnedMesh, skin_cpu};
        use glam::Mat4;

        let model = test_model();
        let mut controller = Controller::new(model.clone(), &locomotion()).unwrap();
        controller.set_parameter("speed", 2.0).unwrap();
        controller.update(0.0);
        let pose = controller.update(0.25).pose;
        let joints = model.skeleton.model_matrices(&pose);
        let mesh = SkinnedMesh {
            name: "mid".into(),
            color: [1.0; 4],
            vertices: vec![SkinVertex {
                position: Vec3::Y.to_array(),
                normal: Vec3::Z.to_array(),
                weights: [1.0, 0.0, 0.0, 0.0],
                ..Default::default()
            }],
            indices: vec![],
            palette: vec![(1, Mat4::from_translation(-Vec3::Y))],
        };
        let vertex = skin_cpu(&mesh.vertices, &mesh.skin_matrices(&joints))[0];
        // Walk has moved (0, 0.1, 0.5). Its weight halfway through the fade is 0.5.
        assert!(Vec3::from(vertex.position).abs_diff_eq(Vec3::new(0.0, 1.05, 0.25), 1e-6));
    }

    #[test]
    fn transitions_follow_conditions_crossfade_and_consume_triggers() {
        let mut controller = Controller::new(test_model(), &locomotion()).unwrap();
        assert_eq!(controller.layer_names().len(), 1);
        assert_eq!(
            controller.parameters().iter().count(),
            locomotion().parameters.len()
        );
        controller.update(0.1);
        assert_eq!(current(&controller), "idle");

        controller.set_parameter("speed", 2.0).unwrap();
        controller.update(0.1);
        assert_eq!(current(&controller), "move");
        // Halfway through the 0.5 s crossfade both states contribute.
        controller.update(0.25);
        let states = controller.active_states(0);
        assert_eq!(states.len(), 2);
        assert!((states[1].weight - 0.5).abs() < 1e-5, "{states:?}");
        assert!((states[0].weight - 0.5).abs() < 1e-5);
        controller.update(0.3);
        assert_eq!(controller.active_states(0).len(), 1);

        // Triggers fire "any state" transitions once, and only while the bool allows.
        controller.set_parameter("grounded", 0.0).unwrap();
        controller.set_parameter("jump", 1.0).unwrap();
        controller.update(0.1);
        assert_eq!(current(&controller), "move");
        controller.set_parameter("grounded", 1.0).unwrap();
        controller.update(0.1);
        assert_eq!(current(&controller), "jump");
        assert_eq!(controller.parameters().get("jump"), Some(0.0));
        // The jump plays out to its exit time, then returns to idle.
        controller.update(0.6);
        assert_eq!(current(&controller), "jump");
        let lifted = controller.update(0.0).pose.local[0].translation.y;
        assert!((lifted - 0.8).abs() < 1e-4, "{lifted}");
        controller.update(0.5);
        assert_eq!(current(&controller), "idle");
        assert!(controller.set_parameter("nope", 1.0).is_err());
    }

    #[test]
    fn looping_exit_times_wait_for_the_marked_point() {
        let mut def = locomotion();
        def.layers[0].transitions = vec![TransitionDef {
            from: "idle".into(),
            to: "jump".into(),
            conditions: Vec::new(),
            exit_time: Some(0.75),
            duration: 0.0,
        }];
        let mut controller = Controller::new(test_model(), &def).unwrap();
        // idle lasts 2 s, so 0.75 is reached at 1.5 s (steps of 1/8 s are exact in f32).
        for _ in 0..11 {
            controller.update(0.125);
        }
        assert_eq!(current(&controller), "idle");
        controller.update(0.125);
        assert_eq!(current(&controller), "jump");
    }

    #[test]
    fn blend_space_motion_and_root_motion_blend_by_weight() {
        let mut def = locomotion();
        def.layers[0].default_state = "move".into();
        def.root_motion = Some(RootMotionDef {
            joint: "root".into(),
            translation: true,
            rotation: false,
        });
        let mut controller = Controller::new(test_model(), &def).unwrap();
        // Speed 4 is halfway between walk (2 m/s) and run (6 m/s); the normalized time is
        // shared, so one play lasts 0.5 * 1 s + 0.5 * 0.5 s = 0.75 s.
        controller.set_parameter("speed", 4.0).unwrap();
        let output = controller.update(0.075);
        let expected = 0.5 * (0.1 * 2.0) + 0.5 * (0.1 * 3.0);
        assert!(
            (output.motion.translation.z - expected).abs() < 1e-4,
            "{:?}",
            output.motion
        );
        // Travel is removed from the pose: the root stays near the origin in XZ.
        let root = output.pose.local[0].translation;
        assert!(root.z.abs() < 1e-5 && root.x.abs() < 1e-5, "{root}");
    }

    #[test]
    fn markers_become_events_from_the_loudest_clip() {
        let mut def = locomotion();
        def.layers[0].default_state = "move".into();
        def.markers.push(MarkerDef {
            clip: "run".into(),
            time: 0.0,
            name: "run_start".into(),
        });
        let mut controller = Controller::new(test_model(), &def).unwrap();
        controller.set_parameter("speed", 2.0).unwrap();
        // walk has markers at 0.25 s (left) and 0.75 s (right).
        assert!(controller.update(0.2).events.is_empty());
        assert_eq!(controller.update(0.1).events, ["left"]);
        let mut seen = Vec::new();
        for _ in 0..10 {
            seen.extend(controller.update(0.1).events);
        }
        assert_eq!(seen, ["right", "left"]);
        assert!(
            Controller::new(test_model(), &{
                let mut bad = def.clone();
                bad.markers[0].clip = "moonwalk".into();
                bad
            })
            .is_err()
        );
    }

    #[test]
    fn masked_and_additive_layers_affect_only_their_joints() {
        let mut def = locomotion();
        def.layers.push(LayerDef {
            name: "upper".into(),
            weight: 1.0,
            mask: vec!["tip".into()],
            default_state: "wave".into(),
            states: vec![StateDef {
                name: "wave".into(),
                motion: MotionDef::Clip("wave".into()),
                speed: 1.0,
                looping: true,
            }],
            ..LayerDef::default()
        });
        let mut controller = Controller::new(test_model(), &def).unwrap();
        let pose = controller.update(0.1).pose;
        assert!(
            pose.local[2]
                .rotation
                .angle_between(Quat::from_rotation_x(1.0))
                < 1e-5
        );
        assert_eq!(pose.local[1].rotation, Quat::IDENTITY);

        def.layers[1].blend = LayerBlend::Additive;
        def.layers[1].weight = 0.5;
        def.layers[1].mask.clear();
        let mut controller = Controller::new(test_model(), &def).unwrap();
        let pose = controller.update(0.1).pose;
        assert!(
            pose.local[2]
                .rotation
                .angle_between(Quat::from_rotation_x(0.5))
                < 1e-5
        );
        assert_eq!(pose.local[0].translation, Vec3::ZERO);
    }

    #[test]
    fn play_crossfades_to_states_or_clips_and_rejects_unknown_names() {
        let mut controller = Controller::new(test_model(), &ControllerDef::default()).unwrap();
        assert_eq!(current(&controller), "idle");
        controller.play("wave", 0.2).unwrap();
        controller.update(0.1);
        let states = controller.active_states(0);
        assert_eq!(states.last().unwrap().name, "wave");
        assert!((states[1].weight - 0.5).abs() < 1e-5);
        assert!(controller.play("moonwalk", 0.2).is_err());
    }

    #[test]
    fn invalid_definitions_are_rejected() {
        let base = locomotion();
        let mut bad = Vec::new();
        let mut def = base.clone();
        def.layers[0].default_state = "fly".into();
        bad.push(def);
        let mut def = base.clone();
        def.layers[0].transitions[0].to = "fly".into();
        bad.push(def);
        let mut def = base.clone();
        def.layers[0].transitions[0].conditions[0].op = Op::Trigger;
        bad.push(def);
        let mut def = base.clone();
        def.layers[0].transitions[0].duration = -1.0;
        bad.push(def);
        let mut def = base.clone();
        def.layers[0].weight = 2.0;
        bad.push(def);
        for def in bad {
            assert!(def.validate().is_err(), "{def:?}");
        }
        assert!(
            serde_json::from_value::<ControllerDef>(json!({"layers": [{"bogus": 1}]})).is_err()
        );
        let mut def = base;
        def.layers[0].states[0].motion = MotionDef::Clip("moonwalk".into());
        assert!(Controller::new(test_model(), &def).is_err());
    }
}
