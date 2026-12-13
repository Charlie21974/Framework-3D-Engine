//! Play mode. Gameplay systems (physics, scripts, animation, audio) run on the live scene;
//! stopping restores the scene exactly as it was before Play.
//!
//! Systems run in registration order every frame. They communicate through [`Event`]s
//! (facts, visible to every system until the end of the next frame) and [`Request`]s
//! (asks addressed to a later system in the same frame, dropped if nobody handles them).

use crate::scene::Transform;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
};

use glam::{Vec2, Vec3};
use serde_json::Value;

use crate::{assets::Asset, camera::Camera, geometry::Geometry, scene::Scene};

/// Longest simulated step after a stall, in seconds.
const MAX_STEP: f32 = 0.1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayState {
    #[default]
    Editing,
    Playing,
    Paused,
}

/// Keyboard and mouse state for gameplay, sampled from the viewport each frame.
#[derive(Clone, Debug, Default)]
#[allow(
    dead_code,
    reason = "read by the character controller and scripting systems"
)]
pub struct Input {
    /// Held keys by lowercase egui name, e.g. "w", "space", "arrowup", "shift".
    pub held: HashSet<String>,
    /// Keys that went down this frame.
    pub pressed: HashSet<String>,
    /// Pointer movement in points since the previous frame.
    pub mouse_delta: Vec2,
    /// Primary, secondary and middle buttons.
    pub mouse_buttons: [bool; 3],
    pub scroll: f32,
}

#[allow(
    dead_code,
    reason = "read by the character controller and scripting systems"
)]
impl Input {
    pub fn held(&self, key: &str) -> bool {
        self.held.contains(key)
    }

    pub fn pressed(&self, key: &str) -> bool {
        self.pressed.contains(key)
    }

    /// -1, 0 or 1 from a pair of keys, e.g. `axis("a", "d")`.
    pub fn axis(&self, negative: &str, positive: &str) -> f32 {
        f32::from(self.held(positive)) - f32::from(self.held(negative))
    }
}

/// Something that happened, published for other systems.
#[derive(Clone, Debug, PartialEq)]
#[allow(
    dead_code,
    reason = "published by physics, animation and scripting systems"
)]
pub enum Event {
    CollisionStarted {
        a: u32,
        b: u32,
    },
    CollisionEnded {
        a: u32,
        b: u32,
    },
    TriggerEntered {
        trigger: u32,
        other: u32,
    },
    TriggerExited {
        trigger: u32,
        other: u32,
    },
    /// A named marker on an animation clip was reached.
    AnimationNotify {
        entity: u32,
        name: String,
    },
    Custom {
        name: String,
        entity: Option<u32>,
        data: Value,
    },
}

/// An ask from one system to another, consumed later in the same frame.
#[derive(Clone, Debug, PartialEq)]
#[allow(
    dead_code,
    reason = "exchanged by scripting, physics, audio and animation systems"
)]
#[derive(Serialize, Deserialize)]
pub enum Request {
    SaveGame(String),
    LoadGame(String),
    ApplyImpulse {
        entity: u32,
        impulse: Vec3,
    },
    SetVelocity {
        entity: u32,
        velocity: Vec3,
    },
    Teleport {
        entity: u32,
        position: Vec3,
    },
    PlaySound {
        entity: Option<u32>,
        clip: String,
        volume: f32,
    },
    PlayAnimation {
        entity: u32,
        clip: String,
        blend_seconds: f32,
    },
    SetAnimationParameter {
        entity: u32,
        name: String,
        value: f32,
    },
    Custom {
        name: String,
        entity: Option<u32>,
        data: Value,
    },
}

/// The engine state a system may read or change during one update.
#[allow(
    dead_code,
    reason = "the full contract for gameplay systems; built-in behaviours read only part"
)]
pub struct Frame<'a> {
    pub scene: &'a mut Scene,
    pub assets: &'a [Asset],
    pub geometry: &'a Geometry,
    pub camera: &'a mut Camera,
    pub input: &'a Input,
    /// Seconds since the previous update, at most [`MAX_STEP`].
    pub dt: f32,
    /// Simulated seconds since Play.
    pub time: f64,
    pub events: &'a mut Vec<Event>,
    pub requests: &'a mut Vec<Request>,
    /// Messages for the editor console.
    pub log: &'a mut Vec<String>,
}

/// The parts of the app a runtime update borrows.
pub struct World<'a> {
    pub scene: &'a mut Scene,
    pub assets: &'a [Asset],
    pub geometry: &'a Geometry,
    pub camera: &'a mut Camera,
    pub input: &'a Input,
}

pub trait System {
    fn name(&self) -> &'static str;
    /// Build internal state from the scene when Play starts.
    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String>;
    fn update(&mut self, frame: &mut Frame<'_>);
    fn save_variables(&self) -> Result<Option<Variables>, String> {
        Ok(None)
    }
    fn load_variables(&mut self, _state: &Variables) -> Result<(), String> {
        Ok(())
    }
    /// Release play-time state. The scene is restored by the runtime afterwards.
    fn stop(&mut self) {}
}

#[derive(Default)]
pub struct Runtime {
    game_name: String,
    save_dir: Option<PathBuf>,
    pending: Option<Request>,
    history: MotionHistory,
    state: PlayState,
    snapshot: Option<Scene>,
    systems: Vec<Box<dyn System>>,
    time: f64,
    events: Vec<Event>,
    /// Events that have already been visible for a full frame.
    stale: usize,
    requests: Vec<Request>,
    log: Vec<String>,
}

impl Runtime {
    pub fn register(&mut self, system: Box<dyn System>) {
        self.systems.push(system);
    }

    pub fn state(&self) -> PlayState {
        self.state
    }

    pub fn is_running(&self) -> bool {
        self.state != PlayState::Editing
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// Console messages produced since the last call.
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.log)
    }

    /// Snapshot the scene and start every system. On failure, everything is rolled back.
    pub fn play(&mut self, world: World<'_>) -> Result<(), String> {
        if self.is_running() {
            return Ok(());
        }
        self.pending = None;
        self.history = MotionHistory::default();
        self.snapshot = Some(world.scene.clone());
        self.time = 0.0;
        self.events.clear();
        self.requests.clear();
        self.stale = 0;
        let mut frame = Frame {
            scene: world.scene,
            assets: world.assets,
            geometry: world.geometry,
            camera: world.camera,
            input: world.input,
            dt: 0.0,
            time: 0.0,
            events: &mut self.events,
            requests: &mut self.requests,
            log: &mut self.log,
        };
        for index in 0..self.systems.len() {
            if self.systems[index].name() == "Physics"
                && frame.scene.entities.iter().any(|e| {
                    e.components.keys().any(|k| {
                        matches!(
                            k.as_str(),
                            "rigidbody" | "character_controller" | "collider"
                        )
                    })
                })
            {
                self.history.initial = Some(frame.scene.clone());
                self.history.remember(frame.scene);
            }
            if let Err(error) = self.systems[index].start(&mut frame) {
                let name = self.systems[index].name();
                for system in &mut self.systems[..index] {
                    system.stop();
                }
                if let Some(snapshot) = self.snapshot.take() {
                    *frame.scene = snapshot;
                }
                return Err(format!("{name} could not start: {error}"));
            }
        }
        self.state = PlayState::Playing;
        self.finish_frame(world.scene, world.geometry, world.camera);
        Ok(())
    }

    pub fn toggle_pause(&mut self) {
        self.state = match self.state {
            PlayState::Playing => PlayState::Paused,
            PlayState::Paused => PlayState::Playing,
            PlayState::Editing => PlayState::Editing,
        };
    }

    /// Stop every system and restore the scene from before Play.
    pub fn stop(&mut self, scene: &mut Scene) {
        if let Some(snapshot) = self.halt() {
            *scene = snapshot;
        }
    }

    /// Stop without restoring, for when the scene is about to be replaced anyway.
    /// Returns the scene from before Play.
    pub fn halt(&mut self) -> Option<Scene> {
        if !self.is_running() {
            return None;
        }
        for system in &mut self.systems {
            system.stop();
        }
        self.history = MotionHistory::default();
        self.pending = None;
        self.state = PlayState::Editing;
        self.events.clear();
        self.requests.clear();
        self.stale = 0;
        self.snapshot.take()
    }

    /// The scene as it was when Play was pressed.
    #[allow(
        dead_code,
        reason = "for tools that inspect the edited scene during play"
    )]
    pub fn snapshot(&self) -> Option<&Scene> {
        self.snapshot.as_ref()
    }

    pub fn update(&mut self, world: World<'_>, dt: f32) {
        if self.state != PlayState::Playing {
            return;
        }
        let dt = if dt.is_finite() {
            dt.clamp(0.0, MAX_STEP)
        } else {
            0.0
        };
        self.time += f64::from(dt);
        self.events.drain(..self.stale);
        self.stale = self.events.len();
        self.requests.clear();
        let mut frame = Frame {
            scene: world.scene,
            assets: world.assets,
            geometry: world.geometry,
            camera: world.camera,
            input: world.input,
            dt,
            time: self.time,
            events: &mut self.events,
            requests: &mut self.requests,
            log: &mut self.log,
        };
        for system in &mut self.systems {
            use crate::performance::{self, Stage};
            let start = std::time::Instant::now();
            let record = system.name() == "Physics" && self.history.initial.is_some();
            if record {
                self.history.record(&frame);
            }
            system.update(&mut frame);
            if record {
                self.history.remember(frame.scene);
            }
            let elapsed = start.elapsed();
            let stage = match system.name() {
                "Scripts" | "Script event cursor" => Stage::Scripts,
                "Behaviours" => Stage::Behaviours,
                "Animation" => Stage::Animation,
                "Audio" => Stage::Audio,
                "Physics" => Stage::Physics,
                _ => continue,
            };
            performance::record(stage, elapsed);
        }
        self.finish_frame(world.scene, world.geometry, world.camera);
    }
}

/// Script fields are tagged so vectors, arrays and characters survive JSON.
#[derive(Serialize, Deserialize)]
pub enum Field {
    Scalar(Value),
    Vector(Vec3),
    Character(char),
    Array(Vec<Field>),
    Map(BTreeMap<String, Field>),
}
#[derive(Default, Serialize, Deserialize)]
pub struct Variables {
    pub scripts: BTreeMap<u32, Field>,
    pub payload: BTreeMap<String, Value>,
}

#[derive(Serialize, Deserialize)]
struct Save {
    version: u32,
    scene: String,
    time: f64,
    transforms: BTreeMap<u32, Transform>,
    variables: Variables,
    motion: Vec<Motion>,
}

// Physics owns its Rapier handles and controller integrators. Replay only this
// system, never scripts, audio, editor actions or other side effects.
#[derive(Default)]
struct MotionHistory {
    initial: Option<Scene>,
    last: Vec<Transform>,
    steps: Vec<Motion>,
}
const KEYS: [&str; 9] = [
    "a",
    "d",
    "w",
    "s",
    "shift",
    "arrowleft",
    "arrowright",
    "arrowup",
    "arrowdown",
];
#[derive(Serialize, Deserialize)]
struct Motion {
    dt: f32,
    keys: u16,
    jump: bool,
    look: Vec2,
    scroll: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    requests: Vec<Request>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    changes: Vec<(u32, Transform)>,
}
impl MotionHistory {
    fn remember(&mut self, scene: &Scene) {
        self.last.clear();
        self.last.extend(scene.entities.iter().map(|e| e.transform));
    }
    fn record(&mut self, f: &Frame<'_>) {
        let input = f.input;
        self.steps.push(Motion {
            dt: f.dt,
            keys: KEYS
                .iter()
                .enumerate()
                .fold(0, |bits, (i, k)| bits | ((input.held(k) as u16) << i)),
            jump: input.pressed("space"),
            look: if input.mouse_buttons[1] {
                input.mouse_delta
            } else {
                Vec2::ZERO
            },
            scroll: input.scroll,
            requests: f
                .requests
                .iter()
                .filter(|r| {
                    matches!(
                        r,
                        Request::Teleport { .. }
                            | Request::SetVelocity { .. }
                            | Request::ApplyImpulse { .. }
                    )
                })
                .cloned()
                .collect(),
            changes: f
                .scene
                .entities
                .iter()
                .zip(&self.last)
                .filter(|(e, t)| e.transform != **t)
                .map(|(e, _)| (e.id, e.transform))
                .collect(),
        });
    }
    fn replay(
        &self,
        steps: &[Motion],
        geometry: &Geometry,
        camera: &mut Camera,
    ) -> Result<crate::physics::Physics, String> {
        let mut scene = self.initial.clone().ok_or("Scene has no physics")?;
        let mut physics = crate::physics::Physics::default();
        let mut frame = Frame {
            scene: &mut scene,
            geometry,
            camera,
            assets: &[],
            input: &Input::default(),
            dt: 0.,
            time: 0.,
            requests: &mut vec![],
            events: &mut vec![],
            log: &mut vec![],
        };
        physics.start(&mut frame)?;
        for step in steps {
            if !(0.0..=MAX_STEP).contains(&step.dt) {
                return Err("Invalid time step".into());
            }
            let mut input = Input::default();
            for (i, key) in KEYS.iter().enumerate() {
                if step.keys & (1 << i) != 0 {
                    input.held.insert((*key).into());
                }
            }
            if step.jump {
                input.pressed.insert("space".into());
            }
            input.mouse_delta = step.look;
            input.mouse_buttons[1] = true;
            input.scroll = step.scroll;
            for (id, pose) in &step.changes {
                if let Some(e) = frame.scene.entities.iter_mut().find(|e| e.id == *id) {
                    e.transform = *pose;
                }
            }
            frame.requests.clone_from(&step.requests);
            frame.events.clear();
            frame.log.clear();
            physics.update(&mut Frame {
                input: &input,
                dt: step.dt,
                scene: frame.scene,
                camera: frame.camera,
                events: frame.events,
                requests: frame.requests,
                log: frame.log,
                ..frame
            });
        }
        Ok(physics)
    }
}

pub fn validate_slot(slot: &str) -> Result<(), String> {
    if !crate::export::safe_name(slot) || slot.len() > 64 || slot.contains(' ') {
        return Err("Invalid save slot".into());
    }
    Ok(())
}
impl Runtime {
    pub fn set_game_name(&mut self, name: &str) {
        self.game_name = name.to_owned();
    }
    /// A request is serviced at the end of the next playing frame.
    pub fn save_game(&mut self, slot: &str) -> Result<(), String> {
        self.queue(slot, false)
    }
    pub fn load_game(&mut self, slot: &str) -> Result<(), String> {
        self.queue(slot, true)
    }
    fn queue(&mut self, slot: &str, load: bool) -> Result<(), String> {
        validate_slot(slot)?;
        if !self.is_running() {
            return Err("Play is required".into());
        }
        if self.pending.is_some() {
            return Err("A save or load is already pending".into());
        }
        self.pending = Some(if load {
            Request::LoadGame(slot.into())
        } else {
            Request::SaveGame(slot.into())
        });
        Ok(())
    }
    fn slot(&self, slot: &str) -> crate::export::Result<PathBuf> {
        validate_slot(slot)?;
        let root = if let Some(dir) = &self.save_dir {
            dir.clone()
        } else {
            let mut base = std::env::var_os("APPDATA")
                .or_else(|| std::env::var_os("XDG_CONFIG_HOME"))
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
                .ok_or("Missing config directory")?;
            let name = if self.game_name.is_empty() {
                "Framework3D"
            } else {
                &self.game_name
            };
            if !crate::export::safe_name(name) {
                return Err("Invalid game name".into());
            }
            for part in [name, "saves"] {
                base.push(part);
                if base.symlink_metadata().is_ok() && crate::ai::security::is_link(&base) {
                    return Err("Linked save directory".into());
                }
            }
            base
        };
        std::fs::create_dir_all(&root)?;
        let path = root.join(format!("{slot}.json"));
        if path.symlink_metadata().is_ok() && crate::ai::security::is_link(&path) {
            return Err("Linked save slot".into());
        }
        Ok(path)
    }
    fn finish_frame(&mut self, scene: &mut Scene, geometry: &Geometry, camera: &mut Camera) {
        let requests = std::mem::take(&mut self.requests);
        for request in &requests {
            let queued = match request {
                Request::SaveGame(s) => self.save_game(s),
                Request::LoadGame(s) => self.load_game(s),
                _ => continue,
            };
            if let Err(e) = queued {
                self.log.push(e)
            }
        }
        self.requests = requests;
        let result = match self.pending.take() {
            Some(Request::SaveGame(slot)) => self.write_save(&slot, scene),
            Some(Request::LoadGame(slot)) => self.read_save(&slot, scene, geometry, camera),
            _ => return,
        };
        if let Err(e) = result {
            self.log.push(format!("Save/load error: {e}"))
        }
    }
    fn write_save(&mut self, slot: &str, scene: &Scene) -> crate::export::Result<()> {
        let path = self.slot(slot)?;
        let mut variables = Variables::default();
        for system in &self.systems {
            if let Some(v) = system.save_variables()? {
                variables = v;
            }
        }
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        let data = Save {
            version: 1,
            scene: scene.name.clone(),
            time: self.time,
            transforms: scene.entities.iter().map(|e| (e.id, e.transform)).collect(),
            variables,
            motion: std::mem::take(&mut self.history.steps),
        };
        let result = serde_json::to_vec(&data);
        self.history.steps = data.motion;
        std::io::Write::write_all(&mut tmp, &result?)?;
        tmp.as_file().sync_all()?;
        tmp.persist(path)?;
        Ok(())
    }
    fn read_save(
        &mut self,
        slot: &str,
        scene: &mut Scene,
        geometry: &Geometry,
        camera: &mut Camera,
    ) -> crate::export::Result<()> {
        let data: Save = serde_json::from_slice(&std::fs::read(self.slot(slot)?)?)?;
        if data.version != 1
            || data.scene != scene.name
            || data.transforms.len() != scene.entities.len()
            || scene
                .entities
                .iter()
                .any(|e| !data.transforms.contains_key(&e.id))
        {
            return Err("Incompatible save".into());
        }
        let mut restored_camera = *camera;
        let physics = if self.history.initial.is_some() {
            Some(
                self.history
                    .replay(&data.motion, geometry, &mut restored_camera)?,
            )
        } else {
            None
        };
        for system in &mut self.systems {
            system.load_variables(&data.variables)?;
        }
        if let Some(physics) = physics
            && let Some(system) = self.systems.iter_mut().find(|s| s.name() == "Physics")
        {
            *system = Box::new(physics);
            self.history.steps = data.motion;
        }
        for e in &mut scene.entities {
            e.transform = data.transforms[&e.id];
        }
        if self.history.initial.is_some() {
            self.history.remember(scene);
        }
        *camera = restored_camera;
        self.time = data.time;
        self.events.clear();
        self.stale = 0;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;

    #[test]
    fn slots_cannot_escape() {
        for name in [
            "",
            "..",
            "../slot",
            "a\\b",
            "C:evil",
            "slot.json",
            "CON",
            "NUL",
            "lpt1",
            " bad",
            "a/b",
        ] {
            assert!(validate_slot(name).is_err(), "{name}");
        }
        assert!(validate_slot("save_01-A").is_ok());
    }
    #[test]
    fn character_motion_continues_across_play_sessions() -> crate::export::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut scene = Scene::demo();
        scene.entities.truncate(1);
        let e = &mut scene.entities[0];
        e.parent = None;
        e.mesh = None;
        e.transform = Transform::default();
        e.components.insert(
            "character_controller".into(),
            serde_json::json!({"camera":"first_person"}),
        );
        let geometry = Geometry::new();
        let mut input = Input::default();
        input.held.insert("w".into());
        input.mouse_buttons[1] = true;
        input.mouse_delta = Vec2::new(7., -4.);
        let tick = |rt: &mut Runtime, scene: &mut Scene| {
            rt.update(
                World {
                    scene,
                    geometry: &geometry,
                    assets: &[],
                    camera: &mut Camera::default(),
                    input: &input,
                },
                0.05,
            );
            scene.entities[0].transform
        };
        let start = |scene: &mut Scene| -> Result<Runtime, String> {
            let mut rt = Runtime {
                save_dir: Some(dir.path().into()),
                ..Default::default()
            };
            rt.register(Box::new(crate::physics::Physics::default()));
            run(&mut rt, scene, None)?;
            Ok(rt)
        };
        let mut rt = start(&mut scene)?;
        tick(&mut rt, &mut scene);
        rt.save_game("hero")?;
        let saved = tick(&mut rt, &mut scene);
        let next = tick(&mut rt, &mut scene);
        assert_ne!(saved, next);
        rt.stop(&mut scene);
        let mut fresh = start(&mut scene)?;
        fresh.load_game("hero")?;
        assert_eq!(tick(&mut fresh, &mut scene), saved);
        assert_eq!(tick(&mut fresh, &mut scene), next);
        Ok(())
    }

    #[test]
    fn restores_motion_script_fields_and_payload() -> crate::export::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = crate::scripting::ScriptRoot::new(dir.path().into());
        let (events, scripts) = crate::scripting::systems(&root);
        let mut runtime = Runtime {
            save_dir: Some(dir.path().into()),
            ..Default::default()
        };
        runtime.register(Box::new(events));
        runtime.register(Box::new(scripts));
        runtime.register(Box::new(crate::physics::Physics::default()));
        let mut scene = Scene::demo();
        scene.entities.truncate(1);
        let e = &mut scene.entities[0];
        e.parent = None;
        e.mesh = Some(crate::geometry::MeshKind::Cube);
        e.transform = Transform::default();
        e.components
            .insert("rigidbody".into(), serde_json::json!({"mass":1.0}));
        e.components
            .insert("collider".into(), serde_json::json!({"shape":"box"}));
        e.components.insert("script".into(),serde_json::json!({"source":r#"
            fn start(){this.count=0; this.dir=vec3(1,2,3);}
            fn update(dt){
                this.count+=1;
                if this.count==2{set_save_payload(#{score:42});save_game("slot");}
                if this.count==3{log(`score ${save_payload().score} count ${this.count} dir ${this.dir.x}`);set_save_payload(#{score:0});}
                if this.count==4{load_game("slot");}
            }"#}));
        run(&mut runtime, &mut scene, None)?;
        let tick = |rt: &mut Runtime, scene: &mut Scene| {
            run(rt, scene, Some(0.05)).unwrap();
            scene.entities[0].transform
        };
        tick(&mut runtime, &mut scene);
        let saved = tick(&mut runtime, &mut scene);
        assert!(
            dir.path().join("slot.json").is_file(),
            "{:?}",
            runtime.take_log()
        );
        let next = tick(&mut runtime, &mut scene);
        assert!(next.position.y < saved.position.y);
        assert_eq!(tick(&mut runtime, &mut scene), saved);
        assert_eq!(tick(&mut runtime, &mut scene), next);
        let log = runtime.take_log();
        assert_eq!(
            log.iter()
                .filter(|l| l.contains("score 42 count 3 dir 1"))
                .count(),
            2,
            "{log:?}"
        );
        runtime.stop(&mut scene);
        assert_eq!(scene.entities[0].transform, Transform::default());
        Ok(())
    }

    /// Moves the first entity up and records what it saw.
    struct Lift {
        seen: Rc<RefCell<Vec<usize>>>,
        fail: bool,
    }

    impl System for Lift {
        fn name(&self) -> &'static str {
            "Lift"
        }

        fn start(&mut self, _: &mut Frame<'_>) -> Result<(), String> {
            if self.fail {
                Err("broken".into())
            } else {
                Ok(())
            }
        }

        fn update(&mut self, frame: &mut Frame<'_>) {
            self.seen.borrow_mut().push(frame.events.len());
            frame.scene.entities[0].transform.position.y += frame.dt;
            frame.events.push(Event::Custom {
                name: "tick".into(),
                entity: None,
                data: Value::Null,
            });
        }
    }

    fn run(runtime: &mut Runtime, scene: &mut Scene, dt: Option<f32>) -> Result<(), String> {
        let geometry = Geometry::new();
        let mut camera = Camera::default();
        let input = Input::default();
        let world = World {
            scene,
            assets: &[],
            geometry: &geometry,
            camera: &mut camera,
            input: &input,
        };
        match dt {
            Some(dt) => {
                runtime.update(world, dt);
                Ok(())
            }
            None => runtime.play(world),
        }
    }

    #[test]
    fn play_simulates_and_stop_restores_the_edited_scene() {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let mut runtime = Runtime::default();
        runtime.register(Box::new(Lift {
            seen: Rc::clone(&seen),
            fail: false,
        }));
        let mut scene = Scene::demo();
        let before = scene.entities[0].transform;
        run(&mut runtime, &mut scene, None).unwrap();
        assert_eq!(runtime.state(), PlayState::Playing);
        run(&mut runtime, &mut scene, Some(0.05)).unwrap();
        run(&mut runtime, &mut scene, Some(5.0)).unwrap();
        runtime.toggle_pause();
        run(&mut runtime, &mut scene, Some(0.05)).unwrap();
        let lifted = scene.entities[0].transform.position.y - before.position.y;
        assert!((lifted - (0.05 + MAX_STEP)).abs() < 1e-5);
        // Each event stays visible for one full frame after the frame that emitted it.
        assert_eq!(*seen.borrow(), [0, 1]);
        runtime.stop(&mut scene);
        assert_eq!(scene.entities[0].transform, before);
        assert_eq!(runtime.state(), PlayState::Editing);
    }

    #[test]
    fn a_failing_system_rolls_play_back() {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let mut runtime = Runtime::default();
        runtime.register(Box::new(Lift {
            seen: Rc::clone(&seen),
            fail: true,
        }));
        let mut scene = Scene::demo();
        let error = run(&mut runtime, &mut scene, None).unwrap_err();
        assert!(error.contains("Lift could not start"));
        assert!(!runtime.is_running());
        assert!(runtime.snapshot().is_none());
    }
}
