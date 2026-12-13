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
    /// Paired systems expose their physics instance without replacing other systems.
    fn physics(&mut self) -> Option<&mut crate::physics::Physics> {
        None
    }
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
            system.update(&mut frame);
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
    physics: Option<crate::physics::PhysicsSnapshot>,
}

const SAVE_VERSION: u32 = 2;

pub fn validate_slot(slot: &str) -> Result<(), String> {
    if !crate::export::safe_name(slot) || slot.len() > 64 || slot.contains(' ') {
        return Err("Invalid save slot".into());
    }
    Ok(())
}
impl Runtime {
    #[cfg(test)]
    pub(crate) fn set_test_save_dir(&mut self, dir: PathBuf) {
        self.save_dir = Some(dir);
    }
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
        if let Err(e) = self.apply_pending_game(scene, geometry, camera) {
            self.log.push(format!("Save/load error: {e}"))
        }
    }

    /// AI handlers run between frames and can report I/O errors synchronously.
    pub(crate) fn apply_pending_game(
        &mut self,
        scene: &mut Scene,
        geometry: &Geometry,
        camera: &mut Camera,
    ) -> crate::export::Result<()> {
        match self.pending.take() {
            Some(Request::SaveGame(slot)) => self.write_save(&slot, scene),
            Some(Request::LoadGame(slot)) => self.read_save(&slot, scene, geometry, camera),
            _ => Ok(()),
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
            version: SAVE_VERSION,
            scene: scene.name.clone(),
            time: self.time,
            transforms: scene.entities.iter().map(|e| (e.id, e.transform)).collect(),
            variables,
            physics: self
                .systems
                .iter_mut()
                .find_map(|s| s.physics())
                .and_then(|p| p.snapshot()),
        };
        {
            use std::io::{BufWriter, Write};
            let mut writer = BufWriter::new(&mut tmp);
            serde_json::to_writer(&mut writer, &data)?;
            writer.flush()?;
        }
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
        if data.version != SAVE_VERSION || data.scene != scene.name {
            return Err("Incompatible save".into());
        }
        if data.physics.is_some() != self.systems.iter_mut().any(|s| s.physics().is_some()) {
            return Err("Incompatible physics configuration".into());
        }
        if let Some(snapshot) = &data.physics {
            snapshot.validate()?;
        }
        for system in &mut self.systems {
            system.load_variables(&data.variables)?;
        }
        for e in &mut scene.entities {
            if let Some(t) = data.transforms.get(&e.id) {
                e.transform = *t;
            }
        }
        if let Some(snapshot) = &data.physics
            && let Some(p) = self.systems.iter_mut().find_map(|s| s.physics())
        {
            p.restore(snapshot, scene, geometry, camera, &mut self.log);
        }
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
            rt.register(Box::new((
                crate::physics::Physics::default(),
                crate::animation::system::Animation::default(),
            )));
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
