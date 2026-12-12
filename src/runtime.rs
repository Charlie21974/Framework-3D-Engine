//! Play mode. Gameplay systems (physics, scripts, animation, audio) run on the live scene;
//! stopping restores the scene exactly as it was before Play.
//!
//! Systems run in registration order every frame. They communicate through [`Event`]s
//! (facts, visible to every system until the end of the next frame) and [`Request`]s
//! (asks addressed to a later system in the same frame, dropped if nobody handles them).

use std::collections::HashSet;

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
    /// Release play-time state. The scene is restored by the runtime afterwards.
    fn stop(&mut self) {}
}

#[derive(Default)]
pub struct Runtime {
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
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;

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
