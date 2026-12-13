//! Rigid-body physics for play mode, built on rapier3d.
//!
//! - Components: `rigidbody`, `collider`, `joint`, `character_controller` ([`COMPONENTS`]).
//! - [`Physics`] is a runtime [`System`]: it builds a rapier world from the scene on Play,
//!   steps it at a fixed 60 Hz, and writes interpolated poses back to entity transforms,
//!   converting world poses to local ones for parented entities.
//! - Events: `CollisionStarted/Ended` and `TriggerEntered/Exited` with entity ids, and
//!   `Custom { name: "physics.interactors" }` for grass bending (see [`INTERACTORS_EVENT`]).
//! - Requests handled: `ApplyImpulse`, `SetVelocity`, `Teleport`.
//! - [`debug_lines`] draws collider wireframes for the editor, in edit or play mode.

mod character;
pub mod components;
mod convert;
mod debug;
pub mod demo;
mod world;

use glam::Vec3;
use serde_json::json;

pub use components::COMPONENTS;
pub use debug::{debug_lines, paint_wireframes};
pub use world::PhysicsSnapshot;
#[cfg(test)]
use world::STEP;

use crate::runtime::{Event, Frame, System};

/// Name of the per-frame event listing grass interactors. `data` is an array of
/// `[x, y, z, radius]`: the bottom center of each moving body or character and the radius of
/// its footprint, in world units. Consumers should read the newest such event.
pub const INTERACTORS_EVENT: &str = "physics.interactors";

/// The physics runtime system. Register it after systems that send physics requests
/// (behaviours, scripting) so their requests are handled in the same frame.
#[derive(Default)]
pub struct Physics {
    sim: Option<world::Sim>,
    published: bool,
}

impl Physics {
    pub(crate) fn snapshot(&self) -> Option<PhysicsSnapshot> {
        self.sim.as_ref().map(world::Sim::snapshot)
    }

    pub(crate) fn restore(
        &mut self,
        snapshot: &PhysicsSnapshot,
        scene: &crate::scene::Scene,
        geometry: &crate::geometry::Geometry,
        camera: &mut crate::camera::Camera,
        log: &mut Vec<String>,
    ) {
        let mut sim = world::Sim::build(scene, geometry, log);
        sim.restore(snapshot);
        if let Some(player) = sim.characters.first_mut() {
            let (_, _, position) = convert::world_parts(scene, player.entity);
            *camera = player.camera(&sim.world, position, 0.);
        }
        self.sim = Some(sim);
        // Publish even an empty interactor list to clear the pre-load feed.
        self.published = true;
    }

    /// Moving bodies and characters as (bottom center, footprint radius), for grass bending.
    #[allow(
        dead_code,
        reason = "direct access for embedders; the runtime path is the event"
    )]
    pub fn interactors(&self) -> Vec<(Vec3, f32)> {
        self.sim
            .as_ref()
            .map_or_else(Vec::new, |sim| sim.interactors.clone())
    }
}

impl System for Physics {
    fn physics(&mut self) -> Option<&mut Physics> {
        Some(self)
    }
    fn name(&self) -> &'static str {
        "Physics"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.sim = Some(world::Sim::build(frame.scene, frame.geometry, frame.log));
        self.published = false;
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        let Some(sim) = self.sim.as_mut() else {
            return;
        };
        if sim.is_stale(frame.scene) {
            // Components were edited while playing: rebuild from the current poses.
            sim.write_back(frame.scene, 1.0);
            let mut next = world::Sim::build(frame.scene, frame.geometry, frame.log);
            sim.carry_over(&mut next);
            *sim = next;
        }
        sim.handle_requests(frame.scene, frame.requests);
        sim.update(frame.scene, frame.input, frame.dt, frame.events);
        if let Some(player) = sim.characters.first_mut() {
            let (_, _, position) = convert::world_parts(frame.scene, player.entity);
            *frame.camera = player.camera(&sim.world, position, frame.dt);
        }
        if !sim.interactors.is_empty() || self.published {
            self.published = !sim.interactors.is_empty();
            let data = sim
                .interactors
                .iter()
                .map(|(p, r)| json!([p.x, p.y, p.z, r]))
                .collect();
            frame.events.push(Event::Custom {
                name: INTERACTORS_EVENT.into(),
                entity: None,
                data: serde_json::Value::Array(data),
            });
        }
    }

    fn stop(&mut self) {
        self.sim = None;
        self.published = false;
    }
}

#[cfg(test)]
mod tests;

/// Physics followed by animation, so locomotion blending and foot placement see this frame's
/// character speed, ground contact and the physics world for foot raycasts.
impl System for (Physics, crate::animation::system::Animation) {
    fn physics(&mut self) -> Option<&mut Physics> {
        Some(&mut self.0)
    }
    fn name(&self) -> &'static str {
        "Character physics and animation"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.0.start(frame)?;
        self.1.start(frame)
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        use crate::animation::locomotion::Input;
        use crate::performance::{self, Stage};
        use rapier3d::prelude as rp;
        use std::time::Instant;

        let start = Instant::now();
        self.0.update(frame);
        performance::record(Stage::Physics, start.elapsed());

        let start = Instant::now();
        if let Some(sim) = &self.0.sim {
            let characters = &sim.characters;
            let world = &sim.world;
            self.1.update_with_characters(
                frame,
                |id| {
                    let c = characters.iter().find(|c| c.entity == id)?;
                    Some(Input {
                        speed: c.velocity.with_y(0.0).length(),
                        vertical: c.vertical,
                        grounded: c.grounded,
                        feet_offset: c.anchor - c.data.height * 0.5,
                        walk_speed: c.data.speed,
                        run_speed: c.data.speed * c.data.sprint,
                    })
                },
                |id, point| {
                    let c = characters.iter().find(|c| c.entity == id)?;
                    let filter = rp::QueryFilter::default()
                        .exclude_rigid_body(c.handle)
                        .exclude_sensors();
                    let origin = point + Vec3::Y * 0.45;
                    let ray =
                        rp::Ray::new(convert::to_rapier(origin), convert::to_rapier(Vec3::NEG_Y));
                    let (_, hit) = world
                        .query_pipeline_with_filter(filter)
                        .cast_ray_and_get_normal(&ray, 0.9, false)?;
                    Some((
                        origin.y - hit.time_of_impact,
                        convert::from_rapier(hit.normal),
                    ))
                },
            );
        } else {
            self.1.update(frame);
        }
        performance::record(Stage::Animation, start.elapsed());
    }

    fn stop(&mut self) {
        self.1.stop();
        self.0.stop();
    }
}
