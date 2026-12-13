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
