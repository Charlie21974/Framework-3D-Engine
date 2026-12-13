//! The rapier world built from the scene, stepped at a fixed rate and written back with
//! interpolation.

use std::{
    collections::HashMap,
    sync::mpsc::{Receiver, channel},
};

use glam::{Quat, Vec3};
use rapier3d::{parry::bounding_volume::BoundingVolume, prelude as rp};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    character::{self, CharacterState},
    components::{self as data, BodyType, JointKind, KEYS, Motor, Shape},
    convert::{self, from_pose, from_rapier, pose, rot_from_rapier, to_rapier, world_parts},
};
use crate::{
    geometry::Geometry,
    runtime::{Event, Input, Request},
    scene::Scene,
};

/// The fixed simulation rate.
pub const STEP: f32 = 1.0 / 60.0;
/// Most steps per frame; the runtime already caps a frame at 0.1 s.
const MAX_STEPS: u32 = 8;
const GRAVITY: f32 = 9.81;
/// Moving bodies slower than this are not published as grass interactors.
const INTERACTOR_SPEED: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    Body(BodyType),
    /// Stable index into Sim::characters, independent of link depth sorting.
    Character(usize),
}

/// One scene entity driven by (or driving) a rapier body.
pub struct Link {
    pub entity: u32,
    pub handle: rp::RigidBodyHandle,
    pub kind: LinkKind,
    depth: usize,
    has_parent: bool,
    /// Poses before and after the last step, for interpolation.
    prev: (Vec3, Quat),
    curr: (Vec3, Quat),
    /// Kinematic bodies: the scene pose at the previous frame, to spread motion over steps.
    from: (Vec3, Quat),
    written: Option<(Vec3, Quat)>,
}

/// Physics components of one entity, to notice edits made while playing.
type Signature = (u32, Option<u32>, [Option<Value>; 4]);

/// Stable entity ids only. Rapier handles and contact caches are local to a world.
#[derive(Serialize, Deserialize)]
pub struct PhysicsSnapshot {
    version: u32,
    accumulator: f32,
    bodies: std::collections::BTreeMap<u32, BodySnapshot>,
}

#[derive(Serialize, Deserialize)]
struct BodySnapshot {
    kind: SavedKind,
    pose: (Vec3, Quat),
    previous: (Vec3, Quat),
    from: (Vec3, Quat),
    linear: Vec3,
    angular: Vec3,
    sleeping: bool,
}

#[derive(Serialize, Deserialize)]
enum SavedKind {
    Body(BodyType),
    Character(character::CharacterSnapshot),
}

impl PhysicsSnapshot {
    const VERSION: u32 = 1;
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.version != Self::VERSION
            || self.accumulator.abs() > STEP
            || self.bodies.values().any(|b| {
                [b.pose, b.previous, b.from]
                    .iter()
                    .any(|(_, q)| !q.is_normalized())
            })
        {
            return Err("Invalid or incompatible physics snapshot".into());
        }
        Ok(())
    }
}

pub struct Sim {
    pub world: rp::PhysicsWorld,
    pub links: Vec<Link>,
    /// Entity id to the body that entity owns.
    pub bodies: HashMap<u32, rp::RigidBodyHandle>,
    /// Collider handle to the entity that owns the collider component.
    pub colliders: HashMap<rp::ColliderHandle, u32>,
    pub characters: Vec<CharacterState>,
    world_anchor: rp::RigidBodyHandle,
    collector: rp::ChannelEventCollector,
    collisions: Receiver<rp::CollisionEvent>,
    _forces: Receiver<rp::ContactForceEvent>,
    _tears: Receiver<rp::SoftBodyTearEvent>,
    accumulator: f32,
    signature: Vec<Signature>,
    terrain: Option<std::sync::Arc<crate::terrain::Terrain>>,
    pub interactors: Vec<(Vec3, f32)>,
    /// Steps taken by the last update, and their total wall time.
    pub last_steps: u32,
    pub last_step_seconds: f64,
}

impl Sim {
    pub fn snapshot(&self) -> PhysicsSnapshot {
        let bodies = self
            .links
            .iter()
            .map(|link| {
                let body = &self.world.bodies[link.handle];
                let kind = match link.kind {
                    LinkKind::Body(t) => SavedKind::Body(t),
                    LinkKind::Character(i) => SavedKind::Character(self.characters[i].snapshot()),
                };
                (
                    link.entity,
                    BodySnapshot {
                        kind,
                        pose: from_pose(body.position()),
                        previous: link.prev,
                        from: link.from,
                        linear: from_rapier(body.linvel()),
                        angular: from_rapier(body.angvel()),
                        sleeping: body.is_sleeping(),
                    },
                )
            })
            .collect();
        PhysicsSnapshot {
            version: PhysicsSnapshot::VERSION,
            accumulator: self.accumulator,
            bodies,
        }
    }

    /// Apply a validated snapshot to a fresh world. New or retyped entities
    /// retain their initial state, and removed entities have no link to visit.
    pub fn restore(&mut self, snapshot: &PhysicsSnapshot) {
        self.accumulator = snapshot.accumulator;
        for link in &mut self.links {
            let Some(saved) = snapshot.bodies.get(&link.entity) else {
                continue;
            };
            match (link.kind, &saved.kind) {
                (LinkKind::Body(a), SavedKind::Body(b)) if a == *b => {}
                (LinkKind::Character(i), SavedKind::Character(c)) => self.characters[i].restore(c),
                _ => continue,
            }
            let body = &mut self.world.bodies[link.handle];
            body.set_position(pose(saved.pose.0, saved.pose.1), true);
            // Rapier ignores velocity setters on position-driven kinematics.
            // Seed their previous step velocity before the first world step,
            // then immediately return control to the position target.
            let kind = body.body_type();
            if kind == rp::RigidBodyType::KinematicPositionBased {
                body.set_body_type(rp::RigidBodyType::KinematicVelocityBased, false);
            }
            body.set_linvel(to_rapier(saved.linear), true);
            body.set_angvel(to_rapier(saved.angular), true);
            body.set_body_type(kind, false);
            if saved.sleeping {
                body.sleep();
            }
            link.prev = saved.previous;
            link.curr = saved.pose;
            link.from = saved.from;
            link.written = None;
        }
        self.refresh_queries();
        self.collect_interactors();
    }

    pub fn build(scene: &Scene, geometry: &Geometry, log: &mut Vec<String>) -> Self {
        let (collision_tx, collisions) = channel();
        let (force_tx, forces) = channel();
        let (tear_tx, tears) = channel();
        let mut world = rp::PhysicsWorld::new();
        world.gravity = rp::Vector::new(0.0, -GRAVITY, 0.0);
        world.integration_parameters.dt = STEP;
        let world_anchor = world.insert_body(rp::RigidBodyBuilder::fixed());
        let mut sim = Self {
            world,
            links: Vec::new(),
            bodies: HashMap::new(),
            colliders: HashMap::new(),
            characters: Vec::new(),
            world_anchor,
            collector: rp::ChannelEventCollector::new(collision_tx, force_tx, tear_tx),
            collisions,
            _forces: forces,
            _tears: tears,
            accumulator: 0.0,
            signature: signature(scene),
            terrain: scene.terrain.clone(),
            interactors: Vec::new(),
            last_steps: 0,
            last_step_seconds: 0.0,
        };
        sim.add_bodies(scene, geometry, log);
        sim.add_colliders(scene, geometry, log);
        if let Some(terrain) = &sim.terrain {
            // Rapier stores Z rows in column-major order, the engine stores X first.
            let field = &terrain.field;
            let [width, depth] = field.resolution;
            let heights =
                rapier3d::parry::utils::Array2::from_fn(depth as usize, width as usize, |z, x| {
                    field.heights[z * width as usize + x]
                });
            let center = field.origin + field.size * 0.5;
            let ground = rp::ColliderBuilder::heightfield_with_flags(
                heights,
                rp::Vector::new(field.size.x, 1.0, field.size.y),
                rp::HeightFieldFlags::FIX_INTERNAL_EDGES,
            )
            .translation(rp::Vector::new(center.x, 0.0, center.y));
            sim.world.colliders.insert(ground);
        }
        sim.distribute_mass(scene);
        sim.add_joints(scene, log);
        sim.links.sort_by_key(|link| link.depth);
        sim
    }

    fn add_bodies(&mut self, scene: &Scene, geometry: &Geometry, log: &mut Vec<String>) {
        for entity in &scene.entities {
            let character = entity.component::<data::Character>(data::CHARACTER);
            let body = entity.component::<data::RigidBody>(data::RIGIDBODY);
            let (_, rotation, position) = world_parts(scene, entity.id);
            let (builder, kind) = match (character, body) {
                (Some(character), body) => {
                    let character = match character
                        .and_then(|c| data::Checked::check(&c).map(|()| c))
                    {
                        Ok(character) => character,
                        Err(error) => {
                            log.push(format!("Character on {} is ignored: {error}", entity.name));
                            continue;
                        }
                    };
                    if body.is_some() {
                        log.push(format!(
                            "{}: the character controller replaces its rigid body",
                            entity.name
                        ));
                    }
                    let anchor =
                        character::mesh_anchor(scene, geometry, entity.id, character.height);
                    let mut state =
                        CharacterState::new(entity.id, character, position, rotation, anchor);
                    let builder = rp::RigidBodyBuilder::kinematic_position_based()
                        .pose(pose(state.position, state.rotation()));
                    let handle = self.world.insert_body(builder);
                    let collider = self.world.insert_collider(state.collider(), Some(handle));
                    self.colliders.insert(collider, entity.id);
                    self.bodies.insert(entity.id, handle);
                    self.push_link(
                        scene,
                        entity.id,
                        handle,
                        LinkKind::Character(self.characters.len()),
                    );
                    state.handle = handle;
                    self.characters.push(state);
                    continue;
                }
                (None, Some(body)) => {
                    let body = match body.and_then(|b| data::Checked::check(&b).map(|()| b)) {
                        Ok(body) => body,
                        Err(error) => {
                            log.push(format!("Rigid body on {} is ignored: {error}", entity.name));
                            continue;
                        }
                    };
                    let builder = match body.body {
                        BodyType::Dynamic => rp::RigidBodyBuilder::dynamic()
                            .linear_damping(body.linear_damping)
                            .angular_damping(body.angular_damping)
                            .gravity_scale(body.gravity_scale)
                            .ccd_enabled(body.ccd)
                            .can_sleep(body.can_sleep),
                        BodyType::Kinematic => rp::RigidBodyBuilder::kinematic_position_based(),
                        BodyType::Fixed => rp::RigidBodyBuilder::fixed(),
                    };
                    (builder, LinkKind::Body(body.body))
                }
                (None, None) => continue,
            };
            let handle = self.world.insert_body(
                builder
                    .pose(pose(position, rotation))
                    .user_data(entity.id.into()),
            );
            self.bodies.insert(entity.id, handle);
            self.push_link(scene, entity.id, handle, kind);
        }
    }

    fn push_link(
        &mut self,
        scene: &Scene,
        entity: u32,
        handle: rp::RigidBodyHandle,
        kind: LinkKind,
    ) {
        // Interpolate body poses. Convert centres to entity origins only at write-back.
        let pose = from_pose(self.world.bodies[handle].position());
        self.links.push(Link {
            entity,
            handle,
            kind,
            depth: convert::depth(scene, entity),
            has_parent: scene.entity(entity).is_some_and(|e| e.parent.is_some()),
            prev: pose,
            curr: pose,
            from: pose,
            written: None,
        });
    }

    /// The body that owns an entity's collider or joint: its own, or its nearest ancestor's.
    pub fn owner(&self, scene: &Scene, id: u32) -> Option<(u32, rp::RigidBodyHandle)> {
        let mut current = Some(id);
        for _ in 0..=scene.entities.len() {
            let id = current?;
            if let Some(handle) = self.bodies.get(&id) {
                return Some((id, *handle));
            }
            current = scene.entity(id).and_then(|entity| entity.parent);
        }
        None
    }

    fn add_colliders(&mut self, scene: &Scene, geometry: &Geometry, log: &mut Vec<String>) {
        let characters: Vec<u32> = self.characters.iter().map(|c| c.entity).collect();
        for entity in &scene.entities {
            let Some(collider) = entity.component::<data::Collider>(data::COLLIDER) else {
                continue;
            };
            let collider = match collider.and_then(|c| data::Checked::check(&c).map(|()| c)) {
                Ok(collider) => collider,
                Err(error) => {
                    log.push(format!("Collider on {} is ignored: {error}", entity.name));
                    continue;
                }
            };
            let owner = self.owner(scene, entity.id);
            if owner.is_some_and(|(id, _)| characters.contains(&id)) {
                if !characters.contains(&entity.id) {
                    log.push(format!(
                        "Collider on {} is ignored: it belongs to a character",
                        entity.name
                    ));
                }
                continue;
            }
            let dynamic = owner.is_some_and(|(_, handle)| self.world.bodies[handle].is_dynamic());
            let matrix = scene.world_matrix(entity.id)
                * glam::Mat4::from_translation(Vec3::from(collider.offset));
            let (scale, rotation, position) = convert::split(matrix);
            let mesh = entity.mesh.and_then(|kind| geometry.mesh(kind));
            let builder = match shape_builder(&collider, scale, mesh, dynamic) {
                Ok(builder) => builder,
                Err(error) => {
                    log.push(format!("Collider on {} is ignored: {error}", entity.name));
                    continue;
                }
            };
            let mut builder = builder
                .friction(collider.friction)
                .restitution(collider.restitution)
                .sensor(collider.sensor)
                .collision_groups(rp::InteractionGroups::new(
                    rp::Group::from_bits_retain(collider.layers),
                    rp::Group::from_bits_retain(collider.mask),
                    rp::InteractionTestMode::And,
                ))
                .active_events(rp::ActiveEvents::COLLISION_EVENTS)
                .user_data(entity.id.into());
            if collider.sensor {
                // Let static triggers see kinematic characters too.
                builder = builder.active_collision_types(rp::ActiveCollisionTypes::all());
            }
            let handle = match owner {
                Some((_, body)) => {
                    let (body_position, body_rotation) =
                        from_pose(self.world.bodies[body].position());
                    let inverse = body_rotation.inverse();
                    let relative = pose(inverse * (position - body_position), inverse * rotation);
                    self.world
                        .insert_collider(builder.position(relative), Some(body))
                }
                None => self
                    .world
                    .insert_collider(builder.position(pose(position, rotation)), None),
            };
            self.colliders.insert(handle, entity.id);
        }
    }

    /// Spread each dynamic body's mass over its colliders by volume.
    fn distribute_mass(&mut self, scene: &Scene) {
        for link in &self.links {
            if link.kind != LinkKind::Body(BodyType::Dynamic) {
                continue;
            }
            let Some(Ok(body)) = scene
                .entity(link.entity)
                .and_then(|entity| entity.component::<data::RigidBody>(data::RIGIDBODY))
            else {
                continue;
            };
            let handles = self.world.bodies[link.handle].colliders().to_vec();
            let volume: f32 = handles
                .iter()
                .map(|handle| self.world.colliders[*handle].volume())
                .sum();
            if volume > 1e-9 {
                for handle in handles {
                    self.world.colliders[handle].set_density(body.mass / volume);
                }
            } else {
                // No collider: a solid ball of the given mass, so it still integrates sanely.
                let props = rp::MassProperties::from_ball(1.0, 0.5);
                let factor = body.mass / props.mass().max(1e-9);
                let props = rp::MassProperties::from_ball(factor, 0.5);
                self.world.bodies[link.handle].set_additional_mass_properties(props, true);
            }
            // Requests can arrive before Rapier's first step processes density changes.
            self.world.bodies[link.handle]
                .recompute_mass_properties_from_colliders(&self.world.colliders);
        }
    }

    fn add_joints(&mut self, scene: &Scene, log: &mut Vec<String>) {
        for entity in &scene.entities {
            let Some(joint) = entity.component::<data::Joint>(data::JOINT) else {
                continue;
            };
            let joint = match joint.and_then(|j| data::Checked::check(&j).map(|()| j)) {
                Ok(joint) => joint,
                Err(error) => {
                    log.push(format!("Joint on {} is ignored: {error}", entity.name));
                    continue;
                }
            };
            let Some((_, body1)) = self.owner(scene, entity.id) else {
                log.push(format!(
                    "Joint on {} is ignored: it has no rigid body",
                    entity.name
                ));
                continue;
            };
            let body2 = if joint.target == 0 {
                self.world_anchor
            } else if scene.entity(joint.target).is_none() {
                log.push(format!(
                    "Joint on {} is ignored: entity {} does not exist",
                    entity.name, joint.target
                ));
                continue;
            } else {
                self.owner(scene, joint.target)
                    .map_or(self.world_anchor, |(_, handle)| handle)
            };
            if body1 == body2 {
                log.push(format!(
                    "Joint on {} is ignored: both ends are the same body",
                    entity.name
                ));
                continue;
            }
            let (_, rotation, _) = world_parts(scene, entity.id);
            let anchor = scene
                .world_matrix(entity.id)
                .transform_point3(Vec3::from(joint.anchor));
            let axis = (rotation * Vec3::from(joint.axis)).normalize();
            let basis = Quat::from_rotation_arc(Vec3::X, axis);
            let frame = |handle: rp::RigidBodyHandle| {
                let (position, rotation) = from_pose(self.world.bodies[handle].position());
                let inverse = rotation.inverse();
                pose(inverse * (anchor - position), inverse * basis)
            };
            // Rapier measures body 2 relative to body 1. Drive the component owner
            // along the authored axis relative to its target.
            let builder = joint_builder(&joint)
                .local_frame1(frame(body2))
                .local_frame2(frame(body1));
            self.world
                .impulse_joints
                .insert(body2, body1, builder, true);
        }
    }

    /// Whether the physics components changed since the world was built.
    pub fn is_stale(&self, scene: &Scene) -> bool {
        if self.terrain.as_ref().map(std::sync::Arc::as_ptr)
            != scene.terrain.as_ref().map(std::sync::Arc::as_ptr)
        {
            return true;
        }
        let mut stored = self.signature.iter();
        for entity in scene
            .entities
            .iter()
            .filter(|e| KEYS.iter().any(|key| e.has_component(key)))
        {
            let Some((id, parent, values)) = stored.next() else {
                return true;
            };
            if entity.id != *id
                || entity.parent != *parent
                || KEYS
                    .iter()
                    .zip(values)
                    .any(|(key, value)| entity.components.get(*key) != value.as_ref())
            {
                return true;
            }
        }
        stored.next().is_some()
    }

    /// Velocities and character state to carry over a rebuild.
    pub fn carry_over(&self, next: &mut Sim) {
        for (entity, handle) in &self.bodies {
            let (Some(old), Some(new)) = (
                self.world.bodies.get(*handle),
                next.bodies
                    .get(entity)
                    .and_then(|h| next.world.bodies.get_mut(*h)),
            ) else {
                continue;
            };
            if new.is_dynamic() {
                new.set_linvel(old.linvel(), true);
                new.set_angvel(old.angvel(), true);
            }
        }
        for character in &mut next.characters {
            if let Some(old) = self
                .characters
                .iter()
                .find(|c| c.entity == character.entity)
            {
                let built_position = character.position;
                character.carry_over(old);
                if character.position != built_position {
                    // Resize instantly, without interpolating from the old centre or
                    // giving the kinematic body an artificial vertical velocity.
                    Self::place_character(&mut next.world, &mut next.links, character);
                }
            }
        }
        next.accumulator = self.accumulator;
    }

    /// Handle physics requests and return the ones meant for other systems.
    pub fn handle_requests(&mut self, scene: &mut Scene, requests: &mut Vec<Request>) {
        requests.retain(|request| match *request {
            Request::ApplyImpulse { entity, impulse } => {
                !self.impulse(scene, entity, impulse, false)
            }
            Request::SetVelocity { entity, velocity } => {
                !self.impulse(scene, entity, velocity, true)
            }
            Request::Teleport { entity, position } => {
                self.teleport(scene, entity, position);
                false
            }
            _ => true,
        });
    }

    fn impulse(&mut self, scene: &Scene, entity: u32, value: Vec3, set: bool) -> bool {
        if !value.is_finite() {
            return true;
        }
        if let Some(character) = self.characters.iter_mut().find(|c| c.entity == entity) {
            if set {
                character.set_velocity(value);
            } else {
                character.apply_impulse(value);
            }
            return true;
        }
        let Some((_, handle)) = self.owner(scene, entity) else {
            return false;
        };
        let body = &mut self.world.bodies[handle];
        if !body.is_dynamic() {
            return true;
        }
        if set {
            body.set_linvel(to_rapier(value), true);
        } else {
            body.apply_impulse(to_rapier(value), true);
        }
        true
    }

    fn teleport(&mut self, scene: &mut Scene, entity: u32, position: Vec3) {
        if !position.is_finite() {
            return;
        }
        if let Some(handle) = self.bodies.get(&entity).copied() {
            let position =
                if let Some(character) = self.characters.iter_mut().find(|c| c.entity == entity) {
                    character.teleport(position);
                    character.position
                } else {
                    position
                };
            let body = &mut self.world.bodies[handle];
            body.set_translation(to_rapier(position), true);
            if body.is_kinematic() {
                body.set_next_kinematic_translation(to_rapier(position));
            }
            let rotation = rot_from_rapier(*body.rotation());
            if let Some(link) = self.links.iter_mut().find(|link| link.entity == entity) {
                let pose = (position, rotation);
                (link.prev, link.curr, link.from) = (pose, pose, pose);
            }
        } else if let Some((&handle, _)) = self.colliders.iter().find(|(_, id)| **id == entity) {
            // A standalone collider or compound child has no body of its own.
            let (_, _, old) = world_parts(scene, entity);
            let delta = position - old;
            let collider = &mut self.world.colliders[handle];
            if let Some(parent) = collider.parent() {
                let (_, rotation, _) =
                    world_parts(scene, self.world.bodies[parent].user_data as u32);
                if let Some(relative) = collider.position_wrt_parent().copied() {
                    collider.set_translation_wrt_parent(
                        relative.translation + to_rapier(rotation.inverse() * delta),
                    );
                }
            } else {
                collider.set_translation(collider.translation() + to_rapier(delta));
            }
        }
        convert::set_world_position(scene, entity, position);
    }

    fn place_character(
        world: &mut rp::PhysicsWorld,
        links: &mut [Link],
        character: &CharacterState,
    ) {
        let body = &mut world.bodies[character.handle];
        body.set_translation(to_rapier(character.position), true);
        body.set_next_kinematic_translation(to_rapier(character.position));
        if let Some(link) = links.iter_mut().find(|l| l.handle == character.handle) {
            link.prev.0 = character.position;
            link.curr.0 = character.position;
            link.from.0 = character.position;
        }
    }

    fn refresh_queries(&mut self) {
        let world = &mut self.world;
        // Casts precede Rapier's step. Include newly built colliders and any
        // solids teleported in the same request batch as the character.
        world
            .bodies
            .propagate_modified_body_positions_to_colliders(&mut world.colliders);
        for (handle, collider) in world.colliders.iter() {
            world.broad_phase.set_aabb(
                &world.integration_parameters,
                handle,
                collider.compute_aabb(),
            );
        }
    }

    fn prepare_characters(&mut self) {
        if !self.characters.iter().any(|c| c.placement_pending) {
            return;
        }
        self.refresh_queries();
        let world = &mut self.world;
        for character in &mut self.characters {
            if !character.placement_pending {
                continue;
            }
            character.placement_pending = false;
            if let Some(position) = character.recover_placement(world) {
                character.position = position;
                Self::place_character(world, &mut self.links, character);
                // Subsequent character queries must see this capsule at its new centre.
                for &handle in world.bodies[character.handle].colliders() {
                    let collider = &mut world.colliders[handle];
                    collider.set_translation(to_rapier(position));
                    world.broad_phase.set_aabb(
                        &world.integration_parameters,
                        handle,
                        collider.compute_aabb(),
                    );
                }
            }
        }
    }

    /// Advance by a frame's worth of fixed steps and write interpolated poses to the scene.
    pub fn update(&mut self, scene: &mut Scene, input: &Input, dt: f32, events: &mut Vec<Event>) {
        self.prepare_characters();
        if let Some(player) = self.characters.first_mut() {
            player.read_input(input);
        }
        let targets: Vec<(usize, (Vec3, Quat))> = self
            .links
            .iter()
            .enumerate()
            .filter(|(_, link)| link.kind == LinkKind::Body(BodyType::Kinematic))
            .map(|(index, link)| {
                let (_, rotation, position) = world_parts(scene, link.entity);
                (index, (position, rotation))
            })
            .collect();
        self.accumulator += dt.max(0.0);
        let steps = ((self.accumulator / STEP) as u32).min(MAX_STEPS);
        if steps == MAX_STEPS {
            self.accumulator = self.accumulator.min(STEP * MAX_STEPS as f32);
        }
        let started = std::time::Instant::now();
        for step in 0..steps {
            let t = (step + 1) as f32 / steps as f32;
            for &(index, (position, rotation)) in &targets {
                let link = &self.links[index];
                let position = link.from.0.lerp(position, t);
                let rotation = link.from.1.slerp(rotation, t);
                self.world.bodies[link.handle]
                    .set_next_kinematic_position(pose(position, rotation));
            }
            for character in &mut self.characters {
                let feet = character.feet();
                let bushes = self.terrain.as_ref().map_or(0.0, |terrain| {
                    if (terrain.height(feet.x, feet.z) - feet.y).abs() > 0.6 {
                        return 0.0;
                    }
                    // The standard bush layer plants 0.06 instances per square metre.
                    let density = terrain.vegetation.density_at(
                        terrain,
                        feet.x,
                        feet.z,
                        crate::vegetation::ScatterKind::Bush,
                    );
                    (density / 0.06).clamp(0.0, 1.0)
                });
                character::step(&mut self.world, character, STEP, GRAVITY, bushes);
            }
            for link in &mut self.links {
                link.prev = link.curr;
            }
            self.world.step_with_events(&(), &self.collector);
            for link in &mut self.links {
                if let Some(body) = self.world.bodies.get(link.handle) {
                    link.curr = from_pose(body.position());
                }
            }
            self.publish_collisions(events);
            self.accumulator -= STEP;
        }
        self.last_steps = steps;
        self.last_step_seconds = started.elapsed().as_secs_f64();
        if steps > 0 {
            for &(index, target) in &targets {
                self.links[index].from = target;
            }
        }
        let alpha = (self.accumulator / STEP).clamp(0.0, 1.0);
        self.write_back(scene, alpha);
        self.collect_interactors();
    }

    fn publish_collisions(&mut self, events: &mut Vec<Event>) {
        while let Ok(event) = self.collisions.try_recv() {
            let (first, second, started) = match event {
                rp::CollisionEvent::Started(a, b, _) => (a, b, true),
                rp::CollisionEvent::Stopped(a, b, _) => (a, b, false),
            };
            let (Some(&a), Some(&b)) = (self.colliders.get(&first), self.colliders.get(&second))
            else {
                continue;
            };
            let sensor = |handle| {
                self.world
                    .colliders
                    .get(handle)
                    .is_some_and(|c| c.is_sensor())
            };
            let trigger = if sensor(first) {
                Some((a, b))
            } else if sensor(second) {
                Some((b, a))
            } else {
                None
            };
            events.push(match (trigger, started) {
                (Some((trigger, other)), true) => Event::TriggerEntered { trigger, other },
                (Some((trigger, other)), false) => Event::TriggerExited { trigger, other },
                (None, true) => Event::CollisionStarted { a, b },
                (None, false) => Event::CollisionEnded { a, b },
            });
        }
    }

    /// Write interpolated poses of dynamic bodies and characters, parents first.
    pub fn write_back(&mut self, scene: &mut Scene, alpha: f32) {
        for link in &mut self.links {
            let anchor = match link.kind {
                LinkKind::Character(index) => self.characters[index].anchor,
                LinkKind::Body(BodyType::Dynamic) => 0.0,
                _ => continue,
            };
            let position = link.prev.0.lerp(link.curr.0, alpha) - Vec3::Y * anchor;
            let rotation = link.prev.1.slerp(link.curr.1, alpha).normalize();
            if !link.has_parent && link.written == Some((position, rotation)) {
                continue;
            }
            link.written = Some((position, rotation));
            convert::set_world_pose(scene, link.entity, position, rotation);
        }
    }

    fn collect_interactors(&mut self) {
        self.interactors.clear();
        for link in &self.links {
            let Some(body) = self.world.bodies.get(link.handle) else {
                continue;
            };
            let moving = match link.kind {
                LinkKind::Character(_) => false,
                LinkKind::Body(BodyType::Fixed) => false,
                LinkKind::Body(BodyType::Dynamic) => {
                    !body.is_sleeping() && from_rapier(body.linvel()).length() > INTERACTOR_SPEED
                }
                LinkKind::Body(BodyType::Kinematic) => {
                    link.prev.0.distance(link.curr.0) > INTERACTOR_SPEED * STEP
                }
            };
            if !moving {
                continue;
            }
            let mut bounds: Option<rp::Aabb> = None;
            for handle in body.colliders() {
                let aabb = self.world.colliders[*handle].compute_aabb();
                bounds = Some(bounds.map_or(aabb, |b| b.merged(&aabb)));
            }
            if let Some(bounds) = bounds {
                let (min, max) = (from_rapier(bounds.mins), from_rapier(bounds.maxs));
                let center = (min + max) * 0.5;
                let radius = ((max.x - min.x).max(max.z - min.z) * 0.5).max(0.05);
                self.interactors
                    .push((Vec3::new(center.x, min.y, center.z), radius));
            }
        }
        for character in &self.characters {
            self.interactors
                .push((character.feet(), character.data.radius));
        }
    }

    #[cfg(test)]
    pub fn body_of(&self, entity: u32) -> Option<&rp::RigidBody> {
        self.bodies
            .get(&entity)
            .and_then(|h| self.world.bodies.get(*h))
    }
}

fn signature(scene: &Scene) -> Vec<Signature> {
    scene
        .entities
        .iter()
        .filter(|entity| KEYS.iter().any(|key| entity.has_component(key)))
        .map(|entity| {
            (
                entity.id,
                entity.parent,
                KEYS.map(|key| entity.components.get(key).cloned()),
            )
        })
        .collect()
}

/// A collider shape at the given world scale. `dynamic` replaces a triangle mesh with its
/// convex hull, since triangle meshes have no volume and can't be simulated.
pub fn shape_builder(
    collider: &data::Collider,
    scale: Vec3,
    mesh: Option<&crate::geometry::Mesh>,
    dynamic: bool,
) -> Result<rp::ColliderBuilder, String> {
    let scale = scale.abs().max(Vec3::splat(1e-4));
    Ok(match collider.shape {
        Shape::Box => {
            let half = Vec3::from(collider.size) * scale * 0.5;
            rp::ColliderBuilder::cuboid(half.x, half.y, half.z)
        }
        Shape::Sphere => rp::ColliderBuilder::ball(collider.radius * scale.max_element()),
        Shape::Capsule => {
            let (radius, half) = capsule_dimensions(collider, scale);
            rp::ColliderBuilder::capsule_y(half, radius)
        }
        Shape::Mesh | Shape::ConvexHull => {
            let mesh = mesh.ok_or("the object has no mesh")?;
            let points: Vec<rp::Vector> = mesh
                .vertices
                .iter()
                .map(|vertex| to_rapier(Vec3::from(vertex.position) * scale))
                .collect();
            if points.len() < 4 {
                return Err("the mesh has too few vertices".into());
            }
            if collider.shape == Shape::ConvexHull || dynamic {
                rp::ColliderBuilder::convex_hull(&points).ok_or("the mesh has no volume")?
            } else {
                let triangles: Vec<[u32; 3]> = mesh.indices.as_chunks::<3>().0.to_vec();
                let flags = rp::TriMeshFlags::FIX_INTERNAL_EDGES
                    | rp::TriMeshFlags::DELETE_DEGENERATE_TRIANGLES
                    | rp::TriMeshFlags::DELETE_DUPLICATE_TRIANGLES;
                rp::ColliderBuilder::trimesh_with_flags(points.clone(), triangles.clone(), flags)
                    .or_else(|_| rp::ColliderBuilder::trimesh(points, triangles))
                    .map_err(|error| format!("bad triangle mesh: {error}"))?
            }
        }
    })
}

/// Capsule radius and half segment length at a world scale.
pub fn capsule_dimensions(collider: &data::Collider, scale: Vec3) -> (f32, f32) {
    let radius = collider.radius * scale.x.abs().max(scale.z.abs());
    let half = (collider.height * scale.y.abs() * 0.5 - radius).max(0.0);
    (radius, half)
}

fn joint_builder(joint: &data::Joint) -> rp::GenericJointBuilder {
    let mask = match joint.kind {
        JointKind::Fixed => rp::JointAxesMask::LOCKED_FIXED_AXES,
        JointKind::Revolute => rp::JointAxesMask::LOCKED_REVOLUTE_AXES,
        JointKind::Prismatic => rp::JointAxesMask::LOCKED_PRISMATIC_AXES,
        JointKind::Spherical => rp::JointAxesMask::LOCKED_SPHERICAL_AXES,
    };
    let mut builder = rp::GenericJointBuilder::new(mask).contacts_enabled(joint.collide_connected);
    let (axis, unit) = match joint.kind {
        JointKind::Prismatic => (rp::JointAxis::LinX, 1.0),
        _ => (rp::JointAxis::AngX, std::f32::consts::PI / 180.0),
    };
    if joint.limits_enabled && joint.kind.has_limits() {
        let limits = joint.limits.map(|limit| limit * unit);
        builder = match joint.kind {
            JointKind::Spherical => builder
                .limits(rp::JointAxis::AngX, limits)
                .limits(rp::JointAxis::AngY, limits)
                .limits(rp::JointAxis::AngZ, limits),
            _ => builder.limits(axis, limits),
        };
    }
    if joint.kind.has_motor() {
        let target = joint.motor_target * unit;
        builder = match joint.motor {
            Motor::Off => builder,
            Motor::Velocity => builder.motor_velocity(axis, target, joint.motor_damping),
            Motor::Position => {
                builder.motor_position(axis, target, joint.motor_stiffness, joint.motor_damping)
            }
        };
        if joint.motor != Motor::Off && joint.motor_max_force > 0.0 {
            builder = builder.motor_max_force(axis, joint.motor_max_force);
        }
    }
    builder
}
