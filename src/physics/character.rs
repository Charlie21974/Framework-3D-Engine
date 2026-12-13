//! Kinematic character controller: WASD movement, sprint, jumping and gravity, slope and step
//! handling from rapier's `KinematicCharacterController`, and a first or third person camera.

use glam::{Quat, Vec3};
use rapier3d::{control as rc, prelude as rp};

use super::{
    components::{CameraMode, Character},
    convert::{from_rapier, to_rapier},
};
use crate::{camera::Camera, geometry::Geometry, runtime::Input, scene::Scene};

/// Signed distance from the entity origin to the capsule centre. Imported models
/// often have a mesh-less root and place their geometry on nested parts.
pub fn mesh_anchor(scene: &Scene, geometry: &Geometry, root: u32, height: f32) -> f32 {
    let origin = scene.world_matrix(root).w_axis.y;
    let mut bottom = f32::INFINITY;
    for entity in &scene.entities {
        let Some(kind) = entity.mesh else { continue };
        // Bound the walk even for malformed cyclic hierarchies.
        let belongs = std::iter::successors(Some(entity), |node| {
            node.parent.and_then(|id| scene.entity(id))
        })
        .take(scene.entities.len())
        .any(|node| node.id == root);
        if !belongs {
            continue;
        }
        let Some(mesh) = geometry.mesh(kind) else {
            continue;
        };
        // Only the world Y row is needed, including inherited scale and rotation.
        let y = scene.world_matrix(entity.id).row(1);
        for vertex in &mesh.vertices {
            let point = Vec3::from(vertex.position);
            bottom = bottom.min(y.truncate().dot(point) + (y.w - origin));
        }
    }
    if bottom.is_finite() {
        bottom + height * 0.5
    } else {
        0.0
    }
}

/// Mass used to push dynamic bodies and to turn impulses into velocity.
pub const MASS: f32 = 80.0;
const PITCH_LIMIT: f32 = 1.45;
/// Degrees per second turned by the arrow keys.
const KEY_TURN: f32 = 120.0;
const COYOTE: f32 = 0.10;
const BUFFER: f32 = 0.12;
// Follow short descents independently of the maximum climbable obstacle.
const GROUND_SNAP: f32 = 0.17;
const OFFSET: f32 = 0.02;

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Follow {
    pivot: Vec3,
    velocity: Vec3,
    distance: f32,
}

fn accelerate(current: Vec3, target: Vec3, grounded: bool, dt: f32) -> Vec3 {
    let rate = if !grounded {
        10.0
    } else if target == Vec3::ZERO {
        44.0
    } else {
        68.0
    };
    current + (target - current).clamp_length_max(rate * dt)
}

pub struct CharacterState {
    pub entity: u32,
    pub handle: rp::RigidBodyHandle,
    pub data: Character,
    /// Capsule center.
    pub position: Vec3,
    /// World Y offset from the scene origin of this entity to its capsule centre.
    pub anchor: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub vertical: f32,
    /// Horizontal velocity from impulses, decaying over time.
    pub push: Vec3,
    pub grounded: bool,
    pub placement_pending: bool,
    /// Controls read from the latest frame (only the player character gets input).
    wish: Vec3,
    sprint: bool,
    pub(super) velocity: Vec3,
    facing: f32,
    grace: f32,
    buffer: f32,
    follow: Option<Follow>,
    tilt: f32,
    turn: f32,
}

/// Persistent movement and camera state. Handles, controller tuning and the
/// mesh anchor belong to the newly built scene. Input is sampled next frame.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct CharacterSnapshot {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    facing: f32,
    velocity: Vec3,
    vertical: f32,
    push: Vec3,
    grounded: bool,
    grace: f32,
    buffer: f32,
    placement_pending: bool,
    follow: Option<Follow>,
    camera_distance: f32,
}

impl CharacterState {
    pub(super) fn snapshot(&self) -> CharacterSnapshot {
        CharacterSnapshot {
            position: self.position,
            yaw: self.yaw,
            pitch: self.pitch,
            facing: self.facing,
            velocity: self.velocity,
            vertical: self.vertical,
            push: self.push,
            grounded: self.grounded,
            grace: self.grace,
            buffer: self.buffer,
            placement_pending: self.placement_pending,
            follow: self.follow,
            camera_distance: self.data.camera_distance,
        }
    }

    pub(super) fn restore(&mut self, s: &CharacterSnapshot) {
        self.position = s.position;
        self.yaw = s.yaw;
        self.pitch = s.pitch;
        self.facing = s.facing;
        self.velocity = s.velocity;
        self.vertical = s.vertical;
        self.push = s.push;
        self.grounded = s.grounded;
        self.grace = s.grace;
        self.buffer = s.buffer;
        self.placement_pending = s.placement_pending;
        self.follow = s.follow;
        self.data.camera_distance = s.camera_distance;
    }

    pub fn new(entity: u32, data: Character, position: Vec3, rotation: Quat, anchor: f32) -> Self {
        let forward = rotation * Vec3::NEG_Z;
        let yaw = if forward.x.abs() + forward.z.abs() > 1e-4 {
            (-forward.x).atan2(-forward.z)
        } else {
            0.0
        };
        Self {
            entity,
            handle: rp::RigidBodyHandle::invalid(),
            pitch: match data.camera {
                CameraMode::FirstPerson => -0.15,
                CameraMode::ThirdPerson => -0.22,
            },
            data,
            position: position + Vec3::Y * anchor,
            anchor,
            yaw,
            vertical: 0.0,
            push: Vec3::ZERO,
            grounded: false,
            placement_pending: true,
            wish: Vec3::ZERO,
            sprint: false,
            velocity: Vec3::ZERO,
            facing: yaw,
            grace: 0.0,
            buffer: 0.0,
            follow: None,
            tilt: 0.0,
            turn: 0.0,
        }
    }

    /// Third-person orbit is independent of the body's heading.
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(match self.data.camera {
            CameraMode::FirstPerson => self.yaw,
            CameraMode::ThirdPerson => self.facing,
        })
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    fn shape(&self) -> rp::SharedShape {
        let half = (self.data.height * 0.5 - self.data.radius).max(0.0);
        rp::SharedShape::capsule_y(half, self.data.radius)
    }

    pub fn collider(&self) -> rp::ColliderBuilder {
        rp::ColliderBuilder::new(self.shape())
            .active_events(rp::ActiveEvents::COLLISION_EVENTS)
            .user_data(self.entity.into())
    }

    /// Lift an embedded spawn or teleport without snapping airborne characters down.
    pub fn recover_placement(&self, world: &rp::PhysicsWorld) -> Option<Vec3> {
        let shape = self.shape();
        let filter = rp::QueryFilter::default()
            .exclude_rigid_body(self.handle)
            .exclude_sensors();
        let queries = world.query_pipeline_with_filter(filter);
        let pose = super::convert::pose(self.position, Quat::IDENTITY);
        // Parry supports capsule/heightfield contacts but not their intersection test.
        let overlaps = |at| {
            let bounds = shape.compute_aabb(&at);
            let capsule = shape.as_ref();
            queries
                .intersect_aabb_conservative(bounds)
                .filter(move |(_, collider)| {
                    let contact = rapier3d::parry::query::contact(
                        &at,
                        capsule,
                        collider.position(),
                        collider.shape(),
                        0.0,
                    );
                    matches!(contact, Ok(Some(contact)) if contact.dist < 0.0)
                })
        };
        // A roof may intersect the raised cast origin. Only cast against solids
        // already touching the lower part of the original capsule.
        let supports: Vec<_> = overlaps(pose)
            .filter(|(_, collider)| collider.compute_aabb().mins.y <= self.position.y)
            .map(|(handle, _)| handle)
            .collect();
        if supports.is_empty() {
            return None;
        }
        let height = self.data.height;
        let raised = self.position + Vec3::Y * height;
        let support = |handle, _: &rp::Collider| supports.contains(&handle);
        let (_, hit) = world
            .query_pipeline_with_filter(filter.predicate(&support))
            .cast_shape(
                &super::convert::pose(raised, Quat::IDENTITY),
                -rp::Vector::Y,
                shape.as_ref(),
                rapier3d::parry::query::ShapeCastOptions::with_max_time_of_impact(
                    height + self.data.step_height + OFFSET,
                ),
            )?;
        let lift = height - hit.time_of_impact + OFFSET;
        if lift <= 0.0 || lift > height || hit.normal1.y <= 0.0 {
            return None;
        }
        let result = self.position + Vec3::Y * lift;
        let corrected = super::convert::pose(result, Quat::IDENTITY);
        overlaps(corrected).next().is_none().then_some(result)
    }

    pub fn feet(&self) -> Vec3 {
        self.position - Vec3::Y * (self.data.height * 0.5)
    }

    pub fn carry_over(&mut self, old: &Self) {
        // The new anchor already includes the new height for a model. Start
        // from the previous feet to avoid applying the height change twice.
        if self.data.height != old.data.height || self.anchor != old.anchor {
            self.position.y = old.feet().y + self.data.height * 0.5;
        }
        self.yaw = old.yaw;
        self.pitch = old.pitch;
        self.vertical = old.vertical;
        self.push = old.push;
        self.grounded = old.grounded;
        self.facing = old.facing;
        self.velocity = old.velocity;
        self.grace = old.grace;
        self.buffer = old.buffer;
        self.follow = old.follow;
    }

    pub fn set_velocity(&mut self, velocity: Vec3) {
        self.velocity = Vec3::ZERO;
        self.vertical = velocity.y;
        self.push = velocity.with_y(0.0);
    }

    pub fn apply_impulse(&mut self, impulse: Vec3) {
        let velocity = impulse / MASS;
        self.vertical += velocity.y;
        self.push += velocity.with_y(0.0);
    }

    pub fn teleport(&mut self, position: Vec3) {
        self.placement_pending = true;
        self.follow = None;
        self.grounded = false;
        self.grace = 0.0;
        self.buffer = 0.0;
        self.velocity = Vec3::ZERO;
        self.position = position + Vec3::Y * self.anchor;
        self.vertical = 0.0;
        self.push = Vec3::ZERO;
    }

    /// Mouse look (while the right button is held) and arrow keys turn immediately; movement
    /// and jumping are applied by the next fixed steps.
    pub fn read_input(&mut self, input: &Input) {
        if input.mouse_buttons[1] {
            let sensitivity = self.data.look_sensitivity.to_radians();
            self.yaw -= input.mouse_delta.x * sensitivity;
            self.pitch =
                (self.pitch - input.mouse_delta.y * sensitivity).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }
        self.turn = input.axis("arrowright", "arrowleft");
        self.tilt = input.axis("arrowdown", "arrowup");
        self.wish = Vec3::new(input.axis("a", "d"), 0.0, input.axis("s", "w"));
        self.sprint = input.held("shift");
        if input.pressed("space") {
            self.buffer = BUFFER;
        }
        if input.scroll != 0.0 {
            self.data.camera_distance =
                (self.data.camera_distance * (-input.scroll * 0.002).exp()).clamp(0.8, 40.0);
        }
    }

    fn controller(&self) -> rc::KinematicCharacterController {
        let slope = self.data.slope_limit.to_radians();
        rc::KinematicCharacterController {
            up: rp::Vector::Y,
            offset: rc::CharacterLength::Absolute(OFFSET),
            slide: true,
            autostep: (self.data.step_height > 0.0).then_some(rc::CharacterAutostep {
                max_height: rc::CharacterLength::Absolute(self.data.step_height),
                min_width: rc::CharacterLength::Absolute(self.data.radius * 0.5),
                include_dynamic_bodies: false,
            }),
            max_slope_climb_angle: slope,
            min_slope_slide_angle: slope,
            snap_to_ground: (self.vertical <= 0.0)
                .then_some(rc::CharacterLength::Absolute(GROUND_SNAP)),
            ..Default::default()
        }
    }

    pub fn camera(&mut self, world: &rp::PhysicsWorld, position: Vec3, dt: f32) -> Camera {
        let eye =
            position + Vec3::Y * (self.anchor - self.data.height * 0.5 + self.data.eye_height);
        let look = Vec3::new(
            -self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        );
        match self.data.camera {
            CameraMode::FirstPerson => {
                self.follow = None;
                Camera::look_at(eye, eye + look)
            }
            CameraMode::ThirdPerson => {
                let right = self.forward().cross(Vec3::Y);
                let distance = self.data.camera_distance;
                let follow = self.follow.get_or_insert(Follow {
                    pivot: eye,
                    velocity: Vec3::ZERO,
                    distance,
                });
                // Exact critically damped spring for a stationary target over this frame.
                let dt = dt.clamp(0.0, 0.25);
                let omega = 18.0;
                let decay = (-omega * dt).exp();
                let error = follow.pivot - eye;
                let delta = (follow.velocity + omega * error) * dt;
                follow.pivot = eye + (error + delta) * decay;
                follow.velocity = (follow.velocity - omega * delta) * decay;

                // Sweep the entire offset from the real eye, including spring lag and shoulder.
                // Frame the upper torso so the feet stay clear of the lower edge.
                let focus = follow.pivot - Vec3::Y * (self.data.eye_height * 0.15);
                let arm = focus - eye + right * self.data.shoulder_offset - look * distance;
                let direction = arm.normalize_or_zero();
                let length = arm.length();
                let filter = rp::QueryFilter::default()
                    .exclude_rigid_body(self.handle)
                    .exclude_sensors();
                let limit = world
                    .query_pipeline_with_filter(filter)
                    .cast_shape(
                        &super::convert::pose(eye, Quat::IDENTITY),
                        to_rapier(direction),
                        &rp::Ball::new(0.18),
                        rapier3d::parry::query::ShapeCastOptions::with_max_time_of_impact(length),
                    )
                    .map_or(length, |(_, hit)| (hit.time_of_impact - 0.02).max(0.0));
                follow.distance = limit.min(limit + (follow.distance - limit) * (-5.0 * dt).exp());
                let camera = eye + direction * follow.distance;
                Camera::look_at(camera, camera + look * follow.distance.max(1.0))
            }
        }
    }

    fn update_jump(&mut self, dt: f32, gravity: f32) {
        if self.grounded && self.vertical <= 0.0 {
            self.grace = COYOTE;
        }
        if self.buffer > 0.0 && self.grace > 0.0 && self.data.jump_height > 0.0 {
            self.vertical = (2.0 * gravity * self.data.jump_height).sqrt();
            self.grounded = false;
            self.grace = 0.0;
            self.buffer = 0.0;
        }
        self.grace = (self.grace - dt).max(0.0);
        self.buffer = (self.buffer - dt).max(0.0);
    }
}

/// Move one character by one fixed step.
pub fn step(
    world: &mut rp::PhysicsWorld,
    state: &mut CharacterState,
    dt: f32,
    gravity: f32,
    bushes: f32,
) {
    state.yaw += state.turn * KEY_TURN.to_radians() * dt;
    state.pitch =
        (state.pitch + state.tilt * KEY_TURN.to_radians() * dt).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    let forward = state.forward();
    let right = Vec3::new(-forward.z, 0.0, forward.x);
    let mut speed = state.data.speed * (1.0 - bushes * (1.0 - state.data.bush_speed));
    if state.sprint {
        speed *= state.data.sprint;
    }
    let wish = (right * state.wish.x + forward * state.wish.z).normalize_or_zero() * speed;
    state.velocity = accelerate(state.velocity, wish, state.grounded, dt);
    if state.velocity.length_squared() > 0.01 {
        let angle = (-state.velocity.x).atan2(-state.velocity.z) - state.facing;
        state.facing += angle.sin().atan2(angle.cos()) * (1.0 - (-16.0 * dt).exp());
    }
    state.update_jump(dt, gravity);
    state.vertical -= gravity * dt;
    let desired = (state.velocity + state.push + Vec3::Y * state.vertical) * dt;

    let controller = state.controller();
    let shape = state.shape();
    let character_pose = super::convert::pose(state.position, Quat::IDENTITY);
    let mut collisions = Vec::new();
    let filter = rp::QueryFilter::default()
        .exclude_rigid_body(state.handle)
        .exclude_sensors();
    let movement = controller.move_shape(
        dt,
        &world.query_pipeline_with_filter(filter),
        shape.as_ref(),
        &character_pose,
        to_rapier(desired),
        |collision| collisions.push(collision),
    );
    let moved = from_rapier(movement.translation);
    state.grounded = movement.grounded && state.vertical <= 0.0;
    if state.grounded && state.vertical < 0.0 {
        state.vertical = 0.0;
    }
    if desired.y > 1e-5 && moved.y < desired.y * 0.5 {
        // Bumped a ceiling.
        state.vertical = state.vertical.min(0.0);
    }
    let decay = if state.grounded { 8.0 } else { 0.5 };
    state.push *= (-decay * dt).exp();
    state.position += moved;

    // Push the dynamic bodies the character walked into.
    let mut queries = world.broad_phase.as_query_pipeline_mut(
        world.narrow_phase.query_dispatcher(),
        &mut world.bodies,
        &mut world.colliders,
        filter,
    );
    controller.solve_character_collision_impulses(
        dt,
        &mut queries,
        shape.as_ref(),
        MASS,
        &collisions,
    );
    if let Some(body) = world.bodies.get_mut(state.handle) {
        body.set_next_kinematic_position(super::convert::pose(state.position, state.rotation()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::STEP;

    fn player() -> CharacterState {
        CharacterState::new(1, Character::default(), Vec3::ZERO, Quat::IDENTITY, 0.0)
    }

    #[test]
    fn acceleration_braking_and_air_control_are_bounded() {
        let target = Vec3::X * 4.0;
        let first = accelerate(Vec3::ZERO, target, true, STEP);
        assert!(first.x > 0.0 && first.x < target.x);
        assert!(accelerate(Vec3::ZERO, target, false, STEP).x < first.x);
        assert!(accelerate(first, Vec3::ZERO, true, STEP).x < first.x);
        assert_eq!(accelerate(first, target, true, 0.2), target);
    }

    #[test]
    fn coyote_jump_is_single_use_and_buffer_expires() {
        let mut state = player();
        state.grounded = true;
        state.update_jump(STEP, 9.81);
        state.grounded = false;
        state.buffer = BUFFER;
        state.update_jump(STEP, 9.81);
        assert!(state.vertical > 0.0);
        state.vertical = 0.0;
        state.buffer = BUFFER;
        state.update_jump(STEP, 9.81);
        assert_eq!(state.vertical, 0.0);
        state.grounded = true;
        state.update_jump(STEP, 9.81);
        assert!(state.vertical > 0.0);

        state.vertical = 0.0;
        state.buffer = BUFFER;
        state.update_jump(0.2, 9.81);
        state.grounded = true;
        state.update_jump(STEP, 9.81);
        assert_eq!(state.vertical, 0.0);
        state.grounded = false;
        state.update_jump(0.2, 9.81);
        state.buffer = BUFFER;
        state.update_jump(STEP, 9.81);
        assert_eq!(state.vertical, 0.0);
    }

    #[test]
    fn slope_limit_controls_climbing() {
        let mut world = rp::PhysicsWorld::default();
        let angle = 30_f32.to_radians();
        world
            .colliders
            .insert(rp::ColliderBuilder::cuboid(10.0, 0.1, 10.0).rotation(rp::Vector::Z * angle));
        world.step();
        let mut climb = |limit| {
            let mut state = player();
            state.data.slope_limit = limit;
            state.data.step_height = 0.0;
            state.position.y = 1.1;
            state.wish = Vec3::X;
            for _ in 0..45 {
                step(&mut world, &mut state, STEP, 9.81, 0.0);
            }
            state.position.y
        };

        assert!(climb(45.0) > 1.6);
        assert!(climb(20.0) < 1.2);
    }

    #[test]
    fn camera_sweeps_shoulder_and_recovers_gradually() {
        let mut state = player();
        state.pitch = 0.0;
        state.data.shoulder_offset = 0.5;
        let mut world = rp::PhysicsWorld::default();
        world.colliders.insert(
            rp::ColliderBuilder::cuboid(0.1, 2.0, 0.1).translation(rp::Vector::new(0.4, 0.0, 2.0)),
        );
        world.step();
        let close = state.camera(&world, Vec3::ZERO, STEP).eye();
        assert!(close.z > 1.0 && close.z < 1.9);
        let clear = rp::PhysicsWorld::default();
        let next = state.camera(&clear, Vec3::ZERO, STEP).eye();
        assert!(next.z > close.z && next.z < 3.0);
    }

    #[test]
    fn terrain_supports_capsule_and_bushes_slow_walking() {
        use crate::{
            geometry::Geometry,
            scene::{Entity, Scene},
            terrain::{Heightfield, Terrain},
            vegetation::{ScatterKind, ScatterLayer},
        };
        use glam::Vec2;
        let field = Heightfield::from_fn(
            [33, 17],
            Vec2::new(32.0, 16.0),
            Vec2::new(-16.0, -8.0),
            |p| p.x * 0.02,
        );
        let mut terrain = Terrain::new(field, 16, 1, 1);
        terrain
            .vegetation
            .scatter
            .push(ScatterLayer::new("Bush", ScatterKind::Bush));
        let mut scene = Scene::empty();
        scene.terrain = Some(std::sync::Arc::new(terrain));
        let mut entity = Entity {
            id: 1,
            ..Default::default()
        };
        entity.transform.position = Vec3::new(5.0, 1.3, 0.0);
        entity
            .components
            .insert("character_controller".into(), serde_json::json!({}));
        scene.entities.push(entity);
        let mut sim = crate::physics::world::Sim::build(&scene, &Geometry::new(), &mut Vec::new());
        let mut input = Input::default();
        for tick in 0..90 {
            if tick == 30 {
                input.held.insert("w".into());
            }
            sim.update(&mut scene, &input, STEP, &mut Vec::new());
        }
        let player = &sim.characters[0];
        assert!(player.grounded);
        assert!((player.feet().y - 0.12).abs() < 0.03, "{:?}", player.feet());
        assert!(
            (player.position.z + 2.4).abs() < 0.1,
            "{:?}",
            player.position
        );
    }
}
