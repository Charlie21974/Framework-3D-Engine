//! Kinematic character controller: WASD movement, sprint, jumping and gravity, slope and step
//! handling from rapier's `KinematicCharacterController`, and a first or third person camera.

use glam::{Quat, Vec3};
use rapier3d::{control as rc, prelude as rp};

use super::{
    components::{CameraMode, Character},
    convert::{from_rapier, to_rapier},
};
use crate::{camera::Camera, runtime::Input};

/// Mass used to push dynamic bodies and to turn impulses into velocity.
pub const MASS: f32 = 80.0;
const PITCH_LIMIT: f32 = 1.45;
/// Degrees per second turned by the arrow keys.
const KEY_TURN: f32 = 120.0;

pub struct CharacterState {
    pub entity: u32,
    pub handle: rp::RigidBodyHandle,
    pub data: Character,
    /// Capsule center.
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub vertical: f32,
    /// Horizontal velocity from impulses, decaying over time.
    pub push: Vec3,
    pub grounded: bool,
    /// Controls read from the latest frame (only the player character gets input).
    wish: Vec3,
    sprint: bool,
    jump: bool,
    turn: f32,
}

impl CharacterState {
    pub fn new(entity: u32, data: Character, position: Vec3, rotation: Quat) -> Self {
        let forward = rotation * Vec3::NEG_Z;
        let yaw = if forward.x.abs() + forward.z.abs() > 1e-4 {
            (-forward.x).atan2(-forward.z)
        } else {
            0.0
        };
        Self {
            entity,
            handle: rp::RigidBodyHandle::invalid(),
            data,
            position,
            yaw,
            pitch: -0.15,
            vertical: 0.0,
            push: Vec3::ZERO,
            grounded: false,
            wish: Vec3::ZERO,
            sprint: false,
            jump: false,
            turn: 0.0,
        }
    }

    /// The body faces along the look direction (local -Z).
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    pub fn collider(&self) -> rp::ColliderBuilder {
        let half = (self.data.height * 0.5 - self.data.radius).max(0.0);
        rp::ColliderBuilder::capsule_y(half, self.data.radius)
            .active_events(rp::ActiveEvents::COLLISION_EVENTS)
            .user_data(self.entity.into())
    }

    pub fn feet(&self) -> Vec3 {
        self.position - Vec3::Y * (self.data.height * 0.5)
    }

    pub fn carry_over(&mut self, old: &Self) {
        self.yaw = old.yaw;
        self.pitch = old.pitch;
        self.vertical = old.vertical;
        self.push = old.push;
        self.grounded = old.grounded;
    }

    pub fn set_velocity(&mut self, velocity: Vec3) {
        self.vertical = velocity.y;
        self.push = velocity.with_y(0.0);
    }

    pub fn apply_impulse(&mut self, impulse: Vec3) {
        let velocity = impulse / MASS;
        self.vertical += velocity.y;
        self.push += velocity.with_y(0.0);
    }

    pub fn teleport(&mut self, position: Vec3) {
        self.position = position;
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
        let pitch_keys = input.axis("arrowdown", "arrowup");
        self.pitch = (self.pitch + pitch_keys * 0.02).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.wish = Vec3::new(input.axis("a", "d"), 0.0, input.axis("s", "w"));
        self.sprint = input.held("shift");
        if input.pressed("space") {
            self.jump = true;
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
            offset: rc::CharacterLength::Absolute(0.02),
            slide: true,
            autostep: (self.data.step_height > 0.0).then_some(rc::CharacterAutostep {
                max_height: rc::CharacterLength::Absolute(self.data.step_height),
                min_width: rc::CharacterLength::Absolute(self.data.radius * 0.5),
                include_dynamic_bodies: false,
            }),
            max_slope_climb_angle: slope,
            min_slope_slide_angle: slope,
            snap_to_ground: Some(rc::CharacterLength::Absolute(0.2)),
            ..Default::default()
        }
    }

    /// Place the camera at the eyes, or behind and above the head without passing through
    /// walls.
    pub fn camera(&self, world: &rp::PhysicsWorld, position: Vec3) -> Camera {
        let eye = position + Vec3::Y * (self.data.eye_height - self.data.height * 0.5);
        let look = Vec3::new(
            -self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        );
        match self.data.camera {
            CameraMode::FirstPerson => Camera::look_at(eye, eye + look),
            CameraMode::ThirdPerson => {
                let back = -look;
                let mut distance = self.data.camera_distance;
                let filter = rp::QueryFilter::default()
                    .exclude_rigid_body(self.handle)
                    .exclude_sensors();
                let ray = rp::Ray::new(to_rapier(eye), to_rapier(back));
                if let Some((_, hit)) = world
                    .query_pipeline_with_filter(filter)
                    .cast_ray(&ray, distance, true)
                {
                    distance = (hit - 0.2).max(0.3);
                }
                Camera::look_at(eye + back * distance, eye)
            }
        }
    }
}

/// Move one character by one fixed step.
pub fn step(world: &mut rp::PhysicsWorld, state: &mut CharacterState, dt: f32, gravity: f32) {
    state.yaw += state.turn * KEY_TURN.to_radians() * dt;
    let forward = state.forward();
    let right = Vec3::new(-forward.z, 0.0, forward.x);
    let mut speed = state.data.speed;
    if state.sprint {
        speed *= state.data.sprint;
    }
    let wish = (right * state.wish.x + forward * state.wish.z).normalize_or_zero() * speed;
    if state.jump && state.grounded && state.data.jump_height > 0.0 {
        state.vertical = (2.0 * gravity * state.data.jump_height).sqrt();
        state.grounded = false;
    }
    state.jump = false;
    state.vertical -= gravity * dt;
    let desired = (wish + state.push + Vec3::Y * state.vertical) * dt;

    let controller = state.controller();
    let shape = rp::SharedShape::capsule_y(
        (state.data.height * 0.5 - state.data.radius).max(0.0),
        state.data.radius,
    );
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
    state.grounded = movement.grounded;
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
