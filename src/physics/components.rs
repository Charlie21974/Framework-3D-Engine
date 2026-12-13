//! Physics component data: `rigidbody`, `collider`, `joint` and `character_controller`.
//! Each type has a typed struct, validation and an inspector, registered in [`COMPONENTS`].

use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::components::ComponentInfo;

pub const RIGIDBODY: &str = "rigidbody";
pub const COLLIDER: &str = "collider";
pub const JOINT: &str = "joint";
pub const CHARACTER: &str = "character_controller";

/// Every key physics reads; a change to any of them during play rebuilds the world.
pub const KEYS: [&str; 4] = [RIGIDBODY, COLLIDER, JOINT, CHARACTER];

pub const COMPONENTS: &[ComponentInfo] = &[
    ComponentInfo {
        key: RIGIDBODY,
        label: "Rigid body",
        description: "Simulates the object with physics while playing. Dynamic bodies fall and \
                      collide, kinematic bodies follow their transform and push dynamic ones, and \
                      fixed bodies never move. Needs a collider on itself or a child.",
        default: default_value::<RigidBody>,
        validate: validate_value::<RigidBody>,
        inspector: Some(rigidbody_inspector),
    },
    ComponentInfo {
        key: COLLIDER,
        label: "Collider",
        description: "A collision shape: box, sphere, capsule, the object's mesh or its convex \
                      hull. Attaches to the nearest rigid body on itself or an ancestor; without \
                      one it is fixed level geometry. Sensors report triggers instead of colliding.",
        default: default_value::<Collider>,
        validate: validate_value::<Collider>,
        inspector: Some(collider_inspector),
    },
    ComponentInfo {
        key: JOINT,
        label: "Joint",
        description: "Connects this object's rigid body to another object (or to the world when \
                      the target is 0) with a fixed, revolute (hinge), prismatic (slider) or \
                      spherical (ball) joint, with optional limits and a motor.",
        default: default_value::<Joint>,
        validate: validate_value::<Joint>,
        inspector: Some(joint_inspector),
    },
    ComponentInfo {
        key: CHARACTER,
        label: "Character controller",
        description: "A player-controlled capsule: WASD to move, Shift to sprint, Space to jump, \
                      right mouse drag or arrow keys to look. The camera follows the first \
                      character in first or third person.",
        default: default_value::<Character>,
        validate: validate_value::<Character>,
        inspector: Some(character_inspector),
    },
];

/// Implemented by each component struct: reject values the simulation can't use.
pub trait Checked: Sized + Default + Serialize + DeserializeOwned + PartialEq + Clone {
    fn check(&self) -> Result<(), String>;
}

fn default_value<T: Checked>() -> Value {
    serde_json::to_value(T::default()).unwrap_or(Value::Null)
}

fn validate_value<T: Checked>(value: &Value) -> Result<(), String> {
    parse::<T>(value).map(drop)
}

/// Deserialize and validate component data.
pub fn parse<T: Checked>(value: &Value) -> Result<T, String> {
    let data = T::deserialize(value).map_err(|error| error.to_string())?;
    data.check()?;
    Ok(data)
}

fn finite(name: &str, values: &[f32]) -> Result<(), String> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(format!("{name} must be finite"))
    }
}

fn non_negative(name: &str, value: f32) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be zero or more"))
    }
}

fn positive(name: &str, value: f32) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be greater than zero"))
    }
}

// ---------------------------------------------------------------------------------------------
// Rigid body

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyType {
    #[default]
    Dynamic,
    Kinematic,
    Fixed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RigidBody {
    pub body: BodyType,
    /// Total mass in kilograms, spread over the body's colliders by volume.
    pub mass: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    /// Continuous collision detection, for fast, small objects.
    pub ccd: bool,
    pub can_sleep: bool,
}

impl Default for RigidBody {
    fn default() -> Self {
        Self {
            body: BodyType::Dynamic,
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.05,
            gravity_scale: 1.0,
            ccd: false,
            can_sleep: true,
        }
    }
}

impl Checked for RigidBody {
    fn check(&self) -> Result<(), String> {
        positive("mass", self.mass)?;
        non_negative("linear_damping", self.linear_damping)?;
        non_negative("angular_damping", self.angular_damping)?;
        finite("gravity_scale", &[self.gravity_scale])
    }
}

// ---------------------------------------------------------------------------------------------
// Collider

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    #[default]
    Box,
    Sphere,
    Capsule,
    /// The entity's triangle mesh. Dynamic bodies use its convex hull instead.
    Mesh,
    ConvexHull,
}

impl Shape {
    pub const ALL: [Self; 5] = [
        Self::Box,
        Self::Sphere,
        Self::Capsule,
        Self::Mesh,
        Self::ConvexHull,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Sphere => "Sphere",
            Self::Capsule => "Capsule",
            Self::Mesh => "Mesh",
            Self::ConvexHull => "Convex hull",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Collider {
    pub shape: Shape,
    /// Box size in the object's local units (the built-in cube is 1×1×1).
    pub size: [f32; 3],
    /// Sphere and capsule radius in local units (the built-in sphere has radius 0.5).
    pub radius: f32,
    /// Capsule height including both caps, in local units, along the local Y axis.
    pub height: f32,
    /// Shape center in the object's local space.
    pub offset: [f32; 3],
    pub friction: f32,
    pub restitution: f32,
    /// Report triggers instead of colliding.
    pub sensor: bool,
    /// Collision layers this collider is on (bit mask).
    pub layers: u32,
    /// Layers this collider collides with (bit mask). Both sides must agree.
    pub mask: u32,
}

impl Default for Collider {
    fn default() -> Self {
        Self {
            shape: Shape::Box,
            size: [1.0; 3],
            radius: 0.5,
            height: 1.0,
            offset: [0.0; 3],
            friction: 0.6,
            restitution: 0.0,
            sensor: false,
            layers: 1,
            mask: u32::MAX,
        }
    }
}

impl Checked for Collider {
    fn check(&self) -> Result<(), String> {
        if !self.size.iter().all(|side| side.is_finite() && *side > 0.0) {
            return Err("size must be greater than zero on every axis".into());
        }
        positive("radius", self.radius)?;
        positive("height", self.height)?;
        finite("offset", &self.offset)?;
        non_negative("friction", self.friction)?;
        if !(0.0..=1.0).contains(&self.restitution) {
            return Err("restitution must be between 0 and 1".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Joint

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Fixed,
    #[default]
    Revolute,
    Prismatic,
    Spherical,
}

impl JointKind {
    pub const ALL: [Self; 4] = [
        Self::Fixed,
        Self::Revolute,
        Self::Prismatic,
        Self::Spherical,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "Fixed",
            Self::Revolute => "Revolute (hinge)",
            Self::Prismatic => "Prismatic (slider)",
            Self::Spherical => "Spherical (ball)",
        }
    }

    pub fn has_axis(self) -> bool {
        matches!(self, Self::Revolute | Self::Prismatic)
    }

    pub fn has_limits(self) -> bool {
        self != Self::Fixed
    }

    /// Motors drive the single free axis of hinges and sliders.
    pub fn has_motor(self) -> bool {
        self.has_axis()
    }

    /// Units of limits and motor targets.
    pub fn unit(self) -> &'static str {
        if self == Self::Prismatic { " m" } else { "°" }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motor {
    #[default]
    Off,
    /// Drive towards `motor_target` per second.
    Velocity,
    /// Spring towards `motor_target`.
    Position,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Joint {
    pub kind: JointKind,
    /// The connected entity id; 0 connects to the world at the anchor.
    pub target: u32,
    /// Joint point in this object's local space.
    pub anchor: [f32; 3],
    /// Hinge or slide axis in this object's local space.
    pub axis: [f32; 3],
    pub limits_enabled: bool,
    /// Minimum and maximum: degrees for revolute and spherical (per axis), metres for prismatic.
    pub limits: [f32; 2],
    pub motor: Motor,
    /// Velocity (per second) or position target, in degrees or metres.
    pub motor_target: f32,
    pub motor_stiffness: f32,
    /// Damping, also the strength of a velocity motor.
    pub motor_damping: f32,
    /// Largest force or torque the motor may apply; 0 means unlimited.
    pub motor_max_force: f32,
    /// Let the connected bodies collide with each other.
    pub collide_connected: bool,
}

impl Default for Joint {
    fn default() -> Self {
        Self {
            kind: JointKind::Revolute,
            target: 0,
            anchor: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            limits_enabled: false,
            limits: [-45.0, 45.0],
            motor: Motor::Off,
            motor_target: 0.0,
            motor_stiffness: 10.0,
            motor_damping: 1.0,
            motor_max_force: 0.0,
            collide_connected: false,
        }
    }
}

impl Checked for Joint {
    fn check(&self) -> Result<(), String> {
        finite("anchor", &self.anchor)?;
        let axis = glam::Vec3::from(self.axis);
        if !axis.is_finite() || axis.length_squared() < 1e-8 {
            return Err("axis must be a non-zero vector".into());
        }
        finite("limits", &self.limits)?;
        if self.limits[0] > self.limits[1] {
            return Err("the lower limit must not exceed the upper limit".into());
        }
        finite("motor_target", &[self.motor_target])?;
        non_negative("motor_stiffness", self.motor_stiffness)?;
        non_negative("motor_damping", self.motor_damping)?;
        non_negative("motor_max_force", self.motor_max_force)
    }
}

// ---------------------------------------------------------------------------------------------
// Character controller

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMode {
    FirstPerson,
    #[default]
    ThirdPerson,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Character {
    /// Walking speed in metres per second.
    pub speed: f32,
    /// Speed multiplier while Shift is held.
    pub sprint: f32,
    /// Movement multiplier at full bush density.
    #[serde(default = "default_bush_speed")]
    pub bush_speed: f32,
    /// Jump apex height in metres; 0 disables jumping.
    pub jump_height: f32,
    /// Steepest walkable slope in degrees.
    pub slope_limit: f32,
    /// Tallest step climbed without jumping, in metres.
    pub step_height: f32,
    /// Capsule height including caps, in metres. Feet align with the model's bottom.
    /// Without mesh geometry the entity position is the capsule centre.
    pub height: f32,
    pub radius: f32,
    pub camera: CameraMode,
    /// Third-person distance behind the head, in metres.
    pub camera_distance: f32,
    /// Signed third-person offset to camera right, in metres.
    #[serde(default)]
    pub shoulder_offset: f32,
    /// Eye height above the feet, in metres.
    pub eye_height: f32,
    /// Degrees of turn per point of mouse movement.
    pub look_sensitivity: f32,
}

fn default_bush_speed() -> f32 {
    0.6
}

impl Default for Character {
    fn default() -> Self {
        Self {
            speed: 4.0,
            sprint: 1.8,
            bush_speed: default_bush_speed(),
            jump_height: 1.1,
            slope_limit: 45.0,
            step_height: 0.35,
            height: 1.8,
            radius: 0.35,
            camera: CameraMode::ThirdPerson,
            camera_distance: 4.5,
            shoulder_offset: 0.0,
            eye_height: 1.6,
            look_sensitivity: 0.25,
        }
    }
}

impl Checked for Character {
    fn check(&self) -> Result<(), String> {
        non_negative("speed", self.speed)?;
        positive("sprint", self.sprint)?;
        if !(0.0..=1.0).contains(&self.bush_speed) {
            return Err("bush_speed must be between 0 and 1".into());
        }
        finite("shoulder_offset", &[self.shoulder_offset])?;
        non_negative("jump_height", self.jump_height)?;
        if !(0.0..90.0).contains(&self.slope_limit) {
            return Err("slope_limit must be between 0 and 90 degrees".into());
        }
        non_negative("step_height", self.step_height)?;
        positive("radius", self.radius)?;
        if !(self.height.is_finite() && self.height >= self.radius * 2.0) {
            return Err("height must be at least twice the radius".into());
        }
        positive("camera_distance", self.camera_distance)?;
        non_negative("eye_height", self.eye_height)?;
        finite("look_sensitivity", &[self.look_sensitivity])
    }
}

// ---------------------------------------------------------------------------------------------
// Inspectors

/// Shared inspector plumbing: parse, edit a copy, and write back only real changes.
fn inspect<T: Checked>(ui: &mut Ui, value: &mut Value, edit: impl FnOnce(&mut Ui, &mut T)) -> bool {
    let Ok(mut data) = T::deserialize(&*value) else {
        ui.label(RichText::new("This component's data is invalid.").weak());
        return false;
    };
    let before = data.clone();
    edit(ui, &mut data);
    if let Err(error) = data.check() {
        ui.label(RichText::new(error).color(egui::Color32::from_rgb(230, 120, 90)));
    }
    if data == before {
        return false;
    }
    match serde_json::to_value(&data) {
        Ok(new) => {
            *value = new;
            true
        }
        Err(_) => false,
    }
}

fn number(ui: &mut Ui, label: &str, value: &mut f32, speed: f64, range: (f32, f32), suffix: &str) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .speed(speed)
                .range(range.0..=range.1)
                .suffix(suffix),
        );
    });
}

fn vector(ui: &mut Ui, label: &str, value: &mut [f32; 3], speed: f64) {
    ui.horizontal(|ui| {
        ui.label(label);
        for component in value.iter_mut() {
            ui.add(egui::DragValue::new(component).speed(speed));
        }
    });
}

fn choice<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    label: &str,
    value: &mut T,
    options: &[(T, &str)],
) {
    ui.horizontal(|ui| {
        ui.label(label);
        let current = options
            .iter()
            .find(|(option, _)| option == value)
            .map_or("?", |(_, name)| name);
        egui::ComboBox::from_id_salt(id)
            .selected_text(current)
            .show_ui(ui, |ui| {
                for (option, name) in options {
                    ui.selectable_value(value, *option, *name);
                }
            });
    });
}

fn layer_bits(ui: &mut Ui, label: &str, bits: &mut u32) {
    ui.horizontal(|ui| {
        ui.label(label);
        for bit in 0..8 {
            let mut on = *bits & (1 << bit) != 0;
            if ui
                .checkbox(&mut on, "")
                .on_hover_text(format!("Layer {}", bit + 1))
                .changed()
            {
                *bits ^= 1 << bit;
            }
        }
    });
}

fn rigidbody_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    inspect::<RigidBody>(ui, value, |ui, body| {
        choice(
            ui,
            "physics_body_type",
            "Type",
            &mut body.body,
            &[
                (BodyType::Dynamic, "Dynamic"),
                (BodyType::Kinematic, "Kinematic"),
                (BodyType::Fixed, "Fixed"),
            ],
        );
        if body.body == BodyType::Dynamic {
            number(ui, "Mass", &mut body.mass, 0.1, (0.001, 1.0e6), " kg");
            number(
                ui,
                "Linear damping",
                &mut body.linear_damping,
                0.01,
                (0.0, 100.0),
                "",
            );
            number(
                ui,
                "Angular damping",
                &mut body.angular_damping,
                0.01,
                (0.0, 100.0),
                "",
            );
            number(
                ui,
                "Gravity scale",
                &mut body.gravity_scale,
                0.05,
                (-10.0, 10.0),
                "",
            );
            ui.checkbox(&mut body.ccd, "Continuous collision (fast objects)");
            ui.checkbox(&mut body.can_sleep, "Can sleep");
        }
    })
}

fn collider_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    inspect::<Collider>(ui, value, |ui, collider| {
        let shapes: Vec<_> = Shape::ALL
            .iter()
            .map(|shape| (*shape, shape.label()))
            .collect();
        choice(ui, "physics_shape", "Shape", &mut collider.shape, &shapes);
        match collider.shape {
            Shape::Box => vector(ui, "Size", &mut collider.size, 0.01),
            Shape::Sphere => number(ui, "Radius", &mut collider.radius, 0.01, (0.001, 1.0e4), ""),
            Shape::Capsule => {
                number(ui, "Radius", &mut collider.radius, 0.01, (0.001, 1.0e4), "");
                number(ui, "Height", &mut collider.height, 0.01, (0.001, 1.0e4), "");
            }
            Shape::Mesh => {
                ui.label(RichText::new("Dynamic bodies use the mesh's convex hull.").weak());
            }
            Shape::ConvexHull => {}
        }
        if !matches!(collider.shape, Shape::Mesh | Shape::ConvexHull) {
            vector(ui, "Offset", &mut collider.offset, 0.01);
        }
        number(
            ui,
            "Friction",
            &mut collider.friction,
            0.01,
            (0.0, 10.0),
            "",
        );
        number(
            ui,
            "Bounciness",
            &mut collider.restitution,
            0.01,
            (0.0, 1.0),
            "",
        );
        ui.checkbox(&mut collider.sensor, "Sensor (trigger only)");
        layer_bits(ui, "Layers", &mut collider.layers);
        layer_bits(ui, "Collides with", &mut collider.mask);
    })
}

fn joint_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    inspect::<Joint>(ui, value, |ui, joint| {
        let kinds: Vec<_> = JointKind::ALL
            .iter()
            .map(|kind| (*kind, kind.label()))
            .collect();
        choice(ui, "physics_joint_kind", "Kind", &mut joint.kind, &kinds);
        ui.horizontal(|ui| {
            ui.label("Connected to entity");
            ui.add(egui::DragValue::new(&mut joint.target));
            if joint.target == 0 {
                ui.label(RichText::new("(world)").weak());
            }
        });
        vector(ui, "Anchor", &mut joint.anchor, 0.01);
        if joint.kind.has_axis() {
            vector(ui, "Axis", &mut joint.axis, 0.01);
        }
        let unit = joint.kind.unit();
        if joint.kind.has_limits() {
            ui.checkbox(&mut joint.limits_enabled, "Limits");
            if joint.limits_enabled {
                let [low, high] = joint.limits;
                number(ui, "Min", &mut joint.limits[0], 0.5, (-1.0e4, high), unit);
                number(ui, "Max", &mut joint.limits[1], 0.5, (low, 1.0e4), unit);
            }
        }
        if joint.kind.has_motor() {
            choice(
                ui,
                "physics_joint_motor",
                "Motor",
                &mut joint.motor,
                &[
                    (Motor::Off, "Off"),
                    (Motor::Velocity, "Velocity"),
                    (Motor::Position, "Position"),
                ],
            );
            match joint.motor {
                Motor::Off => {}
                Motor::Velocity => {
                    number(
                        ui,
                        "Speed",
                        &mut joint.motor_target,
                        1.0,
                        (-1.0e5, 1.0e5),
                        &format!("{unit}/s"),
                    );
                    number(
                        ui,
                        "Strength",
                        &mut joint.motor_damping,
                        0.1,
                        (0.0, 1.0e6),
                        "",
                    );
                }
                Motor::Position => {
                    number(
                        ui,
                        "Target",
                        &mut joint.motor_target,
                        0.5,
                        (-1.0e5, 1.0e5),
                        unit,
                    );
                    number(
                        ui,
                        "Stiffness",
                        &mut joint.motor_stiffness,
                        0.5,
                        (0.0, 1.0e6),
                        "",
                    );
                    number(
                        ui,
                        "Damping",
                        &mut joint.motor_damping,
                        0.1,
                        (0.0, 1.0e6),
                        "",
                    );
                }
            }
            if joint.motor != Motor::Off {
                number(
                    ui,
                    "Max force",
                    &mut joint.motor_max_force,
                    1.0,
                    (0.0, 1.0e9),
                    "",
                );
            }
        }
        ui.checkbox(&mut joint.collide_connected, "Connected bodies collide");
    })
}

fn character_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    inspect::<Character>(ui, value, |ui, character| {
        number(
            ui,
            "Speed",
            &mut character.speed,
            0.05,
            (0.0, 100.0),
            " m/s",
        );
        number(ui, "Sprint ×", &mut character.sprint, 0.05, (0.1, 10.0), "");
        number(
            ui,
            "Bush speed ×",
            &mut character.bush_speed,
            0.01,
            (0.0, 1.0),
            "",
        );
        number(
            ui,
            "Jump height",
            &mut character.jump_height,
            0.05,
            (0.0, 50.0),
            " m",
        );
        number(
            ui,
            "Slope limit",
            &mut character.slope_limit,
            1.0,
            (0.0, 89.0),
            "°",
        );
        number(
            ui,
            "Step height",
            &mut character.step_height,
            0.01,
            (0.0, 5.0),
            " m",
        );
        number(ui, "Height", &mut character.height, 0.01, (0.1, 20.0), " m");
        number(ui, "Radius", &mut character.radius, 0.01, (0.05, 5.0), " m");
        choice(
            ui,
            "physics_character_camera",
            "Camera",
            &mut character.camera,
            &[
                (CameraMode::FirstPerson, "First person"),
                (CameraMode::ThirdPerson, "Third person"),
            ],
        );
        if character.camera == CameraMode::ThirdPerson {
            number(
                ui,
                "Shoulder offset",
                &mut character.shoulder_offset,
                0.01,
                (-2.0, 2.0),
                " m",
            );
            number(
                ui,
                "Distance",
                &mut character.camera_distance,
                0.05,
                (0.5, 100.0),
                " m",
            );
        }
        number(
            ui,
            "Eye height",
            &mut character.eye_height,
            0.01,
            (0.0, 20.0),
            " m",
        );
        number(
            ui,
            "Look sensitivity",
            &mut character.look_sensitivity,
            0.01,
            (0.01, 5.0),
            "°/pt",
        );
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn defaults_validate_and_bad_values_are_rejected() {
        for info in COMPONENTS {
            (info.validate)(&(info.default)()).unwrap();
        }
        for (key, bad) in [
            (RIGIDBODY, json!({"mass": 0.0})),
            (RIGIDBODY, json!({"body": "floating"})),
            (COLLIDER, json!({"size": [1.0, 0.0, 1.0]})),
            (COLLIDER, json!({"restitution": 2.0})),
            (COLLIDER, json!({"shape": "torus"})),
            (JOINT, json!({"axis": [0.0, 0.0, 0.0]})),
            (JOINT, json!({"limits": [10.0, -10.0]})),
            (CHARACTER, json!({"height": 0.5, "radius": 0.4})),
            (CHARACTER, json!({"slope_limit": 95.0})),
        ] {
            let info = COMPONENTS.iter().find(|info| info.key == key).unwrap();
            assert!((info.validate)(&bad).is_err(), "{key}: {bad}");
        }
    }
}
