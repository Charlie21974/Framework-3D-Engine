//! Built-in behaviours: data-only components that animate objects in play mode without a
//! script. They are also the smallest complete example of a subsystem: a typed component,
//! its registry entry with validation and an inspector, and a [`System`] that runs it.

use std::f32::consts::PI;

use eframe::egui::{self, RichText, Ui};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    components::ComponentInfo,
    runtime::{Frame, System},
    scene::Transform,
};

pub const ROTATOR: &str = "rotator";

pub const COMPONENTS: &[ComponentInfo] = &[ComponentInfo {
    key: ROTATOR,
    label: "Rotator",
    description: "Spins the object around one of its own axes while playing, for fans, \
                  windmills, turntables and similar props.",
    default: rotator_default,
    validate: rotator_validate,
    inspector: Some(rotator_inspector),
}];

/// Constant spin around a local axis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rotator {
    /// Axis in the object's local space; normalized on use.
    pub axis: [f32; 3],
    /// Negative values spin the other way.
    pub degrees_per_second: f32,
}

impl Default for Rotator {
    fn default() -> Self {
        Self {
            axis: [0.0, 1.0, 0.0],
            degrees_per_second: 45.0,
        }
    }
}

impl Rotator {
    fn checked(self) -> Result<Self, String> {
        let axis = Vec3::from(self.axis);
        if !axis.is_finite() || axis.length_squared() < 1e-8 {
            return Err("axis must be a non-zero vector".into());
        }
        if !self.degrees_per_second.is_finite() {
            return Err("degrees_per_second must be a finite number".into());
        }
        Ok(self)
    }

    /// Turn a transform by `dt` seconds of spin.
    fn apply(self, transform: &mut Transform, dt: f32) {
        let axis = Vec3::from(self.axis).normalize_or_zero();
        if axis == Vec3::ZERO || dt <= 0.0 {
            return;
        }
        let angles = transform.rotation * (PI / 180.0);
        let current = Quat::from_euler(EulerRot::XYZ, angles.x, angles.y, angles.z);
        // Post-multiplying turns around the object's own axis, so a tilted fan stays tilted.
        let turned =
            current * Quat::from_axis_angle(axis, self.degrees_per_second.to_radians() * dt);
        let (x, y, z) = turned.normalize().to_euler(EulerRot::XYZ);
        transform.rotation = Vec3::new(x, y, z) * (180.0 / PI);
    }
}

fn rotator_default() -> Value {
    serde_json::to_value(Rotator::default()).unwrap_or(Value::Null)
}

fn rotator_validate(value: &Value) -> Result<(), String> {
    Rotator::deserialize(value)
        .map_err(|error| error.to_string())?
        .checked()
        .map(drop)
}

fn rotator_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    let Ok(mut rotator) = Rotator::deserialize(&*value) else {
        ui.label(RichText::new("This rotator's data is invalid.").weak());
        return false;
    };
    let before = rotator;
    ui.horizontal(|ui| {
        ui.label("Speed");
        ui.add(
            egui::DragValue::new(&mut rotator.degrees_per_second)
                .speed(1.0)
                .range(-3600.0..=3600.0)
                .suffix(" °/s"),
        );
    });
    ui.horizontal(|ui| {
        ui.label("Axis");
        for (label, axis) in [
            ("X", [1.0, 0.0, 0.0]),
            ("Y", [0.0, 1.0, 0.0]),
            ("Z", [0.0, 0.0, 1.0]),
        ] {
            if ui.selectable_label(rotator.axis == axis, label).clicked() {
                rotator.axis = axis;
            }
        }
        let [x, y, z] = rotator.axis;
        if ![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].contains(&rotator.axis) {
            ui.label(RichText::new(format!("({x:.2}, {y:.2}, {z:.2})")).weak());
        }
    });
    if rotator == before {
        return false;
    }
    match serde_json::to_value(rotator) {
        Ok(new) => {
            *value = new;
            true
        }
        Err(_) => false,
    }
}

/// Runs every built-in behaviour component.
pub struct Behaviours;

impl System for Behaviours {
    fn name(&self) -> &'static str {
        "Behaviours"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        for entity in &frame.scene.entities {
            if let Some(Err(error)) = entity
                .component::<Rotator>(ROTATOR)
                .map(|rotator| rotator.and_then(Rotator::checked))
            {
                frame
                    .log
                    .push(format!("Rotator on {} is ignored: {error}", entity.name));
            }
        }
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        // Data is read every frame, so edits made while playing take effect at once.
        for entity in &mut frame.scene.entities {
            if let Some(Ok(rotator)) = entity
                .component::<Rotator>(ROTATOR)
                .map(|rotator| rotator.and_then(Rotator::checked))
            {
                rotator.apply(&mut entity.transform, frame.dt);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        camera::Camera,
        components,
        geometry::Geometry,
        runtime::{Input, Runtime, World},
        scene::Scene,
    };

    fn step(runtime: &mut Runtime, scene: &mut Scene, dt: Option<f32>) {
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
            Some(dt) => runtime.update(world, dt),
            None => runtime.play(world).unwrap(),
        }
    }

    #[test]
    fn rotators_spin_while_playing_and_stop_restores_them() {
        let mut scene = Scene::demo();
        scene.entities[0].transform.rotation = Vec3::ZERO;
        scene.entities[0].components.insert(
            ROTATOR.into(),
            json!({"axis": [0.0, 2.0, 0.0], "degrees_per_second": 90.0}),
        );
        let mut runtime = Runtime::default();
        runtime.register(Box::new(Behaviours));
        step(&mut runtime, &mut scene, None);
        for _ in 0..5 {
            step(&mut runtime, &mut scene, Some(0.1));
        }
        let rotation = scene.entities[0].transform.rotation;
        assert!(
            (rotation - Vec3::new(0.0, 45.0, 0.0)).length() < 1e-3,
            "{rotation}"
        );
        runtime.stop(&mut scene);
        assert_eq!(scene.entities[0].transform.rotation, Vec3::ZERO);
    }

    #[test]
    fn spinning_a_tilted_object_keeps_its_tilt() {
        let mut transform = Transform {
            rotation: Vec3::new(30.0, 0.0, 0.0),
            ..Transform::default()
        };
        let rotator = Rotator {
            axis: [0.0, 1.0, 0.0],
            degrees_per_second: 90.0,
        };
        let up = |transform: &Transform| transform.matrix().transform_vector3(Vec3::Y);
        let axis = up(&transform);
        rotator.apply(&mut transform, 1.0);
        assert!((up(&transform) - axis).length() < 1e-4);
    }

    #[test]
    fn invalid_rotators_are_rejected() {
        let mut entity = Scene::demo().entities.remove(0);
        for bad in [
            json!({"axis": [0.0, 0.0, 0.0]}),
            json!({"degrees_per_second": "fast"}),
            json!({"speed": 10.0}),
        ] {
            entity.components.insert(ROTATOR.into(), bad.clone());
            assert!(components::validate(&entity).is_err(), "{bad}");
        }
        entity.components.insert(ROTATOR.into(), rotator_default());
        assert!(components::validate(&entity).is_ok());
    }
}
