//! A physics playground on top of the Pinewatch demo scene: the island and the observatory get
//! fixed colliders, and a stack of crates, balls and capsules drops onto them when playing,
//! next to a hinged sign swinging on a motor.

use glam::Vec3;
use serde_json::json;

use super::components::{COLLIDER, JOINT, RIGIDBODY};
use crate::{
    geometry::MeshKind,
    scene::{Entity, Material, Scene, Transform},
};

/// Add colliders to the demo's ground and observatory and drop dynamic objects above them.
/// Returns the id of the group holding the new objects.
pub fn add_falling_objects(scene: &mut Scene) -> u32 {
    for entity in &mut scene.entities {
        let shape = match entity.mesh {
            Some(MeshKind::IslandSurface | MeshKind::IslandCore) => "mesh",
            Some(MeshKind::Cylinder | MeshKind::Rock) => "convex_hull",
            Some(MeshKind::Cube) => "box",
            _ => continue,
        };
        // Tree trunks and crowns stay ghosts; the ground, terraces, markers and stones collide.
        if entity.name == "Trunk" {
            continue;
        }
        entity
            .components
            .insert(COLLIDER.into(), json!({ "shape": shape }));
    }
    let mut next = scene.entities.iter().map(|e| e.id).max().unwrap_or(0) + 1;
    let mut add = |scene: &mut Scene, entity: Entity| {
        let id = next;
        next += 1;
        scene.entities.push(Entity { id, ..entity });
        id
    };
    let group = add(
        scene,
        Entity {
            name: "Physics drop".into(),
            ..Default::default()
        },
    );
    let colors = [
        [214, 120, 72],
        [92, 150, 204],
        [226, 196, 92],
        [150, 110, 190],
    ];
    for i in 0..18 {
        let (mesh, shape, collider) = match i % 3 {
            0 => (MeshKind::Cube, "box", json!({"shape": "box"})),
            1 => (
                MeshKind::Sphere,
                "sphere",
                json!({"shape": "sphere", "restitution": 0.25}),
            ),
            _ => (
                MeshKind::Cylinder,
                "convex_hull",
                json!({"shape": "convex_hull"}),
            ),
        };
        let ring = i as f32 * 0.9;
        let position = Vec3::new(
            1.6 + ring.cos() * (0.5 + i as f32 * 0.06),
            3.0 + (i / 6) as f32 * 1.1 + (i % 6) as f32 * 0.15,
            1.2 + ring.sin() * (0.5 + i as f32 * 0.06),
        );
        let color = colors[i % colors.len()].map(|c| c as f32 / 255.0);
        let mut entity = Entity {
            parent: Some(group),
            name: format!("Falling {shape} {}", i + 1),
            transform: Transform {
                position,
                rotation: Vec3::new(i as f32 * 23.0, i as f32 * 41.0, i as f32 * 17.0),
                scale: Vec3::splat(0.45),
            },
            mesh: Some(mesh),
            material: Material {
                color,
                metallic: 0.0,
                roughness: 0.55,
            },
            ..Default::default()
        };
        entity.components.insert(
            RIGIDBODY.into(),
            json!({"mass": 2.0 + i as f32 * 0.2, "linear_damping": 1.5, "angular_damping": 2.0}),
        );
        entity.components.insert(COLLIDER.into(), collider);
        add(scene, entity);
    }
    // A sign on a motorized hinge, hanging from a fixed post.
    let post = add(
        scene,
        Entity {
            parent: Some(group),
            name: "Hinge post".into(),
            transform: Transform {
                position: Vec3::new(-1.6, 1.3, 2.4),
                scale: Vec3::new(0.12, 2.4, 0.12),
                ..Transform::default()
            },
            mesh: Some(MeshKind::Cube),
            components: [(COLLIDER.to_owned(), json!({"shape": "box"}))]
                .into_iter()
                .collect(),
            ..Default::default()
        },
    );
    let mut sign = Entity {
        parent: Some(group),
        name: "Swinging sign".into(),
        transform: Transform {
            position: Vec3::new(-1.15, 2.2, 2.4),
            scale: Vec3::new(0.8, 0.5, 0.06),
            ..Transform::default()
        },
        mesh: Some(MeshKind::Cube),
        material: Material {
            color: [0.85, 0.75, 0.55],
            metallic: 0.0,
            roughness: 0.7,
        },
        ..Default::default()
    };
    sign.components
        .insert(RIGIDBODY.into(), json!({"mass": 1.5, "can_sleep": false}));
    sign.components
        .insert(COLLIDER.into(), json!({"shape": "box"}));
    sign.components.insert(
        JOINT.into(),
        json!({
            "kind": "revolute",
            "target": post,
            "anchor": [-0.55, 0.0, 0.0],
            "axis": [0.0, 1.0, 0.0],
            "motor": "velocity",
            "motor_target": 90.0,
            "motor_damping": 2.0,
            "motor_max_force": 30.0
        }),
    );
    add(scene, sign);
    group
}
