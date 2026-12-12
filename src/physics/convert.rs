//! Conversions between the engine's glam 0.30 types and rapier's glam (via glamx), plus scene
//! transform helpers. Rapier uses a newer glam, so values cross as plain floats.

use glam::{EulerRot, Mat4, Quat, Vec3};
use rapier3d::prelude as rp;

use crate::scene::Scene;

pub fn to_rapier(v: Vec3) -> rp::Vector {
    rp::Vector::new(v.x, v.y, v.z)
}

pub fn from_rapier(v: rp::Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

pub fn rot_to_rapier(q: Quat) -> rp::Rotation {
    rp::Rotation::from_xyzw(q.x, q.y, q.z, q.w)
}

pub fn rot_from_rapier(q: rp::Rotation) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

pub fn pose(position: Vec3, rotation: Quat) -> rp::Pose {
    rp::Pose::from_parts(to_rapier(position), rot_to_rapier(rotation))
}

pub fn from_pose(pose: &rp::Pose) -> (Vec3, Quat) {
    (
        from_rapier(pose.translation),
        rot_from_rapier(pose.rotation),
    )
}

/// An entity's world placement split into scale, rotation and translation.
/// Shear from non-uniformly scaled, rotated parents is dropped.
pub fn world_parts(scene: &Scene, id: u32) -> (Vec3, Quat, Vec3) {
    split(scene.world_matrix(id))
}

pub fn split(matrix: Mat4) -> (Vec3, Quat, Vec3) {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    (scale, rotation.normalize(), translation)
}

/// Index of an entity in `scene.entities`, using the id-ordered fast path when it holds.
pub fn index_of(scene: &Scene, id: u32) -> Option<usize> {
    let guess = id.checked_sub(1)? as usize;
    if scene
        .entities
        .get(guess)
        .is_some_and(|entity| entity.id == id)
    {
        return Some(guess);
    }
    scene.entities.iter().position(|entity| entity.id == id)
}

/// Place an entity at a world position and rotation by rewriting its local transform
/// relative to its parent. The local scale is kept.
pub fn set_world_pose(scene: &mut Scene, id: u32, position: Vec3, rotation: Quat) {
    let Some(index) = index_of(scene, id) else {
        return;
    };
    let (local_position, local_rotation) = match scene.entities[index].parent {
        Some(parent) => {
            let matrix = scene.world_matrix(parent);
            if matrix.determinant().abs() < 1e-12 {
                return;
            }
            let (_, parent_rotation, _) = split(matrix);
            (
                matrix.inverse().transform_point3(position),
                parent_rotation.inverse() * rotation,
            )
        }
        None => (position, rotation),
    };
    let transform = &mut scene.entities[index].transform;
    transform.position = local_position;
    transform.rotation = euler_degrees(local_rotation);
}

/// Set only the world position, keeping the entity's rotation.
pub fn set_world_position(scene: &mut Scene, id: u32, position: Vec3) {
    let (_, rotation, _) = world_parts(scene, id);
    set_world_pose(scene, id, position, rotation);
}

pub fn euler_degrees(rotation: Quat) -> Vec3 {
    let (x, y, z) = rotation.normalize().to_euler(EulerRot::XYZ);
    Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI)
}

/// Nesting depth, so parents can be written before their children.
pub fn depth(scene: &Scene, id: u32) -> usize {
    let mut depth = 0;
    let mut current = scene.entity(id).and_then(|entity| entity.parent);
    while let Some(parent) = current {
        depth += 1;
        if depth > scene.entities.len() {
            break;
        }
        current = scene.entity(parent).and_then(|entity| entity.parent);
    }
    depth
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Entity, Transform};

    #[test]
    fn world_pose_round_trips_through_a_rotated_scaled_parent() {
        let mut scene = Scene::empty();
        scene.entities.push(Entity {
            id: 1,
            name: "Parent".into(),
            transform: Transform {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation: Vec3::new(0.0, 90.0, 0.0),
                scale: Vec3::splat(2.0),
            },
            ..Default::default()
        });
        scene.entities.push(Entity {
            id: 2,
            parent: Some(1),
            name: "Child".into(),
            ..Default::default()
        });
        let target = Vec3::new(-4.0, 1.0, 0.5);
        let turn = Quat::from_rotation_x(0.7);
        set_world_pose(&mut scene, 2, target, turn);
        let (_, rotation, position) = world_parts(&scene, 2);
        assert!(position.abs_diff_eq(target, 1e-4), "{position}");
        assert!(rotation.dot(turn).abs() > 0.9999);
        assert_eq!(depth(&scene, 2), 1);
    }
}
