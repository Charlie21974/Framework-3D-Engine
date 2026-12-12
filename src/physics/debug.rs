//! Collider wireframes for the editor viewport. Reads only the scene, so it works in edit
//! mode and during play (where transforms already hold the simulated poses).

use std::{cell::RefCell, collections::HashMap, f32::consts::TAU};

use glam::{Mat4, Quat, Vec3};

use super::{
    components::{self as data, BodyType, Shape},
    convert::{split, world_parts},
    world::capsule_dimensions,
};
use crate::{
    geometry::{Geometry, Mesh, MeshKind},
    scene::Scene,
};

pub type Line = (Vec3, Vec3, [u8; 4]);

const DYNAMIC: [u8; 4] = [255, 170, 60, 255];
const KINEMATIC: [u8; 4] = [90, 170, 255, 255];
const FIXED: [u8; 4] = [130, 220, 140, 255];
const SENSOR: [u8; 4] = [255, 230, 70, 255];
const CHARACTER: [u8; 4] = [240, 100, 240, 255];
const JOINT: [u8; 4] = [255, 255, 255, 255];
/// Edges drawn per mesh collider, so huge meshes stay cheap.
const MAX_MESH_EDGES: usize = 20_000;
const SEGMENTS: usize = 24;

/// World-space line segments outlining every collider, character capsule and joint.
/// Colors: dynamic orange, kinematic blue, fixed green, sensors yellow, characters magenta,
/// joints white. Mesh and convex hull colliders need `geometry` to find the entity's mesh.
pub fn debug_lines(scene: &Scene, geometry: &Geometry) -> Vec<Line> {
    let mut lines = Vec::new();
    for entity in &scene.entities {
        if let Some(Ok(character)) = entity.component::<data::Character>(data::CHARACTER) {
            let (_, _, position) = world_parts(scene, entity.id);
            let shape = data::Collider {
                shape: Shape::Capsule,
                radius: character.radius,
                height: character.height,
                ..data::Collider::default()
            };
            capsule(&mut lines, &shape, Vec3::ONE, position, Quat::IDENTITY, CHARACTER);
            continue;
        }
        if let Some(Ok(collider)) = entity.component::<data::Collider>(data::COLLIDER) {
            let color = if collider.sensor {
                SENSOR
            } else {
                body_color(scene, entity.id)
            };
            let matrix =
                scene.world_matrix(entity.id) * Mat4::from_translation(collider.offset.into());
            let (scale, rotation, position) = split(matrix);
            let scale = scale.abs().max(Vec3::splat(1e-4));
            match collider.shape {
                Shape::Box => {
                    let half = Vec3::from(collider.size) * scale * 0.5;
                    cuboid(&mut lines, half, position, rotation, color);
                }
                Shape::Sphere => {
                    let radius = collider.radius * scale.max_element();
                    for (u, v) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
                        circle(&mut lines, position, rotation * u * radius, rotation * v * radius, color);
                    }
                }
                Shape::Capsule => capsule(&mut lines, &collider, scale, position, rotation, color),
                Shape::Mesh | Shape::ConvexHull => {
                    let Some((kind, mesh)) = entity
                        .mesh
                        .and_then(|kind| geometry.mesh(kind).map(|mesh| (kind, mesh)))
                    else {
                        continue;
                    };
                    let dynamic = color == DYNAMIC;
                    let hull = collider.shape == Shape::ConvexHull || dynamic;
                    let edges = cached_edges(kind, mesh, hull);
                    let place = |p: Vec3| position + rotation * (p * scale);
                    lines.extend(edges.iter().map(|(a, b)| (place(*a), place(*b), color)));
                }
            }
        }
        if let Some(Ok(joint)) = entity.component::<data::Joint>(data::JOINT) {
            let anchor = scene
                .world_matrix(entity.id)
                .transform_point3(joint.anchor.into());
            let (_, _, origin) = world_parts(scene, entity.id);
            lines.push((origin, anchor, JOINT));
            if joint.target != 0 && scene.entity(joint.target).is_some() {
                let (_, _, target) = world_parts(scene, joint.target);
                lines.push((anchor, target, JOINT));
            }
            let size = 0.08;
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                lines.push((anchor - axis * size, anchor + axis * size, JOINT));
            }
        }
    }
    lines
}

/// The color of the body that owns a collider: its own rigid body or the nearest ancestor's.
fn body_color(scene: &Scene, id: u32) -> [u8; 4] {
    let mut current = Some(id);
    for _ in 0..=scene.entities.len() {
        let Some(entity) = current.and_then(|id| scene.entity(id)) else {
            break;
        };
        if let Some(Ok(body)) = entity.component::<data::RigidBody>(data::RIGIDBODY) {
            return match body.body {
                BodyType::Dynamic => DYNAMIC,
                BodyType::Kinematic => KINEMATIC,
                BodyType::Fixed => FIXED,
            };
        }
        current = entity.parent;
    }
    FIXED
}

fn cuboid(lines: &mut Vec<Line>, half: Vec3, position: Vec3, rotation: Quat, color: [u8; 4]) {
    let corner = |i: usize| {
        let sign = Vec3::new(
            if i & 1 == 0 { -1.0 } else { 1.0 },
            if i & 2 == 0 { -1.0 } else { 1.0 },
            if i & 4 == 0 { -1.0 } else { 1.0 },
        );
        position + rotation * (half * sign)
    };
    for i in 0..8 {
        for bit in [1, 2, 4] {
            if i & bit == 0 {
                lines.push((corner(i), corner(i | bit), color));
            }
        }
    }
}

fn circle(lines: &mut Vec<Line>, center: Vec3, u: Vec3, v: Vec3, color: [u8; 4]) {
    arc(lines, center, u, v, 0.0, TAU, color);
}

fn arc(lines: &mut Vec<Line>, center: Vec3, u: Vec3, v: Vec3, from: f32, to: f32, color: [u8; 4]) {
    let point = |t: f32| center + u * t.cos() + v * t.sin();
    for i in 0..SEGMENTS {
        let a = from + (to - from) * i as f32 / SEGMENTS as f32;
        let b = from + (to - from) * (i + 1) as f32 / SEGMENTS as f32;
        lines.push((point(a), point(b), color));
    }
}

fn capsule(
    lines: &mut Vec<Line>,
    collider: &data::Collider,
    scale: Vec3,
    position: Vec3,
    rotation: Quat,
    color: [u8; 4],
) {
    let (radius, half) = capsule_dimensions(collider, scale);
    let up = rotation * Vec3::Y;
    let (x, z) = (rotation * Vec3::X * radius, rotation * Vec3::Z * radius);
    let (top, bottom) = (position + up * half, position - up * half);
    circle(lines, top, x, z, color);
    circle(lines, bottom, x, z, color);
    for side in [x, -x, z, -z] {
        lines.push((top + side, bottom + side, color));
    }
    let r = up * radius;
    for side in [x, z] {
        arc(lines, top, side, r, 0.0, std::f32::consts::PI, color);
        arc(lines, bottom, side, -r, 0.0, std::f32::consts::PI, color);
    }
}

fn mesh_edges(mesh: &Mesh) -> Vec<(Vec3, Vec3)> {
    let mut seen = std::collections::HashSet::new();
    let mut edges = Vec::new();
    let key = |p: Vec3| p.to_array().map(f32::to_bits);
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|i| {
            mesh.vertices
                .get(i as usize)
                .map_or(Vec3::ZERO, |v| Vec3::from(v.position))
        });
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let (kp, kq) = (key(p), key(q));
            if seen.insert(if kp < kq { (kp, kq) } else { (kq, kp) }) {
                edges.push((p, q));
                if edges.len() >= MAX_MESH_EDGES {
                    return edges;
                }
            }
        }
    }
    edges
}

type EdgeKey = (MeshKind, usize, usize, bool);

thread_local! {
    /// Unscaled mesh or convex hull edges per mesh. Keyed by the mesh's address and size too,
    /// so a replaced imported mesh with a reused id is recomputed.
    static EDGES: RefCell<HashMap<EdgeKey, std::rc::Rc<Vec<(Vec3, Vec3)>>>> =
        RefCell::new(HashMap::new());
}

fn cached_edges(kind: MeshKind, mesh: &Mesh, hull: bool) -> std::rc::Rc<Vec<(Vec3, Vec3)>> {
    let key = (kind, mesh.vertices.as_ptr() as usize, mesh.vertices.len(), hull);
    EDGES.with(|cache| {
        cache
            .borrow_mut()
            .entry(key)
            .or_insert_with(|| {
                if !hull {
                    return std::rc::Rc::new(mesh_edges(mesh));
                }
                let points: Vec<_> = mesh
                    .vertices
                    .iter()
                    .map(|v| super::convert::to_rapier(Vec3::from(v.position)))
                    .collect();
                let hull = match rapier3d::parry::transformation::try_convex_hull(&points) {
                    Ok((vertices, triangles)) => {
                        let vertices: Vec<Vec3> =
                            vertices.into_iter().map(super::convert::from_rapier).collect();
                        let mut hull = Mesh::default();
                        hull.vertices = vertices
                            .iter()
                            .map(|p| crate::geometry::Vertex {
                                position: p.to_array(),
                                normal: [0.0, 1.0, 0.0],
                                uv: [0.0; 2],
                            })
                            .collect();
                        hull.indices = triangles.into_iter().flatten().collect();
                        mesh_edges(&hull)
                    }
                    Err(_) => Vec::new(),
                };
                std::rc::Rc::new(hull)
            })
            .clone()
    })
}

