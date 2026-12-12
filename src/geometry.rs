use std::{
    collections::{HashMap, HashSet},
    f32::consts::{PI, TAU},
    sync::Arc,
};

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MeshKind {
    Cube,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    Rock,
    IslandSurface,
    IslandCore,
    Imported { asset: u32, part: u32 },
}

impl MeshKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cube => "Box",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
            Self::Sphere => "Sphere",
            Self::Torus => "Torus",
            Self::Rock => "Basalt shard",
            Self::IslandSurface => "Moss shelf",
            Self::IslandCore => "Basalt core",
            Self::Imported { .. } => "Imported mesh",
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable, Serialize, Deserialize)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    #[serde(default)]
    pub uv: [f32; 2],
}

impl Vertex {
    fn new(position: Vec3, normal: Vec3) -> Self {
        Self {
            position: position.into(),
            normal: normal.into(),
            uv: [0.0; 2],
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

pub struct Geometry {
    pub meshes: Vec<(MeshKind, Arc<Mesh>)>,
}

impl Geometry {
    pub fn new() -> Self {
        use MeshKind::*;
        Self {
            meshes: [
                (Cube, cube()),
                (Cylinder, prism(24, false)),
                (Cone, prism(8, true)),
                (Sphere, sphere(32, 20)),
                (Torus, torus(64, 12)),
                (Rock, rock()),
                (IslandSurface, island_surface()),
                (IslandCore, island_core()),
            ]
            .into_iter()
            .map(|(kind, mesh)| (kind, Arc::new(crate::lod::optimize(mesh))))
            .collect(),
        }
    }

    pub fn mesh(&self, kind: MeshKind) -> Option<&Mesh> {
        self.meshes
            .iter()
            .find(|(key, _)| *key == kind)
            .map(|(_, mesh)| mesh.as_ref())
    }
}

pub fn reduced_mesh(kind: MeshKind, mesh: &Mesh) -> Option<Mesh> {
    let reduced = match kind {
        MeshKind::Cylinder => prism(12, false),
        MeshKind::Cone => prism(4, true),
        MeshKind::Sphere => sphere(12, 8),
        MeshKind::Torus => torus(32, 6),
        MeshKind::Imported { .. } => return cluster_mesh(mesh).map(crate::lod::optimize),
        _ => return None,
    };
    (reduced.indices.len() < mesh.indices.len()).then(|| crate::lod::optimize(reduced))
}

impl Mesh {
    pub(crate) fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        let normal = (b - a).cross(c - a).normalize();
        let first = self.vertices.len() as u32;
        self.vertices
            .extend([a, b, c].map(|point| Vertex::new(point, normal)));
        self.indices.extend([first, first + 1, first + 2]);
    }

    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
        self.triangle(a, b, c);
        self.triangle(a, c, d);
    }

    fn append_ring_strip(&mut self, upper: &[Vec3], lower: &[Vec3]) {
        for i in 0..upper.len() {
            let j = (i + 1) % upper.len();
            if i % 2 == 0 {
                self.quad(upper[i], upper[j], lower[j], lower[i]);
            } else {
                self.quad(lower[i], upper[i], upper[j], lower[j]);
            }
        }
    }
}

fn cube() -> Mesh {
    let mut mesh = Mesh::default();
    for (normal, across) in [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::Z),
        (Vec3::NEG_Y, Vec3::Z),
        (Vec3::Z, Vec3::X),
        (Vec3::NEG_Z, Vec3::X),
    ] {
        let center = normal * 0.5;
        let u = across * 0.5;
        let v = normal.cross(across) * 0.5;
        mesh.quad(
            center - u - v,
            center + u - v,
            center + u + v,
            center - u + v,
        );
    }
    mesh
}

fn radial(index: usize, count: usize, radius: f32, height: f32, phase: f32) -> Vec3 {
    let (sin, cos) = (index as f32 * TAU / count as f32 + phase).sin_cos();
    Vec3::new(radius * cos, height, radius * sin)
}

pub(crate) fn prism(sides: usize, cone: bool) -> Mesh {
    let mut mesh = Mesh::default();
    let top = Vec3::Y * 0.5;
    let bottom = Vec3::NEG_Y * 0.5;
    for i in 0..sides {
        let point = radial(i, sides, 0.5, -0.5, PI / 8.0);
        let next = radial(i + 1, sides, 0.5, -0.5, PI / 8.0);
        mesh.triangle(bottom, point, next);
        if cone {
            mesh.triangle(top, next, point);
        } else {
            let a = point + Vec3::Y;
            let b = next + Vec3::Y;
            mesh.quad(a, b, next, point);
            mesh.triangle(top, b, a);
        }
    }
    mesh
}

fn sphere(sides: usize, latitudes: usize) -> Mesh {
    let mut mesh = Mesh::default();
    for row in 0..=latitudes {
        let polar = PI * row as f32 / latitudes as f32;
        let (radius, y) = polar.sin_cos();
        for col in 0..sides {
            let normal = radial(col, sides, radius, y, 0.0);
            mesh.vertices.push(Vertex::new(normal * 0.5, normal));
        }
    }
    for row in 0..latitudes {
        for col in 0..sides {
            let next_col = (col + 1) % sides;
            let a = (row * sides + col) as u32;
            let b = (row * sides + next_col) as u32;
            let c = b + sides as u32;
            let d = a + sides as u32;
            if row != 0 {
                mesh.indices.extend([a, b, d]);
            }
            if row != latitudes - 1 {
                mesh.indices.extend([b, c, d]);
            }
        }
    }
    mesh
}

fn torus(segments: usize, sides: usize) -> Mesh {
    const MAJOR: f32 = 0.478;
    const MINOR: f32 = 0.022;
    let mut mesh = Mesh::default();
    for segment in 0..segments {
        let radial = radial(segment, segments, 1.0, 0.0, 0.0);
        for side in 0..sides {
            let angle = TAU * side as f32 / sides as f32;
            let normal = radial * angle.cos() + Vec3::Y * angle.sin();
            mesh.vertices
                .push(Vertex::new(radial * MAJOR + normal * MINOR, normal));
        }
    }
    for segment in 0..segments {
        let next_segment = (segment + 1) % segments;
        for side in 0..sides {
            let next_side = (side + 1) % sides;
            let a = (segment * sides + side) as u32;
            let b = (segment * sides + next_side) as u32;
            let c = (next_segment * sides + next_side) as u32;
            let d = (next_segment * sides + side) as u32;
            mesh.indices.extend([a, b, c, a, c, d]);
        }
    }
    mesh
}

// Collapse smooth, connected edges within the same spatial cell. Preserving
// indexed boundaries also preserves seams where the importer split vertices.
fn cluster_mesh(source: &Mesh) -> Option<Mesh> {
    if source.vertices.len() > 250_000 || !(192..=1_500_000).contains(&source.indices.len()) {
        return None;
    }
    let bounds = crate::visibility::Bounds::from_mesh(source)?;
    let scale = bounds.extent().max_element() * 2.0;
    if !scale.is_finite() || scale <= f32::EPSILON {
        return None;
    }
    let edges = mesh_edges(&source.indices)?;
    let mut boundary = vec![false; source.vertices.len()];
    let mut boundary_count = 0;
    for (&(a, b), &count) in &edges {
        if a as usize >= source.vertices.len() || b as usize >= source.vertices.len() || count > 2 {
            return None;
        }
        if count == 1 {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
            boundary_count += 1;
        }
    }
    let cells: Vec<_> = source
        .vertices
        .iter()
        .map(|vertex| {
            let relative = (Vec3::from_array(vertex.position) - bounds.min) / scale;
            (relative * 24.0).floor().as_ivec3()
        })
        .collect();
    let mut representative: Vec<_> = (0..source.vertices.len()).collect();
    for &(a, b) in edges.keys() {
        let (a, b) = (a as usize, b as usize);
        if boundary[a] || boundary[b] || cells[a] != cells[b] {
            continue;
        }
        let normal_a = Vec3::from_array(source.vertices[a].normal);
        let normal_b = Vec3::from_array(source.vertices[b].normal);
        let uv_a = Vec2::from_array(source.vertices[a].uv);
        let uv_b = Vec2::from_array(source.vertices[b].uv);
        if normal_a.dot(normal_b) > 0.94 && uv_a.distance_squared(uv_b) < 0.0016 {
            let a = cluster_root(&mut representative, a);
            let b = cluster_root(&mut representative, b);
            representative[a.max(b)] = a.min(b);
        }
    }

    let mut compact = vec![u32::MAX; source.vertices.len()];
    let mut reduced = Mesh::default();
    let mut original_index = Vec::new();
    let mut unique = HashSet::new();
    for original in source.indices.as_chunks::<3>().0 {
        let collapsed =
            original.map(|index| cluster_root(&mut representative, index as usize) as u32);
        if collapsed[0] == collapsed[1]
            || collapsed[1] == collapsed[2]
            || collapsed[0] == collapsed[2]
        {
            continue;
        }
        let mut key = collapsed;
        key.sort_unstable();
        if !unique.insert(key) {
            continue;
        }
        let before = triangle_normal(&source.vertices, *original);
        let after = triangle_normal(&source.vertices, collapsed);
        if after == Vec3::ZERO {
            continue;
        }
        if before.dot(after) <= 0.15 {
            return None;
        }
        for index in collapsed.map(|index| index as usize) {
            if compact[index] == u32::MAX {
                compact[index] = reduced.vertices.len() as u32;
                reduced.vertices.push(source.vertices[index]);
                original_index.push(index as u32);
            }
            reduced.indices.push(compact[index]);
        }
    }
    if reduced.indices.is_empty() || reduced.indices.len() * 4 > source.indices.len() * 3 {
        return None;
    }
    let reduced_edges = mesh_edges(&reduced.indices)?;
    let mut reduced_boundary_count = 0;
    for ((a, b), count) in reduced_edges {
        if count > 2 {
            return None;
        }
        if count == 1 {
            reduced_boundary_count += 1;
            let a = original_index[a as usize];
            let b = original_index[b as usize];
            if edges.get(&(a.min(b), a.max(b))) != Some(&1) {
                return None;
            }
        }
    }
    if reduced_boundary_count != boundary_count {
        return None;
    }
    Some(reduced)
}

fn mesh_edges(indices: &[u32]) -> Option<HashMap<(u32, u32), u8>> {
    let (triangles, remainder) = indices.as_chunks::<3>();
    if !remainder.is_empty() {
        return None;
    }
    let mut edges = HashMap::<_, u8>::new();
    for &[a, b, c] in triangles {
        for (start, end) in [(a, b), (b, c), (c, a)] {
            if start == end {
                return None;
            }
            let count = edges.entry((start.min(end), start.max(end))).or_default();
            *count = count.saturating_add(1);
        }
    }
    Some(edges)
}

fn cluster_root(roots: &mut [usize], mut index: usize) -> usize {
    while roots[index] != index {
        let parent = roots[index];
        roots[index] = roots[parent];
        index = roots[index];
    }
    index
}

fn triangle_normal(vertices: &[Vertex], triangle: [u32; 3]) -> Vec3 {
    let [a, b, c] = triangle.map(|index| Vec3::from_array(vertices[index as usize].position));
    (b - a).cross(c - a).normalize_or_zero()
}

fn rock() -> Mesh {
    const SIDES: usize = 6;
    let upper = std::array::from_fn::<_, SIDES, _>(|i| {
        radial(
            i,
            SIDES,
            [0.40, 0.34, 0.42, 0.31, 0.36, 0.46][i],
            0.32 + ((i * 3) % 5) as f32 * 0.045,
            0.08,
        )
    });
    let waist = std::array::from_fn::<_, SIDES, _>(|i| {
        radial(
            i,
            SIDES,
            [0.48, 0.47, 0.37, 0.53, 0.49, 0.44][i],
            0.13 - ((i * 2) % 5) as f32 * 0.072,
            -0.04,
        )
    });
    let lower = std::array::from_fn::<_, SIDES, _>(|i| radial(i, SIDES, 0.34, -0.47, 0.13));
    let mut mesh = Mesh::default();
    mesh.append_ring_strip(&upper, &waist);
    mesh.append_ring_strip(&waist, &lower);
    for i in 0..SIDES {
        let next = (i + 1) % SIDES;
        mesh.triangle(Vec3::Y * 0.47, upper[next], upper[i]);
        mesh.triangle(Vec3::NEG_Y * 0.49, lower[i], lower[next]);
    }
    mesh
}

const ISLAND_SIDES: usize = 24;

fn island_rim() -> [Vec3; ISLAND_SIDES] {
    std::array::from_fn(|i| {
        let angle = i as f32 * TAU / ISLAND_SIDES as f32;
        let radius = 4.65 + 0.59 * (angle * 3.0 + 1.0).sin() + 0.30 * (angle * 7.0 - 0.7).cos();
        let height = -0.06 + 0.13 * (angle * 5.0).sin() + 0.08 * (angle * 9.0).cos();
        radial(i, ISLAND_SIDES, radius, height, 0.0)
    })
}

fn island_surface() -> Mesh {
    let rim = island_rim();
    let inner: [Vec3; ISLAND_SIDES] = std::array::from_fn(|i| {
        let scale = 0.54 + 0.11 * (i as f32 * 1.3).sin();
        (rim[i] * scale).with_y(0.13 + (i as f32 * 1.9).sin() * 0.10)
    });
    let center = Vec3::new(-0.15, 0.21, 0.16);
    let moss_edge = rim.map(|p| (p * 0.965).with_y(p.y - 0.24));
    let mut mesh = Mesh::default();
    mesh.append_ring_strip(&inner, &rim);
    mesh.append_ring_strip(&rim, &moss_edge);
    for i in 0..ISLAND_SIDES {
        mesh.triangle(center, inner[(i + 1) % ISLAND_SIDES], inner[i]);
    }
    mesh
}

fn island_core() -> Mesh {
    let rim = island_rim();
    let upper = rim.map(|point| (point * 0.965).with_y(point.y - 0.24));
    let middle: [Vec3; ISLAND_SIDES] = std::array::from_fn(|i| {
        let scale = 0.83 + (i as f32 * 2.63).sin() * 0.11;
        (rim[i] * scale).with_y(-0.99 + (i as f32 * 2.41).cos() * 0.31)
    });
    let lower: [Vec3; ISLAND_SIDES] = std::array::from_fn(|i| {
        let scale = 0.48 + (i as f32 * 1.8).cos() * 0.10;
        (rim[i] * scale + Vec3::new(-0.28, 0.0, -0.08))
            .with_y(-2.01 + (i as f32 * 1.3).sin() * 0.38)
    });
    let foot: [Vec3; ISLAND_SIDES] = std::array::from_fn(|i| {
        (rim[i] * (0.18 + (i as f32 * 0.7).sin() * 0.04) + Vec3::new(-0.52, 0.0, -0.34))
            .with_y(-2.76 + (i as f32 * 0.96).cos() * 0.15)
    });
    let mut mesh = Mesh::default();
    mesh.append_ring_strip(&upper, &middle);
    mesh.append_ring_strip(&middle, &lower);
    mesh.append_ring_strip(&lower, &foot);
    let point = Vec3::new(-0.58, -3.09, -0.21);
    for i in 0..ISLAND_SIDES {
        mesh.triangle(point, foot[i], foot[(i + 1) % ISLAND_SIDES]);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mesh_has_valid_triangles_and_normals() {
        for (kind, mesh) in Geometry::new().meshes {
            assert!(!mesh.indices.is_empty(), "{kind:?}");
            for triangle in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = triangle.map(|index| mesh.vertices[index as usize]);
                let [pa, pb, pc] = [a, b, c].map(|vertex| Vec3::from(vertex.position));
                let normal = (pb - pa).cross(pc - pa);
                assert!(normal.length_squared() > 1e-14, "{kind:?}");
                for vertex in [a, b, c] {
                    let vertex_normal = Vec3::from(vertex.normal);
                    assert!(
                        (vertex_normal.length_squared() - 1.0).abs() < 1e-4,
                        "{kind:?}"
                    );
                    assert!(normal.dot(vertex_normal) > 0.0, "{kind:?}");
                }
            }
        }
    }

    #[test]
    fn procedural_lods_have_fewer_correctly_wound_triangles() {
        for (kind, mesh) in Geometry::new().meshes {
            if let Some(reduced) = reduced_mesh(kind, &mesh) {
                assert!(reduced.indices.len() <= mesh.indices.len() / 2, "{kind:?}");
                let full_bounds = crate::visibility::Bounds::from_mesh(&mesh).unwrap();
                for triangle in reduced.indices.as_chunks::<3>().0 {
                    let normal = triangle_normal(&reduced.vertices, *triangle);
                    assert_ne!(normal, Vec3::ZERO, "{kind:?}");
                    for &index in triangle {
                        let vertex = reduced.vertices[index as usize];
                        let point = Vec3::from_array(vertex.position);
                        assert!(
                            point.cmpge(full_bounds.min - Vec3::splat(1e-5)).all(),
                            "{kind:?}"
                        );
                        assert!(
                            point.cmple(full_bounds.max + Vec3::splat(1e-5)).all(),
                            "{kind:?}"
                        );
                        assert!(
                            normal.dot(Vec3::from_array(vertex.normal)) > 0.0,
                            "{kind:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn imported_lod_reduces_a_dense_mesh_and_preserves_its_outline() {
        const WIDTH: u32 = 96;
        let mut mesh = Mesh::default();
        for y in 0..WIDTH {
            for x in 0..WIDTH {
                let point = Vec3::new(x as f32, y as f32, 0.0) / (WIDTH - 1) as f32;
                mesh.vertices.push(Vertex::new(point, Vec3::Z));
                if y + 1 < WIDTH && x + 1 < WIDTH {
                    let a = y * WIDTH + x;
                    let b = a + 1;
                    let c = a + WIDTH + 1;
                    let d = a + WIDTH;
                    mesh.indices.extend([a, b, d, b, c, d]);
                }
            }
        }
        let lod = reduced_mesh(MeshKind::Imported { asset: 1, part: 0 }, &mesh)
            .expect("regular tessellated surfaces should produce a reduced mesh");
        assert!(lod.indices.len() < mesh.indices.len() / 2);
        assert_eq!(
            crate::visibility::Bounds::from_mesh(&lod),
            crate::visibility::Bounds::from_mesh(&mesh),
        );
    }
}
