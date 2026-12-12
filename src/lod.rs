//! Mesh level-of-detail chains, shared by asset import and the renderer.
//!
//! The renderer chooses levels from these descending pixel thresholds.
//! Level 0 is full resolution. Each subsequent level has fewer triangles.

use std::sync::Arc;

use crate::geometry::{Mesh, MeshKind, Vertex, prism};

/// Most levels a chain holds, including level 0.
pub const MAX_LEVELS: usize = 4;

/// Detail levels of one mesh.
#[derive(Clone)]
pub struct LodChain {
    /// Level 0 first; never empty, at most [`MAX_LEVELS`].
    pub levels: Vec<Arc<Mesh>>,
    /// `thresholds[i]` is the projected size in pixels (bounding-sphere diameter on screen)
    /// below which level `i + 1` is used. One shorter than `levels`, strictly decreasing.
    pub thresholds: Vec<f32>,
}

impl LodChain {
    /// The level to draw for an object whose bounds cover `pixels` on screen.
    pub fn level_for(&self, pixels: f32) -> usize {
        self.thresholds
            .iter()
            .take_while(|&&threshold| pixels < threshold)
            .count()
    }
}

fn adapter(vertices: &[Vertex]) -> meshopt::VertexDataAdapter<'_> {
    meshopt::VertexDataAdapter::new(bytemuck::cast_slice(vertices), size_of::<Vertex>(), 0).unwrap()
}

pub(crate) fn optimize(mut mesh: Mesh) -> Mesh {
    if !mesh.indices.is_empty() {
        meshopt::optimize_vertex_cache_in_place(&mut mesh.indices, mesh.vertices.len());
        meshopt::optimize_overdraw_in_place(&mut mesh.indices, &adapter(&mesh.vertices), 1.05);
        let used = meshopt::optimize_vertex_fetch_in_place(&mut mesh.indices, &mut mesh.vertices);
        mesh.vertices.truncate(used);
    }
    mesh
}

/// Imported chains are shared by all instances. A weak source key lets the next
/// insertion reclaim reduced levels after a scene closes.
pub fn lod_chain(kind: MeshKind, mesh: &Arc<Mesh>) -> LodChain {
    use std::sync::{Mutex, Weak};
    type Entry = (Weak<Mesh>, LodChain);
    static CACHE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
    if !matches!(kind, MeshKind::Imported { .. }) {
        return build(kind, mesh);
    }
    let key = Arc::downgrade(mesh);
    if let Some((_, chain)) = CACHE.lock().unwrap().iter().find(|(k, _)| k.ptr_eq(&key)) {
        return chain.clone();
    }
    let chain = build(kind, mesh);
    let mut cache = CACHE.lock().unwrap();
    cache.retain(|(k, _)| k.strong_count() > 0);
    cache.push((key, chain.clone()));
    chain
}

fn build(kind: MeshKind, mesh: &Mesh) -> LodChain {
    let full = optimize(Mesh {
        vertices: mesh.vertices.clone(),
        indices: mesh.indices.clone(),
    });
    let mut chain = LodChain {
        levels: vec![Arc::new(full)],
        thresholds: Vec::new(),
    };
    let Some(bounds) = crate::visibility::Bounds::from_mesh(mesh) else {
        return chain;
    };
    let diameter = 2.0 * bounds.extent().length();
    if diameter <= 0.0 || kind == MeshKind::Cube {
        return chain;
    }
    let data = adapter(&mesh.vertices);
    let scale = meshopt::simplify_scale(&data);
    let attrs: Vec<_> = mesh
        .vertices
        .iter()
        .map(|v| [v.normal[0], v.normal[1], v.normal[2], v.uv[0], v.uv[1]])
        .collect();
    let imported = matches!(kind, MeshKind::Imported { .. });
    let mut locks = vec![false; mesh.vertices.len()];
    if imported {
        // Pin both copies of a split UV, so permissive normal collapses cannot tear it.
        let mut first = std::collections::HashMap::new();
        for (i, v) in mesh.vertices.iter().enumerate() {
            let j = *first.entry(v.position.map(f32::to_bits)).or_insert(i);
            if v.uv != mesh.vertices[j].uv || locks[j] {
                locks[i] = true;
                locks[j] = true;
            }
        }
    }
    let mut options = meshopt::SimplifyOptions::LockBorder;
    let flat = matches!(
        kind,
        MeshKind::Rock | MeshKind::IslandSurface | MeshKind::IslandCore
    );
    if flat || imported {
        options |= meshopt::SimplifyOptions::Permissive;
    }
    const LIMIT: f32 = 0.12;
    for (step, percent) in [50, 25, 10].into_iter().enumerate() {
        let target = (mesh.indices.len() / 3 * percent / 100).max(1) * 3;
        let mut error = 0.;
        let candidate = if matches!(kind, MeshKind::Cylinder | MeshKind::Cone) {
            let cone = kind == MeshKind::Cone;
            let sides = if cone { 5 } else { [12, 6, 5][step] };
            // Radial sagitta of an inscribed regular polygon.
            error = 0.5 * (1. - (std::f32::consts::PI / sides as f32).cos()) / scale;
            prism(sides, cone)
        } else if percent == 10 && matches!(kind, MeshKind::Sphere | MeshKind::Torus) {
            // At 10% meshopt folds a pole triangle on the sphere and
            // crosses the thin torus tube. Sample the parametric surfaces
            // at the target triangle budget, bounding both angular errors.
            let sagitta = |n: f32| 1. - (std::f32::consts::PI / n).cos();
            if kind == MeshKind::Sphere {
                error = 0.5 * (sagitta(12.) + sagitta(12.)) / scale;
                crate::geometry::sphere(12, 6)
            } else {
                error = (0.5 * sagitta(24.) + 0.022 * sagitta(3.)) / scale;
                crate::geometry::torus(24, 3)
            }
        } else {
            let mut indices = meshopt::simplify_with_attributes_and_locks(
                &mesh.indices,
                &data,
                bytemuck::cast_slice(&attrs),
                &[0.05, 0.05, 0.05, 0.1, 0.1],
                size_of::<[f32; 5]>(),
                &locks,
                target,
                LIMIT,
                options,
                Some(&mut error),
            );
            // Sloppy clustering can smear UV islands even with seam vertices pinned.
            if percent == 10 && indices.len() > target && !flat && !locks.contains(&true) {
                // Sloppy has no LockBorder option. Pin open edges explicitly.
                let mut edges = std::collections::HashSet::new();
                for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
                    for (i, j) in [(a, b), (b, c), (c, a)] {
                        if !edges.remove(&(j, i)) {
                            edges.insert((i, j));
                        }
                    }
                }
                for (i, j) in edges {
                    locks[i as usize] = true;
                    locks[j as usize] = true;
                }
                let mut coarse_error = 0.;
                let coarse = meshopt::simplify_sloppy_with_locks(
                    &mesh.indices,
                    &data,
                    &locks,
                    target,
                    LIMIT,
                    Some(&mut coarse_error),
                );
                if !coarse.is_empty() && coarse.len() < indices.len() && coarse_error <= LIMIT {
                    indices = coarse;
                    error = coarse_error;
                }
            }
            if flat {
                let mut reduced = Mesh::default();
                for tri in indices.as_chunks::<3>().0 {
                    let [a, b, c] =
                        tri.map(|i| glam::Vec3::from(mesh.vertices[i as usize].position));
                    reduced.triangle(a, b, c);
                }
                reduced
            } else {
                Mesh {
                    indices,
                    vertices: mesh.vertices.clone(),
                }
            }
        };
        if candidate.indices.is_empty()
            || candidate.indices.len() * 5 > chain.levels.last().unwrap().indices.len() * 4
            || error > LIMIT
        {
            break;
        }
        // Projected error = pixels * (relative error * meshopt scale) / (2R).
        // Solve for one pixel. Cap near-lossless switches and separate ties.
        let ceiling = chain.thresholds.last().map_or(1024., |x| x * 0.9);
        chain
            .thresholds
            .push((diameter / (error * scale)).min(ceiling));
        chain.levels.push(Arc::new(optimize(candidate)));
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;
    fn triangles(mesh: &Mesh) -> Vec<[[u32; 8]; 3]> {
        let mut triangles: Vec<_> = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| bytemuck::cast(mesh.vertices[i as usize])))
            .collect();
        triangles.sort_unstable();
        triangles
    }
    fn check(name: &str, kind: MeshKind, mesh: &Arc<Mesh>) -> LodChain {
        let start = std::time::Instant::now();
        let c = lod_chain(kind, mesh);
        println!(
            "{name} {:?} {:?}",
            start.elapsed(),
            c.levels
                .iter()
                .map(|m| m.indices.len() / 3)
                .collect::<Vec<_>>()
        );
        assert_eq!(triangles(mesh), triangles(&c.levels[0]));
        assert!(c.levels.len() <= MAX_LEVELS);
        assert!(
            c.levels
                .iter()
                .all(|m| m.indices.len() >= 3 && m.indices.len() % 3 == 0)
        );
        assert!(
            c.levels
                .windows(2)
                .all(|p| p[0].indices.len() > p[1].indices.len())
        );
        assert_eq!(c.thresholds.len() + 1, c.levels.len());
        assert!(c.thresholds.windows(2).all(|p| p[0] > p[1]));
        for (i, &t) in c.thresholds.iter().enumerate() {
            assert_eq!(c.level_for(t), i);
            assert_eq!(c.level_for(t.next_down()), i + 1);
        }
        assert_eq!(c.level_for(0.), c.levels.len() - 1);
        c
    }
    #[test]
    fn primitives() {
        for (kind, m) in crate::geometry::Geometry::new().meshes {
            let c = check(kind.label(), kind, &m);
            if kind == MeshKind::Sphere {
                assert_eq!(c.levels.len(), 4);
            } else if kind != MeshKind::Cube {
                assert!(c.levels.len() > 1);
            }
        }
    }
    #[test]
    fn library_model() {
        let root = std::path::Path::new("assets/library");
        if !root.join("library.json").exists() {
            return;
        }
        let lib = crate::library::Library::open(root).unwrap();
        if lib.entry("Barrel_01").is_none() {
            return;
        }
        let asset = lib.load_model("Barrel_01", &Default::default(), 1).unwrap();
        assert!(!asset.parts.is_empty());
        for p in asset.parts {
            let kind = MeshKind::Imported { asset: 1, part: 0 };
            let c = check(&p.name, kind, &p.mesh);
            assert!(c.levels.len() > 1);
            assert!(Arc::ptr_eq(
                &c.levels[1],
                &lod_chain(kind, &p.mesh).levels[1]
            ));
        }
    }
}
