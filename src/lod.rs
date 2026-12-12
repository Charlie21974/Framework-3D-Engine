//! Mesh level-of-detail chains, shared by asset import and the renderer.
//!
//! Interface contract for the optimisation wave: the LOD worker owns how chains are built,
//! the renderer owns how a level is chosen and drawn. Level 0 is always the full mesh and
//! every later level has fewer triangles than the one before it.
#![allow(
    dead_code,
    reason = "interface added ahead of the renderer and import changes that use it"
)]

use std::sync::Arc;

use crate::geometry::{Mesh, MeshKind, reduced_mesh};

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

/// Build the chain for a mesh. Placeholder implementation: level 0 plus the existing
/// two-level reduction, switching at the renderer's current 48 px threshold.
pub fn lod_chain(kind: MeshKind, mesh: &Arc<Mesh>) -> LodChain {
    let mut chain = LodChain {
        levels: vec![Arc::clone(mesh)],
        thresholds: Vec::new(),
    };
    if let Some(reduced) = reduced_mesh(kind, mesh) {
        chain.levels.push(Arc::new(reduced));
        chain.thresholds.push(48.0);
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_starts_full_and_levels_follow_thresholds() {
        let geometry = crate::geometry::Geometry::new();
        let sphere = geometry.mesh(MeshKind::Sphere).unwrap();
        let mesh = Arc::new(Mesh {
            vertices: sphere.vertices.clone(),
            indices: sphere.indices.clone(),
        });
        let chain = lod_chain(MeshKind::Sphere, &mesh);
        assert!(Arc::ptr_eq(&chain.levels[0], &mesh));
        assert_eq!(chain.thresholds.len() + 1, chain.levels.len());
        assert!(chain.levels.len() <= MAX_LEVELS);
        assert_eq!(chain.level_for(1000.0), 0);
        assert_eq!(chain.level_for(1.0), chain.levels.len() - 1);
    }
}
