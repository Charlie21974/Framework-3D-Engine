use super::{Bounds, GpuMesh, MeshBuffers, Renderer, wgpu};
use crate::animation::system::SkinnedPart;

impl Renderer {
    // Per-entity buffers form a suffix. Static instances keep their original batches.
    pub(super) fn clear_skinned(&mut self) {
        self.meshes.truncate(self.meshes.len() - self.skinned.len());
        self.skinned.clear();
    }

    pub fn update_skinned(&mut self, parts: Vec<SkinnedPart>) {
        if self.skinned.len() != parts.len()
            || parts.iter().any(|part| {
                self.skinned
                    .get(&part.entity)
                    .is_none_or(|&i| self.meshes[i].kind != part.kind)
            })
        {
            self.clear_skinned();
        }
        for part in parts {
            let Some(bounds) = Bounds::from_mesh(&part.mesh) else {
                continue;
            };
            let bytes = bytemuck::cast_slice(&part.mesh.vertices);
            let index = if let Some(&i) = self.skinned.get(&part.entity) {
                i
            } else {
                let Some(&base) = self.mesh_indices.get(&part.kind) else {
                    continue;
                };
                let source = &self.meshes[base];
                if source.full.vertices.size() != bytes.len() as u64 {
                    continue;
                }
                let vertices = self.state.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Animated vertices"),
                    size: bytes.len() as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let i = self.meshes.len();
                self.meshes.push(GpuMesh {
                    kind: part.kind,
                    bounds,
                    full: MeshBuffers {
                        vertices,
                        indices: source.full.indices.clone(),
                        index_count: source.full.index_count,
                    },
                    reduced: None,
                    material: source.material.clone(),
                    alpha_tested: source.alpha_tested,
                });
                self.skinned.insert(part.entity, i);
                i
            };
            let mesh = &mut self.meshes[index];
            mesh.bounds = bounds;
            self.state.queue.write_buffer(&mesh.full.vertices, 0, bytes);
        }
    }
}
