use super::{GpuMesh, MeshBuffers, Renderer, motion::SkinHistory, wgpu};
use crate::animation::system::SkinnedPart;

impl Renderer {
    // Per-entity buffers form a suffix. Static instances keep their original batches.
    pub(super) fn clear_skinned(&mut self) {
        self.meshes.truncate(self.meshes.len() - self.skinned.len());
        self.skinned.clear();
        self.motion.skins.clear();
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
            let Some(bounds) = part.bounds else {
                continue;
            };
            let bytes = bytemuck::cast_slice(&part.mesh.vertices);
            let vertices = |device: &wgpu::Device| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Animated vertices"),
                    size: bytes.len() as u64,
                    // The previous pose is copied next to the motion records.
                    usage: wgpu::BufferUsages::VERTEX
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };
            let index = if let Some(&i) = self.skinned.get(&part.entity) {
                // Double buffering: the stream drawn last frame becomes the previous pose.
                if let Some(history) = self.motion.skins.get_mut(&part.entity) {
                    std::mem::swap(&mut self.meshes[i].full.vertices, &mut history.spare);
                    history.has_previous = true;
                    history.updated = true;
                }
                i
            } else {
                let Some(&base) = self.mesh_indices.get(&part.kind) else {
                    continue;
                };
                let source = &self.meshes[base];
                if source.full.vertices.size() != bytes.len() as u64 {
                    continue;
                }
                let i = self.meshes.len();
                let mesh = GpuMesh {
                    kind: part.kind,
                    bounds,
                    full: MeshBuffers {
                        vertices: vertices(&self.state.device),
                        indices: source.full.indices.clone(),
                        index_count: source.full.index_count,
                    },
                    reduced: None,
                    material: source.material.clone(),
                    alpha_tested: source.alpha_tested,
                };
                self.meshes.push(mesh);
                self.skinned.insert(part.entity, i);
                self.motion.skins.insert(
                    part.entity,
                    SkinHistory {
                        spare: vertices(&self.state.device),
                        has_previous: false,
                        updated: true,
                    },
                );
                i
            };
            let mesh = &mut self.meshes[index];
            mesh.bounds = bounds;
            self.state.queue.write_buffer(&mesh.full.vertices, 0, bytes);
        }
    }
}
