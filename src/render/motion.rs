//! Per-object motion for motion vectors.
//!
//! The forward pass writes each object's own displacement into the velocity target and the
//! TAA motion pass adds the camera reprojection on top (see taa.wgsl `motion`). Static
//! instances carry `Instance::motion == 0` and cost nothing beyond a branch. Moving instances
//! point at a record in one storage buffer (group 0, binding 1):
//!
//! - vec4 0..3: rows 0 to 2 of the previous frame's model matrix (affine);
//! - vec4 3: x = bit pattern of 1 + the first vec4 of the previous skinned vertices, or 0.
//!
//! Previous skinned vertices follow the records, copied on the GPU from the spare half of each
//! skinned mesh's double-buffered vertex stream (`crate::geometry::Vertex`, two vec4 each).
use std::collections::HashMap;

use glam::Mat4;

use super::{Renderer, wgpu};

/// A frame-to-frame jump longer than this is a teleport, respawn or reused entity ID: the
/// object restarts without motion instead of producing a huge vector.
pub(super) const TELEPORT_DISTANCE: f32 = 8.0;
const VERTEX_VEC4S: u64 = (size_of::<crate::geometry::Vertex>() / 16) as u64;
const VEC4: u64 = 16;

/// Previous-frame model of an entity that was drawn last frame with matrix `previous`.
pub(super) fn previous_model(previous: Mat4, model: Mat4) -> Mat4 {
    let jump = (model.w_axis - previous.w_axis).truncate().length();
    if previous.is_finite() && jump <= TELEPORT_DISTANCE {
        previous
    } else {
        model
    }
}

/// CPU side of one frame's motion records.
#[derive(Default)]
pub(super) struct Records {
    rows: Vec<[[f32; 4]; 3]>,
    /// 0 without skinning, otherwise 1 + index into `skins`.
    skin: Vec<u32>,
    /// Vertex count of each previous skinned stream.
    skins: Vec<u64>,
}

impl Records {
    pub fn clear(&mut self) {
        self.rows.clear();
        self.skin.clear();
        self.skins.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Adds a record and returns the `Instance::motion` value that refers to it.
    pub fn push(&mut self, previous: Mat4, skin_vertices: Option<u64>) -> u32 {
        let index = self.rows.len() as u32;
        let rows = previous.transpose().to_cols_array_2d();
        self.rows.push([rows[0], rows[1], rows[2]]);
        self.skin.push(skin_vertices.map_or(0, |vertices| {
            self.skins.push(vertices);
            self.skins.len() as u32
        }));
        1 + index * 4
    }

    /// Storage contents for the records and the first vec4 of each previous skinned stream.
    pub fn finish(&self) -> (Vec<[f32; 4]>, Vec<u64>) {
        let mut bases = Vec::with_capacity(self.skins.len());
        let mut next = self.rows.len() as u64 * 4;
        for &vertices in &self.skins {
            bases.push(next);
            next += vertices * VERTEX_VEC4S;
        }
        let mut data = Vec::with_capacity(self.rows.len() * 4);
        for (rows, &skin) in self.rows.iter().zip(&self.skin) {
            data.extend_from_slice(rows);
            let base = if skin == 0 {
                0
            } else {
                1 + bases[skin as usize - 1] as u32
            };
            data.push([f32::from_bits(base), 0.0, 0.0, 0.0]);
        }
        (data, bases)
    }

    /// Total vec4s including the skinned streams.
    fn len(&self) -> u64 {
        self.rows.len() as u64 * 4 + self.skins.iter().sum::<u64>() * VERTEX_VEC4S
    }
}

/// Vertex stream of the previous frame for one skinned entity.
pub(super) struct SkinHistory {
    pub spare: wgpu::Buffer,
    /// `spare` holds the pose drawn last frame.
    pub has_previous: bool,
    /// A new pose arrived since the last render, so `spare` differs from the current pose.
    pub updated: bool,
}

pub(super) struct Motion {
    pub buffer: wgpu::Buffer,
    pub records: Records,
    pub skins: HashMap<u32, SkinHistory>,
    /// Some instance moved in the last prepared frame.
    pub active: bool,
    copies: Vec<(wgpu::Buffer, u64)>,
}

fn storage(device: &wgpu::Device, vec4s: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Previous transforms"),
        size: vec4s.max(256).next_power_of_two() * VEC4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Motion {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: storage(device, 0),
            records: Records::default(),
            skins: HashMap::new(),
            active: false,
            copies: Vec::new(),
        }
    }
}

impl Renderer {
    /// Assigns motion records to this frame's candidates and uploads them. Without valid
    /// history (first frame, camera cut, TAA off) every instance is static.
    pub(super) fn assign_motion(&mut self, valid: bool) {
        let motion = &mut self.motion;
        motion.records.clear();
        motion.copies.clear();
        let mut sources = Vec::new();
        // Tracks movement even when it is not drawn, so the next frame rebuilds candidates
        // instead of reusing a stale `previous`.
        motion.active = false;
        for c in self.candidates.iter_mut().flatten() {
            c.instance.motion = 0;
            let skin = motion.skins.get(&c.id).filter(|h| {
                h.has_previous && h.updated && self.skinned.get(&c.id) == Some(&c.mesh)
            });
            if c.previous == c.model && skin.is_none() {
                continue;
            }
            motion.active = true;
            if !valid {
                continue;
            }
            let vertices = skin.map(|h| h.spare.size() / (VERTEX_VEC4S * VEC4));
            c.instance.motion = motion.records.push(c.previous, vertices);
            sources.extend(skin.map(|h| h.spare.clone()));
        }
        for history in motion.skins.values_mut() {
            history.updated = false;
        }
        if motion.records.is_empty() {
            return;
        }
        let needed = motion.records.len();
        if motion.buffer.size() < needed * VEC4 {
            motion.buffer = storage(&self.state.device, needed);
            self.frame_group = frame_group(
                &self.state.device,
                &self.frame_layout,
                &self.frame_uniform,
                &motion.buffer,
            );
        }
        let (data, bases) = motion.records.finish();
        self.state
            .queue
            .write_buffer(&motion.buffer, 0, bytemuck::cast_slice(&data));
        motion.copies = sources.into_iter().zip(bases).collect();
    }

    /// Copies last frame's skinned vertices next to the records. Encode before the forward pass.
    pub(super) fn encode_motion(&self, encoder: &mut wgpu::CommandEncoder) {
        for (source, base) in &self.motion.copies {
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &self.motion.buffer,
                base * VEC4,
                source.size(),
            );
        }
    }
}

/// Group 0 of forward pipelines: the frame uniform and the motion records.
pub(super) fn frame_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    motion: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Viewport uniforms"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: motion.as_entire_binding(),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    #[test]
    fn small_moves_keep_history_and_teleports_reset_it() {
        let before = Mat4::from_translation(Vec3::new(1.0, 0.0, 2.0));
        let walked =
            Mat4::from_rotation_translation(Quat::from_rotation_y(0.2), Vec3::new(1.1, 0.0, 2.0));
        assert_eq!(previous_model(before, walked), before);
        let teleported = Mat4::from_translation(Vec3::new(40.0, 0.0, 2.0));
        assert_eq!(previous_model(before, teleported), teleported);
        let broken = Mat4::from_translation(Vec3::splat(f32::NAN));
        assert_eq!(previous_model(broken, walked), walked);
    }

    #[test]
    fn records_pack_previous_rows_and_skinned_streams() {
        let mut records = Records::default();
        assert!(records.is_empty());
        let a = Mat4::from_translation(Vec3::new(3.0, 4.0, 5.0));
        let b = Mat4::from_scale(Vec3::splat(2.0));
        assert_eq!(records.push(a, None), 1);
        assert_eq!(records.push(b, Some(10)), 5);
        assert_eq!(records.push(a, Some(3)), 9);
        let (data, bases) = records.finish();
        assert_eq!(data.len(), 12);
        // Rows of `a`: translation in the w lanes.
        assert_eq!(data[0], [1.0, 0.0, 0.0, 3.0]);
        assert_eq!(data[2], [0.0, 0.0, 1.0, 5.0]);
        assert_eq!(data[3][0].to_bits(), 0);
        assert_eq!(data[5], [0.0, 2.0, 0.0, 0.0]);
        // Streams follow the 12 record vec4s, two vec4s per vertex.
        assert_eq!(bases, [12, 32]);
        assert_eq!(data[7][0].to_bits(), 13);
        assert_eq!(data[11][0].to_bits(), 33);
        assert_eq!(records.len(), 12 + 26);
        records.clear();
        assert!(records.is_empty() && records.finish().1.is_empty());
    }
}
