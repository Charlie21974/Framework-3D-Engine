//! CPU linear blend skinning into the renderer's normal vertex format.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

use crate::geometry::Vertex;

/// Source vertex for skinning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SkinVertex {
    pub position: [f32; 3],
    pub u: f32,
    pub normal: [f32; 3],
    pub v: f32,
    /// Indices into the mesh palette.
    pub joints: [u32; 4],
    /// Normalized to sum to one.
    pub weights: [f32; 4],
}

/// One skinned triangle mesh. `palette[i]` is (skeleton joint, inverse bind matrix).
#[derive(Clone, Debug, PartialEq)]
pub struct SkinnedMesh {
    pub name: String,
    pub color: [f32; 4],
    pub vertices: Vec<SkinVertex>,
    pub indices: Vec<u32>,
    pub palette: Vec<(usize, Mat4)>,
}

impl SkinnedMesh {
    /// Skin matrices from model-space joint matrices: `model[joint] * inverse_bind`.
    pub fn skin_matrices(&self, models: &[Mat4]) -> Vec<Mat4> {
        self.palette
            .iter()
            .map(|&(joint, inverse_bind)| {
                models.get(joint).copied().unwrap_or(Mat4::IDENTITY) * inverse_bind
            })
            .collect()
    }
}

/// Inverse-transpose of `m` up to a positive scale, built from cofactors so that
/// mirrored and non-uniformly scaled joints still give correct normals.
fn normal_matrix(m: Mat3) -> Mat3 {
    let (c0, c1, c2) = (m.x_axis, m.y_axis, m.z_axis);
    let cofactor = Mat3::from_cols(c1.cross(c2), c2.cross(c0), c0.cross(c1));
    let det = c0.dot(c1.cross(c2));
    cofactor * det.signum()
}

fn blended(matrices: &[Mat4], vertex: &SkinVertex) -> Mat4 {
    let mut m = Mat4::ZERO;
    for k in 0..4 {
        if vertex.weights[k] == 0.0 {
            continue;
        }
        let joint = matrices
            .get(vertex.joints[k] as usize)
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        m += joint * vertex.weights[k];
    }
    m
}

#[cfg(test)]
pub fn skin_cpu(vertices: &[SkinVertex], matrices: &[Mat4]) -> Vec<Vertex> {
    let mut out = Vec::new();
    skin_into(vertices, matrices, &mut out);
    out
}

/// Rigid parts share one transform and normal matrix across all vertices.
pub fn skin_into(vertices: &[SkinVertex], matrices: &[Mat4], out: &mut Vec<Vertex>) {
    let rigid = match matrices {
        [m] => Some((*m, normal_matrix(Mat3::from_mat4(*m)))),
        _ => None,
    };
    out.clear();
    out.extend(vertices.iter().map(|vertex| {
        let (m, normals) = rigid.unwrap_or_else(|| {
            let m = blended(matrices, vertex);
            (m, normal_matrix(Mat3::from_mat4(m)))
        });
        let position = m.transform_point3(Vec3::from(vertex.position));
        let source = Vec3::from(vertex.normal);
        let normal = normals * source;
        let length = normal.length();
        let normal = if length > 1e-12 {
            normal / length
        } else {
            source
        };
        Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            uv: [vertex.u, vertex.v],
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn cpu_skinning_blends_joint_matrices_and_fixes_normals() {
        let vertex = SkinVertex {
            position: [1.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            joints: [0, 1, 0, 0],
            weights: [0.5, 0.5, 0.0, 0.0],
            ..SkinVertex::default()
        };
        let lifted = Mat4::from_translation(Vec3::Y * 2.0);
        let out = skin_cpu(&[vertex], &[Mat4::IDENTITY, lifted]);
        assert_eq!(out[0].position, [1.0, 1.0, 0.0]);
        // A squashed joint must tilt normals the other way from positions.
        let squash = Mat4::from_scale(Vec3::new(1.0, 0.25, 1.0))
            * Mat4::from_quat(Quat::from_rotation_z(0.5));
        let slanted = SkinVertex {
            normal: Vec3::new(1.0, 1.0, 0.0).normalize().to_array(),
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..vertex
        };
        let out = skin_cpu(&[slanted], &[squash]);
        let expected = (Mat3::from_mat4(squash).inverse().transpose() * Vec3::from(slanted.normal))
            .normalize();
        assert!((Vec3::from(out[0].normal) - expected).length() < 1e-5);
        // Mirroring keeps normals pointing outwards.
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let out = skin_cpu(&[slanted], &[mirror]);
        assert!(
            (Vec3::from(out[0].normal) - Vec3::new(-1.0, 1.0, 0.0).normalize()).length() < 1e-5
        );
    }
}
