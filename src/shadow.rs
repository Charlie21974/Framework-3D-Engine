use glam::{Mat4, Vec2, Vec3};

use crate::visibility::Bounds;

pub struct Projection {
    pub matrix: Mat4,
    pub texel_size: f32,
    pub inverse_depth: f32,
}

pub fn fit(
    light: Vec3,
    receivers: Bounds,
    casters: impl Iterator<Item = Bounds>,
    resolution: u32,
) -> Projection {
    let up = if light.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let view = Mat4::look_to_rh(Vec3::ZERO, -light, up);
    let receiver = receivers.transformed(view);
    let half = (receiver.extent().truncate().max_element() * 1.08 + 0.18).max(0.5);
    let width = half * 2.0;
    let texel_size = width / resolution as f32;
    let center = (receiver.center().truncate() / texel_size).round() * texel_size;
    let low = center - Vec2::splat(half);
    let high = center + Vec2::splat(half);
    let mut min_z = receiver.min.z;
    let mut max_z = receiver.max.z;
    for bound in casters {
        let bound = bound.transformed(view);
        if bound.max.x >= low.x
            && bound.max.y >= low.y
            && bound.min.x <= high.x
            && bound.min.y <= high.y
        {
            min_z = min_z.min(bound.min.z);
            max_z = max_z.max(bound.max.z);
        }
    }
    let padding = (width * 0.04).max(0.25);
    let near = -max_z - padding;
    let far = -min_z + padding;
    let matrix = Mat4::orthographic_rh(low.x, high.x, low.y, high.y, near, far) * view;
    Projection {
        matrix,
        texel_size,
        inverse_depth: (far - near).recip(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_map_contains_receivers_and_offscreen_casters() {
        let light = Vec3::new(-0.2, 1.0, 0.4).normalize();
        let receivers = Bounds {
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
        };
        let shift = light * 12.0;
        let caster = Bounds {
            min: receivers.min + shift,
            max: receivers.max + shift,
        };
        let map = fit(light, receivers, [caster].into_iter(), 2048);
        assert!(map.texel_size > 0.0 && map.inverse_depth > 0.0);
        for point in receivers.corners().into_iter().chain(caster.corners()) {
            let p = map.matrix.project_point3(point);
            assert!(p.x.abs() <= 1.0 && p.y.abs() <= 1.0 && (0.0..=1.0).contains(&p.z));
        }
    }

    #[test]
    fn camera_receiver_motion_below_one_texel_leaves_the_grid_aligned() {
        let bounds = Bounds {
            min: -Vec3::ONE,
            max: Vec3::ONE,
        };
        let a = fit(Vec3::Y, bounds, std::iter::empty(), 1024);
        let offset = Vec3::X * (a.texel_size * 0.24);
        let shifted = Bounds {
            min: bounds.min + offset,
            max: bounds.max + offset,
        };
        let b = fit(Vec3::Y, shifted, std::iter::empty(), 1024);
        assert!(a.matrix.abs_diff_eq(b.matrix, 1e-6));
    }
}
