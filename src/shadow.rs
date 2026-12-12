use glam::{Mat4, Vec2, Vec3};

use crate::visibility::Bounds;

pub const MAX_CASCADES: usize = 4;
/// Blend between logarithmic (1) and uniform (0) split placement (Zhang et al. 2006).
const SPLIT_LAMBDA: f32 = 0.78;
/// Cascade radii snap up to this many steps per octave, so their texel size only changes
/// when the shadowed range changes noticeably.
const RADIUS_STEPS: f32 = 16.0;
/// Shadowed-range endpoints snap to this many steps per octave.
const RANGE_STEPS: f32 = 8.0;

/// Camera parameters needed to slice the view frustum.
#[derive(Clone, Copy, Debug)]
pub struct CameraFrustum {
    pub eye: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    /// Tangents of half the horizontal and vertical fields of view.
    pub tan_half: Vec2,
    pub near: f32,
    pub far: f32,
}

impl CameraFrustum {
    /// Decomposes a symmetric perspective view-projection (`perspective_rh * look_at_rh`).
    pub fn from_view_projection(view_projection: Mat4) -> Option<Self> {
        let rows = [0, 1, 2, 3].map(|index| view_projection.row(index));
        let scale = Vec2::new(rows[0].truncate().length(), rows[1].truncate().length());
        let forward = rows[3].truncate().try_normalize()?;
        let right = rows[0].truncate() / scale.x;
        let up = rows[1].truncate() / scale.y;
        // Clip x, y and w vanish at the eye, which fixes its position in the camera basis.
        let basis = glam::Mat3::from_cols(right, up, forward).transpose();
        let offsets = Vec3::new(-rows[0].w / scale.x, -rows[1].w / scale.y, -rows[3].w);
        let eye = basis.inverse() * offsets;
        // Clip z = b - r * depth with depth = clip w, so near and far solve z = 0 and z = w.
        let r = -rows[2].truncate().dot(forward);
        let b = rows[2].w - r * forward.dot(eye);
        let depth_of = |ndc: f32| b / (ndc + r);
        let (near, far) = (depth_of(0.0), depth_of(1.0));
        let frustum = Self {
            eye,
            forward,
            up,
            tan_half: scale.recip(),
            near,
            far,
        };
        (frustum.is_finite() && near > 0.0 && far > near).then_some(frustum)
    }

    fn is_finite(&self) -> bool {
        self.eye.is_finite()
            && self.forward.is_finite()
            && self.tan_half.is_finite()
            && self.near.is_finite()
            && self.far.is_finite()
    }

    /// View depth range of a world-space box along the view axis.
    pub fn depth_range(&self, bounds: Bounds) -> (f32, f32) {
        let center = (bounds.center() - self.eye).dot(self.forward);
        let extent = bounds.extent().dot(self.forward.abs());
        (center - extent, center + extent)
    }

    #[cfg(test)]
    fn slice_corners(&self, near: f32, far: f32) -> [Vec3; 8] {
        let mut corners = [Vec3::ZERO; 8];
        let right = self.forward.cross(self.up);
        for (index, corner) in corners.iter_mut().enumerate() {
            let depth = if index < 4 { near } else { far };
            let x = if index & 1 == 0 { -1.0 } else { 1.0 };
            let y = if index & 2 == 0 { -1.0 } else { 1.0 };
            *corner = self.eye
                + self.forward * depth
                + right * (x * depth * self.tan_half.x)
                + self.up * (y * depth * self.tan_half.y);
        }
        corners
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Cascade {
    /// World to shadow clip space.
    pub matrix: Mat4,
    /// World-space size of one shadow texel.
    pub texel_size: f32,
    /// World-space distance spanned by shadow depth 0..1.
    pub depth_range: f32,
    /// Light-space box covered by the cascade, for caster culling.
    pub light_bounds: Bounds,
    /// View depth where this cascade's slice begins. On-screen receivers nearer than this
    /// fall inside an earlier cascade, which the shader selects first.
    pub start: f32,
}

impl Cascade {
    /// Whether a light-space caster box can cast into this cascade.
    pub fn receives_from(&self, caster: Bounds) -> bool {
        let lit = self.light_bounds;
        caster.max.x >= lit.min.x
            && caster.min.x <= lit.max.x
            && caster.max.y >= lit.min.y
            && caster.min.y <= lit.max.y
            && caster.max.z >= lit.min.z
    }
}

/// World-to-light rotation shared by all cascades.
pub fn light_view(light: Vec3) -> Mat4 {
    let up = if light.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    Mat4::look_to_rh(Vec3::ZERO, -light, up)
}

/// Practical split scheme: blends logarithmic and uniform slice boundaries.
pub fn split_depths(near: f32, far: f32, count: usize) -> [f32; MAX_CASCADES + 1] {
    let count = count.clamp(1, MAX_CASCADES);
    let mut splits = [far; MAX_CASCADES + 1];
    splits[0] = near;
    for (index, split) in splits.iter_mut().enumerate().take(count).skip(1) {
        let t = index as f32 / count as f32;
        let logarithmic = near * (far / near).powf(t);
        let uniform = near + (far - near) * t;
        *split = SPLIT_LAMBDA * logarithmic + (1.0 - SPLIT_LAMBDA) * uniform;
    }
    splits
}

/// Smallest sphere around a frustum slice, measured along the view axis. It depends only on
/// the slice depths and field of view, so it stays the same size as the camera turns.
fn slice_sphere(near: f32, far: f32, tan_half: Vec2) -> (f32, f32) {
    let spread = tan_half.length_squared();
    let center = ((near + far) * (1.0 + spread) * 0.5).min(far);
    let to_near = ((center - near).powi(2) + near * near * spread).sqrt();
    let to_far = ((far - center).powi(2) + far * far * spread).sqrt();
    (center, to_near.max(to_far))
}

fn snap_up(value: f32, steps: f32) -> f32 {
    ((value.log2() * steps).ceil() / steps).exp2()
}

fn snap_down(value: f32, steps: f32) -> f32 {
    ((value.log2() * steps).floor() / steps).exp2()
}

/// Fits stable cascades: bounding spheres of the view slices, snapped to the texel grid in a
/// fixed light basis, with depth ranges extended toward the light to include `casters`
/// (light-space boxes).
pub fn fit_cascades(
    light_view: Mat4,
    camera: &CameraFrustum,
    (near, far): (f32, f32),
    count: usize,
    resolution: u32,
    casters: &[Bounds],
) -> Vec<Cascade> {
    let count = count.clamp(1, MAX_CASCADES);
    let splits = split_depths(near, far, count);
    (0..count)
        .map(|index| {
            let (depth, radius) = slice_sphere(splits[index], splits[index + 1], camera.tan_half);
            let radius = snap_up(radius.max(0.05), RADIUS_STEPS);
            let texel_size = 2.0 * radius / resolution as f32;
            let center = light_view.transform_point3(camera.eye + camera.forward * depth);
            let snapped = (center.truncate() / texel_size).round() * texel_size;
            let low = snapped - Vec2::splat(radius);
            let high = snapped + Vec2::splat(radius);
            let min_z = center.z - radius;
            let mut max_z = center.z + radius;
            for caster in casters {
                if caster.max.x >= low.x
                    && caster.min.x <= high.x
                    && caster.max.y >= low.y
                    && caster.min.y <= high.y
                    && caster.max.z >= min_z
                {
                    max_z = max_z.max(caster.max.z);
                }
            }
            let padding = radius * 0.02 + 0.05;
            let (near_plane, far_plane) = (-max_z - padding, -min_z + padding);
            Cascade {
                matrix: Mat4::orthographic_rh(low.x, high.x, low.y, high.y, near_plane, far_plane)
                    * light_view,
                texel_size,
                depth_range: far_plane - near_plane,
                light_bounds: Bounds {
                    min: low.extend(min_z - padding),
                    max: high.extend(max_z + padding),
                },
                start: splits[index],
            }
        })
        .collect()
}

/// Keeps the shadowed depth range on a coarse logarithmic grid with hysteresis, so cascade
/// sizes stay fixed while orbiting and only change when the visible range really changes.
#[derive(Clone, Copy, Debug, Default)]
pub struct StableRange {
    near: f32,
    far: f32,
}

impl StableRange {
    pub fn update(&mut self, near: f32, far: f32) -> (f32, f32) {
        let far = far.max(near * 2.0);
        if self.far <= 0.0 || far > self.far || far < self.far * 0.7 {
            self.far = snap_up(far, RANGE_STEPS);
        }
        if self.near <= 0.0 || near < self.near || near > self.near * 1.6 {
            self.near = snap_down(near, RANGE_STEPS);
        }
        self.near = self.near.min(self.far * 0.5);
        (self.near, self.far)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(eye: Vec3, target: Vec3) -> (Mat4, CameraFrustum) {
        let view_projection = Mat4::perspective_rh(42_f32.to_radians(), 16.0 / 9.0, 0.02, 300.0)
            * Mat4::look_at_rh(eye, target, Vec3::Y);
        let frustum = CameraFrustum::from_view_projection(view_projection).expect("perspective");
        (view_projection, frustum)
    }

    #[test]
    fn decomposes_the_editor_camera_projection() {
        let eye = Vec3::new(3.0, 4.0, 9.0);
        let (view_projection, frustum) = camera(eye, Vec3::new(-1.0, 0.5, 0.0));
        assert!(frustum.eye.abs_diff_eq(eye, 1e-3), "{:?}", frustum.eye);
        assert!((frustum.near - 0.02).abs() < 1e-4, "{}", frustum.near);
        assert!((frustum.far - 300.0).abs() < 0.5, "{}", frustum.far);
        let expected = (Vec3::new(-1.0, 0.5, 0.0) - eye).normalize();
        assert!(frustum.forward.abs_diff_eq(expected, 1e-5));
        // Far corners of the decomposed frustum land on the clip-space corners.
        for corner in frustum.slice_corners(1.0, 50.0) {
            let ndc = view_projection.project_point3(corner);
            assert!(ndc.x.abs() <= 1.0001 && ndc.y.abs() <= 1.0001, "{ndc}");
        }
    }

    #[test]
    fn practical_splits_lie_between_uniform_and_logarithmic() {
        let splits = split_depths(0.5, 80.0, 4);
        assert_eq!(splits[0], 0.5);
        assert_eq!(splits[4], 80.0);
        for index in 1..4 {
            let t = index as f32 / 4.0;
            let logarithmic = 0.5 * 160_f32.powf(t);
            let uniform = 0.5 + 79.5 * t;
            assert!(splits[index] > splits[index - 1]);
            assert!(splits[index] >= logarithmic && splits[index] <= uniform);
        }
        assert_eq!(split_depths(1.0, 9.0, 1)[1], 9.0);
    }

    #[test]
    fn every_cascade_contains_its_view_slice_and_the_casters_above_it() {
        let (_, frustum) = camera(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 1.0, -4.0));
        let light = Vec3::new(-0.6, 0.65, 0.3).normalize();
        let basis = light_view(light);
        let tower = Bounds {
            min: Vec3::new(-1.0, 0.0, -10.0),
            max: Vec3::new(1.0, 60.0, -8.0),
        };
        let casters = [tower.transformed(basis)];
        let cascades = fit_cascades(basis, &frustum, (0.5, 60.0), 4, 2048, &casters);
        let splits = split_depths(0.5, 60.0, 4);
        for (index, cascade) in cascades.iter().enumerate() {
            for corner in frustum.slice_corners(splits[index], splits[index + 1]) {
                let p = cascade.matrix.project_point3(corner);
                assert!(p.x.abs() <= 1.0 && p.y.abs() <= 1.0, "cascade {index}: {p}");
                assert!((0.0..=1.0).contains(&p.z), "cascade {index}: {p}");
            }
            assert!(cascade.texel_size > 0.0 && cascade.depth_range > 0.0);
        }
        // The top of the tower lies far toward the light but still renders into the last map.
        let top = cascades[3]
            .matrix
            .project_point3(Vec3::new(0.0, 60.0, -9.0));
        assert!((0.0..=1.0).contains(&top.z), "{top}");
        assert!(cascades[3].receives_from(casters[0]));
    }

    #[test]
    fn cascades_move_in_whole_texels_and_keep_their_size_when_the_camera_moves() {
        let light = Vec3::new(0.3, 0.8, -0.2).normalize();
        let basis = light_view(light);
        let (_, a) = camera(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 1.0, -4.0));
        let (_, b) = camera(Vec3::new(0.37, 2.11, 7.6), Vec3::new(1.3, 1.0, -4.2));
        let first = fit_cascades(basis, &a, (0.5, 60.0), 3, 1024, &[]);
        let second = fit_cascades(basis, &b, (0.5, 60.0), 3, 1024, &[]);
        let probe = Vec3::new(0.4, 0.2, -3.0);
        for (before, after) in first.iter().zip(&second) {
            assert_eq!(before.texel_size, after.texel_size);
            let texels = |matrix: Mat4| {
                let p = matrix.project_point3(probe);
                Vec2::new(p.x, p.y) * 0.5 * 1024.0
            };
            let shift = texels(after.matrix) - texels(before.matrix);
            assert!(shift.abs_diff_eq(shift.round(), 2e-2), "{shift}");
        }
    }

    #[test]
    fn stable_range_ignores_small_changes_and_follows_large_ones() {
        let mut range = StableRange::default();
        let (near, far) = range.update(3.1, 41.0);
        assert!(near <= 3.1 && far >= 41.0);
        assert_eq!(range.update(3.3, 39.0), (near, far));
        let (_, grown) = range.update(3.3, 70.0);
        assert!((70.0..77.0).contains(&grown));
        let (_, shrunk) = range.update(3.3, 20.0);
        assert!((20.0..22.0).contains(&shrunk));
    }
}
