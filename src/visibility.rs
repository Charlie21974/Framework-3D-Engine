use glam::{Mat4, Vec3, Vec4};

use crate::geometry::Mesh;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub fn from_mesh(mesh: &Mesh) -> Option<Self> {
        let first = Vec3::from_array(mesh.vertices.first()?.position);
        let mut bounds = Self {
            min: first,
            max: first,
        };
        for vertex in &mesh.vertices {
            let point = Vec3::from_array(vertex.position);
            if !point.is_finite() {
                return None;
            }
            bounds.min = bounds.min.min(point);
            bounds.max = bounds.max.max(point);
        }
        Some(bounds)
    }

    pub fn transformed(self, transform: Mat4) -> Self {
        let center = transform.transform_point3(self.center());
        let half_size = self.extent();
        let radius = transform.x_axis.truncate().abs() * half_size.x
            + transform.y_axis.truncate().abs() * half_size.y
            + transform.z_axis.truncate().abs() * half_size.z;
        Self {
            min: center - radius,
            max: center + radius,
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn center(self) -> Vec3 {
        0.5 * self.min + 0.5 * self.max
    }

    pub fn extent(self) -> Vec3 {
        0.5 * self.max - 0.5 * self.min
    }

    #[cfg(test)]
    pub fn corners(self) -> [Vec3; 8] {
        let [x0, y0, z0] = self.min.to_array();
        let [x1, y1, z1] = self.max.to_array();
        [
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
        ]
    }
}

pub struct Frustum {
    pub(crate) planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_matrix(clip_from_world: Mat4) -> Self {
        let x = clip_from_world.row(0);
        let y = clip_from_world.row(1);
        let z = clip_from_world.row(2);
        let w = clip_from_world.row(3);
        // WebGPU clips x/y against [-w, w] and z against [0, w].
        let planes = [w + x, w - x, w + y, w - y, z, w - z].map(|plane| {
            let length = plane.truncate().length();
            if length.is_finite() && length > f32::MIN_POSITIVE {
                plane / length
            } else {
                Vec4::ZERO
            }
        });
        Self { planes }
    }

    /// Same conservative light-ray interval as can_shadow in cull.wgsl.
    pub fn can_shadow(&self, bounds: Bounds, sun: Vec3, margin: f32) -> bool {
        let mut near = 0.0f32;
        let mut far = f32::INFINITY;
        let center = bounds.center();
        let extent = bounds.extent();
        for plane in self.planes {
            let n = plane.truncate();
            let support = n.dot(center) + n.abs().dot(extent) + plane.w + margin;
            let rate = n.dot(sun);
            if rate > 1e-5 {
                far = far.min(support / rate);
            } else if rate < -1e-5 {
                near = near.max(support / rate);
            }
        }
        near <= far
    }

    pub fn intersects(&self, bounds: Bounds) -> bool {
        let center = bounds.center();
        let extent = bounds.extent();
        !self.planes.iter().any(|plane| {
            let normal = plane.truncate();
            let support = center.dot(normal) + extent.dot(normal.abs());
            support + plane.w < -1e-4
        })
    }
}

/// Preserve the 48/64 hysteresis ratio independently at every LOD boundary.
pub fn level(chain: &crate::lod::LodChain, pixels: f32, previous: usize) -> usize {
    chain
        .level_for(pixels)
        .max(previous.min(chain.level_for(pixels * 0.75)))
}

pub fn diameter(bounds: Bounds, eye: Vec3, scale: f32) -> f32 {
    let radius = bounds.extent().length();
    let nearest = bounds.center().distance(eye) - radius;
    if nearest <= 0. || scale <= 0. {
        f32::INFINITY
    } else {
        radius * scale / nearest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn around(center: Vec3, radius: f32) -> Bounds {
        Bounds {
            min: center - Vec3::splat(radius),
            max: center + Vec3::splat(radius),
        }
    }

    #[test]
    fn affine_bounds_enclose_all_corners_under_rotation_and_shear() {
        let local = Bounds {
            min: Vec3::new(-1.0, -0.5, 0.0),
            max: Vec3::new(1.0, 3.0, 2.0),
        };
        let shear = Mat4::from_cols(
            Vec4::X * -2.0,
            Vec4::new(0.7, 0.5, 0.0, 0.0),
            Vec4::new(0.3, 0.0, 0.7, 0.0),
            Vec4::W,
        );
        let matrix =
            Mat4::from_translation(Vec3::new(8.0, -23.0, 5.0)) * Mat4::from_rotation_y(0.6) * shear;
        let world = local.transformed(matrix);
        let corners = local.corners().map(|point| matrix.transform_point3(point));
        let min = corners.into_iter().reduce(Vec3::min).unwrap();
        let max = corners.into_iter().reduce(Vec3::max).unwrap();
        assert!(world.min.abs_diff_eq(min, 1e-5));
        assert!(world.max.abs_diff_eq(max, 1e-5));
        assert_eq!(
            around(Vec3::ZERO, 1.0).union(around(Vec3::X, 1.0)).max.x,
            2.0
        );
    }

    #[test]
    fn perspective_frustum_rejects_all_six_exterior_sides_and_keeps_intersections() {
        let frustum = Frustum::from_matrix(Mat4::perspective_rh(
            std::f32::consts::FRAC_PI_2,
            1.0,
            1.0,
            12.0,
        ));
        assert!(frustum.intersects(around(Vec3::new(0.0, 0.0, -4.0), 0.2)));
        assert!(frustum.intersects(around(Vec3::new(0.0, 0.0, -0.85), 0.2)));
        assert!(!frustum.intersects(around(Vec3::new(0.0, 0.0, -0.60), 0.15)));
        assert!(!frustum.intersects(around(Vec3::new(0.0, 0.0, -12.5), 0.2)));
        for direction in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y] {
            assert!(!frustum.intersects(around(direction * 5.0 - Vec3::Z * 4.0, 0.2)));
            assert!(frustum.intersects(around(direction * 4.0 - Vec3::Z * 4.0, 0.2)));
        }
    }

    #[test]
    fn orthographic_culling_uses_the_light_view_transform() {
        let eye = Vec3::new(5.0, 10.0, -6.0);
        let light_view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let projection = Mat4::orthographic_rh(-3.0, 3.0, -4.0, 4.0, 1.0, 30.0);
        let frustum = Frustum::from_matrix(projection * light_view);
        assert!(frustum.intersects(around(Vec3::ZERO, 0.5)));
        let inverse = light_view.inverse();
        assert!(!frustum.intersects(around(
            inverse.transform_point3(Vec3::new(4.0, 0.0, -5.0)),
            0.2
        )));
        assert!(!frustum.intersects(around(eye, 0.2)));
    }

    #[test]
    fn offscreen_shadow_depends_on_light_direction_and_filter_margin() {
        let f = Frustum::from_matrix(Mat4::IDENTITY);
        let b = around(Vec3::new(1.5, 0., 0.5), 0.1);
        assert!(!f.intersects(b));
        assert!(f.can_shadow(b, Vec3::X, 0.));
        assert!(!f.can_shadow(b, Vec3::NEG_X, 0.));
        assert!(f.can_shadow(b, Vec3::NEG_X, 0.45));
        assert!(!f.can_shadow(b, Vec3::new(0.1, 1., 0.).normalize(), 0.));
    }

    #[test]
    fn projected_size_switches_by_distance_with_hysteresis() {
        let bounds = around(Vec3::ZERO, 0.5);
        let geometry = crate::geometry::Geometry::new();
        let (kind, mesh) = geometry
            .meshes
            .iter()
            .find(|(k, _)| *k == crate::geometry::MeshKind::Sphere)
            .unwrap();
        let mut chain = crate::lod::lod_chain(*kind, mesh);
        chain.thresholds = vec![48., 24., 12.];
        let low = |distance, previous: bool| {
            level(
                &chain,
                diameter(bounds, Vec3::Z * distance, 2.605 * 800.),
                usize::from(previous),
            ) > 0
        };
        assert_eq!(level(&chain, 14., 3), 3);
        assert_eq!(level(&chain, 16., 3), 2);
        assert_eq!(level(&chain, 64., 3), 0);
        assert!(!low(0.5, false));
        assert!(!low(34.0, false));
        assert!(low(34.0, true));
        assert!(low(42.0, false));
        assert!(!low(25.0, true));
    }
}
