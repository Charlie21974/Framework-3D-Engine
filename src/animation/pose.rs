//! Skeletons, local poses and pose blending.

use glam::{Mat4, Quat, Vec3};

/// A local transform: translation, rotation and scale relative to the parent joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Trs {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Trs {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Linear translation and scale, spherical (shortest path) rotation.
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: slerp(self.rotation, other.rotation, t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}

/// Shortest-path spherical interpolation that always returns a unit quaternion.
pub fn slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if a.dot(b) < 0.0 { -b } else { b };
    a.slerp(b, t).normalize()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    pub name: String,
    /// Always a lower index than the joint itself.
    pub parent: Option<usize>,
    pub rest: Trs,
}

/// Joints in parent-before-child order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

impl Skeleton {
    pub fn new(joints: Vec<Joint>) -> Result<Self, String> {
        for (index, joint) in joints.iter().enumerate() {
            if joint.parent.is_some_and(|parent| parent >= index) {
                return Err(format!("joint {} is listed before its parent", joint.name));
            }
        }
        Ok(Self { joints })
    }

    pub fn len(&self) -> usize {
        self.joints.len()
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|joint| joint.name == name)
    }

    pub fn rest_pose(&self) -> Pose {
        Pose {
            local: self.joints.iter().map(|joint| joint.rest).collect(),
        }
    }

    /// Model-space matrices for every joint.
    pub fn model_matrices(&self, pose: &Pose) -> Vec<Mat4> {
        let mut models: Vec<Mat4> = Vec::with_capacity(self.len());
        for (joint, local) in self.joints.iter().zip(&pose.local) {
            let local = local.matrix();
            models.push(joint.parent.map_or(local, |parent| models[parent] * local));
        }
        models
    }

    pub fn is_descendant(&self, joint: usize, ancestor: usize) -> bool {
        let mut current = Some(joint);
        while let Some(index) = current {
            if index == ancestor {
                return true;
            }
            current = self.joints[index].parent;
        }
        false
    }

    /// Per-joint weights: 1 for the named joints and everything below them, 0 elsewhere.
    pub fn mask(&self, roots: &[String]) -> Result<Vec<f32>, String> {
        let roots = roots
            .iter()
            .map(|name| {
                self.find(name)
                    .ok_or_else(|| format!("no joint named {name}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((0..self.joints.len())
            .map(|joint| {
                f32::from(u8::from(
                    roots.iter().any(|&root| self.is_descendant(joint, root)),
                ))
            })
            .collect())
    }
}

/// Local transforms, one per skeleton joint.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub local: Vec<Trs>,
}

/// `out = a` blended towards `b` by `t`.
#[cfg(test)]
pub fn blend(a: &Pose, b: &Pose, t: f32) -> Pose {
    Pose {
        local: a
            .local
            .iter()
            .zip(&b.local)
            .map(|(a, b)| a.lerp(b, t))
            .collect(),
    }
}

/// Weighted blend of several poses. Weights need not sum to one.
pub fn blend_weighted(poses: &[(&Pose, f32)]) -> Option<Pose> {
    let mut iter = poses.iter().filter(|(_, weight)| *weight > 0.0);
    let (first, first_weight) = iter.next()?;
    let mut result = (*first).clone();
    let mut total = *first_weight;
    for (pose, weight) in iter {
        total += weight;
        let t = weight / total;
        for (out, other) in result.local.iter_mut().zip(&pose.local) {
            *out = out.lerp(other, t);
        }
    }
    Some(result)
}

/// Override blend of a layer onto `base`, scaled per joint by `mask`.
pub fn blend_masked(base: &mut Pose, layer: &Pose, weight: f32, mask: Option<&[f32]>) {
    for (index, (out, other)) in base.local.iter_mut().zip(&layer.local).enumerate() {
        let w = weight * mask.map_or(1.0, |mask| mask[index]);
        if w > 0.0 {
            *out = out.lerp(other, w.min(1.0));
        }
    }
}

/// Additive blend: adds the difference between `layer` and `reference` onto `base`.
pub fn blend_additive(
    base: &mut Pose,
    layer: &Pose,
    reference: &Pose,
    weight: f32,
    mask: Option<&[f32]>,
) {
    for (index, ((out, other), reference)) in base
        .local
        .iter_mut()
        .zip(&layer.local)
        .zip(&reference.local)
        .enumerate()
    {
        let w = weight * mask.map_or(1.0, |mask| mask[index]);
        if w <= 0.0 {
            continue;
        }
        let delta_rotation = slerp(
            Quat::IDENTITY,
            (reference.rotation.inverse() * other.rotation).normalize(),
            w,
        );
        out.translation += (other.translation - reference.translation) * w;
        out.rotation = (out.rotation * delta_rotation).normalize();
        out.scale *= Vec3::ONE.lerp(other.scale / reference.scale.max(Vec3::splat(1e-6)), w);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Three joints stacked one unit apart along +Y.
    pub(crate) fn chain() -> Skeleton {
        Skeleton::new(vec![
            Joint {
                name: "root".into(),
                parent: None,
                rest: Trs::IDENTITY,
            },
            Joint {
                name: "mid".into(),
                parent: Some(0),
                rest: Trs {
                    translation: Vec3::Y,
                    ..Trs::IDENTITY
                },
            },
            Joint {
                name: "tip".into(),
                parent: Some(1),
                rest: Trs {
                    translation: Vec3::Y,
                    ..Trs::IDENTITY
                },
            },
        ])
        .unwrap()
    }

    #[test]
    fn model_matrices_follow_the_hierarchy_and_masks_include_children() {
        let skeleton = chain();
        let mut pose = skeleton.rest_pose();
        pose.local[0].rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let tip = skeleton.model_matrices(&pose)[2].w_axis.truncate();
        assert!((tip - Vec3::new(-2.0, 0.0, 0.0)).length() < 1e-5, "{tip}");
        assert_eq!(skeleton.mask(&["mid".into()]).unwrap(), [0.0, 1.0, 1.0]);
        assert!(skeleton.mask(&["nope".into()]).is_err());
        let bad = Joint {
            name: "x".into(),
            parent: Some(0),
            rest: Trs::IDENTITY,
        };
        assert!(Skeleton::new(vec![bad]).is_err());
    }

    #[test]
    fn blends_interpolate_and_masks_limit_layers() {
        let skeleton = chain();
        let a = skeleton.rest_pose();
        let mut b = a.clone();
        for local in &mut b.local {
            local.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
            local.translation += Vec3::X * 2.0;
        }
        let half = blend(&a, &b, 0.5);
        let angle = half.local[0].rotation.angle_between(Quat::IDENTITY);
        assert!((angle - std::f32::consts::FRAC_PI_4).abs() < 1e-5);
        assert!((half.local[1].translation - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6);

        let weighted = blend_weighted(&[(&a, 1.0), (&b, 3.0)]).unwrap();
        assert!((weighted.local[0].translation.x - 1.5).abs() < 1e-6);

        let mut layered = a.clone();
        let mask = skeleton.mask(&["tip".into()]).unwrap();
        blend_masked(&mut layered, &b, 1.0, Some(&mask));
        assert_eq!(layered.local[0], a.local[0]);
        assert!(layered.local[2].rotation.angle_between(b.local[2].rotation) < 1e-5);
        assert_eq!(layered.local[2].translation, b.local[2].translation);

        let mut additive = b.clone();
        blend_additive(&mut additive, &b, &a, 1.0, None);
        let angle = additive.local[0].rotation.angle_between(Quat::IDENTITY);
        assert!((angle - std::f32::consts::PI).abs() < 1e-4);
        assert!((additive.local[0].translation.x - 4.0).abs() < 1e-6);
    }

    #[test]
    fn slerp_takes_the_short_way_round() {
        let a = Quat::from_rotation_y(0.1);
        let b = -Quat::from_rotation_y(0.3);
        let mid = slerp(a, b, 0.5);
        assert!(mid.angle_between(Quat::from_rotation_y(0.2)) < 1e-5);
    }
}
