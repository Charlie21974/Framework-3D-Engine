//! Bake local rest-relative motion once per character/library combination.
use super::{
    clip::{Interpolation, Property},
    gltf::CharacterModel,
    pose::Skeleton,
};
use glam::{Quat, Vec4};
use std::collections::HashMap;

fn joint_name(name: &str) -> String {
    name.rsplit(':').next().unwrap_or(name).to_ascii_lowercase()
}

fn hip_height(s: &Skeleton) -> Option<f32> {
    let hip = s
        .joints
        .iter()
        .position(|j| matches!(joint_name(&j.name).as_str(), "hips" | "hip" | "pelvis"))?;
    let height = s.model_matrices(&s.rest_pose())[hip].w_axis.y;
    (height.is_finite() && height > 1e-5).then_some(height)
}

pub(super) fn append(target: &mut CharacterModel, source: &CharacterModel) {
    let ratio = hip_height(&target.skeleton)
        .zip(hip_height(&source.skeleton))
        .map_or(1.0, |(to, from)| to / from);
    let mut names = HashMap::new();
    for (i, j) in target.skeleton.joints.iter().enumerate() {
        let key = joint_name(&j.name);
        // Ambiguous short names must not drive an arbitrary bone.
        names
            .entry(key)
            .and_modify(|v| *v = None)
            .or_insert(Some(i));
    }
    let mapping: Vec<_> = source
        .skeleton
        .joints
        .iter()
        .map(|j| {
            let key = joint_name(&j.name);
            let id = names.get(&key).copied().flatten()?;
            let root = matches!(key.as_str(), "root" | "hips" | "hip" | "pelvis");
            Some((id, root))
        })
        .collect();
    for clip in &source.clips {
        if target
            .clips
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(&clip.name))
        {
            continue;
        }
        let mut result = clip.clone();
        result.tracks.retain_mut(|track| {
            let Some((id, root)) = mapping[track.joint] else {
                return false;
            };
            let from = source.skeleton.joints[track.joint].rest;
            let to = target.skeleton.joints[id].rest;
            track.joint = id;
            match track.property {
                Property::Rotation => {
                    // Left multiplication is linear in the quaternion components,
                    // so cubic tangents get the same transform without normalization.
                    let basis = to.rotation * from.rotation.inverse();
                    for value in &mut track.values {
                        *value = Vec4::from(basis * Quat::from_vec4(*value));
                    }
                }
                Property::Translation if root => {
                    let offset = to.translation - from.translation * ratio;
                    for (i, value) in track.values.iter_mut().enumerate() {
                        *value *= ratio;
                        if track.interpolation != Interpolation::CubicSpline || i % 3 == 1 {
                            *value += offset.extend(0.0);
                        }
                    }
                }
                _ => return false,
            }
            true
        });
        if !result.tracks.is_empty() {
            target.clips.push(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{
        clip::{Clip, Track},
        pose::{Joint, Trs},
    };
    use glam::Vec3;

    fn model(height: f32, rot: Quat, extra: &str) -> CharacterModel {
        let joint = |name: &str, parent, translation| Joint {
            name: name.into(),
            parent,
            rest: Trs {
                rotation: rot,
                translation,
                ..Default::default()
            },
        };
        let skeleton = Skeleton::new(vec![
            joint("Pelvis", None, Vec3::Y * height),
            joint(extra, Some(0), Vec3::X),
            joint("foot_l", Some(0), Vec3::NEG_Y),
        ])
        .unwrap();
        CharacterModel {
            name: String::new(),
            path: Default::default(),
            skeleton,
            meshes: vec![],
            clips: vec![],
        }
    }

    #[test]
    fn local_deltas_preserve_rest_lengths_and_cubic_tangents() {
        let from = Quat::from_rotation_x(0.7);
        let to = Quat::from_rotation_y(0.4);
        let delta = Quat::from_rotation_z(0.2);
        let mut source = model(1.0, from, "extra");
        let mut target = model(2.0, to, "other");
        target.skeleton.joints.swap(1, 2);
        let key = |i, p, v| Track::new(i, p, Interpolation::Linear, vec![0.0], vec![v]).unwrap();
        let translation = Track::new(
            0,
            Property::Translation,
            Interpolation::CubicSpline,
            vec![0.0],
            vec![Vec4::X, Vec4::Y + Vec4::Z, Vec4::Y],
        )
        .unwrap();
        source.clips.push(Clip::new(
            "stride",
            vec![
                translation,
                key(2, Property::Rotation, Vec4::from(from * delta)),
                key(2, Property::Translation, Vec4::X),
                key(2, Property::Scale, Vec4::ZERO),
                key(1, Property::Rotation, Vec4::W),
            ],
        ));
        append(&mut target, &source);
        append(&mut target, &source);
        assert_eq!(target.clips.len(), 1);
        let clip = &target.clips[0];
        assert_eq!(clip.tracks.len(), 2);
        assert_eq!(clip.tracks[0].values[0], Vec4::X * 2.0);
        let pose = clip.pose_at(&target.skeleton, 0.0);
        assert_eq!(pose.local[0].translation, Vec3::new(0.0, 2.0, 2.0));
        assert!(pose.local[1].rotation.abs_diff_eq(to * delta, 1e-5));
        assert_eq!(pose.local[1].translation, Vec3::NEG_Y);
        assert_eq!(pose.local[1].scale, Vec3::ONE);
        assert_eq!(pose.local[2], target.skeleton.joints[2].rest);
    }
}
