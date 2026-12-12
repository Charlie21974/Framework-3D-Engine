//! Animation clips: keyframed joint tracks, sampling, markers and root motion.

use glam::{Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use super::pose::{Pose, Skeleton, Trs, slerp};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    Step,
    Linear,
    CubicSpline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    Translation,
    Rotation,
    Scale,
}

/// One animated property of one joint.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub joint: usize,
    pub property: Property,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    /// One value per key, or `[in tangent, value, out tangent]` per key for cubic splines.
    /// Vectors use xyz; rotations are quaternions as xyzw.
    pub values: Vec<Vec4>,
}

impl Track {
    pub fn new(
        joint: usize,
        property: Property,
        interpolation: Interpolation,
        times: Vec<f32>,
        values: Vec<Vec4>,
    ) -> Result<Self, String> {
        if times.is_empty() {
            return Err("an animation track has no keys".into());
        }
        if times.iter().any(|time| !time.is_finite())
            || times.windows(2).any(|pair| pair[1] < pair[0])
        {
            return Err("animation key times must be finite and increasing".into());
        }
        let per_key = if interpolation == Interpolation::CubicSpline {
            3
        } else {
            1
        };
        if values.len() != times.len() * per_key {
            return Err(format!(
                "an animation track has {} keys but {} values",
                times.len(),
                values.len()
            ));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err("animation values must be finite".into());
        }
        Ok(Self {
            joint,
            property,
            interpolation,
            times,
            values,
        })
    }

    fn key(&self, index: usize) -> Vec4 {
        match self.interpolation {
            Interpolation::CubicSpline => self.values[index * 3 + 1],
            _ => self.values[index],
        }
    }

    /// The track's value at `time`, held at the first and last keys.
    pub fn sample(&self, time: f32) -> Vec4 {
        let last = self.times.len() - 1;
        if time <= self.times[0] {
            return self.key(0);
        }
        if time >= self.times[last] {
            return self.key(last);
        }
        let next = self.times.partition_point(|&key| key <= time);
        let index = next - 1;
        let span = self.times[next] - self.times[index];
        if span <= 0.0 {
            return self.key(next);
        }
        let t = (time - self.times[index]) / span;
        let rotation = self.property == Property::Rotation;
        match self.interpolation {
            Interpolation::Step => self.key(index),
            Interpolation::Linear if rotation => {
                let a = Quat::from_vec4(self.key(index)).normalize();
                let b = Quat::from_vec4(self.key(next)).normalize();
                Vec4::from(slerp(a, b, t))
            }
            Interpolation::Linear => self.key(index).lerp(self.key(next), t),
            Interpolation::CubicSpline => {
                // glTF cubic Hermite spline: tangents are scaled by the key interval.
                let (t2, t3) = (t * t, t * t * t);
                let value = self.values[index * 3 + 1] * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + self.values[index * 3 + 2] * (span * (t3 - 2.0 * t2 + t))
                    + self.values[next * 3 + 1] * (-2.0 * t3 + 3.0 * t2)
                    + self.values[next * 3] * (span * (t3 - t2));
                if rotation {
                    value.normalize_or(Vec4::W)
                } else {
                    value
                }
            }
        }
    }

    fn apply(&self, time: f32, trs: &mut Trs) {
        let value = self.sample(time);
        match self.property {
            Property::Translation => trs.translation = value.truncate(),
            Property::Rotation => trs.rotation = Quat::from_vec4(value).normalize(),
            Property::Scale => trs.scale = value.truncate(),
        }
    }
}

/// A named point in a clip, published as `Event::AnimationNotify` when playback crosses it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    pub time: f32,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<Track>,
    /// Sorted by time.
    pub markers: Vec<Marker>,
}

impl Clip {
    pub fn new(name: impl Into<String>, tracks: Vec<Track>) -> Self {
        let duration = tracks
            .iter()
            .filter_map(|track| track.times.last().copied())
            .fold(0.0, f32::max);
        Self {
            name: name.into(),
            duration,
            tracks,
            markers: Vec::new(),
        }
    }

    pub fn add_marker(&mut self, marker: Marker) -> Result<(), String> {
        if !marker.time.is_finite() || marker.time < 0.0 || marker.time > self.duration + 1e-4 {
            return Err(format!(
                "marker {} at {}s is outside clip {} (0 to {:.3}s)",
                marker.name, marker.time, self.name, self.duration
            ));
        }
        let at = self
            .markers
            .partition_point(|other| other.time <= marker.time);
        self.markers.insert(at, marker);
        Ok(())
    }

    /// Wrap or clamp an unbounded playback time into the clip.
    pub fn local_time(&self, time: f32, looping: bool) -> f32 {
        if self.duration <= 0.0 {
            0.0
        } else if looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    /// Overwrite the animated properties of `pose` with their values at `time` (clip seconds).
    pub fn sample(&self, time: f32, pose: &mut Pose) {
        for track in &self.tracks {
            if let Some(trs) = pose.local.get_mut(track.joint) {
                track.apply(time, trs);
            }
        }
    }

    /// The pose at `time`, starting from the skeleton's rest pose.
    pub fn pose_at(&self, skeleton: &Skeleton, time: f32) -> Pose {
        let mut pose = skeleton.rest_pose();
        self.sample(time, &mut pose);
        pose
    }

    /// Markers crossed when playback moves from `from` to `to` (unbounded seconds, `from <= to`).
    /// The interval is `(from, to]`, plus `from` itself when `include_start` is set.
    pub fn markers_between(
        &self,
        from: f32,
        to: f32,
        looping: bool,
        include_start: bool,
    ) -> Vec<&str> {
        let mut crossed = Vec::new();
        if self.markers.is_empty() || to < from {
            return crossed;
        }
        let inside = |time: f32| (time > from || (include_start && time == from)) && time <= to;
        if !looping || self.duration <= 0.0 {
            for marker in &self.markers {
                if inside(marker.time) {
                    crossed.push(marker.name.as_str());
                }
            }
            return crossed;
        }
        let first = (from / self.duration).floor() as i64;
        let last = (to / self.duration).floor() as i64;
        for cycle in first..=last {
            for marker in &self.markers {
                if inside(cycle as f32 * self.duration + marker.time) {
                    crossed.push(marker.name.as_str());
                }
            }
        }
        crossed
    }
}

/// Movement extracted from a clip's root joint, in model space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    /// Displacement, expressed relative to the character's facing at the start of the step.
    pub translation: Vec3,
    /// Turn around +Y in radians.
    pub yaw: f32,
}

impl Motion {
    pub fn scaled(self, weight: f32) -> Self {
        Self {
            translation: self.translation * weight,
            yaw: self.yaw * weight,
        }
    }

    pub fn add(&mut self, other: Self) {
        self.translation += other.translation;
        self.yaw += other.yaw;
    }
}

/// Moves a root joint's horizontal travel (and optionally its turning) out of sampled poses,
/// so the entity can be moved by it instead.
#[derive(Clone, Debug, PartialEq)]
pub struct RootMotion {
    pub joint: usize,
    pub translation: bool,
    pub rotation: bool,
    rest: Trs,
    /// Rest model matrix of the joint's parent: converts the joint's local values to model space.
    parent: Mat4,
}

impl RootMotion {
    pub fn new(skeleton: &Skeleton, joint: usize, translation: bool, rotation: bool) -> Self {
        let models = skeleton.model_matrices(&skeleton.rest_pose());
        let parent = skeleton.joints[joint]
            .parent
            .map_or(Mat4::IDENTITY, |parent| models[parent]);
        Self {
            joint,
            translation,
            rotation,
            rest: skeleton.joints[joint].rest,
            parent,
        }
    }

    /// The root's model-space position and yaw at a clip-local time.
    fn model_state(&self, clip: &Clip, time: f32) -> (Vec3, f32) {
        let mut trs = self.rest;
        for track in clip.tracks.iter().filter(|track| track.joint == self.joint) {
            track.apply(time, &mut trs);
        }
        let position = self.parent.transform_point3(trs.translation);
        let (_, parent_rotation, _) = self.parent.to_scale_rotation_translation();
        (position, yaw_of(parent_rotation * trs.rotation))
    }

    /// Root movement while playback runs from `from` to `to` (unbounded seconds).
    pub fn delta(&self, clip: &Clip, from: f32, to: f32, looping: bool) -> Motion {
        let (start_position, start_yaw) = self.model_state(clip, 0.0);
        let (end_position, end_yaw) = self.model_state(clip, clip.duration);
        let (from_position, from_yaw) = self.model_state(clip, clip.local_time(from, looping));
        let (to_position, to_yaw) = self.model_state(clip, clip.local_time(to, looping));
        let cycles = if looping && clip.duration > 0.0 {
            ((to / clip.duration).floor() - (from / clip.duration).floor()).max(0.0)
        } else {
            0.0
        };
        let mut translation = Vec3::ZERO;
        let mut yaw = 0.0;
        if self.translation {
            let travel = to_position - from_position + (end_position - start_position) * cycles;
            translation = Vec3::new(travel.x, 0.0, travel.z);
        }
        if self.rotation {
            yaw = wrap_angle(to_yaw - from_yaw) + wrap_angle(end_yaw - start_yaw) * cycles;
            // The pose keeps the clip's starting facing, so travel happens relative to it.
            translation = Quat::from_rotation_y(-wrap_angle(from_yaw - start_yaw)) * translation;
        }
        Motion { translation, yaw }
    }

    /// Pin the root to its starting horizontal position (and facing) in a pose sampled from
    /// `clip`.
    pub fn remove(&self, clip: &Clip, pose: &mut Pose) {
        let Some(trs) = pose.local.get_mut(self.joint) else {
            return;
        };
        let (start_position, start_yaw) = self.model_state(clip, 0.0);
        let inverse = self.parent.inverse();
        if self.translation {
            let position = self.parent.transform_point3(trs.translation);
            let pinned = Vec3::new(start_position.x, position.y, start_position.z);
            trs.translation = inverse.transform_point3(pinned);
        }
        if self.rotation {
            let (_, parent_rotation, _) = self.parent.to_scale_rotation_translation();
            let model = parent_rotation * trs.rotation;
            let turn = Quat::from_rotation_y(wrap_angle(start_yaw - yaw_of(model)));
            trs.rotation = (parent_rotation.inverse() * turn * model).normalize();
        }
    }
}

/// Heading of a rotation around +Y, from where it sends +Z.
fn yaw_of(rotation: Quat) -> f32 {
    let forward = rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

fn wrap_angle(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::animation::pose::tests::chain;

    fn vec(v: Vec3) -> Vec4 {
        v.extend(0.0)
    }

    /// Root walks +2 on Z over one second while bobbing; the mid joint bends 90 degrees.
    pub(crate) fn walk_clip() -> Clip {
        let root = Track::new(
            0,
            Property::Translation,
            Interpolation::Linear,
            vec![0.0, 0.5, 1.0],
            vec![
                vec(Vec3::ZERO),
                vec(Vec3::new(0.0, 0.2, 1.0)),
                vec(Vec3::new(0.0, 0.0, 2.0)),
            ],
        )
        .unwrap();
        let bend = Track::new(
            1,
            Property::Rotation,
            Interpolation::Linear,
            vec![0.0, 1.0],
            vec![
                Vec4::from(Quat::IDENTITY),
                Vec4::from(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            ],
        )
        .unwrap();
        let mut clip = Clip::new("walk", vec![root, bend]);
        clip.add_marker(Marker {
            time: 0.25,
            name: "left".into(),
        })
        .unwrap();
        clip.add_marker(Marker {
            time: 0.75,
            name: "right".into(),
        })
        .unwrap();
        clip
    }

    #[test]
    fn linear_sampling_interpolates_and_holds_at_the_ends() {
        let skeleton = chain();
        let clip = walk_clip();
        assert_eq!(clip.duration, 1.0);
        let pose = clip.pose_at(&skeleton, 0.25);
        assert!((pose.local[0].translation - Vec3::new(0.0, 0.1, 0.5)).length() < 1e-6);
        let angle = pose.local[1].rotation.angle_between(Quat::IDENTITY);
        assert!(
            (angle - std::f32::consts::FRAC_PI_8).abs() < 1e-5,
            "slerp: {angle}"
        );
        assert_eq!(
            clip.pose_at(&skeleton, 5.0).local[0].translation,
            Vec3::new(0.0, 0.0, 2.0)
        );
        assert_eq!(
            clip.pose_at(&skeleton, -1.0).local[0].translation,
            Vec3::ZERO
        );
        // Untouched joints keep their rest values.
        assert_eq!(pose.local[2], skeleton.joints[2].rest);
        assert!((clip.local_time(2.25, true) - 0.25).abs() < 1e-6);
        assert_eq!(clip.local_time(2.25, false), 1.0);
    }

    #[test]
    fn step_and_cubic_spline_sampling() {
        let step = Track::new(
            0,
            Property::Scale,
            Interpolation::Step,
            vec![0.0, 1.0],
            vec![Vec4::ONE, Vec4::splat(3.0)],
        )
        .unwrap();
        assert_eq!(step.sample(0.99), Vec4::ONE);
        assert_eq!(step.sample(1.0), Vec4::splat(3.0));

        // Zero tangents give smoothstep; tangents of 2 per second over a 2 s span give a line.
        let zero = Vec4::ZERO;
        let smooth = Track::new(
            0,
            Property::Translation,
            Interpolation::CubicSpline,
            vec![0.0, 2.0],
            vec![zero, zero, zero, zero, Vec4::X * 4.0, zero],
        )
        .unwrap();
        assert!((smooth.sample(0.5).x - 4.0 * 0.15625).abs() < 1e-5);
        assert!((smooth.sample(1.0).x - 2.0).abs() < 1e-5);
        let slope = Vec4::X * 2.0;
        let line = Track::new(
            0,
            Property::Translation,
            Interpolation::CubicSpline,
            vec![0.0, 2.0],
            vec![slope, zero, slope, slope, Vec4::X * 4.0, slope],
        )
        .unwrap();
        for t in [0.3, 0.9, 1.7] {
            assert!((line.sample(t).x - 2.0 * t).abs() < 1e-5);
        }
        // Rotation splines stay normalized.
        let q = Vec4::from(Quat::from_rotation_x(1.0));
        let spin = Track::new(
            0,
            Property::Rotation,
            Interpolation::CubicSpline,
            vec![0.0, 1.0],
            vec![zero, Vec4::W, zero, zero, q, zero],
        )
        .unwrap();
        assert!((spin.sample(0.4).length() - 1.0).abs() < 1e-5);

        assert!(
            Track::new(
                0,
                Property::Scale,
                Interpolation::Linear,
                vec![1.0, 0.0],
                vec![Vec4::ONE; 2]
            )
            .is_err()
        );
        assert!(
            Track::new(
                0,
                Property::Scale,
                Interpolation::CubicSpline,
                vec![0.0],
                vec![Vec4::ONE]
            )
            .is_err()
        );
    }

    #[test]
    fn markers_fire_once_per_crossing_including_loops() {
        let clip = walk_clip();
        assert_eq!(clip.markers_between(0.0, 0.5, false, true), ["left"]);
        assert!(clip.markers_between(0.25, 0.5, false, false).is_empty());
        assert_eq!(
            clip.markers_between(0.7, 1.3, true, false),
            ["right", "left"]
        );
        assert_eq!(clip.markers_between(0.0, 2.0, true, false).len(), 4);
        assert!(
            clip.clone()
                .add_marker(Marker {
                    time: 3.0,
                    name: "late".into()
                })
                .is_err()
        );
    }

    #[test]
    fn root_motion_accumulates_across_loops_and_pins_the_pose() {
        let skeleton = chain();
        let clip = walk_clip();
        let root = RootMotion::new(&skeleton, 0, true, false);
        let step = root.delta(&clip, 0.25, 0.5, true);
        assert!((step.translation - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-5);
        // 0.75 -> 2.25 is one and a half cycles of 2 m.
        let wrapped = root.delta(&clip, 0.75, 2.25, true);
        assert!((wrapped.translation.z - 3.0).abs() < 1e-5, "{wrapped:?}");
        // Non-looping clips stop at the end.
        assert!((root.delta(&clip, 0.5, 9.0, false).translation.z - 1.0).abs() < 1e-5);

        let mut pose = clip.pose_at(&skeleton, 0.5);
        root.remove(&clip, &mut pose);
        // Bobbing stays, travel goes.
        assert!((pose.local[0].translation - Vec3::new(0.0, 0.2, 0.0)).length() < 1e-5);
    }

    #[test]
    fn root_rotation_turns_the_entity_and_unturns_the_pose() {
        let skeleton = chain();
        let turn = Track::new(
            0,
            Property::Rotation,
            Interpolation::Linear,
            vec![0.0, 1.0],
            vec![
                Vec4::from(Quat::IDENTITY),
                Vec4::from(Quat::from_rotation_y(1.0)),
            ],
        )
        .unwrap();
        let clip = Clip::new("turn", vec![turn]);
        let root = RootMotion::new(&skeleton, 0, true, true);
        let motion = root.delta(&clip, 0.0, 0.5, false);
        assert!((motion.yaw - 0.5).abs() < 1e-5);
        let mut pose = clip.pose_at(&skeleton, 0.5);
        root.remove(&clip, &mut pose);
        assert!(pose.local[0].rotation.angle_between(Quat::IDENTITY) < 1e-5);
    }
}
