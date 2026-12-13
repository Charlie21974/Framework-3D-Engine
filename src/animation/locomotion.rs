//! Automatic, in-place humanoid gait and analytical ground adaptation.
use super::{
    clip::Clip,
    controller::Output,
    gltf::CharacterModel,
    pose::{Pose, Skeleton, blend_masked, slerp},
};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LegNames {
    thigh: String,
    calf: String,
    foot: String,
}

/// Which way the model's rest pose faces. The controller moves toward local -Z.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Facing {
    /// Detect from the feet: toes pointing +Z turn the pose 180 degrees.
    #[default]
    Auto,
    /// The model already faces -Z (movement direction): no turn.
    Forward,
    /// The model faces +Z: turn the pose 180 degrees.
    Backward,
}

impl Facing {
    pub const ALL: [(Self, &'static str); 3] = [
        (Self::Auto, "Auto"),
        (Self::Forward, "Faces forward"),
        (Self::Backward, "Faces backward (turn 180°)"),
    ];
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    enabled: bool,
    facing: Facing,
    idle: String,
    walk: String,
    run: String,
    jump: String,
    fall: String,
    walk_stride: f32,
    run_stride: f32,
    ik: bool,
    pelvis: String,
    left: LegNames,
    right: LegNames,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            facing: Facing::Auto,
            ik: true,
            // UAL1 Standard RM: root displacement per complete gait cycle.
            walk_stride: 1.3,
            run_stride: 5.5,
            idle: String::new(),
            walk: String::new(),
            run: String::new(),
            jump: String::new(),
            fall: String::new(),
            pelvis: String::new(),
            left: LegNames::default(),
            right: LegNames::default(),
        }
    }
}

impl Config {
    pub(super) fn is_default(&self) -> bool {
        self == &Self::default()
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if [self.walk_stride, self.run_stride]
            .iter()
            .all(|s| s.is_finite() && *s >= 0.01)
        {
            Ok(())
        } else {
            Err("Locomotion strides must be finite and at least 0.01 m".into())
        }
    }
}

#[derive(Clone, Copy)]
pub struct Input {
    pub speed: f32,
    pub vertical: f32,
    pub grounded: bool,
    /// Capsule bottom relative to the rendered entity origin, in world metres.
    pub feet_offset: f32,
    pub walk_speed: f32,
    pub run_speed: f32,
}

fn clip_index(clips: &[Clip], explicit: &str, aliases: &[&str]) -> Option<usize> {
    if !explicit.is_empty() {
        return clips
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(explicit));
    }
    clips
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let name = c.name.to_ascii_lowercase();
            aliases
                .iter()
                .enumerate()
                .filter(|(_, key)| name.contains(**key))
                .map(|(priority, key)| (name != **key, priority, name.len(), i))
                .min()
        })
        .min()
        .map(|(.., i)| i)
}

#[derive(Default)]
struct Parameters {
    speed: f32,
    air: f32,
    rising: f32,
}

impl Parameters {
    fn advance(&mut self, input: Input, dt: f32) -> [f32; 5] {
        let t = 1.0 - (-14.0 * dt).exp();
        self.speed += (input.speed - self.speed) * t;
        self.air += ((if input.grounded { 0.0 } else { 1.0 }) - self.air) * t;
        let rising = (0.5 + input.vertical * 0.5).clamp(0.0, 1.0);
        self.rising += (rising - self.rising) * t;
        let walk = input.walk_speed.max(0.1);
        let moving = (self.speed / (walk * 0.4)).clamp(0.0, 1.0);
        let run = ((self.speed - walk) / (input.run_speed - walk).max(0.1)).clamp(0.0, 1.0);
        let ground = 1.0 - self.air;
        [
            (1.0 - moving) * ground,
            (moving - run) * ground,
            run * ground,
            self.rising * self.air,
            (1.0 - self.rising) * self.air,
        ]
    }
}

pub(super) struct Locomotion {
    clips: [usize; 5],
    strides: [f32; 2],
    params: Parameters,
    phase: f32,
    idle_time: f32,
    air_time: f32,
    grounded: bool,
    turn_around: bool,
    rig: Option<Rig>,
}

impl Locomotion {
    pub fn new(model: &CharacterModel, c: &Config) -> Option<Self> {
        if !c.enabled {
            return None;
        }
        let find = |name: &str, keys: &[&str]| clip_index(&model.clips, name, keys);
        let idle = find(&c.idle, &["idle", "idle_loop"])?;
        let walk = find(&c.walk, &["walk", "walk_loop"]);
        let run = find(&c.run, &["run", "sprint_loop", "jog", "sprint"]);
        let jump = find(&c.jump, &["jump_start", "jump"]);
        let fall = find(&c.fall, &["fall", "jump_loop"]);
        let strides = match (walk, run) {
            (None, _) => [c.run_stride; 2],
            (_, None) => [c.walk_stride; 2],
            _ => [c.walk_stride, c.run_stride],
        };
        Some(Self {
            clips: [
                idle,
                walk.or(run)?,
                run.or(walk)?,
                jump.or(fall).unwrap_or(idle),
                fall.or(jump).unwrap_or(idle),
            ],
            strides,
            params: Parameters::default(),
            phase: 0.0,
            idle_time: 0.0,
            air_time: 0.0,
            grounded: true,
            turn_around: match c.facing {
                Facing::Auto => faces_positive_z(&model.skeleton),
                Facing::Forward => false,
                Facing::Backward => true,
            },
            rig: if c.ik {
                Rig::new(&model.skeleton, c)
            } else {
                None
            },
        })
    }

    pub fn update(
        &mut self,
        model: &CharacterModel,
        input: Input,
        world: Mat4,
        dt: f32,
        ground: impl Fn(Vec3) -> Option<(f32, Vec3)>,
    ) -> Output {
        if self.grounded && !input.grounded {
            self.air_time = 0.0;
            self.params.rising = if input.vertical > 0.0 { 1.0 } else { 0.0 };
        }
        let weights = self.params.advance(
            Input {
                grounded: input.grounded || self.clips[3] == self.clips[0],
                ..input
            },
            dt,
        );
        let run = weights[2] / (weights[1] + weights[2]).max(f32::EPSILON);
        let stride = self.strides[0] + (self.strides[1] - self.strides[0]) * run;
        let cycles = input.speed * dt / stride;
        let mut pose: Option<Pose> = None;
        let mut total = 0.0;
        let mut events = Vec::new();
        let dominant = (0..5)
            .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
            .unwrap();
        for (i, w) in weights.into_iter().enumerate() {
            if w <= 0.0001 {
                continue;
            }
            let clip = &model.clips[self.clips[i]];
            let (from, to) = match i {
                0 => (self.idle_time, self.idle_time + dt),
                1 | 2 => (
                    self.phase * clip.duration,
                    (self.phase + cycles) * clip.duration,
                ),
                _ => (self.air_time, self.air_time + dt),
            };
            let looping = i < 3;
            if i == dominant {
                events.extend(
                    clip.markers_between(from, to, looping, false)
                        .into_iter()
                        .map(str::to_owned),
                );
            }
            let sample = clip.pose_at(&model.skeleton, clip.local_time(to, looping));
            total += w;
            if let Some(base) = &mut pose {
                blend_masked(base, &sample, w / total, None);
            } else {
                pose = Some(sample);
            }
        }
        self.phase = (self.phase + cycles).fract();
        self.idle_time = model.clips[self.clips[0]].local_time(self.idle_time + dt, true);
        self.air_time += dt;
        self.grounded = input.grounded;
        let mut pose = pose.unwrap_or_else(|| model.skeleton.rest_pose());
        if self.turn_around {
            // Orient the rendered pose before ground probes, leaving the
            // controller's transform, camera and movement heading untouched.
            let turn = Quat::from_rotation_y(std::f32::consts::PI);
            for (joint, local) in model.skeleton.joints.iter().zip(&mut pose.local) {
                if joint.parent.is_none() {
                    local.rotation = turn * local.rotation;
                    local.translation = turn * local.translation;
                }
            }
        }
        if let Some(rig) = &mut self.rig {
            rig.place(&model.skeleton, &mut pose, world, input, dt, ground);
        }
        Output {
            pose,
            events,
            motion: Default::default(),
        }
    }
}

fn faces_positive_z(s: &Skeleton) -> bool {
    let rest = s.model_matrices(&s.rest_pose());
    ["left", "right"].iter().all(|side| {
        let Some(foot) = bone(s, "", side, &["foot", "ankle"]) else {
            return false;
        };
        let Some(toe) = bone(s, "", side, &["ball", "toe", "toebase"]) else {
            return false;
        };
        let axis = rest[toe].w_axis - rest[foot].w_axis;
        s.is_descendant(toe, foot) && axis.z > axis.x.abs()
    })
}

fn bone(s: &Skeleton, name: &str, side: &str, keys: &[&str]) -> Option<usize> {
    s.joints.iter().position(|joint| {
        if !name.is_empty() {
            return joint.name.eq_ignore_ascii_case(name);
        }
        let normalized: String = joint
            .name
            .rsplit(':')
            .next()
            .unwrap()
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        keys.iter().any(|key| {
            if side.is_empty() {
                return normalized == *key;
            }
            [side, &side[..1]].iter().any(|prefix| {
                normalized == format!("{prefix}{key}") || normalized == format!("{key}{prefix}")
            })
        })
    })
}

#[derive(Default)]
struct Contact {
    height: f32,
    tilt: Quat,
}

struct Rig {
    pelvis: usize,
    legs: [[usize; 3]; 2],
    contacts: [Contact; 2],
}

impl Rig {
    fn new(s: &Skeleton, c: &Config) -> Option<Self> {
        let leg = |side: &str, n: &LegNames| {
            let thigh = bone(s, &n.thigh, side, &["upperleg", "thigh", "upleg"])?;
            let calf = bone(s, &n.calf, side, &["lowerleg", "calf", "leg", "shin"])?;
            let foot = bone(s, &n.foot, side, &["foot", "ankle"])?;
            (thigh != calf
                && calf != foot
                && s.is_descendant(calf, thigh)
                && s.is_descendant(foot, calf))
            .then_some([thigh, calf, foot])
        };
        let legs = [leg("left", &c.left)?, leg("right", &c.right)?];
        let pelvis = if c.pelvis.is_empty() {
            std::iter::successors(s.joints[legs[0][0]].parent, |&i| s.joints[i].parent)
                .find(|&i| s.is_descendant(legs[1][0], i))?
        } else {
            bone(s, &c.pelvis, "", &[])?
        };
        if legs
            .iter()
            .any(|l| l[0] == pelvis || !s.is_descendant(l[0], pelvis))
            || s.is_descendant(legs[0][0], legs[1][0])
            || s.is_descendant(legs[1][0], legs[0][0])
        {
            return None;
        }
        Some(Self {
            pelvis,
            legs,
            contacts: Default::default(),
        })
    }

    fn place(
        &mut self,
        s: &Skeleton,
        pose: &mut Pose,
        world: Mat4,
        input: Input,
        dt: f32,
        ground: impl Fn(Vec3) -> Option<(f32, Vec3)>,
    ) {
        let t = 1.0 - (-24.0 * dt).exp();
        if !input.grounded
            && self
                .contacts
                .iter()
                .all(|c| c.height.abs() < 1e-5 && c.tilt.w.abs() > 0.999999)
        {
            return;
        }
        let matrices = s.model_matrices(pose);
        let matrix = |i: usize| world * matrices[i];
        let point = |i| matrix(i).w_axis.truncate();
        let parent = s.joints[self.pelvis].parent.map_or(world, matrix);
        if !parent.inverse().is_finite()
            || self
                .legs
                .iter()
                .flatten()
                .any(|&i| matrix(i).determinant() <= 0.0)
        {
            return;
        }
        let mut drop = 0.0_f32;
        let feet_y = world.w_axis.y + input.feet_offset;
        for (contact, [_, _, foot]) in self.contacts.iter_mut().zip(self.legs) {
            let mut probe = point(foot);
            probe.y = feet_y;
            let mut height = 0.0;
            let mut tilt = Quat::IDENTITY;
            if input.grounded
                && let Some((y, n)) = ground(probe)
                && n.y > 0.0
                && n.is_finite()
                && y.is_finite()
            {
                height = (y - feet_y).clamp(-0.4, 0.4);
                let normal = n.normalize_or_zero();
                let angle = normal.y.clamp(0.0, 1.0).acos().min(25_f32.to_radians());
                if let Some(axis) = Vec3::Y.cross(normal).try_normalize() {
                    tilt = Quat::from_axis_angle(axis, angle);
                }
            }
            contact.height += (height - contact.height) * t;
            contact.tilt = slerp(contact.tilt, tilt, t);
            drop = drop.min(contact.height);
        }
        // Move the entire hierarchy, then solve relative to the lowered hips.
        let shift = Vec3::Y * drop;
        pose.local[self.pelvis].translation += parent.inverse().transform_vector3(shift);
        let forward = world.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        for (contact, [hip, knee, foot]) in self.contacts.iter().zip(self.legs) {
            let lift = contact.height - drop;
            if lift < 1e-5 && contact.tilt.w.abs() > 0.999999 {
                continue;
            }
            let [a, b, c] = [hip, knee, foot].map(point);
            let mut upper = Quat::IDENTITY;
            let mut lower = Quat::IDENTITY;
            if lift > 1e-5
                && let Some((joint, end)) = solve(a, b, c, c + Vec3::Y * lift, forward)
            {
                // Fade the pole correction over the last centimetre so tiny
                // height differences cannot abruptly rotate a bent swing knee.
                let weight = (lift / 0.01).min(1.0);
                upper = slerp(
                    Quat::IDENTITY,
                    Quat::from_rotation_arc((b - a).normalize(), (joint - a).normalize()),
                    weight,
                );
                lower = slerp(
                    Quat::IDENTITY,
                    Quat::from_rotation_arc((c - b).normalize(), (end - joint).normalize()),
                    weight,
                );
            }
            // Convert absolute world corrections to local deltas, cancelling the
            // inherited rotation at each link (including any intermediate bones).
            for (i, delta) in [
                (hip, upper),
                (knee, upper.inverse() * lower),
                (foot, lower.inverse() * contact.tilt),
            ] {
                let orientation = matrix(i).to_scale_rotation_translation().1.normalize();
                let local = &mut pose.local[i].rotation;
                *local = (*local * orientation.inverse() * delta * orientation).normalize();
            }
        }
    }
}

/// Law of cosines with a projected pole and a target clamped to the reach annulus.
fn solve(a: Vec3, b: Vec3, c: Vec3, target: Vec3, pole: Vec3) -> Option<(Vec3, Vec3)> {
    let upper = a.distance(b);
    let lower = b.distance(c);
    if upper.min(lower) < 1e-5 {
        return None;
    }
    let axis = (target - a).try_normalize().unwrap_or(Vec3::NEG_Y);
    let d = a
        .distance(target)
        .clamp((upper - lower).abs().max(1e-6), upper + lower);
    let along = (upper * upper - lower * lower + d * d) / (2.0 * d);
    let bend = (upper * upper - along * along).max(0.0).sqrt();
    let side = (pole - axis * axis.dot(pole))
        .try_normalize()
        .unwrap_or_else(|| axis.any_orthonormal_vector());
    Some((a + axis * along + side * bend, a + axis * d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::pose::{Joint, Trs};

    fn input(speed: f32) -> Input {
        Input {
            speed,
            vertical: 0.0,
            grounded: true,
            feet_offset: 0.0,
            walk_speed: 2.0,
            run_speed: 5.0,
        }
    }

    fn humanoid() -> CharacterModel {
        let joint = |name: &str, parent, translation| Joint {
            name: name.into(),
            parent,
            rest: Trs {
                translation,
                ..Trs::IDENTITY
            },
        };
        let skeleton = Skeleton::new(vec![
            joint("Hips", None, Vec3::Y),
            joint("mixamorig:LeftUpLeg", Some(0), Vec3::NEG_X * 0.2),
            joint("mixamorig:LeftLeg", Some(1), Vec3::NEG_Y * 0.5),
            joint("mixamorig:LeftFoot", Some(2), Vec3::NEG_Y * 0.5),
            joint("Thigh.R", Some(0), Vec3::X * 0.2),
            joint("calf_r", Some(4), Vec3::NEG_Y * 0.5),
            joint("FOOT_R", Some(5), Vec3::NEG_Y * 0.5),
        ])
        .unwrap();
        CharacterModel {
            name: String::new(),
            path: Default::default(),
            skeleton,
            meshes: vec![],
            clips: [
                "Armature|IDLE",
                "Walking_A",
                "Fast_Jog",
                "JUMP",
                "fall_loop",
                "Dash",
            ]
            .map(|name| Clip::new(name, vec![]))
            .into(),
        }
    }

    #[test]
    fn quaternius_libraries() {
        use crate::animation::gltf;
        use crate::animation::system::{Animation, Animator};
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/quaternius");
        if !dir.is_dir() {
            eprintln!("Skipping Quaternius check: target/quaternius is absent");
            return;
        }
        let mut animation = Animation::default();
        animation.project_root = Some(crate::scripting::ScriptRoot::new(dir.clone()));
        let library = "UAL1_Standard.glb";
        let rm = gltf::load_library(&dir.join("UAL1_Standard_RM.glb")).unwrap();
        let root = rm.skeleton.find("root").unwrap();
        let config = Config::default();
        for (name, stride) in [
            ("Walk_Loop", config.walk_stride),
            ("Sprint_Loop", config.run_stride),
        ] {
            let clip = &rm.clips[rm.clip(name).unwrap()];
            let pos = |t| {
                rm.skeleton.model_matrices(&clip.pose_at(&rm.skeleton, t))[root]
                    .w_axis
                    .truncate()
            };
            let travel = (pos(clip.duration) - pos(0.0)).with_y(0.0).length();
            assert!((travel - stride).abs() < 0.001, "{name} travelled {travel}");
        }
        for sex in ["Male", "Female"] {
            let file = format!("Superhero_{sex}_FullBody.gltf");
            let animator = Animator {
                model: file.clone(),
                libraries: vec![library.into()],
                ..Default::default()
            };
            let model = animation.model(&animator).unwrap();
            assert!(std::sync::Arc::ptr_eq(
                &model,
                &animation.model(&animator).unwrap()
            ));
            let driver = Locomotion::new(&model, &config).unwrap();
            let chosen = driver.clips.map(|i| model.clips[i].name.as_str());
            println!("{sex} mapped {chosen:?}");
            assert_eq!(
                chosen,
                [
                    "Idle_Loop",
                    "Walk_Loop",
                    "Sprint_Loop",
                    "Jump_Start",
                    "Jump_Loop"
                ]
            );
            assert!(driver.rig.is_some());
            assert!(driver.turn_around);
            assert_eq!(model.clips.len(), 43);
            let idle = &model.clips[driver.clips[0]];
            assert_ne!(
                idle.pose_at(&model.skeleton, 0.0),
                idle.pose_at(&model.skeleton, 0.3)
            );
            if sex == "Male" {
                println!(
                    "Clips: {:?}",
                    model.clips.iter().map(|c| &c.name).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(animation.libraries.len(), 1);
    }

    #[test]
    fn auto_and_explicit_names() {
        let mut model = humanoid();
        let driver = Locomotion::new(&model, &Config::default()).unwrap();
        assert_eq!(driver.clips, [0, 1, 2, 3, 4]);
        assert_eq!(driver.rig.unwrap().legs, [[1, 2, 3], [4, 5, 6]]);
        model.skeleton.joints[1].name = "LeftUpperLeg".into();
        model.skeleton.joints[2].name = "LeftLowerLeg".into();
        model.skeleton.joints[6].name = "shoe".into();
        let config: Config =
            serde_json::from_str(r#"{"run":"dash","right":{"foot":"Shoe"}}"#).unwrap();
        let driver = Locomotion::new(&model, &config).unwrap();
        assert_eq!(driver.clips[2], 5);
        assert!(driver.rig.is_some());
        assert!(
            Locomotion::new(&model, &Config::default())
                .unwrap()
                .rig
                .is_none()
        );
    }

    #[test]
    fn gait_weights_smooth_and_select_by_speed_and_vertical_velocity() {
        let mut params = Parameters::default();
        assert_eq!(params.advance(input(0.0), 0.1), [1., 0., 0., 0., 0.]);
        let w = params.advance(input(2.0), 0.01);
        assert!(w[0] > 0.0 && w[1] > 0.0);
        assert_eq!(params.advance(input(2.0), 2.0)[1], 1.0);
        assert_eq!(params.advance(input(3.5), 2.0)[2], 0.5);
        assert_eq!(params.advance(input(5.0), 2.0)[2], 1.0);
        let mut air = Input {
            grounded: false,
            vertical: 3.0,
            ..input(2.0)
        };
        assert_eq!(params.advance(air, 2.0)[3], 1.0);
        air.vertical = -2.0;
        assert_eq!(params.advance(air, 2.0)[4], 1.0);
    }

    #[test]
    fn sampled_pose_crossfades_gaits_and_uses_air_clips() {
        use crate::animation::clip::{Interpolation, Property, Track};
        let mut model = humanoid();
        for (i, clip) in model.clips.iter_mut().enumerate() {
            let key = Vec3::new(i as f32, 1.0, 0.0).extend(0.0);
            clip.tracks.push(
                Track::new(
                    0,
                    Property::Translation,
                    Interpolation::Linear,
                    vec![0.0],
                    vec![key],
                )
                .unwrap(),
            );
        }
        let mut driver = Locomotion::new(&model, &Config::default()).unwrap();
        let mut sample = |input| {
            driver
                .update(&model, input, Mat4::IDENTITY, 2.0, |_| None)
                .pose
                .local[0]
                .translation
                .x
        };
        assert_eq!(sample(input(0.0)), 0.0);
        assert_eq!(sample(input(2.0)), 1.0);
        assert_eq!(sample(input(3.5)), 1.5);
        assert_eq!(sample(input(5.0)), 2.0);
        assert_eq!(
            sample(Input {
                grounded: false,
                vertical: 2.0,
                ..input(5.0)
            }),
            3.0
        );
        assert_eq!(
            sample(Input {
                grounded: false,
                vertical: -2.0,
                ..input(5.0)
            }),
            4.0
        );
    }

    #[test]
    fn phase_tracks_distance_and_motion_stays_in_place() {
        let model = humanoid();
        let mut driver = Locomotion::new(&model, &Config::default()).unwrap();
        let output = driver.update(
            &model,
            input(2.0),
            Mat4::IDENTITY,
            Config::default().walk_stride / 4.0,
            |_| None,
        );
        assert_eq!(driver.phase, 0.5);
        assert_eq!(output.motion.translation, Vec3::ZERO);
    }

    #[test]
    fn two_bones_reach_or_clamp() {
        let a = Vec3::ZERO;
        let b = Vec3::NEG_Y;
        let c = b * 1.5;
        for (distance, expected) in [(1.0, 1.0), (3.0, 1.5), (0.1, 0.5)] {
            let (knee, end) = solve(a, b, c, Vec3::NEG_Y * distance, Vec3::NEG_Z).unwrap();
            assert!(end.distance(Vec3::NEG_Y * expected) < 1e-5);
            assert!((knee.length() - 1.0).abs() < 1e-5);
            assert!((end.distance(knee) - 0.5).abs() < 1e-5);
            if distance == 1.0 {
                assert!(knee.z < 0.0);
            }
        }
    }

    #[test]
    fn step_lowers_pelvis_and_air_releases_both_feet() {
        let model = humanoid();
        let mut driver = Locomotion::new(&model, &Config::default()).unwrap();
        let calls = std::cell::Cell::new(0);
        let world = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.5),
            Quat::from_rotation_y(0.5),
            Vec3::Z,
        );
        let pose = driver
            .update(&model, input(0.0), world, 1.0, |p| {
                calls.set(calls.get() + 1);
                Some(if p.x < 0.0 {
                    (-0.2, Vec3::Y)
                } else {
                    (0.1, Vec3::new(0.9, 0.1, 0.0))
                })
            })
            .pose;
        assert_eq!(calls.get(), 2);
        let m = model.skeleton.model_matrices(&pose);
        for (i, y) in [(0, 1.3), (3, -0.2), (6, 0.1)] {
            assert!(((world * m[i]).w_axis.y - y).abs() < 1e-5);
        }
        let up = (world * m[6]).transform_vector3(Vec3::Y).normalize();
        assert!((up.angle_between(Vec3::Y).to_degrees() - 25.0).abs() < 1e-3);
        let air = Input {
            grounded: false,
            ..input(0.0)
        };
        let mid = driver.update(&model, air, world, 0.01, |_| panic!()).pose;
        assert!(
            mid.local[0].translation.y > pose.local[0].translation.y
                && mid.local[0].translation.y < 1.0
        );
        let released = driver.update(&model, air, world, 1.0, |_| panic!()).pose;
        assert_eq!(released, model.skeleton.rest_pose());
    }
}
