//! Distance attenuation, reverb zone blending and listener orientation. Pure math, so it is
//! tested without an audio device.

use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// How a source fades between its min and max distance. Every curve is 1 at or inside the
/// min distance and exactly 0 at or beyond the max distance, so far sources cost nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rolloff {
    /// Straight line from full to silent.
    Linear,
    /// Natural inverse-distance falloff (`min / d`), rescaled to reach 0 at max distance.
    #[default]
    Inverse,
    /// Squared linear: holds level longer near the source and then drops faster.
    Quadratic,
}

impl Rolloff {
    pub const ALL: [Rolloff; 3] = [Rolloff::Linear, Rolloff::Inverse, Rolloff::Quadratic];

    pub fn label(self) -> &'static str {
        match self {
            Rolloff::Linear => "Linear",
            Rolloff::Inverse => "Inverse",
            Rolloff::Quadratic => "Quadratic",
        }
    }
}

/// Linear gain (0 to 1) for a source `distance` metres from the listener.
pub fn attenuation(distance: f32, min_distance: f32, max_distance: f32, rolloff: Rolloff) -> f32 {
    if !distance.is_finite() || distance >= max_distance {
        return 0.0;
    }
    if distance <= min_distance {
        return 1.0;
    }
    let span = max_distance - min_distance;
    if span <= f32::EPSILON {
        return 0.0;
    }
    let t = (distance - min_distance) / span;
    let gain = match rolloff {
        Rolloff::Linear => 1.0 - t,
        Rolloff::Quadratic => (1.0 - t) * (1.0 - t),
        Rolloff::Inverse => {
            // min/d falls from 1 at min to min/max at max; stretch that to 1..0.
            let floor = min_distance / max_distance;
            (min_distance / distance - floor) / (1.0 - floor)
        }
    };
    gain.clamp(0.0, 1.0)
}

/// Reverb send level (0 to 1) for a listener `distance` metres from a zone's centre. Full
/// `mix` inside 80% of the radius, then a linear fade to 0 at the edge.
pub fn zone_weight(distance: f32, radius: f32, mix: f32) -> f32 {
    if !distance.is_finite() || radius <= 0.0 || distance >= radius {
        return 0.0;
    }
    let inner = radius * 0.8;
    let fade = if distance <= inner {
        1.0
    } else {
        1.0 - (distance - inner) / (radius - inner)
    };
    (fade * mix).clamp(0.0, 1.0)
}

/// Orientation for a listener looking along `forward`, with ears on its local ±X axis and
/// its face along local −Z (kira's convention).
pub fn look_rotation(forward: Vec3) -> Quat {
    let forward = forward.normalize_or_zero();
    if forward == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let up = if forward.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(up).normalize();
    let up = right.cross(forward);
    Quat::from_mat3(&Mat3::from_cols(right, up, -forward)).normalize()
}

/// World position and orientation from an entity's world matrix, ignoring scale.
pub fn pose(world: Mat4) -> (Vec3, Quat) {
    let (_, rotation, translation) = world.to_scale_rotation_translation();
    let rotation = if rotation.is_finite() {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    (translation, rotation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rolloff_is_full_inside_min_and_silent_beyond_max() {
        for rolloff in Rolloff::ALL {
            assert_eq!(attenuation(0.0, 2.0, 30.0, rolloff), 1.0);
            assert_eq!(attenuation(2.0, 2.0, 30.0, rolloff), 1.0);
            assert_eq!(attenuation(30.0, 2.0, 30.0, rolloff), 0.0);
            assert_eq!(attenuation(500.0, 2.0, 30.0, rolloff), 0.0);
            assert_eq!(attenuation(f32::NAN, 2.0, 30.0, rolloff), 0.0);
            // Monotonic decreasing in between.
            let mut last = 1.0;
            for step in 1..100 {
                let gain = attenuation(2.0 + 0.28 * step as f32, 2.0, 30.0, rolloff);
                assert!(gain <= last && (0.0..=1.0).contains(&gain), "{rolloff:?}");
                last = gain;
            }
        }
    }

    #[test]
    fn rolloff_curves_have_their_documented_shape() {
        // Halfway between 0 and 10 metres.
        assert!((attenuation(5.0, 0.0, 10.0, Rolloff::Linear) - 0.5).abs() < 1e-6);
        assert!((attenuation(5.0, 0.0, 10.0, Rolloff::Quadratic) - 0.25).abs() < 1e-6);
        // Inverse: min/d = 1/2 at 2 m, floor 1/10, so (0.5 - 0.1) / 0.9.
        let inverse = attenuation(2.0, 1.0, 10.0, Rolloff::Inverse);
        assert!((inverse - 0.4 / 0.9).abs() < 1e-6, "{inverse}");
        // Inverse drops fastest near the source.
        assert!(inverse < attenuation(2.0, 1.0, 10.0, Rolloff::Linear));
        // A zero-width range is a hard edge.
        assert_eq!(attenuation(3.0, 3.0, 3.0, Rolloff::Linear), 0.0);
    }

    #[test]
    fn reverb_zones_fade_out_over_their_outer_fifth() {
        assert_eq!(zone_weight(0.0, 10.0, 0.6), 0.6);
        assert_eq!(zone_weight(8.0, 10.0, 0.6), 0.6);
        assert!((zone_weight(9.0, 10.0, 0.6) - 0.3).abs() < 1e-6);
        assert_eq!(zone_weight(10.0, 10.0, 0.6), 0.0);
        assert_eq!(zone_weight(1.0, 0.0, 1.0), 0.0);
    }

    #[test]
    fn listener_ears_point_left_and_right_of_the_view() {
        let rotation = look_rotation(Vec3::new(0.0, 0.0, -1.0));
        assert!((rotation * Vec3::X - Vec3::X).length() < 1e-5);
        // Looking down +X puts the right ear on +Z.
        let rotation = look_rotation(Vec3::X);
        assert!((rotation * Vec3::X - Vec3::Z).length() < 1e-5);
        assert!((rotation * Vec3::NEG_Z - Vec3::X).length() < 1e-5);
        // Straight down does not produce NaNs.
        assert!(look_rotation(Vec3::NEG_Y).is_finite());
        assert_eq!(look_rotation(Vec3::ZERO), Quat::IDENTITY);
    }

    #[test]
    fn pose_ignores_scale() {
        let world = Mat4::from_scale_rotation_translation(
            Vec3::splat(3.0),
            Quat::from_rotation_y(1.0),
            Vec3::new(1.0, 2.0, 3.0),
        );
        let (position, rotation) = pose(world);
        assert!((position - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!(rotation.angle_between(Quat::from_rotation_y(1.0)) < 1e-4);
    }
}
