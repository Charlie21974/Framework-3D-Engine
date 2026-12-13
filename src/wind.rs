use std::ops::RangeInclusive;

use eframe::egui::{self, Align, Layout, RichText, Ui};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::vegetation::noise;

/// WGSL wind library mirroring [`Wind::sample`]; see the header of `wind.wgsl` for its inputs.
pub const WIND_WGSL: &str = include_str!("vegetation/wind.wgsl");

const GUST_LENGTH: f32 = 14.0;
const GUST_WIDTH: f32 = 22.0;
const GUST_WARP: f32 = 0.55;
const EDDY_SIZE: f32 = 3.5;
const GUST_SEED: u32 = 0x51f1_5e1d;
const EDDY_SEED: u32 = 0x2c1b_3c6d;
const FLUTTER_SEED: u32 = 0x297a_2d39;

/// Scene-wide wind. Gusts are noise fronts that travel downwind, so neighboring grass and
/// foliage respond in visible waves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Wind {
    /// Direction the air moves toward, in degrees from +X toward +Z (the sun azimuth convention).
    pub direction_deg: f32,
    /// Mean speed in m/s.
    pub speed: f32,
    /// 0..1 strength of traveling gusts.
    pub gustiness: f32,
    /// 0..1 small-scale direction wobble and flutter.
    pub turbulence: f32,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            direction_deg: 35.0,
            speed: 3.0,
            gustiness: 0.55,
            turbulence: 0.35,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindSample {
    /// Air velocity in the XZ plane, m/s.
    pub velocity: Vec2,
    /// Traveling gust envelope, 0..1.
    pub gust: f32,
    /// Signed small-scale flutter, -1..1.
    pub flutter: f32,
}

impl Wind {
    pub fn direction(&self) -> Vec2 {
        let (sin, cos) = self.direction_deg.to_radians().sin_cos();
        Vec2::new(cos, sin)
    }

    /// Local wind at a world XZ position and scene time. `wind.wgsl` evaluates the same field.
    pub fn sample(&self, position: Vec2, time: f32) -> WindSample {
        let direction = self.direction();
        let across_axis = Vec2::new(-direction.y, direction.x);
        let along = position.dot(direction);
        let across = position.dot(across_axis);
        let speed = self.speed.max(0.0);
        let travel = speed * 0.85 + 0.6;
        let gust_point = Vec2::new((along - travel * time) / GUST_LENGTH, across / GUST_WIDTH);
        let warp = GUST_WARP * (noise::value(gust_point, GUST_SEED) - 0.5);
        let wave = (std::f32::consts::TAU * (gust_point.x + warp)).sin();
        let gust = noise::smoothstep(-0.75, 0.75, wave);
        let strength = speed * (1.0 + self.gustiness * (1.5 * gust - 0.75)).max(0.0);
        let eddy_point = Vec2::new(
            (along - speed * time) / EDDY_SIZE,
            across / EDDY_SIZE + time * 0.27,
        );
        let wobble = noise::value(eddy_point, EDDY_SEED) - 0.5;
        let (sin, cos) = (self.turbulence * wobble * 1.1).sin_cos();
        let turned = Vec2::new(
            direction.x * cos - direction.y * sin,
            direction.x * sin + direction.y * cos,
        );
        let flutter =
            noise::value(eddy_point * 2.7 + Vec2::new(13.1, 5.7), FLUTTER_SEED) * 2.0 - 1.0;
        WindSample {
            velocity: turned * strength,
            gust,
            flutter,
        }
    }

    /// World-space air velocity for physics bodies (horizontal only).
    pub fn velocity(&self, position: Vec3, time: f32) -> Vec3 {
        let velocity = self
            .sample(Vec2::new(position.x, position.z), time)
            .velocity;
        Vec3::new(velocity.x, 0.0, velocity.y)
    }

    /// Uniform words for `wind_sample`: `[direction.xz, speed, gustiness], [turbulence, 0, 0, 0]`.
    pub fn gpu(&self) -> [[f32; 4]; 2] {
        let direction = self.direction();
        [
            [
                direction.x,
                direction.y,
                self.speed.max(0.0),
                self.gustiness.clamp(0.0, 1.0),
            ],
            [self.turbulence.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
        ]
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.direction_deg.is_finite()
            || !(0.0..=60.0).contains(&self.speed)
            || !(0.0..=1.0).contains(&self.gustiness)
            || !(0.0..=1.0).contains(&self.turbulence)
        {
            return Err("Invalid wind settings".into());
        }
        Ok(())
    }
}

/// Horizontal sway of a point `height` meters above an anchored base; mirrors `wind_sway`.
#[cfg(test)]
pub fn sway(sample: WindSample, height: f32, stiffness: f32) -> Vec2 {
    let speed = sample.velocity.length();
    let bend = (1.0 - (-speed * 0.06 / stiffness.max(0.05)).exp()) * (1.0 + 0.15 * sample.flutter);
    let lever = 0.08 * height * height / (height + 2.0);
    sample.velocity / speed.max(0.0001) * bend * lever
}

/// Inspector section for the scene wind. Returns whether a value changed.
pub fn wind_ui(ui: &mut Ui, wind: &mut Wind) -> bool {
    let before = *wind;
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Wind").size(14.0).strong())
        .id_salt("wind")
        .show(ui, |ui| {
            slider(
                ui,
                "Direction",
                &mut wind.direction_deg,
                -180.0..=180.0,
                "°",
            );
            slider(ui, "Speed", &mut wind.speed, 0.0..=20.0, " m/s");
            slider(ui, "Gustiness", &mut wind.gustiness, 0.0..=1.0, "");
            slider(ui, "Turbulence", &mut wind.turbulence, 0.0..=1.0, "");
        });
    *wind != before
}

fn slider(ui: &mut Ui, label: &str, value: &mut f32, range: RangeInclusive<f32>, suffix: &str) {
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            let muted = ui.visuals().weak_text_color();
            ui.label(RichText::new(label).size(12.0).color(muted));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let old_value = *value;
                ui.add(
                    egui::Slider::new(value, range)
                        .max_decimals(2)
                        .suffix(suffix),
                )
                .on_hover_text(label);
                if !value.is_finite() {
                    *value = old_value;
                }
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn breeze() -> Wind {
        Wind {
            direction_deg: 30.0,
            speed: 4.0,
            gustiness: 0.8,
            turbulence: 0.4,
        }
    }

    #[test]
    fn samples_are_deterministic_finite_and_bounded() {
        let wind = breeze();
        for index in 0..2_000 {
            let p = Vec2::new(index as f32 * 0.71 - 300.0, index as f32 * -0.37 + 90.0);
            let t = index as f32 * 0.093;
            let sample = wind.sample(p, t);
            assert_eq!(sample, wind.sample(p, t));
            assert!(sample.velocity.is_finite());
            assert!((0.0..=1.0).contains(&sample.gust));
            assert!((-1.0..=1.0).contains(&sample.flutter));
            assert!(sample.velocity.length() <= wind.speed * (1.0 + 0.75 * wind.gustiness) + 1e-4);
        }
    }

    #[test]
    fn calm_air_has_no_velocity() {
        let wind = Wind {
            speed: 0.0,
            ..breeze()
        };
        let sample = wind.sample(Vec2::new(4.0, -2.0), 13.0);
        assert_eq!(sample.velocity, Vec2::ZERO);
        assert_eq!(sway(sample, 3.0, 1.0), Vec2::ZERO);
    }

    #[test]
    fn mean_flow_matches_configured_speed_and_direction() {
        let wind = breeze();
        let mut sum = Vec2::ZERO;
        let mut speed = 0.0;
        let count = 40_000;
        for index in 0..count {
            let p = Vec2::new((index % 200) as f32 * 1.7, (index / 200) as f32 * 1.3);
            let sample = wind.sample(p, (index % 97) as f32 * 0.61);
            sum += sample.velocity;
            speed += sample.velocity.length();
        }
        let mean_speed = speed / count as f32;
        assert!(
            (mean_speed - wind.speed).abs() < 0.12 * wind.speed,
            "{mean_speed}"
        );
        let heading = sum.y.atan2(sum.x).to_degrees();
        assert!((heading - wind.direction_deg).abs() < 3.0, "{heading}");
    }

    #[test]
    fn gusts_have_distinct_crests_and_lulls_across_the_field() {
        let wind = breeze();
        let along = wind.direction();
        let across = Vec2::new(-along.y, along.x);
        for row in -5..=5 {
            let origin = across * (row as f32 * 7.0);
            let mut crest = 0;
            let mut lull = 0;
            for step in 0..84 {
                let p = origin + along * (step as f32 * 0.25);
                let gust = wind.sample(p, 1.0).gust;
                crest += usize::from(gust > 0.9);
                lull += usize::from(gust < 0.1);
            }
            assert!(crest >= 8 && lull >= 8, "row {row}: {crest}, {lull}");
        }
    }

    #[test]
    fn gust_fronts_travel_downwind() {
        let wind = Wind {
            turbulence: 0.0,
            ..breeze()
        };
        let direction = wind.direction();
        let travel = wind.speed * 0.85 + 0.6;
        let line = |time: f32| -> Vec<f32> {
            (0..600)
                .map(|step| wind.sample(direction * (step as f32 * 0.25), time).gust)
                .collect()
        };
        let (before, after) = (line(0.0), line(2.0));
        // The gust pattern at time 2 s is the pattern at time 0 shifted downwind.
        let mismatch = |lag: usize| -> f32 {
            (0..400)
                .map(|i| (before[i] - after[i + lag]).powi(2))
                .sum::<f32>()
        };
        let best_lag = (0..80)
            .min_by(|&a, &b| mismatch(a).total_cmp(&mismatch(b)))
            .unwrap();
        let shift = best_lag as f32 * 0.25;
        assert!(
            (shift - travel * 2.0).abs() <= 0.5,
            "{shift} vs {}",
            travel * 2.0
        );
    }

    #[test]
    fn sway_grows_with_height_and_points_downwind() {
        let wind = breeze();
        let sample = wind.sample(Vec2::new(1.0, 2.0), 3.0);
        let low = sway(sample, 1.0, 1.0);
        let high = sway(sample, 6.0, 1.0);
        assert!(high.length() > low.length() * 4.0);
        assert!(high.dot(sample.velocity) > 0.0);
        assert!(sway(sample, 6.0, 8.0).length() < high.length());
    }

    #[test]
    fn gpu_words_and_validation() {
        let wind = breeze();
        let [first, second] = wind.gpu();
        assert!((first[0] - 30.0_f32.to_radians().cos()).abs() < 1e-6);
        assert_eq!([first[2], first[3], second[0]], [4.0, 0.8, 0.4]);
        assert!(wind.validate().is_ok());
        assert!(
            Wind {
                gustiness: 1.5,
                ..wind
            }
            .validate()
            .is_err()
        );
        assert!(
            Wind {
                speed: f32::NAN,
                ..wind
            }
            .validate()
            .is_err()
        );
    }
}
