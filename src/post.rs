use std::ops::RangeInclusive;

use eframe::egui::{self, Align, DragValue, Layout, RichText, Ui, vec2};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

/// Scene-linear radiance is relative. EV100 values treat one unit as this many cd/m², which
/// puts the daylight scenes near the photographic "sunny" exposures.
pub const NITS_PER_UNIT: f32 = 8192.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExposureMode {
    Auto,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tonemapper {
    /// Narkowicz's fit of the ACES filmic curve, as before.
    Aces,
    /// Troy Sobotka's AgX with the minimal polynomial fit.
    Agx,
    /// Khronos PBR Neutral: keeps base colors faithful below the shoulder.
    Neutral,
}

impl Tonemapper {
    pub const ALL: [Self; 3] = [Self::Agx, Self::Neutral, Self::Aces];

    pub fn label(self) -> &'static str {
        match self {
            Self::Aces => "ACES (fitted)",
            Self::Agx => "AgX",
            Self::Neutral => "Khronos PBR Neutral",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::Aces => 0.0,
            Self::Agx => 1.0,
            Self::Neutral => 2.0,
        }
    }
}

/// Per-scene camera, tone and lens look. Missing fields in older files take defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostSettings {
    pub exposure: ExposureMode,
    /// Manual exposure value at ISO 100.
    pub ev100: f32,
    /// Added to metered exposure in stops; positive brightens.
    pub compensation: f32,
    pub min_ev100: f32,
    pub max_ev100: f32,
    /// Eye adaptation rates per second toward brighter and darker views.
    pub adapt_brighter: f32,
    pub adapt_darker: f32,
    pub tonemapper: Tonemapper,
    /// Fraction of energy redistributed by bloom.
    pub bloom: f32,
    /// Weight of wider bloom mips (scatter).
    pub bloom_radius: f32,
    pub temperature: f32,
    pub tint: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub vignette: f32,
    /// World-space search radius of ambient occlusion, in metres.
    pub ao_radius: f32,
    pub ao_intensity: f32,
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            exposure: ExposureMode::Auto,
            ev100: 12.75,
            compensation: 0.0,
            min_ev100: 8.0,
            max_ev100: 16.0,
            adapt_brighter: 3.0,
            adapt_darker: 1.5,
            tonemapper: Tonemapper::Neutral,
            bloom: 0.04,
            bloom_radius: 0.65,
            temperature: 0.0,
            tint: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            vignette: 0.15,
            ao_radius: 0.8,
            ao_intensity: 1.0,
        }
    }
}

impl PostSettings {
    /// Clamps every value into its supported range so hand-edited files cannot break shading.
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        let clamp = |value: f32, fallback: f32, range: RangeInclusive<f32>| {
            if value.is_finite() {
                value.clamp(*range.start(), *range.end())
            } else {
                fallback
            }
        };
        let clamp3 = |value: [f32; 3], fallback: f32, range: RangeInclusive<f32>| {
            value.map(|channel| clamp(channel, fallback, range.clone()))
        };
        let min_ev100 = clamp(self.min_ev100, defaults.min_ev100, -6.0..=24.0);
        Self {
            exposure: self.exposure,
            ev100: clamp(self.ev100, defaults.ev100, -6.0..=24.0),
            compensation: clamp(self.compensation, 0.0, -8.0..=8.0),
            min_ev100,
            max_ev100: clamp(self.max_ev100, defaults.max_ev100, min_ev100..=24.0),
            adapt_brighter: clamp(self.adapt_brighter, defaults.adapt_brighter, 0.05..=30.0),
            adapt_darker: clamp(self.adapt_darker, defaults.adapt_darker, 0.05..=30.0),
            tonemapper: self.tonemapper,
            bloom: clamp(self.bloom, defaults.bloom, 0.0..=1.0),
            bloom_radius: clamp(self.bloom_radius, defaults.bloom_radius, 0.05..=0.95),
            temperature: clamp(self.temperature, 0.0, -100.0..=100.0),
            tint: clamp(self.tint, 0.0, -100.0..=100.0),
            contrast: clamp(self.contrast, 1.0, 0.25..=2.5),
            saturation: clamp(self.saturation, 1.0, 0.0..=2.5),
            lift: clamp3(self.lift, 0.0, -0.5..=0.5),
            gamma: clamp3(self.gamma, 1.0, 0.2..=5.0),
            gain: clamp3(self.gain, 1.0, 0.0..=4.0),
            vignette: clamp(self.vignette, defaults.vignette, 0.0..=1.0),
            ao_radius: clamp(self.ao_radius, defaults.ao_radius, 0.05..=8.0),
            ao_intensity: clamp(self.ao_intensity, 1.0, 0.0..=4.0),
        }
    }
}

/// Linear exposure multiplier for scene-linear radiance at the given EV100
/// (saturation-based sensitivity, Lagarde & de Rousiers 2014).
#[cfg(test)]
pub fn exposure_from_ev100(ev100: f32) -> f32 {
    NITS_PER_UNIT / (1.2 * ev100.exp2())
}

/// EV100 that meters the given average scene luminance as middle exposure (K = 12.5).
pub fn ev100_from_luminance(luminance: f32) -> f32 {
    (luminance.max(1e-6) * NITS_PER_UNIT * 100.0 / 12.5).log2()
}

/// Linear-sRGB white balance as a von Kries adaptation in LMS space (CIE CAT02 style).
/// Positive temperature warms the image and positive tint shifts it toward magenta.
pub fn white_balance(temperature: f32, tint: f32) -> Mat3 {
    let t1 = temperature / 65.0;
    let t2 = tint / 65.0;
    let x = 0.31271 - t1 * if t1 < 0.0 { 0.1 } else { 0.05 };
    let y = 2.87 * x - 3.0 * x * x - 0.275_095_07 + t2 * 0.05;
    let d65 = Vec3::new(0.949_237, 1.035_42, 1.087_28);
    let white = xy_to_lms(x, y);
    let scale = Mat3::from_diagonal(d65 / white);
    let linear_to_lms = Mat3::from_cols_array(&[
        0.390_405,
        0.549_941,
        0.008_926_32, //
        0.070_841_6,
        0.963_172,
        0.001_357_75, //
        0.023_108_2,
        0.128_021,
        0.936_245,
    ])
    .transpose();
    let lms_to_linear = Mat3::from_cols_array(&[
        2.858_47,
        -1.628_79,
        -0.024_891, //
        -0.210_182,
        1.158_2,
        0.000_324_281, //
        -0.041_812,
        -0.118_169,
        1.068_67,
    ])
    .transpose();
    lms_to_linear * scale * linear_to_lms
}

fn xy_to_lms(x: f32, y: f32) -> Vec3 {
    let big_x = x / y;
    let big_z = (1.0 - x - y) / y;
    Vec3::new(
        0.7328 * big_x + 0.4296 - 0.1624 * big_z,
        -0.7036 * big_x + 1.6975 + 0.0061 * big_z,
        0.0030 * big_x + 0.0136 + 0.9834 * big_z,
    )
}

/// Inspector section for the scene's camera, tone and lens settings. Returns true on edits.
pub fn post_ui(ui: &mut Ui, post: &mut PostSettings) -> bool {
    let before = *post;
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Camera & Color").size(14.0).strong())
        .id_salt("post")
        .show(ui, |ui| {
            let weak = ui.visuals().weak_text_color();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Exposure").size(12.0).color(weak));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.selectable_value(&mut post.exposure, ExposureMode::Manual, "Manual");
                    ui.selectable_value(&mut post.exposure, ExposureMode::Auto, "Auto");
                });
            });
            match post.exposure {
                ExposureMode::Manual => {
                    field(ui, "EV100", &mut post.ev100, -2.0..=20.0, "");
                }
                ExposureMode::Auto => {
                    field(
                        ui,
                        "Compensation",
                        &mut post.compensation,
                        -4.0..=4.0,
                        " EV",
                    );
                    field(ui, "Min EV100", &mut post.min_ev100, -2.0..=20.0, "");
                    field(ui, "Max EV100", &mut post.max_ev100, -2.0..=20.0, "");
                    post.max_ev100 = post.max_ev100.max(post.min_ev100);
                    field(
                        ui,
                        "Adapt to Light",
                        &mut post.adapt_brighter,
                        0.1..=10.0,
                        "/s",
                    );
                    field(
                        ui,
                        "Adapt to Dark",
                        &mut post.adapt_darker,
                        0.1..=10.0,
                        "/s",
                    );
                }
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("Tone Mapping").size(12.0).color(weak));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("tonemapper")
                        .selected_text(post.tonemapper.label())
                        .show_ui(ui, |ui| {
                            for tonemapper in Tonemapper::ALL {
                                ui.selectable_value(
                                    &mut post.tonemapper,
                                    tonemapper,
                                    tonemapper.label(),
                                );
                            }
                        });
                });
            });
            field(ui, "Bloom", &mut post.bloom, 0.0..=0.3, "");
            field(ui, "Bloom Radius", &mut post.bloom_radius, 0.1..=0.9, "");
            field(ui, "Vignette", &mut post.vignette, 0.0..=1.0, "");
            ui.add_space(4.0);
            field(ui, "Temperature", &mut post.temperature, -100.0..=100.0, "");
            field(ui, "Tint", &mut post.tint, -100.0..=100.0, "");
            field(ui, "Contrast", &mut post.contrast, 0.5..=1.6, "");
            field(ui, "Saturation", &mut post.saturation, 0.0..=2.0, "");
            triple(ui, "Lift", &mut post.lift, -0.25..=0.25);
            triple(ui, "Gamma", &mut post.gamma, 0.4..=2.5);
            triple(ui, "Gain", &mut post.gain, 0.0..=2.5);
            ui.add_space(4.0);
            field(ui, "AO Radius", &mut post.ao_radius, 0.1..=4.0, " m");
            field(ui, "AO Intensity", &mut post.ao_intensity, 0.0..=3.0, "");
            if ui.button("Reset Look").clicked() {
                *post = PostSettings::default();
            }
        });
    *post != before
}

fn field(ui: &mut Ui, label: &str, value: &mut f32, range: RangeInclusive<f32>, suffix: &str) {
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            let weak = ui.visuals().weak_text_color();
            ui.label(RichText::new(label).size(12.0).color(weak));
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

fn triple(ui: &mut Ui, label: &str, value: &mut [f32; 3], range: RangeInclusive<f32>) {
    let weak = ui.visuals().weak_text_color();
    ui.label(RichText::new(label).size(12.0).color(weak));
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let width = ((ui.available_width() - 8.0) / 3.0).floor();
            for (index, channel) in ["R", "G", "B"].into_iter().enumerate() {
                let old_value = value[index];
                ui.add_sized(
                    vec2(width, 25.0),
                    DragValue::new(&mut value[index])
                        .range(range.clone())
                        .speed(0.005)
                        .fixed_decimals(2)
                        .prefix(format!("{channel} ")),
                )
                .on_hover_text(format!("{label} {channel}"));
                if !value[index].is_finite() {
                    value[index] = old_value;
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_white_balance_is_identity_and_warming_adds_red() {
        assert!(white_balance(0.0, 0.0).abs_diff_eq(Mat3::IDENTITY, 2e-3));
        let warm = white_balance(40.0, 0.0) * Vec3::ONE;
        assert!(warm.x > 1.02 && warm.z < 0.98, "{warm}");
        let cool = white_balance(-40.0, 0.0) * Vec3::ONE;
        assert!(cool.z > 1.02 && cool.x < 0.98, "{cool}");
        let magenta = white_balance(0.0, 40.0) * Vec3::ONE;
        assert!(magenta.y < magenta.x && magenta.y < magenta.z, "{magenta}");
    }

    #[test]
    fn ev100_round_trips_and_one_stop_halves_exposure() {
        let ev = ev100_from_luminance(0.25);
        let metered = 0.25 * exposure_from_ev100(ev);
        // Saturation-based exposure maps the metered average to 12.5 / (100 * 1.2).
        assert!((metered - 0.104_166_67).abs() < 1e-5, "{metered}");
        let ratio = exposure_from_ev100(ev + 1.0) / exposure_from_ev100(ev);
        assert!((ratio - 0.5).abs() < 1e-6);
        // The default manual exposure reproduces the previous fixed unit exposure.
        assert!((exposure_from_ev100(PostSettings::default().ev100) - 1.0).abs() < 0.01);
    }

    #[test]
    fn sanitizing_clamps_hand_edited_values_and_old_files_take_defaults() {
        let wild = PostSettings {
            ev100: f32::NAN,
            min_ev100: 12.0,
            max_ev100: 3.0,
            bloom: 7.0,
            gamma: [0.0, 1.0, f32::INFINITY],
            ..PostSettings::default()
        }
        .sanitized();
        assert_eq!(wild.ev100, PostSettings::default().ev100);
        assert_eq!(wild.max_ev100, 12.0);
        assert_eq!(wild.bloom, 1.0);
        assert_eq!(wild.gamma, [0.2, 1.0, 1.0]);
        let partial: PostSettings = serde_json::from_str(r#"{"exposure":"Manual","ev100":9.5}"#)
            .expect("partial look settings load");
        assert_eq!(partial.exposure, ExposureMode::Manual);
        assert_eq!(partial.ev100, 9.5);
        assert_eq!(partial.tonemapper, PostSettings::default().tonemapper);
    }
}
