use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Upscaler {
    #[default]
    Off,
    FsrNativeAa,
    FsrQuality,
    FsrBalanced,
    FsrPerformance,
    Fsr3NativeAa,
    Fsr3Quality,
    Fsr3Balanced,
    Fsr3Performance,
    Fsr3UltraPerformance,
    Fsr4NativeAa,
    Fsr4Quality,
    Fsr4Balanced,
    Fsr4Performance,
    Fsr4UltraPerformance,
}

impl Upscaler {
    const MODES: [(Self, &'static str); 15] = [
        (Self::Off, "Off"),
        (Self::FsrNativeAa, "FSR 1 Native AA"),
        (Self::FsrQuality, "FSR 1 Quality"),
        (Self::FsrBalanced, "FSR 1 Balanced"),
        (Self::FsrPerformance, "FSR 1 Performance"),
        (Self::Fsr3NativeAa, "FSR 3.1 Native AA"),
        (Self::Fsr3Quality, "FSR 3.1 Quality"),
        (Self::Fsr3Balanced, "FSR 3.1 Balanced"),
        (Self::Fsr3Performance, "FSR 3.1 Performance"),
        (Self::Fsr3UltraPerformance, "FSR 3.1 Ultra Performance"),
        (Self::Fsr4NativeAa, "FSR 4 ML Native AA"),
        (Self::Fsr4Quality, "FSR 4 ML Quality"),
        (Self::Fsr4Balanced, "FSR 4 ML Balanced"),
        (Self::Fsr4Performance, "FSR 4 ML Performance"),
        (Self::Fsr4UltraPerformance, "FSR 4 ML Ultra Performance"),
    ];

    /// Temporal FSR modes, which replace TAA with temporal upscaling.
    pub fn fsr3(self) -> bool {
        self.ml() || self.legacy()
    }
    pub fn ml(self) -> bool {
        matches!(
            self,
            Self::Fsr4NativeAa
                | Self::Fsr4Quality
                | Self::Fsr4Balanced
                | Self::Fsr4Performance
                | Self::Fsr4UltraPerformance
        )
    }
    fn legacy(self) -> bool {
        matches!(
            self,
            Self::Fsr3NativeAa
                | Self::Fsr3Quality
                | Self::Fsr3Balanced
                | Self::Fsr3Performance
                | Self::Fsr3UltraPerformance
        )
    }

    /// The FSR 1 mode with the same ratio, used when temporal FSR is unavailable.
    pub fn fsr1_fallback(self) -> Self {
        match self {
            Self::Fsr3NativeAa | Self::Fsr4NativeAa => Self::FsrNativeAa,
            Self::Fsr3Quality | Self::Fsr4Quality => Self::FsrQuality,
            Self::Fsr3Balanced | Self::Fsr4Balanced => Self::FsrBalanced,
            Self::Fsr3Performance
            | Self::Fsr4Performance
            | Self::Fsr3UltraPerformance
            | Self::Fsr4UltraPerformance => Self::FsrPerformance,
            other => other,
        }
    }

    pub fn label(self) -> &'static str {
        Self::MODES
            .into_iter()
            .find(|(mode, _)| *mode == self)
            .map_or("Off", |(_, label)| label)
    }

    pub fn ratio(self) -> f64 {
        match self {
            Self::Off | Self::FsrNativeAa | Self::Fsr3NativeAa | Self::Fsr4NativeAa => 1.0,
            Self::FsrQuality | Self::Fsr3Quality | Self::Fsr4Quality => 1.5,
            Self::FsrBalanced | Self::Fsr3Balanced | Self::Fsr4Balanced => 1.7,
            Self::FsrPerformance | Self::Fsr3Performance | Self::Fsr4Performance => 2.0,
            Self::Fsr3UltraPerformance | Self::Fsr4UltraPerformance => 3.0,
        }
    }

    pub fn render_size(self, scaled: [u32; 2]) -> [u32; 2] {
        scaled.map(|n| ((f64::from(n) / self.ratio()).round() as u32).max(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AntiAliasing {
    Off,
    Fxaa,
    Msaa,
    Hybrid,
    Taa,
}

impl AntiAliasing {
    pub fn msaa(self) -> bool {
        matches!(self, Self::Msaa | Self::Hybrid)
    }

    pub fn fxaa(self) -> bool {
        matches!(self, Self::Fxaa | Self::Hybrid)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fxaa => "FXAA",
            Self::Msaa => "4× MSAA",
            Self::Hybrid => "4× MSAA + FXAA",
            Self::Taa => "TAA",
        }
    }
}

/// Rendering tiers. Every effect's cost scales with the tier; `Settings::apply` maps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Quality {
    Low,
    Medium,
    High,
    Ultra,
    Cinematic,
}

impl Quality {
    pub fn vegetation_tier(self) -> u8 {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
            Self::Ultra => 3,
            Self::Cinematic => 4,
        }
    }
    pub const ALL: [Self; 5] = [
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Ultra,
        Self::Cinematic,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Cinematic => "Cinematic",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|quality| quality.label().eq_ignore_ascii_case(text.trim()))
    }

    fn summary(self) -> &'static str {
        match self {
            Self::Low => "FXAA, two 1024² shadow cascades, no AO or bloom",
            Self::Medium => "4× MSAA, three 2048² cascades, half-resolution AO, bloom",
            Self::High => {
                "TAA, four 2048² cascades with contact-hardening shadows, AO, contact shadows"
            }
            Self::Ultra => "Four 3072² cascades, full-resolution AO, wider bloom",
            Self::Cinematic => "Four 4096² cascades and more shadow, AO and contact shadow samples",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowFilter {
    /// Rotated Vogel-disk PCF with a fixed world-space radius.
    Pcf,
    /// Blocker search first, so penumbrae widen with distance from the occluder.
    Pcss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AmbientOcclusion {
    Off,
    Half,
    Full,
}

impl AmbientOcclusion {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Half => "Half res",
            Self::Full => "Full res",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The tier last applied. Individual fields may have been overridden since.
    pub quality: Quality,
    pub aa: AntiAliasing,
    pub upscaler: Upscaler,
    pub fsr_sharpness: f32,
    pub shadows: bool,
    pub shadow_size: u32,
    pub shadow_softness: f32,
    pub shadow_cascades: u32,
    /// Shadowed range in metres. Grows automatically when the camera zooms far out.
    pub shadow_distance: f32,
    pub shadow_filter: ShadowFilter,
    pub shadow_samples: u32,
    pub ao: AmbientOcclusion,
    pub ao_directions: u32,
    pub ao_steps: u32,
    pub contact_shadows: bool,
    pub contact_steps: u32,
    /// Bloom mip levels; zero disables bloom.
    pub bloom_mips: u32,
    pub culling: bool,
    pub lod: bool,
    pub adaptive: bool,
    pub resolution: f32,
    pub target_fps: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self::preset(Quality::High)
    }
}

impl Settings {
    pub fn preset(quality: Quality) -> Self {
        let mut settings = Self {
            quality,
            aa: AntiAliasing::Taa,
            upscaler: Upscaler::Off,
            fsr_sharpness: 0.5,
            shadows: true,
            shadow_size: 2048,
            shadow_softness: 1.65,
            shadow_cascades: 4,
            shadow_distance: 80.0,
            shadow_filter: ShadowFilter::Pcss,
            shadow_samples: 16,
            ao: AmbientOcclusion::Half,
            ao_directions: 3,
            ao_steps: 6,
            contact_shadows: true,
            contact_steps: 12,
            bloom_mips: 6,
            culling: true,
            lod: true,
            adaptive: false,
            resolution: 1.0,
            target_fps: 60.0,
        };
        settings.apply(quality);
        settings
    }

    /// Applies a tier's effect settings and keeps viewport preferences such as culling,
    /// render scale and shadow softness.
    pub fn apply(&mut self, quality: Quality) {
        let (aa, shadow_size, cascades, distance, filter, samples) = match quality {
            Quality::Low => (AntiAliasing::Fxaa, 1024, 2, 40.0, ShadowFilter::Pcf, 8),
            Quality::Medium => (AntiAliasing::Msaa, 2048, 3, 60.0, ShadowFilter::Pcf, 12),
            Quality::High => (AntiAliasing::Taa, 2048, 4, 80.0, ShadowFilter::Pcss, 16),
            Quality::Ultra => (AntiAliasing::Taa, 3072, 4, 120.0, ShadowFilter::Pcss, 24),
            Quality::Cinematic => (AntiAliasing::Taa, 4096, 4, 160.0, ShadowFilter::Pcss, 32),
        };
        let (ao, directions, steps, contact, contact_steps, bloom) = match quality {
            Quality::Low => (AmbientOcclusion::Off, 2, 4, false, 8, 0),
            Quality::Medium => (AmbientOcclusion::Half, 2, 4, false, 8, 5),
            Quality::High => (AmbientOcclusion::Half, 3, 6, true, 12, 6),
            Quality::Ultra => (AmbientOcclusion::Full, 3, 8, true, 16, 7),
            Quality::Cinematic => (AmbientOcclusion::Half, 4, 12, true, 24, 8),
        };
        *self = Self {
            quality,
            aa,
            shadows: true,
            shadow_size,
            shadow_cascades: cascades,
            shadow_distance: distance,
            shadow_filter: filter,
            shadow_samples: samples,
            ao,
            ao_directions: directions,
            ao_steps: steps,
            contact_shadows: contact,
            contact_steps,
            bloom_mips: bloom,
            ..*self
        };
    }

    /// The tier whose effect settings these exactly match, if any.
    pub fn tier(&self) -> Option<Quality> {
        Quality::ALL.into_iter().find(|&quality| {
            let mut preset = *self;
            preset.apply(quality);
            preset == *self
        })
    }

    pub fn screen_space_lighting(&self) -> bool {
        self.ao != AmbientOcclusion::Off || self.contact_shadows
    }
}

/// Text such as "1280 × 720 → 1920 × 1080": the resolution the scene renders at before
/// the upscaler reconstructs the output. `scale` is the manual or maximum render scale.
pub fn resolution_text(upscaler: Upscaler, scale: f32, output: [u32; 2]) -> String {
    let scaled = output.map(|n| ((f64::from(n) * f64::from(scale)).round() as u32).max(1));
    let [rw, rh] = upscaler.render_size(scaled);
    format!("{rw} × {rh} → {} × {}", output[0], output[1])
}

impl Upscaler {
    fn tooltip(self) -> &'static str {
        match self {
            Self::Off => "No upscaling. Renders at the render scale and presents it directly.",
            Self::FsrNativeAa => {
                "FSR 1 at 100% scale: no resolution saving, adds the sharpening pass"
            }
            Self::FsrQuality => "Renders at 1/1.5 per axis (about 44% of the pixels)",
            Self::FsrBalanced => "Renders at 1/1.7 per axis (about 35% of the pixels)",
            Self::FsrPerformance => "Renders at 1/2 per axis (25% of the pixels): fastest, softest",
            Self::Fsr3NativeAa => {
                "FSR 3.1 temporal anti-aliasing at 100% scale, in place of TAA. No resolution saving"
            }
            Self::Fsr3Quality => {
                "FSR 3.1 renders at 1/1.5 per axis (about 44% of the pixels) and reconstructs \
                 detail over time, in place of TAA"
            }
            Self::Fsr3Balanced => {
                "FSR 3.1 renders at 1/1.7 per axis (about 35% of the pixels), in place of TAA"
            }
            Self::Fsr3Performance => {
                "FSR 3.1 renders at 1/2 per axis (25% of the pixels), in place of TAA"
            }
            Self::Fsr3UltraPerformance => {
                "FSR 3.1 renders at 1/3 per axis (about 11% of the pixels), in place of TAA. \
                 Meant for very high output resolutions"
            }
            Self::Fsr4NativeAa => {
                "FSR 4 ML temporal anti-aliasing at 100% scale, in place of TAA. No resolution saving"
            }
            Self::Fsr4Quality => {
                "FSR 4 ML renders at 1/1.5 per axis (about 44% of the pixels) and reconstructs \
                 detail over time, in place of TAA"
            }
            Self::Fsr4Balanced => {
                "FSR 4 ML renders at 1/1.7 per axis (about 35% of the pixels), in place of TAA"
            }
            Self::Fsr4Performance => {
                "FSR 4 ML renders at 1/2 per axis (25% of the pixels), in place of TAA"
            }
            Self::Fsr4UltraPerformance => {
                "FSR 4 ML renders at 1/3 per axis (about 11% of the pixels), in place of TAA. \
                 Meant for very high output resolutions"
            }
        }
    }
}

/// FSR 3.1 availability as the settings menu shows it.
enum Fsr3 {
    Ready(String),
    Unavailable(String),
}

impl Fsr3 {
    fn current(ml: bool) -> Self {
        use crate::render::fsr3::Status;
        match crate::render::fsr3::status(ml) {
            Status::Ready(version) => Self::Ready(version),
            Status::Unavailable(reason) => Self::Unavailable(reason),
            Status::Unchecked => Self::Unavailable("The renderer has not started yet".into()),
        }
    }
}

/// Upscaler buttons for one family. FSR 3.1 buttons are disabled, with the reason on hover,
/// when it cannot run.
fn upscaler_row(ui: &mut Ui, graphics: &mut Settings, modes: &[(Upscaler, &str)], fsr3: &Fsr3) {
    ui.horizontal_wrapped(|ui| {
        for &(mode, label) in modes {
            let reason = match fsr3 {
                Fsr3::Unavailable(reason) if mode.fsr3() => Some(reason.as_str()),
                _ => None,
            };
            let selected = graphics.upscaler == mode;
            let response =
                ui.add_enabled(reason.is_none(), egui::Button::selectable(selected, label));
            if response.clicked() && !selected {
                graphics.upscaler = mode;
            }
            match reason {
                Some(reason) => {
                    response.on_disabled_hover_text(format!("Unavailable: {reason}"));
                }
                None => {
                    response.on_hover_text(mode.tooltip());
                }
            }
        }
    });
}

fn section(ui: &mut Ui, id: &str, title: &str, open: bool, body: impl FnOnce(&mut Ui)) {
    egui::CollapsingHeader::new(RichText::new(title).strong())
        .id_salt(id)
        .default_open(open)
        .show(ui, body);
}

fn note(ui: &mut Ui, text: impl Into<String>) {
    ui.label(
        RichText::new(text.into())
            .small()
            .color(ui.visuals().weak_text_color()),
    );
}

/// Graphics menu body: quality presets and sections for each part of the renderer.
/// `output` is the viewport size in pixels, used to preview the upscaler's render size.
pub fn settings_ui(ui: &mut Ui, graphics: &mut Settings, gpu_timing: bool, output: [u32; 2]) {
    ui.set_min_width(296.0);
    section(ui, "gfx_preset", "Preset", true, |ui| {
        ui.horizontal_wrapped(|ui| {
            let tier = graphics.tier();
            for quality in Quality::ALL {
                if ui
                    .selectable_label(tier == Some(quality), quality.label())
                    .on_hover_text(quality.summary())
                    .clicked()
                {
                    graphics.apply(quality);
                }
            }
        });
        if graphics.tier().is_none() {
            note(ui, format!("Custom, based on {}", graphics.quality.label()));
        } else {
            note(ui, graphics.quality.summary());
        }
    });
    section(ui, "gfx_upscaling", "Upscaling", true, |ui| {
        let fsr3 = Fsr3::current(graphics.upscaler.ml());
        let modes = Upscaler::MODES;
        upscaler_row(ui, graphics, &modes[..5], &fsr3);
        upscaler_row(ui, graphics, &modes[5..10], &Fsr3::current(false));
        upscaler_row(ui, graphics, &modes[10..], &Fsr3::current(true));
        if graphics.upscaler.fsr3() {
            match &fsr3 {
                Fsr3::Unavailable(reason) => {
                    let fallback = if graphics.upscaler.ml()
                        && matches!(Fsr3::current(false), Fsr3::Ready(_))
                    {
                        "FSR 3.1"
                    } else {
                        graphics.upscaler.fsr1_fallback().label()
                    };
                    note(
                        ui,
                        format!(
                            "{} unavailable. {reason}. Using {fallback}.",
                            graphics.upscaler.label()
                        ),
                    );
                }
                Fsr3::Ready(version) => note(
                    ui,
                    format!("{version}. Replaces the anti-aliasing setting."),
                ),
            }
        }
        if graphics.upscaler != Upscaler::Off {
            ui.add(egui::Slider::new(&mut graphics.fsr_sharpness, 0.0..=1.0).text("Sharpness"))
                .on_hover_text(
                    "FSR RCAS sharpening: 0 is off, 1 is maximum. Costs a little GPU time.",
                );
        }
        if output[0] > 1 || output[1] > 1 {
            note(
                ui,
                resolution_text(graphics.upscaler, graphics.resolution, output),
            );
        }
    });
    section(ui, "gfx_aa", "Anti-aliasing", false, |ui| {
        if graphics.upscaler.fsr3()
            && matches!(Fsr3::current(graphics.upscaler.ml()), Fsr3::Ready(_))
        {
            note(
                ui,
                "Temporal FSR is selected under Upscaling and replaces this setting.",
            );
        }
        ui.horizontal_wrapped(|ui| {
            for aa in [
                AntiAliasing::Off,
                AntiAliasing::Fxaa,
                AntiAliasing::Msaa,
                AntiAliasing::Hybrid,
                AntiAliasing::Taa,
            ] {
                ui.selectable_value(&mut graphics.aa, aa, aa.label())
                    .on_hover_text(match aa {
                        AntiAliasing::Off => "Fastest, with visible jagged edges",
                        AntiAliasing::Fxaa => "Cheap post-process blur of edges",
                        AntiAliasing::Msaa => "Sharp geometry edges; costs memory and fill rate",
                        AntiAliasing::Hybrid => "MSAA for edges plus FXAA for shader aliasing",
                        AntiAliasing::Taa => "Temporal: best quality, can ghost on fast motion",
                    });
            }
        });
    });
    section(ui, "gfx_shadows", "Shadows", false, |ui| {
        ui.checkbox(&mut graphics.shadows, "Directional shadows")
            .on_hover_text("Cascaded sun shadows. The largest single GPU cost after the scene.");
        ui.add_enabled_ui(graphics.shadows, |ui| {
            ui.horizontal(|ui| {
                ui.label("Shadow map");
                for size in [1024, 2048, 3072, 4096] {
                    ui.selectable_value(&mut graphics.shadow_size, size, size.to_string());
                }
            })
            .response
            .on_hover_text("Resolution per cascade. Sharper shadows, more memory and GPU time");
            ui.add(egui::Slider::new(&mut graphics.shadow_cascades, 1..=4).text("Cascades"))
                .on_hover_text("More cascades keep near shadows sharp over a longer range");
            ui.add(
                egui::Slider::new(&mut graphics.shadow_distance, 10.0..=400.0)
                    .logarithmic(true)
                    .suffix(" m")
                    .text("Distance"),
            )
            .on_hover_text("Extends automatically when the camera zooms out further");
            ui.horizontal(|ui| {
                ui.label("Filter");
                ui.selectable_value(&mut graphics.shadow_filter, ShadowFilter::Pcf, "PCF");
                ui.selectable_value(
                    &mut graphics.shadow_filter,
                    ShadowFilter::Pcss,
                    "Contact hardening",
                );
            })
            .response
            .on_hover_text(
                "PCF: fixed softness. Contact hardening: sharper near the caster, costs more",
            );
            ui.add(egui::Slider::new(&mut graphics.shadow_samples, 4..=32).text("Samples"))
                .on_hover_text("Filter taps per pixel: smoother edges, more GPU time");
            ui.add(egui::Slider::new(&mut graphics.shadow_softness, 0.6..=3.0).text("Softness"));
        });
    });
    section(ui, "gfx_ao", "Ambient occlusion", false, |ui| {
        ui.horizontal(|ui| {
            for ao in [
                AmbientOcclusion::Off,
                AmbientOcclusion::Half,
                AmbientOcclusion::Full,
            ] {
                ui.selectable_value(&mut graphics.ao, ao, ao.label());
            }
        })
        .response
        .on_hover_text(
            "Darkens creases and contact areas. Full resolution costs about four times Half",
        );
    });
    section(ui, "gfx_effects", "Effects", false, |ui| {
        ui.checkbox(&mut graphics.contact_shadows, "Sun contact shadows")
            .on_hover_text("Short-range screen-space shadow detail near surfaces");
        ui.add(egui::Slider::new(&mut graphics.bloom_mips, 0..=8).text("Bloom levels"))
            .on_hover_text("Glow around bright areas. Zero disables bloom; more levels widen it");
    });
    section(ui, "gfx_performance", "Performance", false, |ui| {
        ui.checkbox(&mut graphics.adaptive, "Dynamic resolution")
            .on_hover_text("Lowers the render scale when frames run over the target time");
        let mut percent = graphics.resolution * 100.0;
        let label = if graphics.adaptive {
            "Maximum scale"
        } else {
            "Render scale"
        };
        if ui
            .add(
                egui::Slider::new(&mut percent, 50.0..=100.0)
                    .step_by(5.0)
                    .suffix("%")
                    .text(label),
            )
            .on_hover_text("Fraction of the viewport size the scene renders at")
            .changed()
        {
            graphics.resolution = percent / 100.0;
        }
        if graphics.adaptive {
            ui.add(
                egui::Slider::new(&mut graphics.target_fps, 30.0..=360.0)
                    .step_by(5.0)
                    .suffix(" FPS")
                    .text("Target"),
            );
            note(
                ui,
                if gpu_timing {
                    "GPU viewport timing"
                } else {
                    "Editor frame timing"
                },
            );
        }
        ui.checkbox(&mut graphics.culling, "Frustum culling")
            .on_hover_text("Skip objects outside the view. Turn off only to compare cost");
        ui.checkbox(&mut graphics.lod, "Distance LOD")
            .on_hover_text("Draw simpler meshes for distant objects");
    });
}

#[derive(Clone, Copy, Default)]
pub struct RenderStats {
    pub size: [u32; 2],
    pub native_size: [u32; 2],
    pub msaa: u32,
    pub draws: usize,
    pub visible: usize,
    pub culled: usize,
    pub lod: usize,
    pub triangles: u64,
    /// Instances drawn into all shadow cascades.
    pub shadow_instances: usize,
    pub cascades: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_text_shows_render_and_output_sizes() {
        assert_eq!(
            resolution_text(Upscaler::FsrQuality, 1.0, [1920, 1080]),
            "1280 × 720 → 1920 × 1080"
        );
        assert_eq!(
            resolution_text(Upscaler::Off, 0.5, [1920, 1080]),
            "960 × 540 → 1920 × 1080"
        );
        assert_eq!(
            resolution_text(Upscaler::FsrPerformance, 0.5, [1920, 1080]),
            "480 × 270 → 1920 × 1080"
        );
    }

    #[test]
    fn tiers_scale_every_effect_monotonically() {
        let tiers = Quality::ALL.map(Settings::preset);
        for pair in tiers.windows(2) {
            let (lower, higher) = (pair[0], pair[1]);
            assert!(lower.shadow_size <= higher.shadow_size);
            assert!(lower.shadow_cascades <= higher.shadow_cascades);
            assert!(lower.shadow_distance <= higher.shadow_distance);
            assert!(lower.shadow_samples <= higher.shadow_samples);
            assert!(lower.ao_directions * lower.ao_steps <= higher.ao_directions * higher.ao_steps);
            assert!(lower.bloom_mips <= higher.bloom_mips);
        }
        let low = tiers[0];
        use AntiAliasing::{Fxaa, Msaa, Taa};
        assert_eq!(tiers.map(|tier| tier.aa), [Fxaa, Msaa, Taa, Taa, Taa]);
        assert!(!Taa.msaa() && !Taa.fxaa());
        assert!(!low.aa.msaa() && low.aa.fxaa());
        assert_eq!(low.ao, AmbientOcclusion::Off);
        assert!(!low.contact_shadows && low.bloom_mips == 0);
        assert!(low.shadow_cascades < tiers[4].shadow_cascades);
        // Cinematic traces the most AO samples at half resolution; it matched full resolution in captures.
        assert_eq!(tiers[4].ao, AmbientOcclusion::Half);
    }

    #[test]
    fn upscaler_sizes_and_preferences() {
        use Upscaler::*;
        let modes = [Off, FsrNativeAa, FsrQuality, FsrBalanced, FsrPerformance];
        assert_eq!(modes.map(Upscaler::ratio), [1.0, 1.0, 1.5, 1.7, 2.0]);
        assert_eq!(FsrQuality.render_size([1920, 1080]), [1280, 720]);
        assert_eq!(FsrBalanced.render_size([1920, 1080]), [1129, 635]);
        assert_eq!(FsrPerformance.render_size([961, 0]), [481, 1]);
        assert_eq!(FsrNativeAa.render_size([1, 7]), [1, 7]);
        let mut old: Settings = serde_json::from_str(r#"{"resolution":0.75}"#).unwrap();
        assert_eq!((old.upscaler, old.fsr_sharpness), (Off, 0.5));
        old.upscaler = FsrQuality;
        old.fsr_sharpness = 0.25;
        for tier in Quality::ALL {
            assert_eq!(Settings::preset(tier).upscaler, Off);
            old.apply(tier);
            assert_eq!((old.upscaler, old.fsr_sharpness), (FsrQuality, 0.25));
            assert_eq!(old.tier(), Some(tier));
        }
    }

    #[test]
    fn presets_round_trip_and_keep_viewport_preferences() {
        assert_eq!(Quality::ALL.map(Quality::vegetation_tier), [0, 1, 2, 3, 4]);
        assert_eq!(Settings::default(), Settings::preset(Quality::High));
        let mut settings = Settings::preset(Quality::Ultra);
        settings.resolution = 0.75;
        settings.culling = false;
        settings.shadow_softness = 2.4;
        settings.apply(Quality::Low);
        assert_eq!(settings.tier(), Some(Quality::Low));
        assert_eq!(settings.resolution, 0.75);
        assert!(!settings.culling);
        assert_eq!(settings.shadow_softness, 2.4);
        settings.bloom_mips = 3;
        assert_eq!(settings.tier(), None);
        assert_eq!(settings.quality, Quality::Low);
    }

    #[test]
    fn parses_tier_names_case_insensitively() {
        assert_eq!(Quality::parse("ULTRA"), Some(Quality::Ultra));
        assert_eq!(Quality::parse("cinematic"), Some(Quality::Cinematic));
        assert_eq!(Quality::parse("epic"), None);
    }
}
