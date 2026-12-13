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
}

impl Upscaler {
    const MODES: [(Self, &'static str); 5] = [
        (Self::Off, "Off"),
        (Self::FsrNativeAa, "FSR 1 Native AA"),
        (Self::FsrQuality, "FSR 1 Quality"),
        (Self::FsrBalanced, "FSR 1 Balanced"),
        (Self::FsrPerformance, "FSR 1 Performance"),
    ];

    pub fn ratio(self) -> f64 {
        match self {
            Self::Off | Self::FsrNativeAa => 1.0,
            Self::FsrQuality => 1.5,
            Self::FsrBalanced => 1.7,
            Self::FsrPerformance => 2.0,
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

/// Graphics menu body: quality presets, advanced overrides and viewport options.
pub fn settings_ui(ui: &mut Ui, graphics: &mut Settings, gpu_timing: bool) {
    ui.set_min_width(296.0);
    let weak = ui.visuals().weak_text_color();
    ui.label(RichText::new("Quality").strong());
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
        ui.label(
            RichText::new(format!("Custom, based on {}", graphics.quality.label()))
                .small()
                .color(weak),
        );
    }
    egui::CollapsingHeader::new("Advanced")
        .id_salt("graphics_advanced")
        .show(ui, |ui| advanced_ui(ui, graphics));
    ui.separator();
    ui.checkbox(&mut graphics.culling, "Frustum culling");
    ui.checkbox(&mut graphics.lod, "Distance LOD");
    ui.separator();
    ui.checkbox(&mut graphics.adaptive, "Dynamic resolution");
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
        let source = if gpu_timing {
            "GPU viewport timing"
        } else {
            "Editor frame timing"
        };
        ui.label(RichText::new(source).small().color(weak));
    }
}

fn advanced_ui(ui: &mut Ui, graphics: &mut Settings) {
    ui.label(RichText::new("Upscaling").strong());
    ui.horizontal_wrapped(|ui| {
        for (mode, label) in Upscaler::MODES {
            ui.selectable_value(&mut graphics.upscaler, mode, label);
        }
    });
    if graphics.upscaler != Upscaler::Off {
        ui.add(egui::Slider::new(&mut graphics.fsr_sharpness, 0.0..=1.0).text("FSR sharpness"));
    }
    ui.separator();
    ui.label(RichText::new("Anti-aliasing").strong());
    ui.horizontal_wrapped(|ui| {
        for aa in [
            AntiAliasing::Off,
            AntiAliasing::Fxaa,
            AntiAliasing::Msaa,
            AntiAliasing::Hybrid,
            AntiAliasing::Taa,
        ] {
            ui.selectable_value(&mut graphics.aa, aa, aa.label());
        }
    });
    ui.separator();
    ui.checkbox(&mut graphics.shadows, "Directional shadows");
    ui.add_enabled_ui(graphics.shadows, |ui| {
        ui.horizontal(|ui| {
            ui.label("Shadow map");
            ui.selectable_value(&mut graphics.shadow_size, 1024, "1024");
            ui.selectable_value(&mut graphics.shadow_size, 2048, "2048");
            ui.selectable_value(&mut graphics.shadow_size, 3072, "3072");
            ui.selectable_value(&mut graphics.shadow_size, 4096, "4096");
        });
        ui.add(egui::Slider::new(&mut graphics.shadow_cascades, 1..=4).text("Cascades"));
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
        });
        ui.add(egui::Slider::new(&mut graphics.shadow_samples, 4..=32).text("Samples"));
        ui.add(egui::Slider::new(&mut graphics.shadow_softness, 0.6..=3.0).text("Softness"));
    });
    ui.separator();
    ui.horizontal(|ui| {
        ui.label("Ambient occlusion");
        for ao in [
            AmbientOcclusion::Off,
            AmbientOcclusion::Half,
            AmbientOcclusion::Full,
        ] {
            ui.selectable_value(&mut graphics.ao, ao, ao.label());
        }
    });
    ui.checkbox(&mut graphics.contact_shadows, "Sun contact shadows");
    ui.add(egui::Slider::new(&mut graphics.bloom_mips, 0..=8).text("Bloom levels"))
        .on_hover_text("Zero disables bloom");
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
