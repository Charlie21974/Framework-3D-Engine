//! Project Settings: graphics quality presets and the individual renderer settings.

use eframe::egui::{self, RichText, Ui};

use super::theme;
use crate::{
    graphics::{AntiAliasing, Settings},
    performance::Metrics,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Low,
    Medium,
    High,
    Ultra,
}

impl Quality {
    pub const ALL: [Quality; 4] = [Quality::Low, Quality::Medium, Quality::High, Quality::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "Low",
            Quality::Medium => "Medium",
            Quality::High => "High",
            Quality::Ultra => "Ultra",
        }
    }

    pub fn settings(self) -> Settings {
        let base = Settings::default();
        match self {
            Quality::Low => Settings {
                aa: AntiAliasing::Fxaa,
                shadow_size: 1024,
                shadow_softness: 1.0,
                resolution: 0.75,
                ..base
            },
            Quality::Medium => Settings {
                aa: AntiAliasing::Msaa,
                shadow_size: 2048,
                shadow_softness: 1.4,
                resolution: 0.9,
                ..base
            },
            Quality::High => base,
            Quality::Ultra => Settings {
                shadow_size: 4096,
                shadow_softness: 2.0,
                lod: false,
                ..base
            },
        }
    }

    /// The preset these settings match. Dynamic resolution and its target are ignored,
    /// since they are a policy rather than a quality level.
    pub fn of(settings: &Settings) -> Option<Self> {
        Self::ALL.into_iter().find(|quality| {
            let preset = quality.settings();
            preset.aa == settings.aa
                && preset.shadows == settings.shadows
                && preset.shadow_size == settings.shadow_size
                && (preset.shadow_softness - settings.shadow_softness).abs() < 1e-3
                && preset.culling == settings.culling
                && preset.lod == settings.lod
                && (preset.resolution - settings.resolution).abs() < 1e-3
        })
    }

    /// Apply the preset, keeping the dynamic-resolution policy.
    pub fn apply(self, settings: &mut Settings) {
        *settings = Settings {
            adaptive: settings.adaptive,
            target_fps: settings.target_fps,
            ..self.settings()
        };
    }
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(theme::SPACE_S);
    ui.label(RichText::new(title).size(theme::SIZE_TITLE).strong());
    ui.add_space(2.0);
}

/// The full Project Settings panel. Returns true when a setting changed.
pub fn project_settings_ui(ui: &mut Ui, settings: &mut Settings, metrics: &Metrics<'_>) -> bool {
    let before = *settings;
    egui::ScrollArea::vertical()
        .id_salt("project_settings")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            section(ui, "Quality");
            let current = Quality::of(settings);
            ui.horizontal(|ui| {
                for quality in Quality::ALL {
                    if ui
                        .selectable_label(current == Some(quality), quality.label())
                        .clicked()
                    {
                        quality.apply(settings);
                    }
                }
            });
            ui.label(
                RichText::new(match current {
                    Some(quality) => format!("{} preset", quality.label()),
                    None => "Custom settings".to_owned(),
                })
                .font(theme::small())
                .color(theme::TEXT_FAINT),
            );
            ui.separator();
            graphics_ui(ui, settings, metrics);
            ui.add_space(theme::SPACE_S);
            if ui
                .button("Reset to Defaults")
                .on_hover_text("Restore the High preset with fixed resolution")
                .clicked()
            {
                *settings = Settings::default();
            }
        });
    changed(&before, settings)
}

fn changed(a: &Settings, b: &Settings) -> bool {
    serde_json::to_value(a).ok() != serde_json::to_value(b).ok()
}

/// Individual renderer settings, shared by Project Settings and the toolbar Graphics menu.
pub fn graphics_ui(ui: &mut Ui, graphics: &mut Settings, metrics: &Metrics<'_>) {
    section(ui, "Anti-aliasing");
    ui.horizontal_wrapped(|ui| {
        for aa in [
            AntiAliasing::Off,
            AntiAliasing::Fxaa,
            AntiAliasing::Msaa,
            AntiAliasing::Hybrid,
        ] {
            ui.selectable_value(&mut graphics.aa, aa, aa.label());
        }
    });
    section(ui, "Shadows");
    ui.checkbox(&mut graphics.shadows, "Directional shadows");
    ui.add_enabled_ui(graphics.shadows, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Shadow map").color(theme::TEXT_MUTED));
            for size in [1024, 2048, 4096] {
                ui.selectable_value(&mut graphics.shadow_size, size, size.to_string());
            }
        });
        ui.add(egui::Slider::new(&mut graphics.shadow_softness, 0.6..=3.0).text("Softness"));
    });
    section(ui, "Visibility");
    ui.checkbox(&mut graphics.culling, "Frustum culling");
    ui.checkbox(&mut graphics.lod, "Distance LOD");
    section(ui, "Resolution");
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
        let source = if metrics.gpu_ms.is_some() {
            "Driven by GPU viewport timing"
        } else {
            "Driven by editor frame timing"
        };
        ui.label(
            RichText::new(source)
                .font(theme::small())
                .color(theme::TEXT_FAINT),
        );
    }
    let stats = metrics.rendering;
    let [width, height] = stats.size;
    ui.add_space(theme::SPACE_XS);
    ui.label(
        RichText::new(format!(
            "{width} × {height} px · {}× samples · {} triangles",
            stats.msaa, stats.triangles
        ))
        .font(theme::small())
        .color(theme::TEXT_FAINT),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_round_trip_and_keep_the_dynamic_resolution_policy() {
        for quality in Quality::ALL {
            assert_eq!(Quality::of(&quality.settings()), Some(quality));
        }
        assert_eq!(Quality::of(&Settings::default()), Some(Quality::High));
        let mut settings = Settings {
            adaptive: true,
            target_fps: 144.0,
            ..Settings::default()
        };
        Quality::Low.apply(&mut settings);
        assert!(settings.adaptive && settings.target_fps == 144.0);
        assert_eq!(Quality::of(&settings), Some(Quality::Low));
        settings.shadow_size = 4096;
        assert_eq!(Quality::of(&settings), None);
        assert!(changed(&settings, &Settings::default()));
    }
}
