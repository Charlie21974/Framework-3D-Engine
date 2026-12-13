//! Project Settings: graphics quality presets and the individual renderer settings.
//!
//! The presets and controls live in `graphics::settings_ui` (Low to Cinematic, with
//! the advanced shadow, ambient occlusion and bloom overrides); this panel frames them.

use eframe::egui::{self, RichText, Ui};

use super::theme;
use crate::{graphics::Settings, performance::Metrics};

/// The full Project Settings panel. Returns true when a setting changed.
pub fn project_settings_ui(ui: &mut Ui, settings: &mut Settings, metrics: &Metrics<'_>) -> bool {
    let before = *settings;
    egui::ScrollArea::vertical()
        .id_salt("project_settings")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add_space(theme::SPACE_S);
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

/// Renderer settings, shared by Project Settings and the toolbar Graphics menu.
pub fn graphics_ui(ui: &mut Ui, graphics: &mut Settings, metrics: &Metrics<'_>) {
    let stats = metrics.rendering;
    crate::graphics::settings_ui(ui, graphics, metrics.gpu_ms.is_some(), stats.native_size);
    egui::CollapsingHeader::new(RichText::new("Display").strong())
        .id_salt("gfx_display")
        .default_open(false)
        .show(ui, |ui| {
            super::preferences::vsync_ui(ui);
            ui.horizontal(|ui| {
                ui.label("Performance overlay");
                super::overlay::overlay_menu_ui(ui);
            });
        });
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
    use crate::graphics::Quality;

    #[test]
    fn presets_round_trip_and_keep_the_dynamic_resolution_policy() {
        for quality in Quality::ALL {
            let mut settings = Settings::default();
            settings.apply(quality);
            assert_eq!(settings.tier(), Some(quality));
        }
        assert_eq!(Settings::default().tier(), Some(Quality::High));
        let mut settings = Settings {
            adaptive: true,
            target_fps: 144.0,
            ..Settings::default()
        };
        settings.apply(Quality::Low);
        assert!(settings.adaptive && settings.target_fps == 144.0);
        assert_eq!(settings.tier(), Some(Quality::Low));
        settings.shadow_size = 3072;
        assert_eq!(settings.tier(), None);
        assert!(changed(&settings, &Settings::default()));
    }
}
