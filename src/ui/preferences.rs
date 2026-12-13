//! Machine-level editor preferences that apply when the window is created, saved to
//! `<config>/Framework3D/preferences.json` next to `layouts.json`.
//!
//! VSync is fixed by the windowing backend when the surface is created, so a change takes
//! effect on the next start; the panel says so while the running value differs.

use std::{path::PathBuf, sync::OnceLock};

use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize};

use super::theme;
use crate::export::latency::{FpsCap, Settings};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Wait for the display's refresh before presenting (no tearing, frame rate capped).
    pub vsync: bool,
    pub latency: Settings,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            vsync: true,
            latency: Settings::default(),
        }
    }
}

/// The VSync value the window was created with.
static RUNNING_VSYNC: OnceLock<bool> = OnceLock::new();

impl Preferences {
    pub fn load() -> Self {
        default_path()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = default_path().ok_or_else(|| std::io::Error::other("no config directory"))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, text)?;
        std::fs::rename(&temporary, path)
    }
}

/// Record the VSync value the window is about to be created with.
pub fn set_running_vsync(vsync: bool) {
    let _ = RUNNING_VSYNC.set(vsync);
}

pub fn default_path() -> Option<PathBuf> {
    super::workspace::default_path().map(|path| path.with_file_name("preferences.json"))
}

/// The VSync toggle. The saved preferences are cached in egui memory, so the file is read once.
pub fn vsync_ui(ui: &mut Ui) {
    let id = egui::Id::new("framework3d_preferences");
    let mut preferences = ui
        .data(|data| data.get_temp::<Preferences>(id))
        .unwrap_or_else(Preferences::load);
    let response = ui.checkbox(&mut preferences.vsync, "VSync").on_hover_text(
        "Off: present frames as soon as they are ready (higher frame rate, may tear)",
    );
    let previous_latency = preferences.latency;
    latency_ui(ui, &mut preferences.latency);
    if (response.changed() || previous_latency != preferences.latency)
        && let Err(error) = preferences.save()
    {
        eprintln!("Could not save preferences: {error}");
    }
    ui.data_mut(|data| data.insert_temp(id, preferences));
    if RUNNING_VSYNC
        .get()
        .is_some_and(|running| *running != preferences.vsync)
        || crate::export::latency::running().is_some_and(|running| running != preferences.latency)
    {
        ui.label(
            RichText::new("Applies on next start")
                .font(theme::small())
                .color(theme::TEXT_FAINT),
        );
    }
}

pub(super) fn latency_ui(ui: &mut Ui, settings: &mut Settings) {
    const PRESETS: [(FpsCap, &str); 6] = [
        (FpsCap::Off, "Off"),
        (FpsCap::Fps30, "30"),
        (FpsCap::Fps60, "60"),
        (FpsCap::Fps120, "120"),
        (FpsCap::Fps144, "144"),
        (FpsCap::Custom(60), "Custom"),
    ];
    let selected = match settings.fps_cap {
        FpsCap::Custom(_) => FpsCap::Custom(60),
        cap => cap,
    };
    let mut preset = selected;
    ui.horizontal(|ui| {
        ui.label("FPS cap");
        egui::ComboBox::from_id_salt("fps_cap")
            .selected_text(
                PRESETS
                    .iter()
                    .find(|(cap, _)| *cap == selected)
                    .map_or("Off", |(_, label)| *label),
            )
            .show_ui(ui, |ui| {
                for (value, label) in PRESETS {
                    ui.selectable_value(&mut preset, value, label);
                }
            });
        if preset != selected {
            settings.fps_cap = preset;
        }
        if let FpsCap::Custom(fps) = &mut settings.fps_cap {
            ui.add(egui::DragValue::new(fps).range(1..=u32::MAX));
        }
    });
    if crate::gpu::capabilities().anti_lag {
        ui.checkbox(&mut settings.anti_lag, "AMD Anti-Lag 2");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_fields_default_to_vsync_on() {
        let preferences: Preferences = serde_json::from_str("{}").unwrap();
        assert!(preferences.vsync);
        let off: Preferences = serde_json::from_str(r#"{"vsync":false}"#).unwrap();
        assert!(!off.vsync);
    }
}
