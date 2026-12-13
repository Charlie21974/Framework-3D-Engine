//! Machine-level editor preferences that apply when the window is created, saved to
//! `<config>/Framework3D/preferences.json` next to `layouts.json`.
//!
//! VSync is fixed by the windowing backend when the surface is created, so a change takes
//! effect on the next start; the panel says so while the running value differs.

use std::{path::PathBuf, sync::OnceLock};

use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize};

use super::theme;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Wait for the display's refresh before presenting (no tearing, frame rate capped).
    pub vsync: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self { vsync: true }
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
    if response.changed()
        && let Err(error) = preferences.save()
    {
        eprintln!("Could not save preferences: {error}");
    }
    ui.data_mut(|data| data.insert_temp(id, preferences));
    if RUNNING_VSYNC
        .get()
        .is_some_and(|running| *running != preferences.vsync)
    {
        ui.label(
            RichText::new("Applies on next start")
                .font(theme::small())
                .color(theme::TEXT_FAINT),
        );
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
