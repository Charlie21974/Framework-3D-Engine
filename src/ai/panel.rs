//! The editor's AI panel: live bridge status and the operation log.

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use eframe::egui::{self, RichText};
use serde_json::Value;

use super::security;

const REFRESH: Duration = Duration::from_secs(2);
const SHOWN: usize = 200;

pub struct AiPanel {
    pub root: PathBuf,
    /// The bridge's port, or why it is not running.
    pub bridge: Result<u16, String>,
    entries: Vec<Value>,
    refreshed: Option<Instant>,
}

impl AiPanel {
    pub fn new(root: PathBuf, bridge: Result<u16, String>) -> Self {
        Self {
            root,
            bridge,
            entries: Vec::new(),
            refreshed: None,
        }
    }

    /// Re-read the operation log at most every two seconds.
    pub fn refresh(&mut self, force: bool) {
        if force || self.refreshed.is_none_or(|time| time.elapsed() >= REFRESH) {
            self.entries = security::read_log(&self.root, SHOWN);
            self.refreshed = Some(Instant::now());
        }
    }
}

/// Bridge status and the most recent AI calls, newest first. Returns true when changed
/// (never: the panel is read-only).
pub fn ai_ui(ui: &mut egui::Ui, panel: &mut AiPanel) -> bool {
    panel.refresh(false);
    match &panel.bridge {
        Ok(port) => ui.label(format!("Live bridge listening on 127.0.0.1:{port}")),
        Err(reason) => ui.label(RichText::new(format!("Live bridge off: {reason}")).weak()),
    };
    ui.label(
        RichText::new(format!(
            "Log: {}",
            panel
                .root
                .join(security::STATE_DIR)
                .join(security::LOG_FILE)
                .display()
        ))
        .small()
        .weak(),
    );
    if ui.small_button("Reload").clicked() {
        panel.refresh(true);
    }
    ui.separator();
    if panel.entries.is_empty() {
        ui.label(RichText::new("No AI calls yet.").weak());
        return false;
    }
    egui::ScrollArea::vertical()
        .id_salt("ai_log")
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for entry in panel.entries.iter().rev() {
                let ok = entry["ok"].as_bool().unwrap_or(false);
                let tool = entry["tool"].as_str().unwrap_or("?");
                let time = entry["time"].as_str().unwrap_or("");
                let source = entry["source"].as_str().unwrap_or("");
                ui.horizontal(|ui| {
                    let mark = if ok {
                        RichText::new("ok").color(egui::Color32::from_rgb(120, 200, 140))
                    } else {
                        RichText::new("error").color(egui::Color32::from_rgb(230, 120, 110))
                    };
                    ui.label(mark);
                    ui.label(RichText::new(tool).strong());
                    ui.label(RichText::new(format!("{source} {time}")).small().weak());
                });
                if let Some(summary) = entry["summary"].as_str().filter(|s| !s.is_empty()) {
                    ui.label(RichText::new(summary).small());
                }
            }
        });
    false
}
