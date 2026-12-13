//! Viewport performance overlay: FPS and frame times, a frame-time graph, the render and
//! output resolution with the upscaler mode, and the slowest GPU passes.
//!
//! `overlay_ui` draws over a rectangle (the viewport). The detail level is kept in
//! `<config>/Framework3D/overlay.json` next to `preferences.json` and cached in egui memory.

// TODO(lead): remove this allow once `overlay_ui` is called from editor.rs.
#![allow(dead_code)]

use std::{collections::VecDeque, time::Duration};

use eframe::egui::{
    self, Align2, Color32, Context, Id, Order, Pos2, Rect, RichText, Sense, Shape, Stroke, Ui,
    pos2, vec2,
};
use serde::{Deserialize, Serialize};

use super::{profiler::Summary, theme};
use crate::{
    graphics::{RenderStats, Upscaler},
    performance::Metrics,
};

/// Frames kept for the graph and the percentile readout.
pub const HISTORY: usize = 240;
const TOP_PASSES: usize = 4;
const GRAPH_SIZE: egui::Vec2 = vec2(216.0, 44.0);
const MARGIN: f32 = 10.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlayLevel {
    #[default]
    Off,
    Minimal,
    Detailed,
}

impl OverlayLevel {
    pub const ALL: [Self; 3] = [Self::Off, Self::Minimal, Self::Detailed];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Detailed => "Detailed",
        }
    }

    /// Off, Minimal, Detailed, then back to Off.
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Minimal,
            Self::Minimal => Self::Detailed,
            Self::Detailed => Self::Off,
        }
    }
}

fn level_id() -> Id {
    Id::new("framework3d_overlay_level")
}

fn level_path() -> Option<std::path::PathBuf> {
    super::preferences::default_path().map(|path| path.with_file_name("overlay.json"))
}

fn load_level() -> OverlayLevel {
    level_path()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn save_level(level: OverlayLevel) {
    let Some(path) = level_path() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string(&level)
        && let Err(error) = std::fs::write(path, text)
    {
        eprintln!("Could not save overlay setting: {error}");
    }
}

/// The saved level. The file is read once and then cached in egui memory.
pub fn overlay_level(ctx: &Context) -> OverlayLevel {
    ctx.data_mut(|data| *data.get_temp_mut_or_insert_with(level_id(), load_level))
}

pub fn set_overlay_level(ctx: &Context, level: OverlayLevel) {
    ctx.data_mut(|data| data.insert_temp(level_id(), level));
    save_level(level);
}

/// Advance Off, Minimal, Detailed. Returns the new level.
pub fn cycle_overlay_level(ctx: &Context) -> OverlayLevel {
    let level = overlay_level(ctx).next();
    set_overlay_level(ctx, level);
    level
}

/// A level picker for a menu (View menu or similar). Returns true when it changed.
pub fn overlay_menu_ui(ui: &mut Ui) -> bool {
    let current = overlay_level(ui.ctx());
    let mut chosen = current;
    for level in OverlayLevel::ALL {
        ui.radio_value(&mut chosen, level, level.label());
    }
    if chosen != current {
        set_overlay_level(ui.ctx(), chosen);
    }
    chosen != current
}

/// Fixed-capacity frame-time history.
#[derive(Clone, Default)]
pub struct Ring {
    samples: VecDeque<f32>,
}

impl Ring {
    pub fn push(&mut self, ms: f32) {
        if self.samples.len() == HISTORY {
            self.samples.pop_front();
        }
        self.samples.push_back(ms);
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.samples.iter().copied().collect()
    }

    pub fn summary(&self) -> Option<Summary> {
        Summary::of(&self.to_vec())
    }
}

/// "60 FPS", or a dash while there is no measurement.
pub fn fps_text(fps: Option<f64>) -> String {
    fps.map_or_else(|| "– FPS".into(), |fps| format!("{fps:.0} FPS"))
}

/// "16.7 ms", or a dash while there is no measurement.
pub fn ms_text(ms: Option<f64>) -> String {
    ms.map_or_else(|| "– ms".into(), |ms| format!("{ms:.1} ms"))
}

/// "960 × 540 → 1920 × 1080 · FSR 1 Quality", or just the size when nothing is upscaled.
pub fn resolution_line(stats: RenderStats, upscaler: Upscaler) -> String {
    let [rw, rh] = stats.size;
    let [ow, oh] = stats.native_size;
    if stats.size == stats.native_size && upscaler == Upscaler::Off {
        format!("{ow} × {oh}")
    } else {
        format!("{rw} × {rh} → {ow} × {oh} · {}", upscaler.label())
    }
}

/// The slowest `count` passes, longest first, in milliseconds.
pub fn top_passes(passes: &[(&'static str, Duration)], count: usize) -> Vec<(&'static str, f64)> {
    let mut sorted: Vec<_> = passes
        .iter()
        .map(|&(name, time)| (name, time.as_secs_f64() * 1000.0))
        .collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    sorted.truncate(count);
    sorted
}

fn ring_id() -> Id {
    Id::new("framework3d_overlay_ring")
}

fn text(ui: &mut Ui, label: String, color: Color32) {
    ui.label(RichText::new(label).font(theme::mono()).color(color));
}

/// Draw the overlay in the top-left corner of `rect`. Call once per frame, whatever the
/// level, so the history keeps filling. `passes` is the renderer's GPU pass timing list.
pub fn overlay_ui(
    ctx: &Context,
    rect: Rect,
    metrics: &Metrics<'_>,
    level: OverlayLevel,
    upscaler: Upscaler,
    passes: &[(&'static str, Duration)],
) {
    let mut ring: Ring = ctx
        .data_mut(|data| data.get_temp(ring_id()))
        .unwrap_or_default();
    if let Some(&latest) = metrics.history_ms.last() {
        ring.push(latest);
    }
    ctx.data_mut(|data| data.insert_temp(ring_id(), ring.clone()));
    if level == OverlayLevel::Off || rect.width() < 120.0 || rect.height() < 60.0 {
        return;
    }
    egui::Area::new(Id::new("framework3d_overlay"))
        .order(Order::Middle)
        .fixed_pos(rect.left_top() + vec2(MARGIN, MARGIN))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(theme::CHROME.gamma_multiply(0.82))
                .stroke(Stroke::new(1.0_f32, theme::LINE))
                .corner_radius(theme::RADIUS)
                .inner_margin(theme::SPACE_S)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    let heading =
                        format!("{}   {}", fps_text(metrics.fps), ms_text(metrics.frame_ms));
                    ui.label(
                        RichText::new(heading)
                            .font(theme::body())
                            .strong()
                            .color(theme::TEXT),
                    );
                    if level == OverlayLevel::Minimal {
                        return;
                    }
                    if let Some(gpu) = metrics.gpu_ms {
                        text(ui, format!("GPU {}", ms_text(Some(gpu))), theme::TEXT_MUTED);
                    }
                    if let Some(summary) = ring.summary() {
                        text(
                            ui,
                            format!(
                                "avg {:.1}  p95 {:.1}  p99 {:.1} ms",
                                summary.mean, summary.p95, summary.p99
                            ),
                            theme::TEXT_MUTED,
                        );
                    }
                    graph(ui, &ring.to_vec());
                    text(
                        ui,
                        resolution_line(metrics.rendering, upscaler),
                        theme::TEXT_MUTED,
                    );
                    for (name, ms) in top_passes(passes, TOP_PASSES) {
                        text(ui, format!("{ms:>5.2} ms  {name}"), theme::TEXT_FAINT);
                    }
                });
        });
}

fn graph(ui: &mut Ui, samples: &[f32]) {
    let (rect, _) = ui.allocate_exact_size(GRAPH_SIZE, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, theme::PANEL.gamma_multiply(0.7));
    let peak = samples.iter().copied().fold(0.0, f32::max);
    let top = (peak * 1.1).clamp(40.0, 100.0);
    let y = |ms: f32| rect.bottom() - rect.height() * (ms / top).clamp(0.0, 1.0);
    for guide in [16.7, 33.3] {
        painter.hline(
            rect.x_range(),
            y(guide),
            Stroke::new(1.0_f32, theme::LINE_STRONG),
        );
        painter.text(
            pos2(rect.right() - 2.0, y(guide)),
            Align2::RIGHT_BOTTOM,
            format!("{guide}"),
            theme::small(),
            theme::TEXT_FAINT,
        );
    }
    let step = rect.width() / (HISTORY - 1) as f32;
    let start = rect.right() - step * samples.len().saturating_sub(1) as f32;
    let points: Vec<Pos2> = samples
        .iter()
        .enumerate()
        .map(|(i, &ms)| pos2(start + step * i as f32, y(ms)))
        .collect();
    if points.len() > 1 {
        painter.add(Shape::line(points, Stroke::new(1.5_f32, theme::ACCENT)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_keeps_only_the_newest_frames() {
        let mut ring = Ring::default();
        assert!(ring.is_empty() && ring.summary().is_none());
        for i in 0..HISTORY + 10 {
            ring.push(i as f32);
        }
        assert_eq!(ring.len(), HISTORY);
        assert_eq!(ring.to_vec()[0], 10.0);
        let summary = ring.summary().unwrap();
        assert_eq!(summary.max, (HISTORY + 9) as f32);
        assert!((summary.mean - 129.5).abs() < 1e-3);
    }

    #[test]
    fn percentiles_follow_the_ring() {
        let mut ring = Ring::default();
        for ms in 1..=100 {
            ring.push(ms as f32);
        }
        let summary = ring.summary().unwrap();
        assert_eq!((summary.p95, summary.p99), (95.0, 99.0));
    }

    #[test]
    fn levels_cycle_and_text_handles_missing_data() {
        assert_eq!(OverlayLevel::Off.next(), OverlayLevel::Minimal);
        assert_eq!(OverlayLevel::Detailed.next(), OverlayLevel::Off);
        assert_eq!(fps_text(Some(59.6)), "60 FPS");
        assert_eq!(fps_text(None), "– FPS");
        assert_eq!(ms_text(Some(16.66)), "16.7 ms");
        assert_eq!(ms_text(None), "– ms");
    }

    #[test]
    fn resolution_line_names_the_upscaler_only_when_it_matters() {
        let stats = RenderStats {
            size: [1280, 720],
            native_size: [1920, 1080],
            ..RenderStats::default()
        };
        assert_eq!(
            resolution_line(stats, Upscaler::FsrQuality),
            "1280 × 720 → 1920 × 1080 · FSR 1 Quality"
        );
        let native = RenderStats {
            size: [1920, 1080],
            ..stats
        };
        assert_eq!(resolution_line(native, Upscaler::Off), "1920 × 1080");
    }

    #[test]
    fn slowest_passes_come_first() {
        let ms = Duration::from_millis;
        let passes = [("a", ms(1)), ("b", ms(5)), ("c", ms(3)), ("d", ms(2))];
        let top = top_passes(&passes, 2);
        assert_eq!(top.len(), 2);
        assert_eq!((top[0].0, top[1].0), ("b", "c"));
    }
}
