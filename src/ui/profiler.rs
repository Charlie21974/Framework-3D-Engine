//! Frame profiler: editor frame interval and GPU viewport time graphs, percentiles and
//! renderer workload counters.

use std::{collections::VecDeque, time::Duration};

use eframe::egui::{
    self, Align2, Color32, Grid, Rect, RichText, Sense, Shape, Stroke, Ui, pos2, vec2,
};

use super::theme;
use crate::performance::Metrics;

const SAMPLES: usize = 120;
/// The GPU series uses a neutral light grey so the accent stays reserved for the CPU line.
const GPU_COLOR: Color32 = Color32::from_rgb(190, 192, 198);

#[derive(Default)]
pub struct Profiler {
    gpu: VecDeque<f32>,
    paused: bool,
    frozen_cpu: Vec<f32>,
    stages: crate::performance::CpuTimes,
}

#[derive(Debug, PartialEq)]
pub struct Summary {
    pub mean: f32,
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
}

impl Summary {
    pub fn of(samples: &[f32]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable_by(f32::total_cmp);
        let percentile = |p: f32| {
            let rank = ((p * sorted.len() as f32).ceil() as usize).clamp(1, sorted.len());
            sorted[rank - 1]
        };
        Some(Self {
            mean: sorted.iter().sum::<f32>() / sorted.len() as f32,
            p50: percentile(0.50),
            p95: percentile(0.95),
            p99: percentile(0.99),
            max: sorted[sorted.len() - 1],
        })
    }
}

impl Profiler {
    /// Record a fresh GPU timestamp sample (None when no new sample arrived this frame).
    pub fn record(&mut self, gpu_sample: Option<Duration>) {
        if self.paused {
            return;
        }
        self.stages = crate::performance::cpu_times();
        if let Some(sample) = gpu_sample {
            if self.gpu.len() == SAMPLES {
                self.gpu.pop_front();
            }
            self.gpu.push_back(sample.as_secs_f32() * 1_000.0);
        }
    }

    pub fn ui(&mut self, ui: &mut Ui, metrics: &Metrics<'_>) {
        let cpu: Vec<f32> = if self.paused {
            self.frozen_cpu.clone()
        } else {
            metrics.history_ms.to_vec()
        };
        let gpu: Vec<f32> = self.gpu.iter().copied().collect();
        ui.horizontal(|ui| {
            legend(ui, theme::ACCENT, "CPU frame");
            legend(ui, GPU_COLOR, "GPU viewport");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let label = if self.paused { "Resume" } else { "Pause" };
                if ui
                    .button(label)
                    .on_hover_text("Freeze the graphs to inspect a spike")
                    .clicked()
                {
                    self.paused = !self.paused;
                    if self.paused {
                        self.frozen_cpu = metrics.history_ms.to_vec();
                    }
                }
            });
        });
        let height = (ui.available_height() * 0.45).clamp(90.0, 180.0);
        graph(ui, &cpu, &gpu, height);
        ui.add_space(theme::SPACE_S);

        egui::ScrollArea::vertical()
            .id_salt("profiler_stats")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.columns(2, |columns| {
                    timing_table(&mut columns[0], &cpu, &gpu, metrics);
                    workload_table(&mut columns[1], metrics);
                    columns[0].separator();
                    columns[0].strong("CPU · last frame");
                    egui::Grid::new("cpu_stages").show(&mut columns[0], |ui| {
                        for (label, ms) in self.stages.entries() {
                            row(ui, label, format!("{ms:.3} ms"));
                        }
                    });
                });
            });
    }
}

fn legend(ui: &mut Ui, color: Color32, label: &str) {
    let (rect, _) = ui.allocate_exact_size(vec2(14.0, 10.0), Sense::hover());
    ui.painter()
        .hline(rect.x_range(), rect.center().y, Stroke::new(2.0_f32, color));
    ui.label(
        RichText::new(label)
            .font(theme::small())
            .color(theme::TEXT_MUTED),
    );
}

/// The frame-time scale: the 95th percentile with headroom, at least 10 ms and rounded up
/// to a 2 ms step. A start-up hitch is clipped at the top instead of flattening the graph.
fn scale_ms(cpu: &[f32], gpu: &[f32]) -> f32 {
    let mut all: Vec<f32> = cpu
        .iter()
        .chain(gpu)
        .copied()
        .filter(|ms| ms.is_finite())
        .collect();
    all.sort_by(f32::total_cmp);
    let p95 = all
        .get(((all.len() as f32 * 0.95) as usize).min(all.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);
    ((p95 * 1.25).max(10.0) / 2.0).ceil() * 2.0
}

fn graph(ui: &mut Ui, cpu: &[f32], gpu: &[f32], height: f32) {
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, theme::RADIUS, theme::CHROME);
    let plot = Rect::from_min_max(rect.min + vec2(34.0, 8.0), rect.max - vec2(8.0, 8.0));
    let high = scale_ms(cpu, gpu);
    let y = |ms: f32| plot.bottom() - plot.height() * (ms / high).clamp(0.0, 1.0);
    for (ms, label) in [(1000.0 / 60.0, "60 fps"), (1000.0 / 120.0, "120 fps")] {
        if ms < high {
            painter.hline(
                plot.x_range(),
                y(ms),
                Stroke::new(1.0_f32, theme::LINE_STRONG),
            );
            painter.text(
                pos2(plot.right() - 2.0, y(ms) - 2.0),
                Align2::RIGHT_BOTTOM,
                label,
                theme::small(),
                theme::TEXT_FAINT,
            );
        }
    }
    for ms in [0.0, high] {
        painter.text(
            pos2(plot.left() - 6.0, y(ms)),
            Align2::RIGHT_CENTER,
            format!("{ms:.0}"),
            theme::small(),
            theme::TEXT_FAINT,
        );
    }
    let series = |samples: &[f32], color: Color32| {
        if samples.len() < 2 {
            return;
        }
        let step = plot.width() / (SAMPLES - 1) as f32;
        let offset = SAMPLES.saturating_sub(samples.len());
        let points = samples
            .iter()
            .enumerate()
            .map(|(index, ms)| pos2(plot.left() + step * (offset + index) as f32, y(*ms)))
            .collect();
        painter.add(Shape::line(points, Stroke::new(1.5_f32, color)));
    };
    series(gpu, GPU_COLOR);
    series(cpu, theme::ACCENT);
    if cpu.len() < 2 && gpu.len() < 2 {
        painter.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "Collecting samples…",
            theme::small(),
            theme::TEXT_FAINT,
        );
    }
    if let Some(pointer) = response.hover_pos().filter(|pos| plot.contains(*pos)) {
        let step = plot.width() / (SAMPLES - 1) as f32;
        let slot = ((pointer.x - plot.left()) / step).round() as usize;
        let sample = |samples: &[f32]| {
            let offset = SAMPLES.saturating_sub(samples.len());
            slot.checked_sub(offset)
                .and_then(|index| samples.get(index))
                .copied()
        };
        painter.vline(
            pointer.x,
            plot.y_range(),
            Stroke::new(1.0_f32, theme::LINE_STRONG),
        );
        let mut text = String::new();
        if let Some(ms) = sample(cpu) {
            text.push_str(&format!("CPU {ms:.2} ms"));
        }
        if let Some(ms) = sample(gpu) {
            if !text.is_empty() {
                text.push_str("  ·  ");
            }
            text.push_str(&format!("GPU {ms:.2} ms"));
        }
        if !text.is_empty() {
            response.on_hover_text_at_pointer(text);
        }
    }
}

fn row(ui: &mut Ui, label: &str, value: String) {
    ui.label(RichText::new(label).color(theme::TEXT_MUTED));
    ui.label(RichText::new(value).font(theme::mono()));
    ui.end_row();
}

fn ms(value: Option<f32>) -> String {
    value.map_or_else(|| "—".into(), |ms| format!("{ms:.2} ms"))
}

fn timing_table(ui: &mut Ui, cpu: &[f32], gpu: &[f32], metrics: &Metrics<'_>) {
    ui.label(RichText::new("Timing").size(theme::SIZE_TITLE).strong());
    Grid::new("profiler_timing")
        .num_columns(2)
        .spacing(vec2(theme::SPACE_M, 4.0))
        .show(ui, |ui| {
            let fps = metrics
                .fps
                .map_or_else(|| "—".into(), |fps| format!("{fps:.0}"));
            row(ui, "FPS (last 30)", fps);
            let cpu = Summary::of(cpu);
            row(ui, "CPU mean", ms(cpu.as_ref().map(|s| s.mean)));
            row(ui, "CPU p50", ms(cpu.as_ref().map(|s| s.p50)));
            row(ui, "CPU p95", ms(cpu.as_ref().map(|s| s.p95)));
            row(ui, "CPU p99", ms(cpu.as_ref().map(|s| s.p99)));
            row(ui, "CPU worst", ms(cpu.as_ref().map(|s| s.max)));
            let gpu_summary = Summary::of(gpu);
            row(ui, "GPU latest", ms(metrics.gpu_ms.map(|ms| ms as f32)));
            row(ui, "GPU mean", ms(gpu_summary.as_ref().map(|s| s.mean)));
            row(ui, "GPU p95", ms(gpu_summary.as_ref().map(|s| s.p95)));
        });
    ui.add_space(theme::SPACE_XS);
    let passes = if metrics.gpu_ms.is_some() {
        "GPU time spans the shadow, scene and resolve passes as one timestamp pair. The renderer does not report per-pass timings yet."
    } else {
        "This adapter does not support GPU timestamp queries."
    };
    ui.label(
        RichText::new(passes)
            .font(theme::small())
            .color(theme::TEXT_FAINT),
    );
}

fn workload_table(ui: &mut Ui, metrics: &Metrics<'_>) {
    let stats = metrics.rendering;
    ui.label(RichText::new("Workload").size(theme::SIZE_TITLE).strong());
    Grid::new("profiler_workload")
        .num_columns(2)
        .spacing(vec2(theme::SPACE_M, 4.0))
        .show(ui, |ui| {
            row(ui, "Draw calls", stats.draws.to_string());
            row(ui, "Triangles", grouped(stats.triangles));
            row(ui, "Instances drawn", stats.visible.to_string());
            row(ui, "Culled", stats.culled.to_string());
            row(ui, "Reduced LOD", stats.lod.to_string());
            let [width, height] = stats.size;
            let [native_width, native_height] = stats.native_size;
            row(ui, "Render size", format!("{width} × {height}"));
            row(
                ui,
                "Viewport size",
                format!("{native_width} × {native_height}"),
            );
            let scale = 100.0 * height as f32 / native_height.max(1) as f32;
            row(ui, "Render scale", format!("{scale:.0}%"));
            row(ui, "MSAA", format!("{}×", stats.msaa));
        });
    ui.add_space(theme::SPACE_XS);
    ui.add(
        egui::Label::new(
            RichText::new(metrics.adapter)
                .font(theme::small())
                .color(theme::TEXT_FAINT),
        )
        .truncate(),
    );
}

/// 1234567 → "1,234,567".
pub fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_use_nearest_rank_percentiles() {
        let samples: Vec<f32> = (1..=100).map(|value| value as f32).collect();
        let summary = Summary::of(&samples).unwrap();
        assert_eq!(summary.p50, 50.0);
        assert_eq!(summary.p95, 95.0);
        assert_eq!(summary.p99, 99.0);
        assert_eq!(summary.max, 100.0);
        assert!((summary.mean - 50.5).abs() < 1e-4);
        assert!(Summary::of(&[]).is_none());
        assert_eq!(grouped(1_234_567), "1,234,567");
        assert_eq!(grouped(12), "12");
    }

    #[test]
    fn gpu_history_is_bounded_and_pausable() {
        let mut profiler = Profiler::default();
        for _ in 0..SAMPLES + 5 {
            profiler.record(Some(Duration::from_millis(2)));
        }
        profiler.record(None);
        assert_eq!(profiler.gpu.len(), SAMPLES);
        profiler.paused = true;
        profiler.gpu.clear();
        profiler.record(Some(Duration::from_millis(2)));
        assert!(profiler.gpu.is_empty());
        assert_eq!(scale_ms(&[3.0], &[41.0]), 52.0);
        let mut spiky = vec![4.0; 100];
        spiky[0] = 100.0;
        assert_eq!(scale_ms(&spiky, &[]), 10.0);
        assert_eq!(scale_ms(&[], &[]), 10.0);
    }
}
