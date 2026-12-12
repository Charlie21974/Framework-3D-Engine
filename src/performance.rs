use std::time::{Duration, Instant};

use crate::graphics::RenderStats;

const HISTORY_LENGTH: usize = 120;
const WARMUP: Duration = Duration::from_secs(2);
const SAMPLE: Duration = Duration::from_secs(8);

pub struct Metrics<'a> {
    pub fps: Option<f64>,
    pub frame_ms: Option<f64>,
    pub history_ms: &'a [f32],
    pub adapter: &'a str,
    pub rendering: RenderStats,
    pub gpu_ms: Option<f64>,
}

#[derive(Default)]
pub struct FrameHistory {
    previous: Option<Instant>,
    samples: Vec<f32>,
}

impl FrameHistory {
    pub fn update(&mut self, now: Instant) -> Option<Duration> {
        let interval = now.checked_duration_since(self.previous.replace(now)?)?;
        if self.samples.len() == HISTORY_LENGTH {
            self.samples.remove(0);
        }
        self.samples.push(interval.as_secs_f32() * 1_000.0);
        Some(interval)
    }

    pub fn metrics<'a>(
        &'a self,
        adapter: &'a str,
        rendering: RenderStats,
        gpu_time: Option<Duration>,
    ) -> Metrics<'a> {
        let samples = &self.samples[self.samples.len().saturating_sub(30)..];
        let frame_ms = (!samples.is_empty())
            .then(|| samples.iter().map(|&ms| f64::from(ms)).sum::<f64>() / samples.len() as f64);
        Metrics {
            fps: frame_ms.filter(|ms| *ms > 0.0).map(|ms| 1_000.0 / ms),
            frame_ms,
            history_ms: &self.samples,
            adapter,
            rendering,
            gpu_ms: gpu_time.map(|time| time.as_secs_f64() * 1_000.0),
        }
    }
}

#[derive(Default)]
pub struct Benchmark {
    started: Option<Instant>,
    samples: Vec<f64>,
    gpu_count: u64,
    gpu_total_ms: f64,
    draws: u64,
    triangles: u64,
    culled: u64,
    lod: u64,
    shadow_instances: u64,
    /// Summed GPU time and sample count per pass label, in first-seen order.
    passes: Vec<(&'static str, f64, u64)>,
    finished: bool,
}

impl Benchmark {
    pub fn update(
        &mut self,
        now: Instant,
        interval: Option<Duration>,
        adapter: &str,
        stats: RenderStats,
        gpu_sample: Option<Duration>,
        gpu_passes: &[(&'static str, Duration)],
    ) -> bool {
        if self.finished {
            return true;
        }
        let elapsed = now.duration_since(*self.started.get_or_insert(now));
        if elapsed < WARMUP {
            return false;
        }
        if let Some(interval) = interval.filter(|interval| elapsed - WARMUP >= *interval) {
            self.samples.push(interval.as_secs_f64() * 1_000.0);
            self.draws += stats.draws as u64;
            self.triangles += stats.triangles;
            self.culled += stats.culled as u64;
            self.lod += stats.lod as u64;
            self.shadow_instances += stats.shadow_instances as u64;
            if let Some(time) = gpu_sample {
                self.gpu_count += 1;
                self.gpu_total_ms += time.as_secs_f64() * 1_000.0;
                self.record_passes(gpu_passes);
            }
        }
        if elapsed < WARMUP + SAMPLE || self.samples.is_empty() {
            return false;
        }
        self.samples.sort_unstable_by(f64::total_cmp);
        let count = self.samples.len();
        let mean = self.samples.iter().sum::<f64>() / count as f64;
        let percentile = |p: f64| self.samples[((p * count as f64).ceil() as usize) - 1];
        let [width, height] = stats.native_size;
        let [render_width, render_height] = stats.size;
        let workload = |total: u64| total as f64 / count as f64;
        let gpu = if self.gpu_count == 0 {
            "GPU time unavailable".to_string()
        } else {
            format!(
                "GPU {:.2} ms ({} samples)",
                self.gpu_total_ms / self.gpu_count as f64,
                self.gpu_count
            )
        };
        println!(
            "{adapter} | viewport {width}x{height} px | rendered {render_width}x{render_height} px | {}× samples | {count} frames | {:.1} FPS | mean {mean:.2} ms | p50 {:.2} ms | p95 {:.2} ms | p99 {:.2} ms | {gpu} | {:.1} draws, {:.0} triangles, {:.1} culled, {:.1} LOD, {:.1} shadow instances per frame | {} cascades",
            stats.msaa,
            1_000.0 / mean,
            percentile(0.50),
            percentile(0.95),
            percentile(0.99),
            workload(self.draws),
            workload(self.triangles),
            workload(self.culled),
            workload(self.lod),
            workload(self.shadow_instances),
            stats.cascades,
        );
        if !self.passes.is_empty() {
            let passes = self
                .passes
                .iter()
                .map(|(label, total, samples)| format!("{label} {:.3} ms", total / *samples as f64))
                .collect::<Vec<_>>()
                .join(" | ");
            println!("GPU passes (mean): {passes}");
        }
        self.finished = true;
        true
    }
}

impl Benchmark {
    fn record_passes(&mut self, passes: &[(&'static str, Duration)]) {
        for &(label, time) in passes {
            let milliseconds = time.as_secs_f64() * 1_000.0;
            if let Some(entry) = self.passes.iter_mut().find(|entry| entry.0 == label) {
                entry.1 += milliseconds;
                entry.2 += 1;
            } else {
                self.passes.push((label, milliseconds, 1));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_metrics_use_elapsed_time_and_have_no_startup_sample() {
        let mut history = FrameHistory::default();
        let start = Instant::now();
        assert!(history.update(start).is_none());
        assert_eq!(
            history.metrics("adapter", RenderStats::default(), None).fps,
            None
        );
        history.update(start + Duration::from_millis(10));
        history.update(start + Duration::from_millis(30));
        let metrics = history.metrics("adapter", RenderStats::default(), None);
        assert_eq!(metrics.frame_ms, Some(15.0));
        assert!((metrics.fps.unwrap() - 66.667).abs() < 0.001);
        assert_eq!(metrics.history_ms, &[10.0, 20.0]);
    }

    #[test]
    fn benchmark_averages_each_gpu_pass() {
        let mut benchmark = Benchmark::default();
        let ms = Duration::from_millis;
        benchmark.record_passes(&[("Forward", ms(2)), ("Bloom", ms(1))]);
        benchmark.record_passes(&[("Forward", ms(4))]);
        assert_eq!(benchmark.passes.len(), 2);
        assert_eq!(benchmark.passes[0], ("Forward", 6.0, 2));
        assert_eq!(benchmark.passes[1], ("Bloom", 1.0, 1));
    }
}
