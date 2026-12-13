use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

use eframe::egui_wgpu::wgpu;

/// Each timed pass writes a begin and an end timestamp.
const MAX_PASSES: u32 = 48;
const QUERY_COUNT: u32 = MAX_PASSES * 2;
const QUERY_BYTES: u64 = QUERY_COUNT as u64 * 8;
const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    labels: Vec<&'static str>,
}

/// Samples every third frame with per-pass timestamps and reads them back without stalling.
/// Per-pass GPU durations, labelled.
type PassTimes = Vec<(&'static str, Duration)>;

pub struct GpuTimer {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    ring: [Readback; 4],
    period_ns: f64,
    frame: u64,
    passes: Vec<(&'static str, Duration)>,
}

/// Hands out timestamp writes for the passes of one sampled frame.
pub struct FrameTimestamps<'a> {
    query: &'a wgpu::QuerySet,
    slot: usize,
    labels: Vec<&'static str>,
}

impl<'a> FrameTimestamps<'a> {
    fn next(&mut self, label: &'static str) -> Option<(u32, u32)> {
        let index = u32::try_from(self.labels.len()).ok()?;
        if index >= MAX_PASSES {
            return None;
        }
        self.labels.push(label);
        Some((index * 2, index * 2 + 1))
    }

    /// Timestamps for one render pass. Passes that share a label are summed.
    pub fn render(&mut self, label: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
        let query_set = self.query;
        self.next(label)
            .map(|(begin, end)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(begin),
                end_of_pass_write_index: Some(end),
            })
    }

    /// A begin and end query pair for work that spans several passes or command encoders,
    /// such as FSR 3.1, which records outside wgpu passes.
    pub fn span(&mut self, label: &'static str) -> Option<(&'a wgpu::QuerySet, u32, u32)> {
        let query_set = self.query;
        self.next(label).map(|(begin, end)| (query_set, begin, end))
    }

    pub fn compute(&mut self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
        let query_set = self.query;
        self.next(label)
            .map(|(begin, end)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(begin),
                end_of_pass_write_index: Some(end),
            })
    }
}

/// Convenience for optional timestamp scopes.
pub fn render_stamp<'a>(
    stamps: &mut Option<FrameTimestamps<'a>>,
    label: &'static str,
) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
    stamps.as_mut().and_then(|stamps| stamps.render(label))
}

pub fn compute_stamp<'a>(
    stamps: &mut Option<FrameTimestamps<'a>>,
    label: &'static str,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    stamps.as_mut().and_then(|stamps| stamps.compute(label))
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let query = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Viewport GPU timestamp queries"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Viewport timestamp resolve"),
            size: QUERY_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ring = std::array::from_fn(|_| Readback {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Viewport timestamp readback"),
                size: QUERY_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(IDLE)),
            frame: 0,
            labels: Vec::new(),
        });
        Some(Self {
            query,
            resolve,
            ring,
            period_ns: f64::from(queue.get_timestamp_period()),
            frame: 0,
            passes: Vec::new(),
        })
    }

    /// Collects finished samples. Returns the ring slot to fill this frame, if any, and the
    /// whole-frame GPU time of the newest sample that completed since the previous call.
    pub fn begin_frame(&mut self, device: &wgpu::Device) -> (Option<usize>, Option<Duration>) {
        self.frame += 1;
        if self
            .ring
            .iter()
            .any(|slot| slot.state.load(Ordering::Acquire) == PENDING)
        {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let mut latest: Option<(u64, Duration, PassTimes)> = None;
        for slot in &mut self.ring {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let mapped = slot.buffer.slice(..).get_mapped_range();
                    let timestamps: &[u64] = bytemuck::cast_slice(&mapped);
                    let (total, passes) = summarize(timestamps, &slot.labels, self.period_ns);
                    if let Some(total) = total
                        && latest
                            .as_ref()
                            .is_none_or(|(frame, ..)| *frame < slot.frame)
                    {
                        latest = Some((slot.frame, total, passes));
                    }
                    drop(mapped);
                    slot.buffer.unmap();
                    slot.state.store(IDLE, Ordering::Release);
                }
                FAILED => slot.state.store(IDLE, Ordering::Release),
                _ => {}
            }
        }
        let total = latest.map(|(_, total, passes)| {
            self.passes = passes;
            total
        });
        let next = self
            .frame
            .is_multiple_of(3)
            .then(|| {
                self.ring
                    .iter()
                    .position(|slot| slot.state.load(Ordering::Acquire) == IDLE)
            })
            .flatten();
        (next, total)
    }

    pub fn timestamps(&self, slot: usize) -> FrameTimestamps<'_> {
        FrameTimestamps {
            query: &self.query,
            slot,
            labels: Vec::new(),
        }
    }

    /// Resolves the frame's queries into its readback slot. Call before submitting.
    pub fn finish(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stamps: FrameTimestamps<'_>,
    ) -> (usize, Vec<&'static str>) {
        let count = stamps.labels.len() as u32 * 2;
        if count > 0 {
            encoder.resolve_query_set(&self.query, 0..count, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &self.resolve,
                0,
                &self.ring[stamps.slot].buffer,
                0,
                u64::from(count) * 8,
            );
        }
        (stamps.slot, stamps.labels)
    }

    /// Starts the asynchronous readback. Call after submitting.
    pub fn read_result(&mut self, slot: usize, labels: Vec<&'static str>) {
        let readback = &mut self.ring[slot];
        if labels.is_empty() {
            return;
        }
        readback.frame = self.frame;
        readback.labels = labels;
        readback.state.store(PENDING, Ordering::Release);
        let state = Arc::clone(&readback.state);
        readback
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                state.store(
                    if result.is_ok() { READY } else { FAILED },
                    Ordering::Release,
                );
            });
    }

    /// Per-pass GPU durations of the newest completed sample, in submission order.
    pub fn passes(&self) -> &[(&'static str, Duration)] {
        &self.passes
    }
}

/// Sums pass durations by label and measures the span from the first begin to the last end.
fn summarize(
    timestamps: &[u64],
    labels: &[&'static str],
    period_ns: f64,
) -> (Option<Duration>, Vec<(&'static str, Duration)>) {
    let mut passes: Vec<(&'static str, Duration)> = Vec::new();
    let mut first = u64::MAX;
    let mut last = 0;
    for (index, label) in labels.iter().enumerate() {
        let (Some(&begin), Some(&end)) = (timestamps.get(index * 2), timestamps.get(index * 2 + 1))
        else {
            break;
        };
        if begin == 0 || end == 0 {
            continue;
        }
        first = first.min(begin);
        last = last.max(end);
        let duration = to_duration(end.saturating_sub(begin), period_ns);
        if let Some(entry) = passes.iter_mut().find(|(name, _)| name == label) {
            entry.1 += duration;
        } else {
            passes.push((label, duration));
        }
    }
    let total = (last > first)
        .then(|| to_duration(last - first, period_ns))
        .filter(|total| !total.is_zero());
    (total, passes)
}

fn to_duration(ticks: u64, period_ns: f64) -> Duration {
    Duration::try_from_secs_f64(ticks as f64 * period_ns * 1.0e-9).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_with_a_shared_label_are_summed_and_the_frame_spans_all_passes() {
        let labels = ["Shadows", "Shadows", "Forward"];
        let stamps = [1_000, 1_400, 1_500, 1_700, 2_000, 3_000];
        let (total, passes) = summarize(&stamps, &labels, 1.0);
        assert_eq!(total, Some(Duration::from_nanos(2_000)));
        assert_eq!(
            passes,
            vec![
                ("Shadows", Duration::from_nanos(600)),
                ("Forward", Duration::from_nanos(1_000)),
            ]
        );
    }

    #[test]
    fn unwritten_queries_are_ignored() {
        let (total, passes) = summarize(&[0, 0], &["Bloom"], 1.0);
        assert!(total.is_none() && passes.is_empty());
    }
}
