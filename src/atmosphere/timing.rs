//! GPU timestamps around the atmosphere's compute passes (sky LUTs and clouds).

use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

use eframe::egui_wgpu::wgpu;

/// Timestamp pairs: 0 = sky LUTs and sky lighting, 1 = clouds (march, resolve, shadow).
pub const PAIRS: u32 = 2;
const BYTES: u64 = PAIRS as u64 * 2 * 8;
const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    used: [bool; PAIRS as usize],
}

pub struct PassTimer {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<Slot>,
    period_ns: f64,
    used: [bool; PAIRS as usize],
    /// Latest measured duration per pair, smoothed.
    pub latest: [Option<Duration>; PAIRS as usize],
}

impl PassTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        Some(Self {
            query: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Atmosphere timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: PAIRS * 2,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Atmosphere timestamp resolve"),
                size: BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            slots: (0..3)
                .map(|_| Slot {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Atmosphere timestamp readback"),
                        size: BYTES,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(IDLE)),
                    used: [false; PAIRS as usize],
                })
                .collect(),
            period_ns: f64::from(queue.get_timestamp_period()),
            used: [false; PAIRS as usize],
            latest: [None; PAIRS as usize],
        })
    }

    /// Collect finished readbacks. Call once per frame before recording.
    pub fn poll(&mut self, device: &wgpu::Device) {
        self.used = [false; PAIRS as usize];
        if self
            .slots
            .iter()
            .any(|slot| slot.state.load(Ordering::Acquire) == PENDING)
        {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let mapped = slot.buffer.slice(..).get_mapped_range();
                    let stamps: &[u64] = bytemuck::cast_slice(&mapped);
                    for pair in 0..PAIRS as usize {
                        if !slot.used[pair] {
                            continue;
                        }
                        let ticks = stamps[pair * 2 + 1].saturating_sub(stamps[pair * 2]);
                        let seconds = ticks as f64 * self.period_ns * 1e-9;
                        if seconds > 0.0 && seconds < 1.0 {
                            let sample = Duration::from_secs_f64(seconds);
                            self.latest[pair] = Some(match self.latest[pair] {
                                Some(previous) => previous.mul_f64(0.9) + sample.mul_f64(0.1),
                                None => sample,
                            });
                        }
                    }
                    drop(mapped);
                    slot.buffer.unmap();
                    slot.state.store(IDLE, Ordering::Release);
                }
                FAILED => slot.state.store(IDLE, Ordering::Release),
                _ => {}
            }
        }
    }

    pub fn writes(&mut self, pair: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        self.used[pair as usize] = true;
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(pair * 2),
            end_of_pass_write_index: Some(pair * 2 + 1),
        }
    }

    /// Resolve this frame's queries into a free readback slot. Returns the slot to map
    /// after submission.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<usize> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.state.load(Ordering::Acquire) == IDLE)?;
        for pair in 0..PAIRS {
            if self.used[pair as usize] {
                encoder.resolve_query_set(
                    &self.query,
                    pair * 2..pair * 2 + 2,
                    &self.resolve,
                    u64::from(pair) * 16,
                );
            }
        }
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.slots[index].buffer, 0, BYTES);
        self.slots[index].used = self.used;
        Some(index)
    }

    pub fn map(&mut self, index: usize) {
        let slot = &self.slots[index];
        slot.state.store(PENDING, Ordering::Release);
        let state = Arc::clone(&slot.state);
        slot.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                state.store(
                    if result.is_ok() { READY } else { FAILED },
                    Ordering::Release,
                );
            });
    }
}
