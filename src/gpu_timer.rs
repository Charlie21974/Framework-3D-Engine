use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

use eframe::egui_wgpu::wgpu;

const QUERY_BYTES: u64 = 16;
const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
}

pub struct GpuTimer {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    ring: [Readback; 4],
    period_ns: f64,
    frame: u64,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let query = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Viewport GPU timestamp queries"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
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
        });
        Some(Self {
            query,
            resolve,
            ring,
            period_ns: f64::from(queue.get_timestamp_period()),
            frame: 0,
        })
    }

    pub fn begin_frame(&mut self, device: &wgpu::Device) -> (Option<usize>, Option<Duration>) {
        self.frame += 1;
        if self
            .ring
            .iter()
            .any(|slot| slot.state.load(Ordering::Acquire) == PENDING)
        {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let mut latest = None;
        for slot in &self.ring {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let mapped = slot.buffer.slice(..).get_mapped_range();
                    let timestamps: &[u64] = bytemuck::cast_slice(&mapped);
                    let nanoseconds =
                        timestamps[1].saturating_sub(timestamps[0]) as f64 * self.period_ns;
                    if nanoseconds > 0.0 && latest.is_none_or(|(frame, _)| frame < slot.frame) {
                        latest = Duration::try_from_secs_f64(nanoseconds * 1.0e-9)
                            .ok()
                            .map(|duration| (slot.frame, duration));
                    }
                    drop(mapped);
                    slot.buffer.unmap();
                    slot.state.store(IDLE, Ordering::Release);
                }
                FAILED => slot.state.store(IDLE, Ordering::Release),
                _ => {}
            }
        }
        let next = self
            .frame
            .is_multiple_of(3)
            .then(|| {
                self.ring
                    .iter()
                    .position(|slot| slot.state.load(Ordering::Acquire) == IDLE)
            })
            .flatten();
        (next, latest.map(|(_, duration)| duration))
    }

    pub fn stamp(&self, begin: bool) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: begin.then_some(0),
            end_of_pass_write_index: (!begin).then_some(1),
        }
    }

    pub fn copy_result(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        encoder.resolve_query_set(&self.query, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.ring[slot].buffer, 0, QUERY_BYTES);
    }

    pub fn read_result(&mut self, slot: usize) {
        let readback = &mut self.ring[slot];
        readback.frame = self.frame;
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
}
