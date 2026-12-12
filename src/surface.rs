use std::{collections::HashMap, sync::Arc};

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

use crate::assets::SurfaceMaps;

#[path = "texture/chain.rs"]
pub(crate) mod chain;
use crate::assets::TextureImage;
use chain::{Chain, Spec};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
    mpsc,
};

static BEFORE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn record_bytes(spec: Spec) {
    let [a, b] = spec.bytes();
    BEFORE.fetch_add(a, Ordering::Relaxed);
    AFTER.fetch_add(b, Ordering::Relaxed);
}
impl Drop for Surfaces {
    fn drop(&mut self) {
        static PRINT: std::sync::Once = std::sync::Once::new();
        if std::env::args_os().any(|a| a == "--benchmark") {
            PRINT.call_once(|| {
                println!(
                    "texture_bytes rgba8={} uploaded={}",
                    BEFORE.load(Ordering::Relaxed),
                    AFTER.load(Ordering::Relaxed)
                )
            })
        }
    }
}

type Key = (usize, bool, Option<u32>);
struct Job {
    key: Key,
    source: Arc<TextureImage>,
    spec: Spec,
}
type CachedView = (std::sync::Weak<TextureImage>, Option<wgpu::TextureView>);
struct Stream {
    started: Option<std::time::Instant>,
    send: mpsc::Sender<Job>,
    ready: Mutex<mpsc::Receiver<(Key, Option<Chain>)>>,
    upload: Option<(Key, Chain, wgpu::Texture)>,
    views: HashMap<Key, CachedView>,
    waiting: HashMap<Key, Vec<(wgpu::BindGroup, SurfaceMaps)>>,
}
impl Stream {
    fn new() -> Self {
        let (send, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let (tx, ready) = mpsc::sync_channel(2);
        for _ in 0..3 {
            let rx = rx.clone();
            let tx = tx.clone();
            std::thread::spawn(move || {
                let root = chain::directory();
                loop {
                    let Ok(job) = rx.lock().unwrap().recv() else {
                        break;
                    };
                    let chain =
                        job.spec
                            .prepare(job.source.source_bytes(), root.as_deref(), || {
                                job.source.decode().ok()
                            });
                    if tx.send((job.key, chain)).is_err() {
                        break;
                    }
                }
            });
        }
        Self {
            send,
            ready: Mutex::new(ready),
            upload: None,
            views: HashMap::new(),
            waiting: HashMap::new(),
            started: None,
        }
    }
}

pub struct Surfaces {
    pub layout: wgpu::BindGroupLayout,
    pub(crate) sampler: wgpu::Sampler,
    defaults: [wgpu::TextureView; 4],
    stream: Stream,
}

impl Surfaces {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PBR material maps"),
            entries: &[
                binding(
                    0,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                binding(1, texture),
                binding(2, texture),
                binding(3, texture),
                binding(4, texture),
                binding(
                    5,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("PBR texture mip sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let defaults = [[255; 4], [128, 128, 255, 255], [255; 4], [255; 4]]
            .into_iter()
            .enumerate()
            .map(|(index, rgba)| {
                material_texture(
                    device,
                    queue,
                    image::RgbaImage::from_raw(1, 1, rgba.to_vec()).unwrap(),
                    index == 0,
                )
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        Self {
            layout,
            sampler,
            defaults,
            stream: Stream::new(),
        }
    }

    pub fn clear(&mut self) {
        self.stream = Stream::new();
    }

    pub fn poll(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut replace: impl FnMut(&wgpu::BindGroup, wgpu::BindGroup),
    ) {
        let start = std::time::Instant::now();
        let mut budget = 4 << 20;
        while start.elapsed().as_micros() < 1250 && budget > 0 {
            let mut completed = None;
            if self.stream.upload.is_none() {
                let Ok((key, result)) = self.stream.ready.get_mut().unwrap().try_recv() else {
                    break;
                };
                if let Some(chain) = result {
                    let tex = chain.spec.texture(device);
                    self.stream.upload = Some((key, chain, tex));
                } else {
                    completed = Some(key);
                    self.stream.views.get_mut(&key).unwrap().1 =
                        Some(self.defaults[if key.1 { 0 } else { 2 }].clone());
                }
            }
            if let Some((key, chain, tex)) = &mut self.stream.upload {
                let mut chunk = budget.min(1 << 20);
                let old = chunk;
                let done = chain.write(queue, tex, &mut chunk);
                budget -= old - chunk;
                if !done {
                    if old == chunk {
                        break;
                    }
                    continue;
                }
                record_bytes(chain.spec);
                completed = Some(*key);
                self.stream.views.get_mut(key).unwrap().1 =
                    Some(tex.create_view(&Default::default()));
                self.stream.upload = None;
            }
            let key = completed.unwrap();
            for (old, maps) in self.stream.waiting.remove(&key).unwrap_or_default() {
                let new = self.material(device, queue, &maps);
                replace(&old, new);
            }
            if self.stream.waiting.is_empty()
                && let Some(start) = self.stream.started.take()
                && std::env::var_os("FRAMEWORK_TEXTURE_STATS").is_some()
            {
                eprintln!(
                    "Material stream {:.1} ms",
                    start.elapsed().as_secs_f64() * 1000.
                );
            }
        }
    }

    pub fn material(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        maps: &SurfaceMaps,
    ) -> wgpu::BindGroup {
        let sources = [
            &maps.base_color,
            &maps.normal,
            &maps.metal_rough,
            &maps.occlusion,
        ];
        let maps_enabled = sources.iter().any(|map| map.is_some()) || maps.alpha_cutoff.is_some();
        let mut pending = None;
        let views: [wgpu::TextureView; 4] = std::array::from_fn(|index| {
            let Some(source) = sources[index] else {
                return self.defaults[index].clone();
            };
            let srgb = index == 0;
            let cutoff = if srgb { maps.alpha_cutoff } else { None };
            let key = (Arc::as_ptr(source) as usize, srgb, cutoff.map(f32::to_bits));
            let entry = self.stream.views.entry(key).or_insert_with(|| {
                let spec = Spec::new(
                    (source.width, source.height),
                    device
                        .features()
                        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
                    srgb,
                    cutoff,
                );
                let _ = self.stream.send.send(Job {
                    key,
                    source: source.clone(),
                    spec,
                });
                (Arc::downgrade(source), None)
            });
            entry.1.clone().unwrap_or_else(|| {
                pending = Some(key);
                self.defaults[index].clone()
            })
        });
        let options = [
            f32::from(maps_enabled),
            if maps.normal.is_some() {
                maps.normal_scale
            } else {
                0.0
            },
            maps.occlusion_strength,
            maps.alpha_cutoff.unwrap_or(-1.0),
        ];
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("PBR material options"),
            contents: bytemuck::cast_slice(&options),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("PBR material"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&views[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        if let Some(key) = pending {
            self.stream
                .started
                .get_or_insert_with(std::time::Instant::now);
            self.stream
                .waiting
                .entry(key)
                .or_default()
                .push((group.clone(), maps.clone()))
        }
        group
    }
}

pub(crate) fn material_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut image: image::RgbaImage,
    srgb: bool,
) -> wgpu::TextureView {
    let (width, height) = image.dimensions();
    let levels = width.max(height).ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mipped PBR map"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    for level in 0..levels {
        let (width, height) = image.dimensions();
        upload_level(queue, &texture, level, [width, height], 4, image.as_raw());
        if level + 1 < levels {
            image = image::imageops::resize(
                &image,
                (width / 2).max(1),
                (height / 2).max(1),
                image::imageops::FilterType::Triangle,
            );
        }
    }
    texture.create_view(&Default::default())
}

pub fn upload_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    [width, height]: [u32; 2],
    bytes_per_pixel: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bytes_per_pixel),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}
