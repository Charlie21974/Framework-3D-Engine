//! Workers prepare meshes and mip chains. Queue writes are serialized with
//! rendering and capture readback, in bounded chunks.
use super::*;
use crate::vegetation::{ScatterLayer, default_models, models, plant_model_ids};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc},
};
use wgpu::util::DeviceExt;

pub(super) struct Variant {
    pub material: wgpu::BindGroup,
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    pub levels: [std::ops::Range<u32>; 3],
    pub height: f32,
    pub reach: f32,
}

pub(super) struct Cache {
    known: HashMap<String, std::ops::Range<usize>>,
    pub variants: Vec<Variant>,
    requests: mpsc::Sender<String>,
    results: Mutex<mpsc::Receiver<Upload>>,
    pending: Option<Upload>,
    trace: bool,
}

impl Cache {
    pub fn new(device: &wgpu::Device, layout: wgpu::BindGroupLayout) -> Self {
        let (requests, rx) = mpsc::channel::<String>();
        let rx = Arc::new(Mutex::new(rx));
        let (send, ready) = mpsc::sync_channel::<Upload>(1);
        for _ in 0..3 {
            let rx = rx.clone();
            let send = send.clone();
            let device = device.clone();
            let layout = layout.clone();
            std::thread::spawn(move || {
                loop {
                    let Ok(id) = rx.lock().unwrap().recv() else {
                        break;
                    };
                    let result = if plant_model_ids().contains(&id.as_str()) {
                        models::load(&id)
                    } else {
                        Err("plant unavailable in installed library".into())
                    };
                    match result {
                        Ok(model) => {
                            if send.send(Upload::new(&device, &layout, id, model)).is_err() {
                                break;
                            }
                        }
                        Err(error) => {
                            eprintln!("Vegetation: {id}: {error}. Using procedural scatter.")
                        }
                    }
                }
            });
        }
        Self {
            known: HashMap::new(),
            variants: Vec::new(),
            requests,
            results: Mutex::new(ready),
            pending: None,
            trace: std::env::var_os("FRAMEWORK_PLANT_STATS").is_some(),
        }
    }

    pub fn update(&mut self, queue: &wgpu::Queue) {
        let start = std::time::Instant::now();
        if self.pending.is_none() {
            let Ok(upload) = self.results.get_mut().unwrap().try_recv() else {
                return;
            };
            self.pending = Some(upload);
        }
        let upload = self.pending.as_mut().unwrap();
        for _ in 0..4 {
            if start.elapsed().as_micros() >= 1250 {
                break;
            }
            if upload.write_chunk(queue) {
                let mut upload = self.pending.take().unwrap();
                let first = self.variants.len();
                self.variants.append(&mut upload.variants);
                self.known.insert(upload.id, first..self.variants.len());
                break;
            }
        }
        if self.trace {
            eprintln!("Plant upload {} us", start.elapsed().as_micros());
        }
    }

    pub fn resolve(&mut self, layer: &ScatterLayer) -> Vec<usize> {
        let ids = layer.models.as_ref().map_or_else(
            || default_models(layer.kind).to_vec(),
            |ids| ids.iter().map(String::as_str).collect(),
        );
        for &id in &ids {
            if !self.known.contains_key(id) {
                // Empty ranges are pending or failed. Never retry every frame.
                self.known.insert(id.into(), 0..0);
                let _ = self.requests.send(id.into());
            }
        }
        ready_set(&self.known, &ids)
    }
}

fn ready_set(known: &HashMap<String, std::ops::Range<usize>>, ids: &[&str]) -> Vec<usize> {
    let mut set = Vec::new();
    for &id in ids {
        let Some(range) = known.get(id).filter(|r| !r.is_empty()) else {
            return Vec::new();
        };
        set.extend(range.clone());
    }
    set
}

struct Upload {
    id: String,
    variants: Vec<Variant>,
    maps: [Vec<image::RgbaImage>; 3],
    textures: [wgpu::Texture; 3],
    map: usize,
    level: usize,
    row: usize,
}

impl Upload {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        id: String,
        model: models::Model,
    ) -> Self {
        let textures = std::array::from_fn(|i| {
            let mips = &model.maps[i];
            let srgb = i == 0;
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Plant atlas"),
                size: wgpu::Extent3d {
                    width: mips[0].width(),
                    height: mips[0].height(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if srgb {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });
        Self {
            id,
            variants: Self::meshes(device, layout, &textures, model.variants, model.cutoff),
            maps: model.maps,
            textures,
            map: 0,
            level: 0,
            row: 0,
        }
    }

    fn write_chunk(&mut self, queue: &wgpu::Queue) -> bool {
        // Complete the small tail mips in the same chunk.
        let mut remaining = 1 << 20;
        while self.map < 3 {
            let pixels = &self.maps[self.map][self.level];
            let stride = pixels.width() as usize * 4;
            if remaining < stride {
                return false;
            }
            let y = self.row;
            let rows = (remaining / stride).min(pixels.height() as usize - y);
            let mut dst = self.textures[self.map].as_image_copy();
            dst.mip_level = self.level as u32;
            dst.origin.y = y as u32;
            queue.write_texture(
                dst,
                &pixels.as_raw()[y * stride..(y + rows) * stride],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: pixels.width(),
                    height: rows as u32,
                    depth_or_array_layers: 1,
                },
            );

            self.row += rows;
            remaining -= rows * stride;
            if self.row == pixels.height() as usize {
                self.maps[self.map][self.level] = Default::default();
                self.row = 0;
                self.level += 1;
                if self.level == self.maps[self.map].len() {
                    self.map += 1;
                    self.level = 0;
                }
            }
        }
        true
    }
    fn meshes(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        textures: &[wgpu::Texture; 3],
        variants: Vec<models::Variant>,
        alpha_cutoff: f32,
    ) -> Vec<Variant> {
        let views = textures
            .each_ref()
            .map(|t| t.create_view(&Default::default()));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Plant mesh"),
                contents,
                usage,
            })
        };
        let cutoff = buffer(
            bytemuck::bytes_of(&alpha_cutoff),
            wgpu::BufferUsages::UNIFORM,
        );
        let atlas = |i: usize| wgpu::BindGroupEntry {
            binding: i as u32 + 5,
            resource: wgpu::BindingResource::TextureView(&views[i]),
        };
        let material = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Plant atlas"),
            layout,
            entries: &[
                atlas(0),
                atlas(1),
                atlas(2),
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: cutoff.as_entire_binding(),
                },
            ],
        });
        variants
            .into_iter()
            .map(|variant| {
                let mut indices = Vec::new();
                let levels = variant.levels.map(|level| {
                    let first = indices.len() as u32;
                    indices.extend(level);
                    first..indices.len() as u32
                });
                Variant {
                    material: material.clone(),
                    height: variant.height,
                    reach: variant.reach,
                    levels,
                    vertices: buffer(
                        bytemuck::cast_slice(&variant.vertices),
                        wgpu::BufferUsages::VERTEX,
                    ),
                    indices: buffer(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_id_falls_back_for_whole_layer() {
        let known = HashMap::from([("fern_02".to_string(), 0..4)]);
        assert!(ready_set(&known, &["fern_02", "missing_plant"]).is_empty());
        assert_eq!(ready_set(&known, &["fern_02"]), vec![0, 1, 2, 3]);
        assert!(models::load("missing_plant").is_err());
    }
}
