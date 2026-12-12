use std::{collections::HashMap, sync::Arc};

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

use crate::assets::SurfaceMaps;

pub struct Surfaces {
    pub layout: wgpu::BindGroupLayout,
    pub(crate) sampler: wgpu::Sampler,
    defaults: [wgpu::TextureView; 4],
    textures: HashMap<(usize, bool), wgpu::TextureView>,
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
            textures: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.textures.clear();
    }

    pub fn material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        maps: &SurfaceMaps,
    ) -> wgpu::BindGroup {
        let sources = [
            &maps.base_color,
            &maps.normal,
            &maps.metal_rough,
            &maps.occlusion,
        ];
        let maps_enabled = sources.iter().any(|map| map.is_some()) || maps.alpha_cutoff.is_some();
        let views: [wgpu::TextureView; 4] = std::array::from_fn(|index| {
            let Some(source) = sources[index] else {
                return self.defaults[index].clone();
            };
            let srgb = index == 0;
            let key = (Arc::as_ptr(source) as usize, srgb);
            self.textures
                .entry(key)
                .or_insert_with(|| {
                    source.decode().map_or_else(
                        |_| self.defaults[index].clone(),
                        |image| material_texture(device, queue, image, srgb),
                    )
                })
                .clone()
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
        device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        })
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
