use std::{error::Error, path::Path};

use eframe::egui_wgpu::wgpu;
use half::f16;
use image::{Rgb, Rgb32FImage};

use crate::surface::upload_level;

pub struct Environment {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    pub available: bool,
}

impl Environment {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            ty,
            count: None,
            visibility: wgpu::ShaderStages::FRAGMENT,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Woodland environment HDRI"),
            entries: &[
                binding(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                binding(
                    1,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Equirectangular environment sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = background(device, queue, &layout, &sampler, Rgb32FImage::new(1, 1));
        Self {
            layout,
            group,
            sampler,
            available: false,
        }
    }

    pub fn load(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let mut photo = image::ImageReader::open(path)?
            .with_guessed_format()?
            .decode()?
            .into_rgb32f();
        let max_side = device.limits().max_texture_dimension_2d;
        if photo.width() == 0 || photo.height() == 0 || photo.width().max(photo.height()) > max_side
        {
            return Err("The environment dimensions are invalid for this GPU.".into());
        }
        let mut luminance = Vec::new();
        for pixel in photo.pixels().step_by(17) {
            let [r, g, b] = pixel.0;
            luminance.push((0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0));
        }
        let percentile = luminance.len() * 2 / 3;
        let (_, representative, _) = luminance.select_nth_unstable_by(percentile, f32::total_cmp);
        let exposure = (0.32 / representative.max(0.001)).clamp(0.01, 64.0);
        for pixel in photo.pixels_mut() {
            pixel.0 = pixel.0.map(|value| (value * exposure).clamp(0.0, 40.0));
        }
        self.group = background(device, queue, &self.layout, &self.sampler, photo);
        self.available = true;
        Ok(())
    }
}

fn background(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    mut photo: Rgb32FImage,
) -> wgpu::BindGroup {
    let (width, height) = photo.dimensions();
    let levels = width.max(height).ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Linear woodland HDR environment"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    for level in 0..levels {
        let (width, height) = photo.dimensions();
        let rgba: Vec<[f16; 4]> = photo
            .pixels()
            .map(|pixel| {
                let [r, g, b] = pixel.0.map(f16::from_f32);
                [r, g, b, f16::ONE]
            })
            .collect();
        upload_level(
            queue,
            &texture,
            level,
            [width, height],
            8,
            bytemuck::cast_slice(&rgba),
        );
        if level + 1 < levels {
            photo = downsample(&photo);
        }
    }
    let view = texture.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Environment radiance"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn downsample(source: &Rgb32FImage) -> Rgb32FImage {
    let (width, height) = source.dimensions();
    Rgb32FImage::from_fn((width / 2).max(1), (height / 2).max(1), |x, y| {
        let [a, b, c, d] = std::array::from_fn(|index| {
            source.get_pixel(
                (x * 2 + index as u32 % 2).min(width - 1),
                (y * 2 + index as u32 / 2).min(height - 1),
            )
        });
        Rgb(std::array::from_fn(|channel| {
            (a[channel] + b[channel] + c[channel] + d[channel]) * 0.25
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_point_mips_preserve_hdr_radiance() {
        let image = Rgb32FImage::from_fn(2, 2, |x, y| Rgb([8.0 * (x + y) as f32, 0.4, 2.0]));
        assert_eq!(downsample(&image).get_pixel(0, 0).0, [8.0, 0.4, 2.0]);
    }
}
