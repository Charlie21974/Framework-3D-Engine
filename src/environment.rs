use std::{
    error::Error,
    f32::consts::PI,
    path::{Path, PathBuf},
};

use eframe::egui_wgpu::wgpu;
use glam::Vec3;
use half::f16;
use image::{Rgb, Rgb32FImage};

use crate::surface::upload_level;

/// Width of the prefiltered specular panorama's sharpest level.
const SPECULAR_WIDTH: u32 = 512;
/// Upper bound. Mip m holds GGX roughness m / (actual level count - 1).
const SPECULAR_LEVELS: u32 = 6;
const SPECULAR_SAMPLES: u32 = 48;

/// Temporary CPU results for one HDRI.
struct Prefiltered {
    photo: Rgb32FImage,
    specular: Vec<Rgb32FImage>,
    irradiance: [Vec3; 9],
}

struct CachedSky {
    path: PathBuf,
    group: wgpu::BindGroup,
    irradiance: [Vec3; 9],
}

pub struct Environment {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    pub available: bool,
    irradiance: [Vec3; 9],
    cache: Vec<CachedSky>,
}

impl Environment {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            ty,
            count: None,
            visibility: wgpu::ShaderStages::FRAGMENT,
        };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Environment HDRI"),
            entries: &[
                binding(0, texture),
                binding(
                    1,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                binding(2, texture),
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
        let empty = Prefiltered {
            photo: Rgb32FImage::new(1, 1),
            specular: vec![Rgb32FImage::new(1, 1)],
            irradiance: [Vec3::ZERO; 9],
        };
        let group = upload(device, queue, &layout, &sampler, &empty);
        Self {
            layout,
            group,
            sampler,
            available: false,
            irradiance: [Vec3::ZERO; 9],
            cache: Vec::new(),
        }
    }

    /// Loads an equirectangular HDR, prefilters it for image-based lighting and binds it.
    /// Results are cached per path, so switching between loaded panoramas is cheap.
    pub fn load(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let sky = if let Some(index) = self.cache.iter().position(|sky| sky.path == key) {
            self.cache.remove(index)
        } else {
            let filtered = prefilter(read_panorama(device, path)?);
            CachedSky {
                path: key,
                group: upload(device, queue, &self.layout, &self.sampler, &filtered),
                irradiance: filtered.irradiance,
            }
        };
        self.group = sky.group.clone();
        self.irradiance = sky.irradiance;
        // Keep the three most recently used panoramas resident, including the active one.
        self.cache.insert(0, sky);
        self.cache.truncate(3);
        self.available = true;
        Ok(())
    }

    /// Ambient irradiance / pi of the loaded panorama as order-2 spherical harmonics.
    pub fn irradiance(&self) -> [Vec3; 9] {
        self.irradiance
    }
}

fn read_panorama(
    device: &wgpu::Device,
    path: &Path,
) -> Result<Rgb32FImage, Box<dyn Error + Send + Sync>> {
    let mut photo = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?
        .into_rgb32f();
    let max_side = device.limits().max_texture_dimension_2d;
    if photo.width() < 2 || photo.height() < 2 || photo.width().max(photo.height()) > max_side {
        return Err("The environment dimensions are invalid for this GPU.".into());
    }
    // Normalize to a representative brightness so any photo suits the scene's lighting scale.
    let mut luminance = Vec::new();
    for pixel in photo.pixels().step_by(17) {
        let [r, g, b] = pixel.0;
        luminance.push((0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0));
    }
    let percentile = luminance.len() * 2 / 3;
    let (_, representative, _) = luminance.select_nth_unstable_by(percentile, f32::total_cmp);
    let exposure = (0.32 / representative.max(0.001)).clamp(0.01, 64.0);
    for pixel in photo.pixels_mut() {
        pixel.0 = pixel.0.map(|value| {
            let value = value * exposure;
            if value.is_finite() {
                value.clamp(0.0, 40.0)
            } else {
                0.0
            }
        });
    }
    Ok(photo)
}

fn prefilter(photo: Rgb32FImage) -> Prefiltered {
    // A box pyramid of the photo feeds both the convolutions and the sharpest specular level.
    let mut pyramid = vec![photo.clone()];
    while pyramid.last().is_some_and(|level| level.width() > 4) {
        let next = downsample(pyramid.last().expect("pyramid has a level"));
        pyramid.push(next);
    }
    let base_level = pyramid
        .iter()
        .position(|level| level.width() <= SPECULAR_WIDTH)
        .unwrap_or(pyramid.len() - 1);
    let mut specular = vec![pyramid[base_level].clone()];
    let (width, height) = specular[0].dimensions();
    let levels = SPECULAR_LEVELS.min(width.max(height).ilog2() + 1);
    for level in 1..levels {
        let roughness = level as f32 / (levels - 1) as f32;
        let size = ((width >> level).max(1), (height >> level).max(1));
        specular.push(convolve_ggx(&pyramid[base_level..], roughness, size));
    }
    let irradiance_source = pyramid
        .iter()
        .find(|level| level.width() <= 128)
        .unwrap_or(&pyramid[pyramid.len() - 1]);
    Prefiltered {
        irradiance: irradiance_sh(irradiance_source),
        photo,
        specular,
    }
}

/// Direction for an equirectangular texel center, matching the shader's lookup.
fn direction(u: f32, v: f32) -> Vec3 {
    let phi = (u - 0.5) * 2.0 * PI;
    let theta = v * PI;
    Vec3::new(
        theta.sin() * phi.cos(),
        theta.cos(),
        theta.sin() * phi.sin(),
    )
}

fn sample(image: &Rgb32FImage, direction: Vec3) -> Vec3 {
    let (width, height) = image.dimensions();
    let u = direction.z.atan2(direction.x) / (2.0 * PI) + 0.5;
    let v = direction.y.clamp(-1.0, 1.0).acos() / PI;
    let x = u * width as f32 - 0.5;
    let y = (v * height as f32 - 0.5).clamp(0.0, height as f32 - 1.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let texel = |x: f32, y: f32| {
        let column = (x as i64).rem_euclid(i64::from(width)) as u32;
        let row = (y as u32).min(height - 1);
        Vec3::from_array(image.get_pixel(column, row).0)
    };
    let top = texel(x0, y0).lerp(texel(x0 + 1.0, y0), fx);
    let bottom = texel(x0, y0 + 1.0).lerp(texel(x0 + 1.0, y0 + 1.0), fx);
    top.lerp(bottom, fy)
}

fn hammersley(index: u32, count: u32) -> (f32, f32) {
    (
        (index as f32 + 0.5) / count as f32,
        index.reverse_bits() as f32 * 2.328_306_4e-10,
    )
}

/// GGX-prefiltered radiance (N = V = R) with filtered importance sampling (Karis 2013).
fn convolve_ggx(
    pyramid: &[Rgb32FImage],
    roughness: f32,
    (width, height): (u32, u32),
) -> Rgb32FImage {
    let alpha = roughness * roughness;
    let source_texel_angle = 4.0 * PI / (pyramid[0].width() * pyramid[0].height()) as f32;
    let mut output = Rgb32FImage::new(width, height);
    let rows: Vec<(u32, Vec<[f32; 3]>)> = std::thread::scope(|scope| {
        let threads = std::thread::available_parallelism()
            .map_or(4, |count| count.get())
            .min(8);
        let handles: Vec<_> = (0..threads as u32)
            .map(|thread| {
                scope.spawn(move || {
                    let mut rows = Vec::new();
                    for y in (thread..height).step_by(threads) {
                        let row = (0..width)
                            .map(|x| {
                                let normal = direction(
                                    (x as f32 + 0.5) / width as f32,
                                    (y as f32 + 0.5) / height as f32,
                                );
                                prefilter_texel(pyramid, normal, alpha, source_texel_angle)
                                    .to_array()
                            })
                            .collect();
                        rows.push((y, row));
                    }
                    rows
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap_or_default())
            .collect()
    });
    for (y, row) in rows {
        for (x, color) in row.into_iter().enumerate() {
            output.put_pixel(x as u32, y, Rgb(color));
        }
    }
    output
}

fn prefilter_texel(pyramid: &[Rgb32FImage], normal: Vec3, alpha: f32, texel_angle: f32) -> Vec3 {
    let up = if normal.y.abs() < 0.999 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent = up.cross(normal).normalize();
    let bitangent = normal.cross(tangent);
    let alpha2 = alpha * alpha;
    let mut sum = Vec3::ZERO;
    let mut weight = 0.0;
    for index in 0..SPECULAR_SAMPLES {
        let (e1, e2) = hammersley(index, SPECULAR_SAMPLES);
        let phi = 2.0 * PI * e1;
        let cos_theta = ((1.0 - e2) / (1.0 + (alpha2 - 1.0) * e2)).sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let half = (tangent * (sin_theta * phi.cos())
            + bitangent * (sin_theta * phi.sin())
            + normal * cos_theta)
            .normalize();
        let light = 2.0 * normal.dot(half) * half - normal;
        let cos_light = normal.dot(light);
        if cos_light <= 0.0 {
            continue;
        }
        // Pick the source mip whose texels match this sample's solid angle.
        let denominator = cos_theta * cos_theta * (alpha2 - 1.0) + 1.0;
        let distribution = alpha2 / (PI * denominator * denominator);
        let pdf = distribution * 0.25;
        let sample_angle = 1.0 / (SPECULAR_SAMPLES as f32 * pdf.max(1e-6));
        let level = (0.5 * (sample_angle / texel_angle).log2() + 1.0)
            .clamp(0.0, (pyramid.len() - 1) as f32);
        sum += sample(&pyramid[level.round() as usize], light) * cos_light;
        weight += cos_light;
    }
    sum / weight.max(1e-6)
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    [
        0.282_095,
        0.488_603 * d.y,
        0.488_603 * d.z,
        0.488_603 * d.x,
        1.092_548 * d.x * d.y,
        1.092_548 * d.y * d.z,
        0.315_392 * (3.0 * d.z * d.z - 1.0),
        1.092_548 * d.x * d.z,
        0.546_274 * (d.x * d.x - d.y * d.y),
    ]
}

/// Projects radiance onto SH and applies the clamped-cosine convolution (Ramamoorthi &
/// Hanrahan 2001), divided by pi so shading multiplies it directly with albedo.
fn irradiance_sh(image: &Rgb32FImage) -> [Vec3; 9] {
    let (width, height) = image.dimensions();
    let mut coefficients = [Vec3::ZERO; 9];
    let mut total = 0.0;
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        let solid_angle = (v * PI).sin();
        for x in 0..width {
            let d = direction((x as f32 + 0.5) / width as f32, v);
            let radiance = Vec3::from_array(image.get_pixel(x, y).0);
            for (coefficient, basis) in coefficients.iter_mut().zip(sh_basis(d)) {
                *coefficient += radiance * basis * solid_angle;
            }
            total += solid_angle;
        }
    }
    let normalize = 4.0 * PI / total;
    let band = [
        1.0,
        2.0 / 3.0,
        2.0 / 3.0,
        2.0 / 3.0,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
    ];
    for (coefficient, scale) in coefficients.iter_mut().zip(band) {
        *coefficient *= normalize * scale;
    }
    coefficients
}

#[cfg(test)]
pub fn evaluate_sh(coefficients: &[Vec3; 9], direction: Vec3) -> Vec3 {
    coefficients
        .iter()
        .zip(sh_basis(direction))
        .map(|(coefficient, basis)| *coefficient * basis)
        .sum()
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    prefiltered: &Prefiltered,
) -> wgpu::BindGroup {
    let photo = upload_chain(
        device,
        queue,
        "HDR environment",
        mip_chain(&prefiltered.photo),
    );
    let specular = upload_chain(
        device,
        queue,
        "GGX-prefiltered environment",
        prefiltered.specular.iter().collect(),
    );
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Environment radiance"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&photo),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&specular),
            },
        ],
    })
}

fn mip_chain(photo: &Rgb32FImage) -> Vec<std::borrow::Cow<'_, Rgb32FImage>> {
    let levels = photo.width().max(photo.height()).ilog2() + 1;
    let mut chain = vec![std::borrow::Cow::Borrowed(photo)];
    for _ in 1..levels {
        let next = downsample(chain.last().expect("chain has a level"));
        chain.push(std::borrow::Cow::Owned(next));
    }
    chain
}

fn upload_chain<I: std::ops::Deref<Target = Rgb32FImage>>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    levels: Vec<I>,
) -> wgpu::TextureView {
    let (width, height) = levels[0].dimensions();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    for (level, image) in levels.iter().enumerate() {
        // Mip sizes follow the texture's own halving, so resample mismatched levels.
        let expected = ((width >> level).max(1), (height >> level).max(1));
        let resized;
        let image: &Rgb32FImage = if image.dimensions() == expected {
            image
        } else {
            resized = image::imageops::resize(
                &**image,
                expected.0,
                expected.1,
                image::imageops::FilterType::Triangle,
            );
            &resized
        };
        let rgba: Vec<[f16; 4]> = image
            .pixels()
            .map(|pixel| {
                let [r, g, b] = pixel.0.map(f16::from_f32);
                [r, g, b, f16::ONE]
            })
            .collect();
        upload_level(
            queue,
            &texture,
            level as u32,
            [expected.0, expected.1],
            8,
            bytemuck::cast_slice(&rgba),
        );
    }
    texture.create_view(&Default::default())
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
    fn small_panorama_limits_specular_mips_to_texture_dimensions() {
        let sky = prefilter(Rgb32FImage::new(4, 2));
        assert_eq!(sky.specular.len(), 3);
        assert_eq!(sky.specular[2].dimensions(), (1, 1));
    }

    #[test]
    fn floating_point_mips_preserve_hdr_radiance() {
        let image = Rgb32FImage::from_fn(2, 2, |x, y| Rgb([8.0 * (x + y) as f32, 0.4, 2.0]));
        assert_eq!(downsample(&image).get_pixel(0, 0).0, [8.0, 0.4, 2.0]);
    }

    #[test]
    fn uniform_sky_gives_uniform_irradiance_and_unchanged_prefiltered_radiance() {
        let sky = Rgb32FImage::from_pixel(64, 32, Rgb([0.5, 1.0, 2.0]));
        let sh = irradiance_sh(&sky);
        for normal in [
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::X,
            Vec3::new(0.3, -0.5, 0.8).normalize(),
        ] {
            let value = evaluate_sh(&sh, normal);
            assert!(value.abs_diff_eq(Vec3::new(0.5, 1.0, 2.0), 0.02), "{value}");
        }
        let filtered = convolve_ggx(&[sky], 0.6, (16, 8));
        assert!(
            Vec3::from_array(filtered.get_pixel(3, 2).0)
                .abs_diff_eq(Vec3::new(0.5, 1.0, 2.0), 1e-3)
        );
    }

    #[test]
    fn bright_upper_hemisphere_lights_upward_normals_more() {
        let sky = Rgb32FImage::from_fn(
            64,
            32,
            |_, y| {
                if y < 16 { Rgb([1.0; 3]) } else { Rgb([0.0; 3]) }
            },
        );
        let sh = irradiance_sh(&sky);
        let up = evaluate_sh(&sh, Vec3::Y).x;
        let side = evaluate_sh(&sh, Vec3::X).x;
        let down = evaluate_sh(&sh, Vec3::NEG_Y).x;
        // Exact: up 1, side 0.5, down 0; order-2 SH stays close.
        assert!(
            (up - 1.0).abs() < 0.1 && (side - 0.5).abs() < 0.05 && down < 0.1,
            "{up} {side} {down}"
        );
    }
}
