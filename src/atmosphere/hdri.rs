//! HDR panoramas: a catalog of `.hdr` files under `assets/`, background decoding with mips,
//! exposure normalization and an estimate of the sun for the directional light.

use std::{
    path::{Path, PathBuf},
    sync::mpsc,
};

use glam::Vec3;
use half::f16;
use image::{Rgb, Rgb32FImage};

/// The panorama is scaled so that its 2/3 luminance percentile is this value.
const REPRESENTATIVE: f32 = 0.32;
/// Highest radiance kept in the texture; the sun's energy goes to the directional light.
const CLAMP: f32 = 40.0;

#[derive(Clone, Debug, PartialEq)]
pub struct HdriEntry {
    /// File stem without the resolution suffix, e.g. `forest_slope`.
    pub name: String,
    pub path: PathBuf,
}

/// Every `.hdr` file under the `assets` folders near the working directory or executable,
/// one entry per name (the highest resolution up to 2K, which suits the viewport).
pub fn catalog() -> Vec<HdriEntry> {
    let mut roots = vec![PathBuf::from("assets")];
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            roots.push(ancestor.join("assets"));
        }
    }
    if let Some(pack) = std::env::var_os("FRAMEWORK3D_ASSET_PACK") {
        roots.push(PathBuf::from(pack));
    }
    let mut files = Vec::new();
    for root in roots {
        if root.is_dir() {
            collect(&root, 4, &mut files);
        }
    }
    let mut entries: Vec<(HdriEntry, u32)> = Vec::new();
    for path in files {
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        let (name, rank) = split_resolution(stem);
        match entries.iter_mut().find(|(entry, _)| entry.name == name) {
            Some((entry, best)) if rank > *best => {
                *entry = HdriEntry { name, path };
                *best = rank;
            }
            Some(_) => {}
            None => entries.push((HdriEntry { name, path }, rank)),
        }
    }
    let mut entries: Vec<_> = entries.into_iter().map(|(entry, _)| entry).collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

fn collect(directory: &Path, depth: u32, files: &mut Vec<PathBuf>) {
    let Ok(read) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        if path.is_dir() && depth > 0 {
            collect(&path, depth - 1, files);
        } else if path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("hdr"))
        {
            files.push(path);
        }
    }
}

/// `noon_grass_2k` → (`noon_grass`, preference). 2K is preferred, then 1K, then 4K.
fn split_resolution(stem: &str) -> (String, u32) {
    for (suffix, rank) in [("_2k", 4), ("_1k", 3), ("_4k", 2), ("_8k", 1)] {
        if let Some(name) = stem.strip_suffix(suffix) {
            return (name.to_string(), rank);
        }
    }
    (stem.to_string(), 0)
}

/// Resolve a settings value: a catalog name or a path to a file.
pub fn resolve(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(name);
    if path.is_file() {
        return Some(path);
    }
    catalog()
        .into_iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.path)
}

pub struct Panorama {
    /// Mip levels from full size down: (width, height, RGBA16F texels).
    pub levels: Vec<(u32, u32, Vec<[f16; 4]>)>,
    pub sun: Option<Sun>,
}

/// The panorama's sun as a texture coordinate and its illuminance after normalization.
#[derive(Clone, Copy, Debug)]
pub struct Sun {
    pub uv: [f32; 2],
    pub illuminance: Vec3,
}

impl Sun {
    /// Direction toward the sun for a panorama rotated by `rotation` radians, matching
    /// `panorama_uv` in common.wgsl.
    pub fn direction(&self, rotation: f32) -> Vec3 {
        let [u, v] = self.uv;
        let azimuth = (u - 0.5) * std::f32::consts::TAU - rotation;
        let polar = v * std::f32::consts::PI;
        Vec3::new(
            polar.sin() * azimuth.cos(),
            polar.cos(),
            polar.sin() * azimuth.sin(),
        )
    }
}

pub type Pending = mpsc::Receiver<Result<Panorama, String>>;

/// Decode on a worker thread so a 2K panorama doesn't stall the editor.
pub fn load_async(path: PathBuf, max_side: u32) -> Pending {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(load(&path, max_side).map_err(|error| error.to_string()));
    });
    receiver
}

fn load(path: &Path, max_side: u32) -> Result<Panorama, Box<dyn std::error::Error + Send + Sync>> {
    let photo = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?
        .into_rgb32f();
    let (width, height) = photo.dimensions();
    if width == 0 || height == 0 || width.max(height) > max_side {
        return Err("The panorama dimensions are invalid for this GPU.".into());
    }
    Ok(prepare(photo))
}

pub fn prepare(mut photo: Rgb32FImage) -> Panorama {
    let mut luminance: Vec<f32> = photo
        .pixels()
        .step_by(7)
        .map(|pixel| lum(pixel.0).max(0.0))
        .collect();
    let percentile = luminance.len() * 2 / 3;
    let (_, representative, _) = luminance.select_nth_unstable_by(percentile, f32::total_cmp);
    let exposure = (REPRESENTATIVE / representative.max(1e-4)).clamp(0.01, 64.0);
    let sun = estimate_sun(&photo, *representative).map(|sun| Sun {
        illuminance: (sun.illuminance * exposure).min(Vec3::splat(12.0)),
        ..sun
    });
    for pixel in photo.pixels_mut() {
        pixel.0 = pixel.0.map(|value| (value * exposure).clamp(0.0, CLAMP));
    }
    let mut levels = Vec::new();
    loop {
        let (width, height) = photo.dimensions();
        levels.push((
            width,
            height,
            photo
                .pixels()
                .map(|pixel| {
                    let [r, g, b] = pixel.0.map(f16::from_f32);
                    [r, g, b, f16::ONE]
                })
                .collect(),
        ));
        if width == 1 && height == 1 {
            break;
        }
        photo = downsample(&photo);
    }
    Panorama { levels, sun }
}

fn lum([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The brightest compact region, if it stands far above the sky: its direction and the
/// illuminance it delivers (radiance × solid angle).
fn estimate_sun(photo: &Rgb32FImage, representative: f32) -> Option<Sun> {
    let (width, height) = photo.dimensions();
    let (mut best, mut peak) = ((0, 0), 0.0f32);
    for (x, y, pixel) in photo.enumerate_pixels() {
        let value = lum(pixel.0);
        if value > peak {
            peak = value;
            best = (x, y);
        }
    }
    if peak < representative.max(1e-4) * 200.0 {
        return None;
    }
    let radius = (width / 90).max(2) as i64;
    let texel = std::f32::consts::TAU / width as f32 * std::f32::consts::PI / height as f32;
    let mut illuminance = Vec3::ZERO;
    for dy in -radius..=radius {
        let y = best.1 as i64 + dy;
        if !(0..height as i64).contains(&y) {
            continue;
        }
        let polar = (y as f32 + 0.5) / height as f32 * std::f32::consts::PI;
        for dx in -radius..=radius {
            let x = (best.0 as i64 + dx).rem_euclid(width as i64);
            let pixel = photo.get_pixel(x as u32, y as u32).0;
            if lum(pixel) > peak * 0.05 {
                illuminance += Vec3::from(pixel) * texel * polar.sin();
            }
        }
    }
    Some(Sun {
        uv: [
            (best.0 as f32 + 0.5) / width as f32,
            (best.1 as f32 + 0.5) / height as f32,
        ],
        illuminance,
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
    fn finds_a_bright_sun_and_its_direction() {
        let (width, height) = (256, 128);
        let mut photo = Rgb32FImage::from_pixel(width, height, Rgb([0.5, 0.6, 0.8]));
        // A sun 30° above the horizon at azimuth 0 (u = 0.5 + 0).
        let (sx, sy) = (128, 43);
        for y in sy - 1..=sy + 1 {
            for x in sx - 1..=sx + 1 {
                photo.put_pixel(x, y, Rgb([20000.0, 19000.0, 17000.0]));
            }
        }
        let panorama = prepare(photo);
        let sun = panorama.sun.expect("sun found");
        let direction = sun.direction(0.0);
        assert!((direction.y.asin().to_degrees() - 29.5).abs() < 2.0, "{direction}");
        assert!(direction.x > 0.8);
        // Rotating the panorama by 90° moves the sun to -Z, like the shader mapping.
        assert!(sun.direction(std::f32::consts::FRAC_PI_2).z < -0.8);
        assert!(sun.illuminance.x > 0.5 && sun.illuminance.x <= 12.0);
        assert_eq!(panorama.levels.len(), 9);
        assert_eq!(panorama.levels.last().unwrap().0, 1);
        // Overcast: no directional light.
        let flat = prepare(Rgb32FImage::from_pixel(64, 32, Rgb([1.0; 3])));
        assert!(flat.sun.is_none());
    }

    #[test]
    fn catalog_prefers_2k_files() {
        assert_eq!(split_resolution("noon_grass_2k"), ("noon_grass".into(), 4));
        assert!(split_resolution("noon_grass_4k").1 < split_resolution("noon_grass_1k").1);
        assert_eq!(split_resolution("plain").0, "plain");
    }
}
