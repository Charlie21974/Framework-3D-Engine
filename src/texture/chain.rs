use eframe::egui_wgpu::wgpu::{self, TextureFormat as Format};
use image::RgbaImage;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    path::{Path, PathBuf},
};

fn hash(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

pub(crate) fn directory() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
        .map(|p| p.join("framework3d/textures"))
}

#[derive(Clone, Copy, Hash)]
pub(crate) struct Spec {
    w: u32,
    h: u32,
    format: Format,
    cutoff: Option<u8>,
}
impl Spec {
    pub(crate) fn new((w, h): (u32, u32), bc: bool, color: bool, cutoff: Option<f32>) -> Self {
        // BC base dimensions must be block aligned. Preserve UVs on odd atlases.
        let format = match (bc && w.is_multiple_of(4) && h.is_multiple_of(4), color) {
            (true, true) => Format::Bc7RgbaUnormSrgb,
            (true, false) => Format::Bc7RgbaUnorm,
            (false, true) => Format::Rgba8UnormSrgb,
            _ => Format::Rgba8Unorm,
        };
        Self {
            w,
            h,
            format,
            cutoff: cutoff.map(|c| (255. * c).round() as u8),
        }
    }
    fn levels(self) -> u32 {
        self.w.max(self.h).ilog2() + 1
    }
    fn dims(self, i: u32) -> (u32, u32) {
        ((self.w >> i).max(1), (self.h >> i).max(1))
    }
    fn layout(self, i: u32) -> (usize, usize) {
        let (w, h) = self.dims(i);
        let b = self.format.block_dimensions().0;
        (
            (w.div_ceil(b) * self.format.block_copy_size(None).unwrap()) as usize,
            h.div_ceil(b) as usize,
        )
    }
    pub(crate) fn bytes(self) -> [usize; 2] {
        let mut sizes = [0; 2];
        for i in 0..self.levels() {
            let (w, h) = self.dims(i);
            let (stride, rows) = self.layout(i);
            sizes[0] += (w * h * 4) as usize;
            sizes[1] += stride * rows;
        }
        sizes
    }
    pub(crate) fn texture(self, d: &wgpu::Device) -> wgpu::Texture {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some("Streamed map"),
            size: wgpu::Extent3d {
                width: self.w,
                height: self.h,
                depth_or_array_layers: 1,
            },
            mip_level_count: self.levels(),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }
    pub(crate) fn prepare(
        self,
        source: &[u8],
        root: Option<&Path>,
        decode: impl FnOnce() -> Option<RgbaImage>,
    ) -> Option<Chain> {
        let len = self.bytes()[1];
        let path = root.filter(|_| self.format.is_compressed()).map(|p| {
            p.join(format!(
                "{:016x}.bc",
                hash(("ispc-bc7-veryfast-v1", source, self))
            ))
        });
        if let Some(p) = &path
            && let Ok(f) = std::fs::File::open(p)
            && f.metadata().is_ok_and(|m| m.len() == len as u64 + 8)
        {
            use std::io::Read;
            let mut data = vec![0; len];
            let mut sum = [0; 8];
            let mut f = f;
            if f.read_exact(&mut sum).is_ok()
                && f.read_exact(&mut data).is_ok()
                && hash(&data) == u64::from_le_bytes(sum)
            {
                return Some(Chain::new(self, data));
            }
        }
        let mut img = decode()?;
        if img.dimensions() != self.dims(0) {
            return None;
        }
        let mut data = Vec::with_capacity(len);
        for i in 0..self.levels() {
            if i > 0 {
                img = downsample(&img, self.format.is_srgb(), self.cutoff)
            }
            if self.format.is_compressed() {
                encode(&img, &mut data)
            } else {
                data.extend_from_slice(&img)
            }
        }
        if let Some(p) = path
            && let Some(dir) = p.parent()
            && std::fs::create_dir_all(dir).is_ok()
            && let Ok(mut f) = tempfile::NamedTempFile::new_in(dir)
            && f.write_all(&hash(&data).to_le_bytes())
                .and_then(|_| f.write_all(&data))
                .is_ok()
        {
            let _ = f.persist(&p);
        }
        Some(Chain::new(self, data))
    }
}

pub(crate) struct Chain {
    pub(crate) spec: Spec,
    data: Vec<u8>,
    level: u32,
    row: usize,
    offset: usize,
}
impl Chain {
    fn new(spec: Spec, data: Vec<u8>) -> Self {
        Self {
            spec,
            data,
            level: 0,
            row: 0,
            offset: 0,
        }
    }
    pub(crate) fn write(&mut self, q: &wgpu::Queue, t: &wgpu::Texture, budget: &mut usize) -> bool {
        let b = self.spec.format.block_dimensions().0;
        while self.level < self.spec.levels() {
            let (stride, height) = self.spec.layout(self.level);
            let rows = (height - self.row).min(*budget / stride);
            if rows == 0 {
                return false;
            }
            let mut dst = t.as_image_copy();
            dst.mip_level = self.level;
            dst.origin.y = self.row as u32 * b;
            let end = self.offset + rows * stride;
            q.write_texture(
                dst,
                &self.data[self.offset..end],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: self.spec.dims(self.level).0.next_multiple_of(b),
                    height: rows as u32 * b,
                    depth_or_array_layers: 1,
                },
            );
            self.offset = end;
            *budget -= rows * stride;
            self.row += rows;
            if self.row == height {
                self.level += 1;
                self.row = 0
            }
        }
        true
    }
}

fn downsample(img: &RgbaImage, color: bool, cut: Option<u8>) -> RgbaImage {
    let (w, h) = img.dimensions();
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    static LINEAR: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let v = i as f32 / 255.;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    let mut out = RgbaImage::from_fn(nw, nh, |x, y| {
        let mut sum = [0.; 4];
        let mut n = 0.;
        for j in y * h / nh..(y + 1) * h / nh {
            for i in x * w / nw..(x + 1) * w / nw {
                let p = img[(i, j)];
                n += 1.;
                for k in 0..4 {
                    sum[k] += if color && k < 3 {
                        LINEAR[p[k] as usize]
                    } else {
                        p[k] as f32
                    }
                }
            }
        }
        image::Rgba(std::array::from_fn(|k| {
            let v = sum[k] / n;
            if color && k < 3 {
                (255.
                    * if v <= 0.0031308 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    })
                .round() as u8
            } else {
                v.round() as u8
            }
        }))
    });
    if let Some(c) = cut.filter(|c| *c > 0) {
        let target = (img.pixels().filter(|p| p[3] >= c).count() as f64 * (nw * nh) as f64
            / (w * h) as f64)
            .round() as usize;
        let mut hist = [0usize; 256];
        for p in out.pixels() {
            hist[p[3] as usize] += 1
        }
        let mut count = 0;
        let mut best = (target, c as usize);
        for i in (1..256).rev() {
            count += hist[i];
            let diff = count.abs_diff(target);
            if (diff, i.abs_diff(c as usize)) < (best.0, best.1.abs_diff(c as usize)) {
                best = (diff, i)
            }
        }
        let scale = c as f32 / best.1 as f32;
        for p in out.pixels_mut() {
            p[3] = (p[3] as f32 * scale).round() as u8
        }
    }
    out
}

// BC7 through Intel's ISPC texture compressor (intel_tex_2, prebuilt kernels). Mip levels
// smaller than a block, or with odd edges, are padded by repeating the last row and column.
fn encode(img: &RgbaImage, out: &mut Vec<u8>) {
    let (w, h) = img.dimensions();
    let (pw, ph) = (w.div_ceil(4) * 4, h.div_ceil(4) * 4);
    let padded;
    let source = if (pw, ph) == (w, h) {
        img
    } else {
        padded = RgbaImage::from_fn(pw, ph, |x, y| *img.get_pixel(x.min(w - 1), y.min(h - 1)));
        &padded
    };
    let settings = if source.pixels().all(|p| p[3] == 255) {
        intel_tex_2::bc7::opaque_very_fast_settings()
    } else {
        intel_tex_2::bc7::alpha_very_fast_settings()
    };
    let start = out.len();
    out.resize(start + intel_tex_2::bc7::calc_output_size(pw, ph), 0);
    // Blocks are independent: compress horizontal strips of block rows on all cores.
    let block_rows = (ph / 4) as usize;
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(block_rows)
        .max(1);
    let rows_per = block_rows.div_ceil(threads);
    let strip_bytes = rows_per * (pw as usize / 4) * 16;
    let data = source.as_raw();
    std::thread::scope(|scope| {
        for (index, blocks) in out[start..].chunks_mut(strip_bytes).enumerate() {
            let first = index * rows_per * 4;
            let height = (blocks.len() / ((pw as usize / 4) * 16) * 4) as u32;
            let surface = intel_tex_2::RgbaSurface {
                data: &data[first * pw as usize * 4..],
                width: pw,
                height,
                stride: pw * 4,
            };
            let settings = &settings;
            scope.spawn(move || intel_tex_2::bc7::compress_blocks_into(settings, &surface, blocks));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats_mips_and_fallback() {
        let s = Spec::new((8, 4), true, true, None);
        assert_eq!(s.format, Format::Bc7RgbaUnormSrgb);
        assert_eq!(s.levels(), 4);
        assert_eq!(s.bytes(), [172, 80]);
        assert_eq!(
            Spec::new((8, 4), true, false, None).format,
            Format::Bc7RgbaUnorm
        );
        assert_eq!(
            Spec::new((7, 4), true, false, None).format,
            Format::Rgba8Unorm
        );
        let raw = Spec::new((8, 4), false, true, None);
        assert_eq!(raw.format, Format::Rgba8UnormSrgb);
        let img = RgbaImage::from_fn(8, 4, |x, _| {
            image::Rgba([if x % 2 == 0 { 255 } else { 0 }; 4])
        });
        let c = raw.prepare(&[], None, || Some(img)).unwrap();
        assert_eq!(c.data.len(), 172);
        assert_eq!(c.data[128], 188);
    }
    #[test]
    fn cache_round_trip_and_repair() {
        let dir = tempfile::tempdir().unwrap();
        let spec = Spec::new((4, 4), true, true, Some(0.5));
        let load = |decode: fn() -> Option<RgbaImage>| {
            spec.prepare(b"test", Some(dir.path()), decode)
                .unwrap()
                .data
        };
        let make = || Some(RgbaImage::from_pixel(4, 4, image::Rgba([255; 4])));
        let bytes = load(make);
        assert_eq!(bytes.len(), 48);
        assert_ne!(bytes[0], 0, "each BC7 block starts with a mode bit");
        assert_eq!(load(|| None), bytes);
        let path = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        for len in [56, 3] {
            std::fs::write(&path, vec![0; len]).unwrap();
            assert_eq!(load(make), bytes);
            assert_eq!(load(|| None), bytes)
        }
    }
}
#[cfg(test)]
mod parallel_encode {
    #[test]
    fn parallel_strips_fill_odd_sized_chains() {
        let img =
            image::RgbaImage::from_fn(260, 132, |x, y| image::Rgba([x as u8, y as u8, 128, 255]));
        let spec = super::Spec::new((260, 132), true, true, None);
        let dir = tempfile::tempdir().unwrap();
        let chain = spec
            .prepare(b"probe", Some(dir.path()), || Some(img))
            .unwrap();
        assert_eq!(
            chain.data.len(),
            spec.bytes()[1],
            "strips cover every block of every mip"
        );
    }
}
