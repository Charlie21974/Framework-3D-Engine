use std::{
    error::Error,
    fs::File,
    io::{self, Cursor, Read},
    path::Path,
    sync::Arc,
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
const MAX_DIMENSION: u32 = 8192;
const MAX_PIXELS: u64 = 32 * 1024 * 1024;

/// Texture maps of one surface, in the renderer's layout:
///
/// - `base_color`: sRGB color, alpha used for `alpha_cutoff` cutouts.
/// - `normal`: tangent-space normal map, OpenGL convention (green = +V).
/// - `metal_rough`: glTF packing, linear: G = roughness, B = metallic. The
///   library also stores ambient occlusion in R, so the same image can serve
///   as `occlusion` (which samples R).
/// - `occlusion`: linear, R channel.
///
/// `height`, `emissive` and `opacity` are kept for completeness and future
/// shader work; the current scene shader does not sample them (opacity is
/// already merged into `base_color` alpha by the library and importer).
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SurfaceMaps {
    pub base_color: Option<Arc<TextureImage>>,
    pub normal: Option<Arc<TextureImage>>,
    pub metal_rough: Option<Arc<TextureImage>>,
    pub occlusion: Option<Arc<TextureImage>>,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub alpha_cutoff: Option<f32>,
    /// Height or displacement map (linear, R). Not yet sampled by the shader.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<Arc<TextureImage>>,
    /// Emission color (sRGB). Not yet sampled by the shader.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emissive: Option<Arc<TextureImage>>,
    /// Opacity mask (linear, R). Not sampled directly; see `base_color` alpha.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opacity: Option<Arc<TextureImage>>,
}

impl Default for SurfaceMaps {
    fn default() -> Self {
        Self {
            base_color: None,
            normal: None,
            metal_rough: None,
            occlusion: None,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            alpha_cutoff: None,
            height: None,
            emissive: None,
            opacity: None,
        }
    }
}

impl SurfaceMaps {
    /// True when no texture is bound at all.
    pub fn is_untextured(&self) -> bool {
        self.textures().iter().all(|texture| texture.is_none())
    }

    fn textures(&self) -> [&Option<Arc<TextureImage>>; 7] {
        [
            &self.base_color,
            &self.normal,
            &self.metal_rough,
            &self.occlusion,
            &self.height,
            &self.emissive,
            &self.opacity,
        ]
    }

    fn textures_mut(&mut self) -> [&mut Option<Arc<TextureImage>>; 7] {
        [
            &mut self.base_color,
            &mut self.normal,
            &mut self.metal_rough,
            &mut self.occlusion,
            &mut self.height,
            &mut self.emissive,
            &mut self.opacity,
        ]
    }

    /// Downsize every map larger than `max_size` on its longer side. Maps
    /// shared between slots (one `Arc`) stay shared after resizing.
    pub fn limit_size(&mut self, max_size: u32) -> Result<()> {
        let mut resized: Vec<(*const TextureImage, Arc<TextureImage>)> = Vec::new();
        for slot in self.textures_mut() {
            let Some(texture) = slot else {
                continue;
            };
            let key = Arc::as_ptr(texture);
            if let Some((_, done)) = resized.iter().find(|(pointer, _)| *pointer == key) {
                *texture = Arc::clone(done);
                continue;
            }
            if let Some(smaller) = texture.downsized(max_size)? {
                let smaller = Arc::new(smaller);
                resized.push((key, Arc::clone(&smaller)));
                *texture = smaller;
            }
        }
        Ok(())
    }
}

pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    format: ImageFormat,
    encoded: Vec<u8>,
}

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

impl TextureImage {
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        if bytes.len() > MAX_FILE_BYTES {
            return Err(invalid("A texture may contain at most 64 MiB of compressed data.").into());
        }
        let format = image::guess_format(&bytes)?;
        if !matches!(format, ImageFormat::Jpeg | ImageFormat::Png) {
            return Err(invalid("This material texture must be a JPEG or PNG.").into());
        }
        let (width, height) =
            ImageReader::with_format(Cursor::new(&bytes), format).into_dimensions()?;
        if width == 0
            || height == 0
            || width > MAX_DIMENSION
            || height > MAX_DIMENSION
            || u64::from(width) * u64::from(height) > MAX_PIXELS
        {
            return Err(
                invalid("This material texture exceeds the supported image dimensions.").into(),
            );
        }
        let texture = Self {
            width,
            height,
            format,
            encoded: bytes,
        };
        // Validate the full compressed image before accepting it into a scene.
        texture.read_pixels()?;
        Ok(texture)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut bytes = Vec::new();
        file.take(MAX_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(bytes)
    }

    pub(crate) fn source_bytes(&self) -> &[u8] {
        &self.encoded
    }

    pub fn decode(&self) -> image::ImageResult<image::RgbaImage> {
        Ok(self.read_pixels()?.into_rgba8())
    }

    /// Encode pixels losslessly as PNG. Packed and derived maps use this, since
    /// JPEG chroma subsampling would bleed channels into each other.
    pub fn from_rgba(pixels: &image::RgbaImage) -> Result<Self> {
        let mut png = Cursor::new(Vec::new());
        // Opaque images are stored as RGB to keep files and scene documents small.
        if pixels.pixels().all(|pixel| pixel.0[3] == 255) {
            image::DynamicImage::ImageRgba8(pixels.clone())
                .into_rgb8()
                .write_to(&mut png, ImageFormat::Png)?;
        } else {
            pixels.write_to(&mut png, ImageFormat::Png)?;
        }
        Self::from_bytes(png.into_inner())
    }

    /// A copy whose longer side is at most `max_size`, or `None` if this one
    /// already fits. The copy is always a PNG.
    pub fn downsized(&self, max_size: u32) -> Result<Option<Self>> {
        let max_size = max_size.max(1);
        if self.width.max(self.height) <= max_size {
            return Ok(None);
        }
        let scale = f64::from(max_size) / f64::from(self.width.max(self.height));
        let width = ((f64::from(self.width) * scale).round() as u32).max(1);
        let height = ((f64::from(self.height) * scale).round() as u32).max(1);
        let pixels = self.decode()?;
        let smaller = image::imageops::resize(
            &pixels,
            width,
            height,
            image::imageops::FilterType::Triangle,
        );
        Self::from_rgba(&smaller).map(Some)
    }

    fn read_pixels(&self) -> image::ImageResult<image::DynamicImage> {
        let mut reader = ImageReader::with_format(Cursor::new(&self.encoded), self.format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(self.width);
        limits.max_image_height = Some(self.height);
        reader.limits(limits);
        reader.decode()
    }
}

impl Serialize for TextureImage {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(&self.encoded))
    }
}

impl<'de> Deserialize<'de> for TextureImage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        Self::from_base64(&encoded).map_err(D::Error::custom)
    }
}

impl TextureImage {
    pub(super) fn from_base64(base64: &str) -> Result<Self> {
        if base64.len() > MAX_FILE_BYTES.div_ceil(3) * 4 {
            return Err(invalid("A texture may contain at most 64 MiB of compressed data.").into());
        }
        Self::from_bytes(STANDARD.decode(base64)?)
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressed_texture_round_trip_decodes_original_pixels() -> Result<()> {
        let pixels = image::RgbaImage::from_pixel(2, 4, image::Rgba([194, 81, 32, 154]));
        let mut png = Cursor::new(Vec::new());
        pixels.write_to(&mut png, ImageFormat::Png)?;
        let texture = TextureImage::from_bytes(png.into_inner())?;
        let json = serde_json::to_string(&texture)?;
        let loaded: TextureImage = serde_json::from_str(&json)?;
        assert_eq!([loaded.width, loaded.height], [2, 4]);
        assert_eq!(loaded.decode()?, pixels);
        Ok(())
    }
}
