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
        }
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

    pub fn decode(&self) -> image::ImageResult<image::RgbaImage> {
        Ok(self.read_pixels()?.into_rgba8())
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
