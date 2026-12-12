use std::{
    error::Error,
    ops::{Add, Mul},
    sync::Arc,
    thread,
};

use glam::{Vec2, Vec3};
use image::{ExtendedColorType, ImageEncoder, RgbImage, RgbaImage, codecs::jpeg::JpegEncoder};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    assets::{Asset, AssetPart, SurfaceMaps, TextureImage},
    geometry::{Mesh, MeshKind, Vertex},
    scene::{Material, Scene},
    vegetation::{Vegetation, noise},
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Chunk distance thresholds in meters for switching to LOD 1, 2 and 3.
pub const LOD_DISTANCES: [f32; 3] = [22.0, 44.0, 80.0];
const LOD_RETURN: f32 = 0.9;
const MAX_LAYERS: usize = 8;
const MAX_PAGE_PIXELS: f32 = 4096.0;

/// Regular grid of heights in the XZ plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Heightfield {
    /// Sample counts along X and Z.
    pub resolution: [u32; 2],
    /// World extent in meters along X and Z.
    pub size: Vec2,
    /// World XZ position of sample (0, 0).
    pub origin: Vec2,
    /// Row-major heights, `resolution[0]` samples per row of constant Z.
    pub heights: Vec<f32>,
}

impl Heightfield {
    pub fn from_fn(
        resolution: [u32; 2],
        size: Vec2,
        origin: Vec2,
        height: impl Fn(Vec2) -> f32,
    ) -> Self {
        let mut field = Self {
            resolution,
            size,
            origin,
            heights: Vec::with_capacity(resolution[0] as usize * resolution[1] as usize),
        };
        for row in 0..resolution[1] {
            for column in 0..resolution[0] {
                let height = height(field.position(column, row));
                field.heights.push(height);
            }
        }
        field
    }

    /// Seeded procedural terrain: the sum of the given noise layers.
    pub fn generate(resolution: [u32; 2], size: Vec2, origin: Vec2, layers: &[NoiseLayer]) -> Self {
        Self::from_fn(resolution, size, origin, |point| {
            layers.iter().map(|layer| layer.evaluate(point)).sum()
        })
    }

    pub fn spacing(&self) -> Vec2 {
        self.size
            / Vec2::new(
                self.resolution[0].saturating_sub(1).max(1) as f32,
                self.resolution[1].saturating_sub(1).max(1) as f32,
            )
    }

    pub fn position(&self, column: u32, row: u32) -> Vec2 {
        self.origin + Vec2::new(column as f32, row as f32) * self.spacing()
    }

    pub fn index(&self, column: u32, row: u32) -> usize {
        row as usize * self.resolution[0] as usize + column as usize
    }

    pub fn at(&self, column: u32, row: u32) -> f32 {
        self.heights[self.index(column, row)]
    }

    /// Bilinear height, clamped to the field's edges.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.interpolate(x, z, |index| self.heights[index])
    }

    /// Bilinearly interpolated vertex normal; matches the shading of full-detail chunk meshes.
    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.interpolate(x, z, |index| {
            let width = self.resolution[0] as usize;
            self.sample_normal((index % width) as u32, (index / width) as u32)
        })
        .normalize_or(Vec3::Y)
    }

    /// Central-difference normal at a sample, one-sided on the field's border.
    pub fn sample_normal(&self, column: u32, row: u32) -> Vec3 {
        let [width, depth] = self.resolution;
        let spacing = self.spacing();
        let (left, right) = (column.saturating_sub(1), (column + 1).min(width - 1));
        let (near, far) = (row.saturating_sub(1), (row + 1).min(depth - 1));
        let dx = (self.at(right, row) - self.at(left, row)) / ((right - left) as f32 * spacing.x);
        let dz = (self.at(column, far) - self.at(column, near)) / ((far - near) as f32 * spacing.y);
        Vec3::new(-dx, 1.0, -dz).normalize()
    }

    pub fn normal_grid(&self) -> Vec<Vec3> {
        let [width, height] = self.resolution;
        let sample = |i: u32| self.sample_normal(i % width, i / width);
        let cells = 0..width * height;
        if cells.len() >= 65536 {
            cells
                .into_par_iter()
                .with_min_len(4096)
                .map(sample)
                .collect()
        } else {
            cells.map(sample).collect()
        }
    }

    /// Bilinear blend of per-sample values fetched by sample index.
    pub fn interpolate<R>(&self, x: f32, z: f32, fetch: impl Fn(usize) -> R) -> R
    where
        R: Copy + Add<Output = R> + Mul<f32, Output = R>,
    {
        let [width, depth] = self.resolution;
        let spacing = self.spacing();
        let gx = ((x - self.origin.x) / spacing.x).clamp(0.0, (width - 1) as f32);
        let gz = ((z - self.origin.y) / spacing.y).clamp(0.0, (depth - 1) as f32);
        let column = (gx as u32).min(width - 2);
        let row = (gz as u32).min(depth - 2);
        let (fx, fz) = (gx - column as f32, gz - row as f32);
        let index = self.index(column, row);
        let stride = width as usize;
        let near = fetch(index) * (1.0 - fx) + fetch(index + 1) * fx;
        let far = fetch(index + stride) * (1.0 - fx) + fetch(index + stride + 1) * fx;
        near * (1.0 - fz) + far * fz
    }

    /// Adds a noise layer scaled per sample by `mask` (0..1).
    pub fn add_noise(&mut self, layer: &NoiseLayer, mask: impl Fn(Vec2) -> f32) {
        for row in 0..self.resolution[1] {
            for column in 0..self.resolution[0] {
                let point = self.position(column, row);
                let index = self.index(column, row);
                self.heights[index] += layer.evaluate(point) * mask(point);
            }
        }
    }

    /// Samples whose positions lie within `radius` of `center`, as a half-open index rectangle.
    pub fn rect_around(&self, center: Vec2, radius: f32) -> Option<SampleRect> {
        let spacing = self.spacing();
        let low = ((center - radius - self.origin) / spacing).ceil();
        let high = ((center + radius - self.origin) / spacing).floor();
        let limit = Vec2::new(
            (self.resolution[0] - 1) as f32,
            (self.resolution[1] - 1) as f32,
        );
        if !low.is_finite() || !high.is_finite() || high.x < 0.0 || high.y < 0.0 {
            return None;
        }
        let low = low.max(Vec2::ZERO);
        let high = high.min(limit);
        (low.x <= high.x && low.y <= high.y).then(|| SampleRect {
            min: [low.x as u32, low.y as u32],
            max: [high.x as u32 + 1, high.y as u32 + 1],
        })
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        let [width, depth] = self.resolution;
        if width < 2
            || depth < 2
            || u64::from(width) * u64::from(depth) > 16_777_216
            || self.heights.len() != width as usize * depth as usize
            || !self.size.is_finite()
            || self.size.min_element() <= 0.0
            || !self.origin.is_finite()
            || !self.heights.iter().all(|height| height.is_finite())
        {
            return Err("Invalid terrain heightfield".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleRect {
    pub min: [u32; 2],
    pub max: [u32; 2],
}

/// One seeded octave stack for procedural heights.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseLayer {
    pub seed: u32,
    /// Wavelength of the first octave in meters.
    pub scale: f32,
    /// Height range in meters. fBm is centered on zero; ridged noise rises from zero.
    pub amplitude: f32,
    pub octaves: u32,
    pub ridged: bool,
}

impl NoiseLayer {
    pub fn evaluate(&self, point: Vec2) -> f32 {
        let point = point / self.scale.max(1e-3);
        if self.ridged {
            noise::ridged(point, self.seed, self.octaves, 2.03, 0.5) * self.amplitude
        } else {
            (noise::fbm(point, self.seed, self.octaves, 2.03, 0.5) - 0.5) * self.amplitude
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BrushKind {
    Raise,
    Lower,
    Smooth,
    Flatten { height: f32 },
    Noise { seed: u32, scale: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    pub kind: BrushKind,
    /// World radius in meters.
    pub radius: f32,
    /// Raise, Lower and Noise: meters per dab at full weight. Smooth and Flatten: blend 0..1.
    pub strength: f32,
    /// 0 keeps full weight to the edge, 1 fades smoothly from the center.
    pub falloff: f32,
}

impl Brush {
    pub fn weight(&self, distance: f32) -> f32 {
        if !distance.is_finite() || distance >= self.radius {
            return 0.0;
        }
        let core = self.radius * (1.0 - self.falloff.clamp(0.0, 1.0));
        if distance <= core {
            1.0
        } else {
            1.0 - noise::smoothstep(core, self.radius, distance)
        }
    }

    /// Applies one dab centered at world XZ `center` and returns the changed samples.
    /// The result depends only on the field, the brush and the center.
    pub fn apply(&self, field: &mut Heightfield, center: Vec2) -> Option<SampleRect> {
        let rect = field.rect_around(center, self.radius)?;
        let original = matches!(self.kind, BrushKind::Smooth).then(|| field.heights.clone());
        let blend = self.strength.clamp(0.0, 1.0);
        for row in rect.min[1]..rect.max[1] {
            for column in rect.min[0]..rect.max[0] {
                let point = field.position(column, row);
                let weight = self.weight(point.distance(center));
                if weight <= 0.0 {
                    continue;
                }
                let index = field.index(column, row);
                let height = field.heights[index];
                field.heights[index] = match self.kind {
                    BrushKind::Raise => height + self.strength * weight,
                    BrushKind::Lower => height - self.strength * weight,
                    BrushKind::Smooth => {
                        let source = original.as_deref().unwrap_or(&field.heights);
                        let average = neighborhood(field, source, column, row);
                        height + (average - height) * blend * weight
                    }
                    BrushKind::Flatten { height: target } => {
                        height + (target - height) * blend * weight
                    }
                    BrushKind::Noise { seed, scale } => {
                        let value = noise::value(point / scale.max(1e-3), seed) * 2.0 - 1.0;
                        height + value * self.strength * weight
                    }
                };
            }
        }
        Some(rect)
    }
}

fn neighborhood(field: &Heightfield, heights: &[f32], column: u32, row: u32) -> f32 {
    let [width, depth] = field.resolution;
    let mut sum = 0.0;
    let mut count = 0.0;
    for z in row.saturating_sub(1)..=(row + 1).min(depth - 1) {
        for x in column.saturating_sub(1)..=(column + 1).min(width - 1) {
            sum += heights[field.index(x, z)];
            count += 1.0;
        }
    }
    sum / count
}

/// Named per-sample weights, e.g. a painted trail or a grass density mask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaintChannel {
    pub name: String,
    /// One weight per heightfield sample, 0..=255.
    pub weights: Vec<u8>,
}

/// Texturing rule. The first layer covers everything; later layers blend over it in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceLayer {
    pub name: String,
    /// Index of the texture set supplied to [`Terrain::build_asset`].
    pub texture: usize,
    /// Linear multiplier for the layer's base color.
    pub tint: [f32; 3],
    /// Height band in meters.
    pub height: Option<[f32; 2]>,
    /// Slope band in degrees.
    pub slope: Option<[f32; 2]>,
    /// Softening of band edges, in meters for height and degrees for slope.
    pub blend: f32,
    /// Paint channel multiplying the weight.
    pub paint: Option<usize>,
    /// 0..1 noise that breaks up transition edges.
    pub breakup: f32,
    pub opacity: f32,
}

impl SurfaceLayer {
    #[cfg(test)]
    pub fn base(name: &str, texture: usize) -> Self {
        Self {
            name: name.into(),
            texture,
            tint: [1.0; 3],
            height: None,
            slope: None,
            blend: 1.0,
            paint: None,
            breakup: 0.0,
            opacity: 1.0,
        }
    }

    /// Coverage before edge breakup.
    pub fn coverage(&self, height: f32, slope_degrees: f32, paint: &[f32]) -> f32 {
        let blend = self.blend.max(1e-4);
        let band = |value: f32, [low, high]: [f32; 2]| {
            noise::smoothstep(low - blend, low, value)
                * (1.0 - noise::smoothstep(high, high + blend, value))
        };
        let mut weight = self.opacity.clamp(0.0, 1.0);
        if let Some(range) = self.height {
            weight *= band(height, range);
        }
        if let Some(range) = self.slope {
            weight *= band(slope_degrees, range);
        }
        if let Some(channel) = self.paint {
            weight *= paint.get(channel).copied().unwrap_or(0.0);
        }
        weight
    }
}

/// Decoded texture set for baking plus its tiled maps for uniformly covered chunks.
pub struct LayerTexture {
    pub maps: SurfaceMaps,
    pub color: RgbaImage,
    pub normal: RgbaImage,
    /// Occlusion in red, roughness in green.
    pub rough_ao: RgbaImage,
    /// World meters per texture repeat.
    pub tile: f32,
}

/// Terrain data stored in the scene. Its chunk meshes live in asset `asset`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Terrain {
    pub field: Heightfield,
    /// Quads per chunk side at full detail.
    pub chunk_cells: u32,
    pub lod_count: u32,
    /// Asset whose parts are chunk meshes: `part = chunk * lod_count + lod`.
    pub asset: u32,
    #[serde(default)]
    pub paint: Vec<PaintChannel>,
    #[serde(default)]
    pub layers: Vec<SurfaceLayer>,
    #[serde(default)]
    pub vegetation: Vegetation,
    /// Texels per meter for baked layer pages.
    #[serde(default = "default_bake_density")]
    pub bake_density: f32,
}

fn default_bake_density() -> f32 {
    128.0
}

impl Terrain {
    pub fn new(field: Heightfield, chunk_cells: u32, lod_count: u32, asset: u32) -> Self {
        Self {
            field,
            chunk_cells,
            lod_count,
            asset,
            paint: Vec::new(),
            layers: Vec::new(),
            vegetation: Vegetation::default(),
            bake_density: default_bake_density(),
        }
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.field.height(x, z)
    }

    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.field.normal(x, z)
    }

    /// Bilinear paint weight in 0..1.
    pub fn paint_weight(&self, channel: usize, x: f32, z: f32) -> f32 {
        let Some(channel) = self.paint.get(channel) else {
            return 0.0;
        };
        self.field
            .interpolate(x, z, |index| f32::from(channel.weights[index]))
            / 255.0
    }

    pub fn add_paint(&mut self, name: &str, weight: impl Fn(Vec2) -> f32) -> usize {
        let field = &self.field;
        let weights = (0..field.resolution[1])
            .flat_map(|row| (0..field.resolution[0]).map(move |column| (column, row)))
            .map(|(column, row)| {
                let value = weight(field.position(column, row));
                (value.clamp(0.0, 1.0) * 255.0).round() as u8
            })
            .collect();
        self.paint.push(PaintChannel {
            name: name.into(),
            weights,
        });
        self.paint.len() - 1
    }

    pub fn chunk_counts(&self) -> [u32; 2] {
        let cells = self.chunk_cells.max(1);
        self.field.resolution.map(|samples| (samples - 1) / cells)
    }

    pub fn chunk_count(&self) -> u32 {
        let [x, z] = self.chunk_counts();
        x * z
    }

    pub fn part(&self, chunk: u32, lod: u32) -> u32 {
        chunk * self.lod_count + lod
    }

    /// First sample column and row of a chunk.
    fn chunk_origin(&self, chunk: u32) -> [u32; 2] {
        let columns = self.chunk_counts()[0];
        [
            chunk % columns * self.chunk_cells,
            chunk / columns * self.chunk_cells,
        ]
    }

    /// World XZ rectangle of a chunk.
    pub fn chunk_rect(&self, chunk: u32) -> (Vec2, Vec2) {
        let [column, row] = self.chunk_origin(chunk);
        let min = self.field.position(column, row);
        let max = self
            .field
            .position(column + self.chunk_cells, row + self.chunk_cells);
        (min, max)
    }

    /// Distance from a point to the terrain surface region of a chunk.
    pub fn chunk_distance(&self, chunk: u32, eye: Vec3) -> f32 {
        let (min, max) = self.chunk_rect(chunk);
        let closest = Vec2::new(eye.x, eye.z).clamp(min, max);
        let ground = self.height(closest.x, closest.y);
        Vec3::new(eye.x - closest.x, eye.y - ground, eye.z - closest.y).length()
    }

    /// Skirt depth that hides cracks between neighbors at any pair of detail levels.
    fn skirt_depth(&self, chunk: u32) -> f32 {
        let [column, row] = self.chunk_origin(chunk);
        let cells = self.chunk_cells;
        let mut deviation: f32 = 0.0;
        for lod in 1..self.lod_count {
            let step = 1 << lod;
            for k in 0..=cells {
                let base = k / step * step;
                let next = (base + step).min(cells);
                let t = if next > base {
                    (k - base) as f32 / (next - base) as f32
                } else {
                    0.0
                };
                for (a, b, sample) in [
                    (
                        self.field.at(column + base, row),
                        self.field.at(column + next, row),
                        self.field.at(column + k, row),
                    ),
                    (
                        self.field.at(column + base, row + cells),
                        self.field.at(column + next, row + cells),
                        self.field.at(column + k, row + cells),
                    ),
                    (
                        self.field.at(column, row + base),
                        self.field.at(column, row + next),
                        self.field.at(column, row + k),
                    ),
                    (
                        self.field.at(column + cells, row + base),
                        self.field.at(column + cells, row + next),
                        self.field.at(column + cells, row + k),
                    ),
                ] {
                    deviation = deviation.max((a + (b - a) * t - sample).abs());
                }
            }
        }
        2.0 * deviation + 0.03
    }

    /// Grid mesh for one chunk at a detail level, with skirts along edges shared with neighbors.
    pub fn chunk_mesh(
        &self,
        chunk: u32,
        lod: u32,
        normals: &[Vec3],
        uv: &dyn Fn(Vec2) -> [f32; 2],
    ) -> Mesh {
        let [first_column, first_row] = self.chunk_origin(chunk);
        let step = 1_u32 << lod.min(self.lod_count.saturating_sub(1));
        let quads = (self.chunk_cells / step).max(1);
        let side = quads + 1;
        let mut mesh = Mesh::default();
        for j in 0..side {
            for i in 0..side {
                let (column, row) = (first_column + i * step, first_row + j * step);
                let point = self.field.position(column, row);
                let index = self.field.index(column, row);
                mesh.vertices.push(Vertex {
                    position: [point.x, self.field.heights[index], point.y],
                    normal: normals[index].to_array(),
                    uv: uv(point),
                });
            }
        }
        for j in 0..quads {
            for i in 0..quads {
                let a = j * side + i;
                let b = a + 1;
                let c = a + side;
                let d = c + 1;
                if (i + j) % 2 == 0 {
                    mesh.indices.extend([a, c, b, b, c, d]);
                } else {
                    mesh.indices.extend([a, c, d, a, d, b]);
                }
            }
        }

        let [columns, rows] = self.chunk_counts();
        let (cx, cz) = (chunk % columns, chunk / columns);
        let depth = self.skirt_depth(chunk);
        let edges: [(bool, Vec<u32>); 4] = [
            (cz > 0, (0..side).collect()),
            (cz + 1 < rows, (0..side).map(|i| quads * side + i).collect()),
            (cx > 0, (0..side).map(|j| j * side).collect()),
            (
                cx + 1 < columns,
                (0..side).map(|j| j * side + quads).collect(),
            ),
        ];
        for (shared, edge) in edges {
            if !shared {
                continue;
            }
            let first = mesh.vertices.len() as u32;
            for &index in &edge {
                let mut vertex = mesh.vertices[index as usize];
                vertex.position[1] -= depth;
                mesh.vertices.push(vertex);
            }
            for k in 0..edge.len() as u32 - 1 {
                let (top, next) = (edge[k as usize], edge[k as usize + 1]);
                let (bottom, bottom_next) = (first + k, first + k + 1);
                mesh.indices
                    .extend([top, bottom, next, next, bottom, bottom_next]);
            }
        }
        mesh
    }

    /// Layer weights at a point; the base layer always has weight 1.
    fn weights(
        &self,
        height: f32,
        normal: Vec3,
        paint: &[f32],
        point: Vec2,
        breakup: bool,
    ) -> [f32; MAX_LAYERS] {
        let slope = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
        let mut weights = [0.0; MAX_LAYERS];
        for (index, layer) in self.layers.iter().enumerate().take(MAX_LAYERS) {
            weights[index] = if index == 0 {
                1.0
            } else {
                let weight = layer.coverage(height, slope, paint);
                if breakup && layer.breakup > 0.0 {
                    let jitter = noise::fbm(point / 0.33, 0x7e11_a000 + index as u32, 2, 2.3, 0.45);
                    (weight + layer.breakup * (jitter - 0.5) * 8.0 * weight * (1.0 - weight))
                        .clamp(0.0, 1.0)
                } else {
                    weight
                }
            };
        }
        weights
    }

    fn mixed_chunk(&self, chunk: u32, normals: &[Vec3]) -> bool {
        let [column, row] = self.chunk_origin(chunk);
        let mut paint = [0.0; MAX_LAYERS];
        for z in row..=row + self.chunk_cells {
            for x in column..=column + self.chunk_cells {
                let index = self.field.index(x, z);
                for (value, channel) in paint.iter_mut().zip(&self.paint) {
                    *value = f32::from(channel.weights[index]) / 255.0;
                }
                let weights = self.weights(
                    self.field.heights[index],
                    normals[index],
                    &paint,
                    self.field.position(x, z),
                    false,
                );
                if weights[1..].iter().any(|&weight| weight > 1.0 / 255.0) {
                    return true;
                }
            }
        }
        false
    }

    /// Builds chunk meshes for every detail level and bakes layer blends where layers mix.
    pub fn build_asset(
        &self,
        textures: &[LayerTexture],
        name: &str,
        material: Material,
    ) -> Result<Asset> {
        self.validate_data()?;
        if self
            .layers
            .iter()
            .any(|layer| layer.texture >= textures.len())
        {
            return Err("Each terrain layer needs a texture set.".into());
        }
        let normals = self.field.normal_grid();
        let chunk_count = self.chunk_count();
        let columns = self.chunk_counts()[0];
        let mixed: Vec<u32> = (0..chunk_count)
            .filter(|_| self.layers.len() > 1)
            .filter(|&chunk| self.mixed_chunk(chunk, &normals))
            .collect();
        let page = if mixed.is_empty() {
            None
        } else {
            let (low, high) = mixed
                .iter()
                .fold(([u32::MAX; 2], [0; 2]), |(low, high), &chunk| {
                    let cell = [chunk % columns, chunk / columns];
                    (
                        [low[0].min(cell[0]), low[1].min(cell[1])],
                        [high[0].max(cell[0]), high[1].max(cell[1])],
                    )
                });
            let min = self.chunk_rect(low[1] * columns + low[0]).0;
            let max = self.chunk_rect(high[1] * columns + high[0]).1;
            let size = max - min;
            let density = self
                .bake_density
                .min(MAX_PAGE_PIXELS / size.max_element())
                .max(1.0);
            let maps = self.bake(textures, &normals, min, size, density)?;
            Some((low, high, min, size, maps))
        };

        let plain = SurfaceMaps::default();
        let (base_maps, tile) = self.layers.first().map_or((&plain, 2.1), |layer| {
            let base = &textures[layer.texture];
            (&base.maps, base.tile.max(1e-3))
        });
        let world_uv = move |point: Vec2| [point.x / tile, point.y / tile];
        // Indexed collection preserves part = chunk * lod_count + lod.
        let parts = (0..chunk_count)
            .into_par_iter()
            .flat_map_iter(|chunk| {
                let mut parts = Vec::with_capacity(self.lod_count as usize);
                let cell = [chunk % columns, chunk / columns];
                let paged = page.as_ref().filter(|(low, high, ..)| {
                    (low[0]..=high[0]).contains(&cell[0]) && (low[1]..=high[1]).contains(&cell[1])
                });
                type UvMapping = Box<dyn Fn(Vec2) -> [f32; 2]>;
                let (maps, uv): (&SurfaceMaps, UvMapping) = match paged {
                    Some((_, _, min, size, maps)) => {
                        let (min, size) = (*min, *size);
                        (
                            maps,
                            Box::new(move |point: Vec2| ((point - min) / size).to_array()),
                        )
                    }
                    None => (base_maps, Box::new(world_uv)),
                };
                for lod in 0..self.lod_count {
                    parts.push(AssetPart {
                        name: format!("Chunk {:02}·{:02} LOD {lod}", cell[0], cell[1]),
                        mesh: Arc::new(self.chunk_mesh(chunk, lod, &normals, &*uv)),
                        material,
                        maps: maps.clone(),
                    });
                }
                parts
            })
            .collect();
        Ok(Asset {
            source: None,
            id: self.asset,
            name: name.into(),
            format: "Terrain".into(),
            parts,
        })
    }

    fn bake(
        &self,
        textures: &[LayerTexture],
        normals: &[Vec3],
        min: Vec2,
        size: Vec2,
        density: f32,
    ) -> Result<SurfaceMaps> {
        let width = ((size.x * density).round() as u32).max(1);
        let height = ((size.y * density).round() as u32).max(1);
        let sources: Vec<_> = textures
            .iter()
            .map(|texture| Prefiltered::new(texture, density))
            .collect();
        let paint: Vec<Vec<f32>> = self
            .paint
            .iter()
            .map(|channel| {
                channel
                    .weights
                    .iter()
                    .map(|&weight| f32::from(weight) / 255.0)
                    .collect()
            })
            .collect();
        let mut color = vec![0_u8; (width * height * 3) as usize];
        let mut normal = color.clone();
        let mut rough_ao = color.clone();
        let threads = thread::available_parallelism()
            .map_or(4, usize::from)
            .min(16);
        let rows_per_band = (height as usize).div_ceil(threads);
        let row_bytes = width as usize * 3;
        thread::scope(|scope| {
            for (band, ((color, normal), rough_ao)) in color
                .chunks_mut(rows_per_band * row_bytes)
                .zip(normal.chunks_mut(rows_per_band * row_bytes))
                .zip(rough_ao.chunks_mut(rows_per_band * row_bytes))
                .enumerate()
            {
                let (sources, paint) = (&sources, &paint);
                scope.spawn(move || {
                    let first_row = band * rows_per_band;
                    let mut values = [0.0; MAX_LAYERS];
                    for (offset, pixel) in (0..color.len() / 3).enumerate() {
                        let x = (pixel % width as usize) as f32;
                        let y = (first_row + pixel / width as usize) as f32;
                        let point = min + Vec2::new(x + 0.5, y + 0.5) / density;
                        for (value, channel) in values.iter_mut().zip(paint) {
                            *value = self.field.interpolate(point.x, point.y, |i| channel[i]);
                        }
                        let ground = self.field.height(point.x, point.y);
                        let up = self
                            .field
                            .interpolate(point.x, point.y, |i| normals[i])
                            .normalize_or(Vec3::Y);
                        let weights = self.weights(ground, up, &values, point, true);
                        let mut texel = [Vec3::ZERO; 3];
                        for (index, layer) in self.layers.iter().enumerate().take(MAX_LAYERS) {
                            let weight = weights[index];
                            if weight <= 0.0 {
                                continue;
                            }
                            let source = &sources[layer.texture];
                            let uv = point / source.tile;
                            let samples = [
                                source.color.sample(uv) * Vec3::from_array(layer.tint),
                                source.normal.sample(uv),
                                source.rough_ao.sample(uv),
                            ];
                            for (blended, sample) in texel.iter_mut().zip(samples) {
                                *blended = blended.lerp(sample, weight);
                            }
                        }
                        for (target, value) in [&mut *color, &mut *normal, &mut *rough_ao]
                            .into_iter()
                            .zip(texel)
                        {
                            let bytes = (value.clamp(Vec3::ZERO, Vec3::ONE) * 255.0).round();
                            target[offset * 3..offset * 3 + 3].copy_from_slice(&[
                                bytes.x as u8,
                                bytes.y as u8,
                                bytes.z as u8,
                            ]);
                        }
                    }
                });
            }
        });
        let encode = |pixels: Vec<u8>| -> Result<Arc<TextureImage>> {
            let image = RgbImage::from_raw(width, height, pixels)
                .ok_or("The baked terrain page has an unexpected size.")?;
            encode_jpeg(&image)
        };
        let base = &textures[self.layers[0].texture].maps;
        let packed = encode(rough_ao)?;
        Ok(SurfaceMaps {
            base_color: Some(encode(color)?),
            normal: Some(encode(normal)?),
            metal_rough: Some(Arc::clone(&packed)),
            occlusion: Some(packed),
            normal_scale: base.normal_scale,
            ..SurfaceMaps::default()
        })
    }

    /// Checks internal consistency; `asset_parts` is the part count of the chunk asset.
    pub fn validate(&self, asset_parts: Option<usize>) -> std::result::Result<(), String> {
        self.validate_data()?;
        let needed = (self.chunk_count() * self.lod_count) as usize;
        match asset_parts {
            Some(parts) if parts >= needed => Ok(()),
            _ => Err(format!(
                "Terrain asset {} must provide {needed} chunk meshes",
                self.asset
            )),
        }
    }

    fn validate_data(&self) -> std::result::Result<(), String> {
        self.field.validate()?;
        // first_instance packs a 16-bit tile index and a 16-bit instance index.
        let tiles = (self.field.size / crate::vegetation::GRASS_TILE).ceil();
        if tiles.x * tiles.y > 65536.0
            || !self.field.spacing().is_finite()
            || self.field.spacing().min_element() <= 0.0
        {
            return Err("Terrain exceeds the vegetation tile grid".into());
        }
        let samples = self.field.heights.len();
        let lod_step = 1_u32
            .checked_shl(self.lod_count.saturating_sub(1))
            .unwrap_or(0);
        if !(1..=6).contains(&self.lod_count)
            || self.chunk_cells < lod_step
            || !self.chunk_cells.is_multiple_of(lod_step.max(1))
            || self
                .field
                .resolution
                .iter()
                .any(|samples| !(samples - 1).is_multiple_of(self.chunk_cells))
            || !(1.0..=1024.0).contains(&self.bake_density)
        {
            return Err("Invalid terrain chunk layout".into());
        }
        if self
            .paint
            .iter()
            .any(|channel| channel.weights.len() != samples)
            || self.layers.len() > MAX_LAYERS
            || self.layers.iter().any(|layer| {
                layer
                    .paint
                    .is_some_and(|channel| channel >= self.paint.len())
                    || !layer.tint.iter().all(|value| (0.0..=4.0).contains(value))
                    || ![layer.blend, layer.breakup, layer.opacity]
                        .into_iter()
                        .all(f32::is_finite)
                    || layer
                        .height
                        .into_iter()
                        .chain(layer.slope)
                        .flatten()
                        .any(|value| !value.is_finite())
            })
        {
            return Err("Invalid terrain paint or layer settings".into());
        }
        self.vegetation.validate(self.paint.len())
    }
}

/// Chooses a chunk detail level from its distance, with hysteresis toward finer levels.
pub fn select_lod(distance: f32, current: u32, lod_count: u32) -> u32 {
    let mut lod = 0;
    for (level, &threshold) in LOD_DISTANCES
        .iter()
        .enumerate()
        .take(lod_count.saturating_sub(1) as usize)
    {
        let threshold = if (level as u32) < current {
            threshold * LOD_RETURN
        } else {
            threshold
        };
        if distance > threshold {
            lod = level as u32 + 1;
        }
    }
    lod
}

/// Physics builds static mesh colliders once at Play start. Keep their geometry
/// independent of the last editor camera position.
pub fn full_detail(scene: &mut Scene) {
    if let Some(terrain) = &scene.terrain {
        for entity in &mut scene.entities {
            if let Some(MeshKind::Imported { asset, part }) = &mut entity.mesh
                && *asset == terrain.asset
                && *part < terrain.chunk_count() * terrain.lod_count
            {
                *part -= *part % terrain.lod_count;
            }
        }
    }
}

/// Points every terrain chunk entity at the mesh for its current detail level.
pub fn update_lods(scene: &mut Scene, eye: Vec3) {
    let Some(terrain) = scene.terrain.as_ref() else {
        return;
    };
    let lods = terrain.lod_count.max(1);
    let parts = terrain.chunk_count() * lods;
    let select = |(index, entity): (usize, &crate::scene::Entity)| {
        let MeshKind::Imported { asset, part } = entity.mesh? else {
            return None;
        };
        if asset != terrain.asset || part >= parts {
            return None;
        }
        let world = scene.world_matrix(entity.id);
        if world.determinant().abs() <= 1e-8 {
            return None;
        }
        let local_eye = world.inverse().transform_point3(eye);
        let (chunk, lod) = (part / lods, part % lods);
        let next = select_lod(terrain.chunk_distance(chunk, local_eye), lod, lods);
        (next != lod).then(|| (index, terrain.part(chunk, next)))
    };
    let changes: Vec<_> = if terrain.chunk_count() >= 128 {
        scene
            .entities
            .par_iter()
            .enumerate()
            .filter_map(select)
            .collect()
    } else {
        scene
            .entities
            .iter()
            .enumerate()
            .filter_map(select)
            .collect()
    };
    for (index, part) in changes {
        scene.entities[index].mesh = Some(MeshKind::Imported {
            asset: terrain.asset,
            part,
        });
    }
}

/// Source maps resampled to the bake density, so pages are filtered rather than aliased.
struct Prefiltered {
    color: Texels,
    normal: Texels,
    rough_ao: Texels,
    tile: f32,
}

impl Prefiltered {
    fn new(texture: &LayerTexture, density: f32) -> Self {
        let pixels = ((texture.tile * density).round() as u32).max(4);
        let resample = |image: &RgbaImage| {
            let image = if pixels < image.width() || pixels < image.height() {
                image::imageops::resize(
                    image,
                    pixels,
                    pixels,
                    image::imageops::FilterType::Triangle,
                )
            } else {
                image.clone()
            };
            Texels::new(&image)
        };
        Self {
            color: resample(&texture.color),
            normal: resample(&texture.normal),
            rough_ao: resample(&texture.rough_ao),
            tile: texture.tile.max(1e-3),
        }
    }
}

struct Texels {
    width: u32,
    height: u32,
    rgb: Vec<Vec3>,
}

impl Texels {
    fn new(image: &RgbaImage) -> Self {
        Self {
            width: image.width(),
            height: image.height(),
            rgb: image
                .pixels()
                .map(|pixel| Vec3::new(pixel[0] as f32, pixel[1] as f32, pixel[2] as f32) / 255.0)
                .collect(),
        }
    }

    /// Bilinear sample with wrapping; `uv` in repeats.
    fn sample(&self, uv: Vec2) -> Vec3 {
        let x = uv.x.rem_euclid(1.0) * self.width as f32 - 0.5;
        let y = uv.y.rem_euclid(1.0) * self.height as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let wrap = |value: f32, size: u32| value.rem_euclid(size as f32) as u32 % size;
        let (x0, x1) = (wrap(x0, self.width), wrap(x0 + 1.0, self.width));
        let (y0, y1) = (wrap(y0, self.height), wrap(y0 + 1.0, self.height));
        let at = |x: u32, y: u32| self.rgb[(y * self.width + x) as usize];
        at(x0, y0)
            .lerp(at(x1, y0), fx)
            .lerp(at(x0, y1).lerp(at(x1, y1), fx), fy)
    }
}

pub fn encode_jpeg(image: &RgbImage) -> Result<Arc<TextureImage>> {
    let mut buffer = Vec::new();
    JpegEncoder::new_with_quality(&mut buffer, 94).write_image(
        image.as_raw(),
        image.width(),
        image.height(),
        ExtendedColorType::Rgb8,
    )?;
    Ok(Arc::new(TextureImage::from_bytes(buffer)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane() -> Heightfield {
        Heightfield::from_fn([9, 5], Vec2::new(8.0, 4.0), Vec2::new(-4.0, 1.0), |p| {
            2.0 + 0.5 * p.x - 0.25 * p.y
        })
    }

    fn bumpy(resolution: [u32; 2], size: f32) -> Heightfield {
        Heightfield::generate(
            resolution,
            Vec2::splat(size),
            Vec2::ZERO,
            &[
                NoiseLayer {
                    seed: 4,
                    scale: 6.0,
                    amplitude: 3.0,
                    octaves: 4,
                    ridged: false,
                },
                NoiseLayer {
                    seed: 9,
                    scale: 11.0,
                    amplitude: 1.5,
                    octaves: 3,
                    ridged: true,
                },
            ],
        )
    }

    #[test]
    fn bilinear_height_and_normal_match_a_plane_and_clamp_outside() {
        let field = plane();
        for (x, z) in [(-3.3, 1.2), (0.0, 2.5), (3.99, 4.9), (1.234, 3.21)] {
            assert!((field.height(x, z) - (2.0 + 0.5 * x - 0.25 * z)).abs() < 1e-5);
            let normal = field.normal(x, z);
            assert!(normal.abs_diff_eq(Vec3::new(-0.5, 1.0, 0.25).normalize(), 1e-5));
        }
        assert_eq!(field.height(-100.0, 1.0), field.height(-4.0, 1.0));
        assert_eq!(field.height(100.0, 100.0), field.at(8, 4));
    }

    #[test]
    fn bilinear_center_of_a_cell_is_the_corner_average() {
        let field = bumpy([17, 17], 16.0);
        let corners = [
            field.at(3, 5),
            field.at(4, 5),
            field.at(3, 6),
            field.at(4, 6),
        ];
        let center = field.position(3, 5) + field.spacing() * 0.5;
        let average = corners.iter().sum::<f32>() / 4.0;
        assert!((field.height(center.x, center.y) - average).abs() < 1e-5);
    }

    #[test]
    fn generated_terrain_is_seeded_and_bounded() {
        let a = bumpy([33, 33], 32.0);
        assert_eq!(a, bumpy([33, 33], 32.0));
        let mut other = bumpy([33, 33], 32.0);
        other.heights.iter_mut().for_each(|height| *height = 0.0);
        other.add_noise(
            &NoiseLayer {
                seed: 5,
                scale: 6.0,
                amplitude: 3.0,
                octaves: 4,
                ridged: false,
            },
            |_| 1.0,
        );
        assert!(other.heights.iter().zip(&a.heights).any(|(x, y)| x != y));
        assert!(a.heights.iter().all(|height| (-1.5..=3.0).contains(height)));
        let spread = a.heights.iter().fold(f32::NEG_INFINITY, |m, &h| m.max(h))
            - a.heights.iter().fold(f32::INFINITY, |m, &h| m.min(h));
        assert!(spread > 1.0);
    }

    #[test]
    fn brush_weight_falls_off_from_core_to_radius() {
        let brush = Brush {
            kind: BrushKind::Raise,
            radius: 2.0,
            strength: 1.0,
            falloff: 0.5,
        };
        assert_eq!(brush.weight(0.0), 1.0);
        assert_eq!(brush.weight(1.0), 1.0);
        assert_eq!(brush.weight(2.0), 0.0);
        assert_eq!(brush.weight(f32::NAN), 0.0);
        let mut previous = 1.0;
        for step in 0..=40 {
            let weight = brush.weight(step as f32 * 0.05);
            assert!(weight <= previous + 1e-6);
            previous = weight;
        }
        let hard = Brush {
            falloff: 0.0,
            ..brush
        };
        assert_eq!(hard.weight(1.99), 1.0);
    }

    #[test]
    fn raise_and_lower_are_local_and_cancel() {
        let original = bumpy([33, 33], 16.0);
        let mut field = original.clone();
        let center = Vec2::new(8.0, 8.0);
        let raise = Brush {
            kind: BrushKind::Raise,
            radius: 3.0,
            strength: 0.4,
            falloff: 0.7,
        };
        let rect = raise.apply(&mut field, center).unwrap();
        assert!(rect.min[0] > 0 && rect.max[0] < 33);
        let middle = field.index(16, 16);
        assert!((field.heights[middle] - original.heights[middle] - 0.4).abs() < 1e-5);
        for row in 0..33 {
            for column in 0..33 {
                let index = field.index(column, row);
                if field.position(column, row).distance(center) >= 3.0 {
                    assert_eq!(field.heights[index], original.heights[index]);
                } else {
                    assert!(field.heights[index] >= original.heights[index]);
                }
            }
        }
        Brush {
            kind: BrushKind::Lower,
            ..raise
        }
        .apply(&mut field, center);
        for (a, b) in field.heights.iter().zip(&original.heights) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(raise.apply(&mut field, Vec2::splat(-50.0)).is_none());
    }

    #[test]
    fn smooth_reduces_a_spike_and_keeps_flat_ground() {
        let mut field = Heightfield::from_fn([17, 17], Vec2::splat(8.0), Vec2::ZERO, |_| 1.0);
        let flat = field.clone();
        let smooth = Brush {
            kind: BrushKind::Smooth,
            radius: 2.0,
            strength: 1.0,
            falloff: 0.0,
        };
        smooth.apply(&mut field, Vec2::splat(4.0));
        assert_eq!(field, flat);
        let spike = field.index(8, 8);
        field.heights[spike] = 5.0;
        smooth.apply(&mut field, Vec2::splat(4.0));
        assert!(field.heights[spike] < 2.0);
        assert!(field.heights[field.index(9, 8)] > 1.0);
        let total: f32 = field.heights.iter().sum();
        assert!(
            (total - (17.0 * 17.0 + 4.0)).abs() < 1e-3,
            "smoothing conserves volume"
        );
    }

    #[test]
    fn flatten_and_noise_brushes() {
        let mut field = bumpy([33, 33], 16.0);
        let flatten = Brush {
            kind: BrushKind::Flatten { height: 0.25 },
            radius: 2.5,
            strength: 1.0,
            falloff: 0.0,
        };
        flatten.apply(&mut field, Vec2::splat(8.0));
        assert!((field.height(8.0, 8.0) - 0.25).abs() < 1e-5);
        let noisy = Brush {
            kind: BrushKind::Noise {
                seed: 3,
                scale: 0.8,
            },
            radius: 2.5,
            strength: 0.2,
            falloff: 0.5,
        };
        let mut a = field.clone();
        let mut b = field.clone();
        noisy.apply(&mut a, Vec2::splat(8.0));
        noisy.apply(&mut b, Vec2::splat(8.0));
        assert_eq!(a, b);
        assert_ne!(a, field);
        assert!(
            a.heights
                .iter()
                .zip(&field.heights)
                .all(|(x, y)| (x - y).abs() <= 0.2 + 1e-6)
        );
    }

    fn terrain() -> Terrain {
        let mut terrain = Terrain::new(bumpy([65, 33], 16.0), 16, 4, 9);
        terrain.field.size = Vec2::new(32.0, 16.0);
        terrain
    }

    #[test]
    fn chunk_lods_share_boundary_samples_and_skirts_cover_cracks() {
        let terrain = terrain();
        let normals = terrain.field.normal_grid();
        let uv = |point: Vec2| point.to_array();
        assert_eq!(terrain.chunk_counts(), [4, 2]);
        let chunk = 1;
        let full = terrain.chunk_mesh(chunk, 0, &normals, &uv);
        assert_eq!(full.vertices.len(), 17 * 17 + 3 * 17);
        assert_eq!(full.indices.len(), 16 * 16 * 6 + 3 * 16 * 6);
        for lod in 0..4 {
            let mesh = terrain.chunk_mesh(chunk, lod, &normals, &uv);
            let side = (16 >> lod) + 1;
            for vertex in &mesh.vertices[..side * side] {
                let [x, y, z] = vertex.position;
                assert!(
                    (terrain.height(x, z) - y).abs() < 1e-5,
                    "grid vertices sit on samples"
                );
            }
        }
        // Along the edge shared with chunk 2, compare every pair of detail levels.
        let depth = terrain.skirt_depth(chunk).min(terrain.skirt_depth(2));
        let (_, max) = terrain.chunk_rect(chunk);
        let edge = |lod: u32, z: f32| -> f32 {
            let step = terrain.field.spacing().y * (1 << lod) as f32;
            let (min, _) = terrain.chunk_rect(chunk);
            let t = (z - min.y) / step;
            let (a, b) = (t.floor(), (t.floor() + 1.0).min(16.0 / (1 << lod) as f32));
            let ha = terrain.height(max.x, min.y + a * step);
            let hb = terrain.height(max.x, min.y + b * step);
            ha + (hb - ha) * (t - a)
        };
        for a in 0..4 {
            for b in 0..4 {
                for step in 0..=32 {
                    let z = step as f32 * 0.25;
                    assert!((edge(a, z) - edge(b, z)).abs() <= depth);
                }
            }
        }
    }

    #[test]
    fn lod_selection_uses_distance_with_hysteresis() {
        assert_eq!(select_lod(5.0, 0, 4), 0);
        assert_eq!(select_lod(23.0, 0, 4), 1);
        assert_eq!(
            select_lod(21.0, 1, 4),
            1,
            "stays coarse inside the return band"
        );
        assert_eq!(select_lod(19.0, 1, 4), 0);
        assert_eq!(select_lod(60.0, 0, 4), 2);
        assert_eq!(select_lod(500.0, 0, 4), 3);
        assert_eq!(
            select_lod(500.0, 0, 2),
            1,
            "never exceeds the available levels"
        );
        assert_eq!(select_lod(41.0, 2, 4), 2);
        assert_eq!(select_lod(39.0, 2, 4), 1);
    }

    #[test]
    fn parallel_chunks_keep_lod_indices() {
        let terrain = Terrain::new(bumpy([129, 65], 32.0), 8, 4, 9);
        let asset = terrain
            .build_asset(&[], "Terrain", Material::default())
            .unwrap();
        let mut scene = Scene::empty();
        for chunk in 0..terrain.chunk_count() {
            let part = terrain.part(chunk, 0);
            let vertex = &asset.parts[part as usize].mesh.vertices[0];
            assert_eq!(
                Vec2::new(vertex.position[0], vertex.position[2]),
                terrain.chunk_rect(chunk).0
            );
            scene.entities.push(crate::scene::Entity {
                id: chunk + 1,
                mesh: Some(MeshKind::Imported { asset: 9, part }),
                ..Default::default()
            });
        }
        scene.terrain = Some(Arc::new(terrain));
        update_lods(&mut scene, Vec3::splat(500.0));
        for (i, e) in scene.entities.iter().enumerate() {
            assert_eq!(
                e.mesh,
                Some(MeshKind::Imported {
                    asset: 9,
                    part: i as u32 * 4 + 3
                })
            );
        }
    }

    #[test]
    fn update_lods_switches_chunk_entities_by_camera_distance() {
        let mut scene = Scene::empty();
        let mut terrain = terrain();
        terrain.asset = 5;
        scene.terrain = Some(Arc::new(terrain.clone()));
        for chunk in 0..terrain.chunk_count() {
            scene.entities.push(crate::scene::Entity {
                id: chunk + 1,
                name: format!("Chunk {chunk}"),
                mesh: Some(MeshKind::Imported {
                    asset: 5,
                    part: terrain.part(chunk, 0),
                }),
                ..Default::default()
            });
        }
        update_lods(&mut scene, Vec3::new(14.0, 3.0, 8.0));
        assert!(scene.entities.iter().all(|entity| matches!(
            entity.mesh,
            Some(MeshKind::Imported { part, .. }) if part % 4 == 0
        )));
        update_lods(&mut scene, Vec3::new(-150.0, 5.0, 2.0));
        assert!(scene.entities.iter().all(|entity| matches!(
            entity.mesh,
            Some(MeshKind::Imported { part, .. }) if part % 4 == 3
        )));
    }

    #[test]
    fn layer_rules_blend_by_slope_height_and_paint() {
        let mut terrain = terrain();
        let trail = terrain.add_paint("Trail", |p| f32::from(p.x < 4.0));
        terrain.layers = vec![
            SurfaceLayer::base("Moss", 0),
            SurfaceLayer {
                paint: Some(trail),
                ..SurfaceLayer::base("Trail", 1)
            },
            SurfaceLayer {
                slope: Some([30.0, 90.0]),
                blend: 5.0,
                ..SurfaceLayer::base("Cliff", 1)
            },
            SurfaceLayer {
                height: Some([10.0, 20.0]),
                blend: 0.5,
                ..SurfaceLayer::base("Peak", 1)
            },
        ];
        let flat = terrain.weights(0.0, Vec3::Y, &[1.0], Vec2::ZERO, false);
        assert_eq!(&flat[..4], &[1.0, 1.0, 0.0, 0.0]);
        let steep = Vec3::new(1.0, 1.0, 0.0).normalize();
        let cliff = terrain.weights(11.0, steep, &[0.0], Vec2::ZERO, false);
        assert_eq!(&cliff[..4], &[1.0, 0.0, 1.0, 1.0]);
        let broken = terrain.weights(0.0, Vec3::Y, &[0.5], Vec2::new(3.0, 1.0), true);
        assert!((0.0..=1.0).contains(&broken[1]));
        let normals = terrain.field.normal_grid();
        assert!(terrain.mixed_chunk(0, &normals));
        assert_eq!(terrain.paint_weight(trail, 1.0, 1.0), 1.0);
        assert_eq!(terrain.paint_weight(trail, 20.0, 1.0), 0.0);
    }

    #[test]
    fn validation_rejects_inconsistent_terrain() {
        let mut terrain = terrain();
        assert!(terrain.validate(Some(32)).is_ok());
        assert!(terrain.validate(Some(31)).is_err());
        assert!(terrain.validate(None).is_err());
        terrain.chunk_cells = 12;
        assert!(terrain.validate(Some(32)).is_err());
        let mut terrain = self::terrain();
        terrain.field.heights[3] = f32::NAN;
        assert!(terrain.validate(Some(32)).is_err());
        let mut terrain = self::terrain();
        terrain.paint.push(PaintChannel {
            name: "Short".into(),
            weights: vec![0; 3],
        });
        assert!(terrain.validate(Some(32)).is_err());
    }

    #[test]
    fn bakes_a_page_only_where_layers_mix() -> Result<()> {
        let mut terrain = terrain();
        terrain.bake_density = 8.0;
        let trail = terrain.add_paint("Trail", |p| f32::from(p.x < 3.0));
        terrain.layers = vec![
            SurfaceLayer::base("Moss", 0),
            SurfaceLayer {
                paint: Some(trail),
                breakup: 0.5,
                ..SurfaceLayer::base("Trail", 1)
            },
        ];
        let texture = |color: [u8; 4]| -> Result<LayerTexture> {
            let image = RgbaImage::from_pixel(8, 8, image::Rgba(color));
            let encoded = encode_jpeg(&image::DynamicImage::ImageRgba8(image.clone()).to_rgb8())?;
            Ok(LayerTexture {
                maps: SurfaceMaps {
                    base_color: Some(encoded),
                    ..SurfaceMaps::default()
                },
                color: image.clone(),
                normal: image.clone(),
                rough_ao: image,
                tile: 2.0,
            })
        };
        let textures = [texture([40, 120, 40, 255])?, texture([120, 80, 40, 255])?];
        let asset = terrain.build_asset(&textures, "Test ground", Material::default())?;
        assert_eq!(asset.parts.len(), 32);
        let paged = &asset.parts[0].maps.base_color;
        assert!(!Arc::ptr_eq(
            paged.as_ref().unwrap(),
            textures[0].maps.base_color.as_ref().unwrap()
        ));
        let far = &asset.parts[terrain.part(3, 0) as usize].maps.base_color;
        assert!(Arc::ptr_eq(
            far.as_ref().unwrap(),
            textures[0].maps.base_color.as_ref().unwrap()
        ));
        let page = paged.as_ref().unwrap().decode()?;
        assert_eq!(page.width(), 64);
        let left = page.get_pixel(2, 30).0;
        let right = page.get_pixel(60, 30).0;
        assert!(left[0] > right[0] + 40, "trail texels use the trail layer");
        Ok(())
    }
}
