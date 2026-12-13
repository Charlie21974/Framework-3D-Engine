//! Procedural vegetation on terrain: GPU grass blades, wind-swayed ferns, flowers and bushes,
//! the grass interaction field, and the terrain editing tools.
//!
//! GPU placement is shared by procedural vertices and model instance compaction.

pub mod gpu;
mod models;
pub mod noise;
pub mod tool;

#[cfg(test)]
use crate::visibility::Bounds;
use eframe::egui::{self, RichText, Ui};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::{scene::Scene, terrain::Terrain};

/// Interactors uploaded per frame; extra ones are ignored.
pub const MAX_INTERACTORS: usize = 16;
/// Scatter layers per terrain (one mask channel each, after grass).
pub const MAX_SCATTER: usize = 3;
/// The tile index and instance index share `first_instance`: 16 bits each.
pub const MAX_TILE_INSTANCES: u32 = 65_535;
/// Grass tiles are this many meters on a side.
pub const GRASS_TILE: f32 = 4.0;
/// Scatter tiles are this many meters on a side.
pub const SCATTER_TILE: f32 = 8.0;

/// Where a vegetation layer grows. The mask is evaluated per heightfield sample on the CPU and
/// sampled per instance on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Placement {
    /// Instances per square meter where the mask is 1.
    pub density: f32,
    /// Allowed slope band in degrees.
    pub slope: [f32; 2],
    /// Softening of the slope band edges in degrees.
    pub slope_blend: f32,
    /// Allowed height band in meters.
    pub height: [f32; 2],
    /// Softening of the height band edges in meters.
    pub height_blend: f32,
    /// Paint channel that must be present.
    pub include: Option<usize>,
    /// Paint channel that removes instances.
    pub exclude: Option<usize>,
    /// 0..1 patchiness from low-frequency noise.
    pub clumping: f32,
    /// Patch size in meters.
    pub clump_scale: f32,
    pub seed: u32,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            density: 1.0,
            slope: [0.0, 38.0],
            slope_blend: 6.0,
            height: [-1000.0, 1000.0],
            height_blend: 1.0,
            include: None,
            exclude: None,
            clumping: 0.0,
            clump_scale: 6.0,
            seed: 1,
        }
    }
}

impl Placement {
    /// Coverage 0..1 at a point with the given height, slope and paint weights.
    pub fn mask(&self, height: f32, slope_degrees: f32, paint: &[f32], point: Vec2) -> f32 {
        let band = |value: f32, [low, high]: [f32; 2], blend: f32| {
            let blend = blend.max(1e-4);
            noise::smoothstep(low - blend, low, value)
                * (1.0 - noise::smoothstep(high, high + blend, value))
        };
        let mut mask = band(slope_degrees, self.slope, self.slope_blend)
            * band(height, self.height, self.height_blend);
        if let Some(channel) = self.include {
            mask *= paint.get(channel).copied().unwrap_or(0.0);
        }
        if let Some(channel) = self.exclude {
            mask *= 1.0 - paint.get(channel).copied().unwrap_or(0.0);
        }
        if self.clumping > 0.0 {
            let patch = noise::fbm(point / self.clump_scale.max(0.1), self.seed, 3, 2.1, 0.5);
            mask *= 1.0 + (noise::smoothstep(0.38, 0.62, patch) - 1.0) * self.clumping.min(1.0);
        }
        mask.clamp(0.0, 1.0)
    }

    fn validate(&self, paint_channels: usize) -> Result<(), String> {
        let finite = [
            self.density,
            self.slope_blend,
            self.height_blend,
            self.clumping,
            self.clump_scale,
        ]
        .into_iter()
        .chain(self.slope)
        .chain(self.height)
        .all(f32::is_finite);
        if !finite
            || !(0.0..=4000.0).contains(&self.density)
            || self
                .include
                .is_some_and(|channel| channel >= paint_channels)
            || self
                .exclude
                .is_some_and(|channel| channel >= paint_channels)
        {
            return Err("Invalid vegetation placement".into());
        }
        Ok(())
    }
}

/// Look of the grass blades.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GrassStyle {
    pub placement: Placement,
    /// Blade height range in meters.
    pub height: [f32; 2],
    /// Blade width at the root in meters.
    pub width: f32,
    /// Resistance to wind; 1 is a soft meadow grass.
    pub stiffness: f32,
    /// 0..1 resting lean away from vertical.
    pub lean: f32,
    /// Linear colors at the root and the tip.
    pub base_color: [f32; 3],
    pub tip_color: [f32; 3],
    /// Linear color of dry patches and their 0..1 coverage.
    pub dry_color: [f32; 3],
    pub dry_amount: f32,
}

impl Default for GrassStyle {
    fn default() -> Self {
        Self {
            placement: Placement {
                density: 260.0,
                ..Placement::default()
            },
            height: [0.16, 0.42],
            width: 0.010,
            stiffness: 1.0,
            lean: 0.35,
            base_color: [0.035, 0.060, 0.016],
            tip_color: [0.20, 0.27, 0.075],
            dry_color: [0.28, 0.22, 0.10],
            dry_amount: 0.25,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScatterKind {
    Fern,
    Flower,
    Bush,
}

impl ScatterKind {
    pub const ALL: [Self; 3] = [Self::Fern, Self::Flower, Self::Bush];

    pub fn label(self) -> &'static str {
        match self {
            Self::Fern => "Fern",
            Self::Flower => "Flower",
            Self::Bush => "Bush",
        }
    }

    /// Vertices of one full-detail instance; must match `grass.wgsl`.
    pub fn vertex_count(self) -> u32 {
        match self {
            Self::Fern => FERN_FRONDS * FERN_SEGMENTS * 6,
            Self::Flower => FLOWER_STEM_SEGMENTS * 6 + 12,
            Self::Bush => BUSH_CARDS * 6,
        }
    }

    /// Vertices drawn at reduced detail: fewer fronds or cards.
    pub fn reduced_vertex_count(self) -> u32 {
        match self {
            Self::Fern => (FERN_FRONDS - 2) * FERN_SEGMENTS * 6,
            Self::Flower => self.vertex_count(),
            Self::Bush => BUSH_CARDS / 2 * 6,
        }
    }

    pub fn index(self) -> u32 {
        match self {
            Self::Fern => 0,
            Self::Flower => 1,
            Self::Bush => 2,
        }
    }
}

const FERN_FRONDS: u32 = 7;
const FERN_SEGMENTS: u32 = 8;
const FLOWER_STEM_SEGMENTS: u32 = 4;
const BUSH_CARDS: u32 = 32;

/// Ferns, flowers or bushes scattered over the terrain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScatterLayer {
    pub name: String,
    pub kind: ScatterKind,
    #[serde(default)]
    pub placement: Placement,
    /// Uniform scale range.
    pub scale: [f32; 2],
    /// None selects kind defaults. An explicit empty list forces procedural scatter.
    #[serde(default)]
    pub models: Option<Vec<String>>,
    #[serde(default = "white")]
    pub tint: [f32; 3],
    /// Linear base color.
    pub color: [f32; 3],
    /// Resistance to wind.
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
}

fn white() -> [f32; 3] {
    [1.; 3]
}

pub fn default_models(kind: ScatterKind) -> &'static [&'static str] {
    match kind {
        ScatterKind::Fern => &["fern_02"],
        ScatterKind::Flower => &[
            "flower_empodium",
            "flower_ursinia",
            "periwinkle_plant",
            "flower_gazania",
            "dandelion_01",
        ],
        ScatterKind::Bush => &["shrub_02", "shrub_03", "wild_rooibos_bush"],
    }
}

/// Installed single-atlas plants supported by the scatter loader.
pub fn plant_model_ids() -> Vec<&'static str> {
    crate::library::installed()
        .into_iter()
        .flat_map(|lib| lib.entries())
        .filter(|entry| models::supported(entry))
        .map(|entry| entry.id.as_str())
        .collect()
}

fn default_stiffness() -> f32 {
    1.5
}

impl ScatterLayer {
    pub fn new(name: &str, kind: ScatterKind) -> Self {
        let (density, scale, color) = match kind {
            ScatterKind::Fern => (0.25, [0.7, 1.15], [0.075, 0.13, 0.035]),
            ScatterKind::Flower => (1.5, [0.8, 1.2], [0.85, 0.82, 0.70]),
            ScatterKind::Bush => (0.06, [0.7, 1.3], [0.05, 0.085, 0.03]),
        };
        Self {
            name: name.into(),
            kind,
            placement: Placement {
                density,
                seed: 7 + kind.index() * 31,
                ..Placement::default()
            },
            scale,
            models: None,
            tint: white(),
            color,
            stiffness: default_stiffness(),
        }
    }
}

/// Vegetation stored with the terrain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Vegetation {
    pub grass: Option<GrassStyle>,
    pub scatter: Vec<ScatterLayer>,
}

impl Vegetation {
    pub fn validate(&self, paint_channels: usize) -> Result<(), String> {
        if let Some(grass) = &self.grass {
            grass.placement.validate(paint_channels)?;
            let colors = [grass.base_color, grass.tip_color, grass.dry_color];
            if !(0.01..=3.0).contains(&grass.height[0])
                || !(grass.height[0]..=3.0).contains(&grass.height[1])
                || !(0.001..=0.1).contains(&grass.width)
                || !(0.05..=20.0).contains(&grass.stiffness)
                || !(0.0..=1.0).contains(&grass.lean)
                || !(0.0..=1.0).contains(&grass.dry_amount)
                || !colors
                    .iter()
                    .flatten()
                    .all(|value| (0.0..=1.0).contains(value))
            {
                return Err("Invalid grass settings".into());
            }
        }
        if self.scatter.len() > MAX_SCATTER {
            return Err(format!(
                "At most {MAX_SCATTER} scatter layers are supported"
            ));
        }
        for layer in &self.scatter {
            layer.placement.validate(paint_channels)?;
            if layer.models.as_ref().is_some_and(|ids| {
                ids.len() > 8
                    || ids.iter().any(|id| {
                        id.is_empty()
                            || !id
                                .bytes()
                                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                    })
            }) || !layer.tint.iter().all(|v| v.is_finite() && *v >= 0.)
                || !(0.05..=10.0).contains(&layer.scale[0])
                || !(layer.scale[0]..=10.0).contains(&layer.scale[1])
                || !(0.05..=20.0).contains(&layer.stiffness)
                || !layer.color.iter().all(|value| (0.0..=1.0).contains(value))
            {
                return Err(format!("Invalid scatter layer {}", layer.name));
            }
        }
        Ok(())
    }

    /// Expected instances per square metre before view-dependent thinning.
    /// Match the GPU's bilinear sampling of quantized mask texels without baking the field.
    pub fn density_at(&self, terrain: &Terrain, x: f32, z: f32, kind: ScatterKind) -> f32 {
        let field = &terrain.field;
        let local = Vec2::new(x, z) - field.origin;
        if local.min_element() < 0.0 || local.cmpgt(field.size).any() {
            return 0.0;
        }
        let width = field.resolution[0];
        self.scatter
            .iter()
            .take(MAX_SCATTER)
            .filter(|layer| layer.kind == kind && layer.placement.density > 0.0)
            .map(|layer| {
                // Remap the two referenced channels to a stack buffer for the fixed-step path.
                let mut placement = layer.placement;
                let channels = [placement.include, placement.exclude];
                placement.include = placement.include.map(|_| 0);
                placement.exclude = placement.exclude.map(|_| 1);
                placement.density
                    * field.interpolate(x, z, |i| {
                        let (col, row) = (i as u32 % width, i as u32 / width);
                        let slope = field
                            .sample_normal(col, row)
                            .y
                            .clamp(-1.0, 1.0)
                            .acos()
                            .to_degrees();
                        let paint = channels.map(|channel| {
                            channel
                                .and_then(|id| terrain.paint.get(id))
                                .map_or(0.0, |channel| f32::from(channel.weights[i]) / 255.0)
                        });
                        let mask = placement.mask(
                            field.heights[i],
                            slope,
                            &paint,
                            field.position(col, row),
                        );
                        (mask * 255.0).round() / 255.0
                    })
            })
            .sum()
    }

    /// Per-sample masks: grass in red, scatter layers in green, blue and alpha.
    pub fn masks(&self, terrain: &Terrain) -> Vec<[u8; 4]> {
        let field = &terrain.field;
        let mut paint = vec![0.0; terrain.paint.len()];
        let mut masks = Vec::with_capacity(field.heights.len());
        for row in 0..field.resolution[1] {
            for column in 0..field.resolution[0] {
                let index = field.index(column, row);
                for (value, channel) in paint.iter_mut().zip(&terrain.paint) {
                    *value = f32::from(channel.weights[index]) / 255.0;
                }
                let height = field.heights[index];
                let slope = field
                    .sample_normal(column, row)
                    .y
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                let point = field.position(column, row);
                let byte = |placement: &Placement| {
                    (placement.mask(height, slope, &paint, point) * 255.0).round() as u8
                };
                let mut mask = [0; 4];
                if let Some(grass) = &self.grass {
                    mask[0] = byte(&grass.placement);
                }
                for (slot, layer) in mask[1..].iter_mut().zip(&self.scatter) {
                    *slot = byte(&layer.placement);
                }
                masks.push(mask);
            }
        }
        masks
    }
}

/// Runtime quality, not saved with the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VegetationSettings {
    pub enabled: bool,
    /// Multiplier for every layer's density.
    pub density: f32,
    /// Full density within this many meters of the eye.
    pub near: f32,
    /// Grass ends here.
    pub grass_distance: f32,
    /// Ferns, flowers and bushes end here.
    pub scatter_distance: f32,
    pub plant_shadow_distance: f32,
    pub plant_triangles: u32,
    /// Blade segments for the nearest tiles.
    pub segments: u32,
    /// Interaction field resolution; 0 disables interaction.
    pub field_size: u32,
    /// Meters covered by the interaction field.
    pub field_extent: f32,
    /// Seconds for a flattened blade to recover half way.
    pub recovery_half_life: f32,
}

impl Default for VegetationSettings {
    fn default() -> Self {
        Self::for_tier(3)
    }
}

impl VegetationSettings {
    /// Quality tiers 0 (lowest) to 4 (highest).
    pub fn for_tier(tier: u8) -> Self {
        let tier = tier.min(4);
        let pick = |values: [f32; 5]| values[usize::from(tier)];
        Self {
            enabled: true,
            density: pick([0.25, 0.45, 0.7, 1.0, 1.35]),
            near: pick([3.0, 4.5, 6.0, 8.0, 10.0]),
            grass_distance: pick([18.0, 26.0, 34.0, 44.0, 60.0]),
            scatter_distance: pick([25.0, 32.0, 40.0, 50.0, 70.0]),
            plant_shadow_distance: pick([0., 8., 12., 18., 25.]),
            plant_triangles: [150_000, 400_000, 900_000, 1_800_000, 3_600_000][usize::from(tier)],
            segments: [2, 3, 4, 5, 6][usize::from(tier)],
            field_size: [0, 128, 256, 256, 512][usize::from(tier)],
            field_extent: pick([24.0, 24.0, 32.0, 32.0, 48.0]),
            recovery_half_life: 1.5,
        }
    }
}

/// Fraction of a layer's instances kept at `distance`; the GPU evaluates the same curve per
/// instance, so a tile's count only needs to use its nearest point.
pub fn keep(distance: f32, near: f32, far: f32) -> f32 {
    let near = near.max(0.1);
    let falloff = (near / distance.max(near)).powf(1.5);
    falloff * (1.0 - noise::smoothstep(far * 0.75, far, distance))
}

/// Width multiplier that preserves coverage as instances thin out.
#[cfg(test)]
pub fn widen(distance: f32, near: f32) -> f32 {
    let near = near.max(0.1);
    (distance.max(near) / near).powf(0.75).min(3.0)
}

/// A region that flattens grass: a capsule from `start` to `end`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interactor {
    pub start: Vec3,
    pub end: Vec3,
    pub radius: f32,
    /// 0..1 push strength.
    pub strength: f32,
}

/// Meters beyond an interactor's radius over which its push fades out.
#[cfg(test)]
pub const INTERACTOR_REACH: f32 = 0.3;

impl Interactor {
    pub fn sphere(center: Vec3, radius: f32) -> Self {
        Self::capsule(center, center, radius)
    }

    pub fn capsule(start: Vec3, end: Vec3, radius: f32) -> Self {
        Self {
            start,
            end,
            radius: radius.max(0.01),
            strength: 1.0,
        }
    }

    /// A capsule lying in the bottom of the box along its longer horizontal side.
    #[cfg(test)]
    pub fn from_bounds(bounds: Bounds) -> Self {
        let size = bounds.max - bounds.min;
        let center = bounds.center();
        let radius = (size.x.min(size.z) * 0.5).clamp(0.05, 4.0);
        let y = bounds.min.y + radius.min(size.y * 0.5);
        let (start, end) = if size.x >= size.z {
            let half = (size.x * 0.5 - radius).max(0.0);
            (
                Vec3::new(center.x - half, y, center.z),
                Vec3::new(center.x + half, y, center.z),
            )
        } else {
            let half = (size.z * 0.5 - radius).max(0.0);
            (
                Vec3::new(center.x, y, center.z - half),
                Vec3::new(center.x, y, center.z + half),
            )
        };
        Self::capsule(start, end, radius)
    }

    /// Horizontal tip displacement, as a fraction of blade height, for grass rooted below `point`.
    /// Mirrors `interactor_push` in `grass.wgsl`.
    #[cfg(test)]
    pub fn push(&self, point: Vec3) -> Vec2 {
        let axis = self.end - self.start;
        let t = if axis.length_squared() > 1e-8 {
            ((point - self.start).dot(axis) / axis.length_squared()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let offset = point - (self.start + axis * t);
        let distance = offset.length();
        let amount = ((self.radius + INTERACTOR_REACH - distance) / INTERACTOR_REACH)
            .clamp(0.0, 1.0)
            * self.strength.clamp(0.0, 1.0);
        let flat = Vec2::new(offset.x, offset.z);
        let direction = if flat.length_squared() > 1e-8 {
            flat.normalize()
        } else {
            Vec2::X
        };
        direction * amount
    }
}

/// Critically damped spring constant for a recovery half-life in seconds.
pub fn spring_omega(half_life: f32) -> f32 {
    // (1 + w t) e^(-w t) = 1/2 at w t = 1.678.
    1.678 / half_life.max(1e-3)
}

/// Exact critically damped step toward zero. Mirrors `field_cs`.
#[cfg(test)]
pub fn spring_step(offset: Vec2, velocity: Vec2, omega: f32, dt: f32) -> (Vec2, Vec2) {
    let decay = (-omega * dt).exp();
    let j = velocity + offset * omega;
    (
        (offset + j * dt) * decay,
        (velocity - j * omega * dt) * decay,
    )
}

/// Pushes an offset at least `push` far along the push direction and holds it there.
#[cfg(test)]
pub fn stamp(offset: Vec2, velocity: Vec2, push: Vec2) -> (Vec2, Vec2) {
    let amount = push.length();
    if amount <= 1e-4 {
        return (offset, velocity);
    }
    let direction = push / amount;
    let along = offset.dot(direction);
    if along >= amount {
        return (offset, velocity);
    }
    (offset + direction * (amount - along), Vec2::ZERO)
}

/// The interaction field's world window: texel-snapped so scrolling never resamples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldWindow {
    pub origin: Vec2,
    pub texel: f32,
    pub size: u32,
}

impl FieldWindow {
    pub fn centered(focus: Vec2, extent: f32, size: u32) -> Self {
        let size = size.max(1);
        let texel = extent.max(1.0) / size as f32;
        let corner = focus - Vec2::splat(extent.max(1.0) * 0.5);
        Self {
            origin: (corner / texel).floor() * texel,
            texel,
            size,
        }
    }

    /// Texel offset from this window to `previous`: texel `p` here was `p + offset` there.
    pub fn scroll_from(&self, previous: &Self) -> [i32; 2] {
        if previous.size != self.size || (previous.texel - self.texel).abs() > 1e-6 {
            return [i32::MAX / 2; 2];
        }
        let shift = ((self.origin - previous.origin) / self.texel).round();
        [shift.x as i32, shift.y as i32]
    }

    #[cfg(test)]
    pub fn texel_center(&self, x: u32, y: u32) -> Vec2 {
        self.origin + (Vec2::new(x as f32, y as f32) + 0.5) * self.texel
    }
}

/// Everything the renderer needs from the app for vegetation this frame.
#[derive(Clone, Copy)]
pub struct VegetationFrame<'a> {
    pub settings: VegetationSettings,
    /// Scene clock in seconds; wind is a function of it.
    pub time: f32,
    /// Seconds since the previous frame, for the interaction field.
    pub delta: f32,
    /// Center of the interaction field, usually the camera target.
    pub focus: Vec3,
    pub interactors: &'a [Interactor],
}

impl VegetationFrame<'_> {
    pub fn disabled() -> VegetationFrame<'static> {
        VegetationFrame {
            settings: VegetationSettings {
                enabled: false,
                ..VegetationSettings::default()
            },
            time: 0.0,
            delta: 0.0,
            focus: Vec3::ZERO,
            interactors: &[],
        }
    }
}

/// Read the newest footprint list after physics has updated the world.
#[derive(Clone, Default)]
pub struct PhysicsFeed(pub std::rc::Rc<std::cell::RefCell<Vec<Interactor>>>);

impl crate::runtime::System for PhysicsFeed {
    fn name(&self) -> &'static str {
        "Vegetation"
    }
    fn start(&mut self, _: &mut crate::runtime::Frame<'_>) -> Result<(), String> {
        self.0.borrow_mut().clear();
        Ok(())
    }
    fn stop(&mut self) {
        self.0.borrow_mut().clear();
    }
    fn update(&mut self, frame: &mut crate::runtime::Frame<'_>) {
        let mut out = self.0.borrow_mut();
        out.clear();
        if let Some(rows) = frame.events.iter().rev().find_map(|event| match event {
            crate::runtime::Event::Custom { name, data, .. }
                if name == crate::physics::INTERACTORS_EVENT =>
            {
                data.as_array()
            }
            _ => None,
        }) {
            for row in rows {
                if let Ok([x, y, z, r]) = <[f32; 4]>::deserialize(row)
                    && r > 0.0
                {
                    out.push(Interactor::sphere(Vec3::new(x, y, z), r));
                }
            }
        }
    }
}

/// Terrain panel section for the scene's vegetation layers. Returns whether anything changed.
pub fn scene_vegetation_ui(ui: &mut Ui, scene: &mut Scene) -> bool {
    let Some(terrain) = &mut scene.terrain else {
        return false;
    };
    let mut vegetation = terrain.vegetation.clone();
    let channels: Vec<String> = terrain.paint.iter().map(|c| c.name.clone()).collect();
    let mut changed = false;
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Vegetation").size(14.0).strong())
        .id_salt("vegetation_layers")
        .show(ui, |ui| {
            let mut has_grass = vegetation.grass.is_some();
            if ui.checkbox(&mut has_grass, "Grass").changed() {
                vegetation.grass = has_grass.then(GrassStyle::default);
            }
            if let Some(grass) = &mut vegetation.grass {
                ui.push_id("grass", |ui| {
                    placement_ui(ui, &mut grass.placement, &channels, 1000.0);
                    tool::slider(ui, "Min height", &mut grass.height[0], 0.02..=1.5, " m");
                    tool::slider(ui, "Max height", &mut grass.height[1], 0.02..=1.5, " m");
                    grass.height[1] = grass.height[1].max(grass.height[0]);
                    tool::slider(ui, "Width", &mut grass.width, 0.002..=0.04, " m");
                    tool::slider(ui, "Stiffness", &mut grass.stiffness, 0.2..=6.0, "");
                    tool::slider(ui, "Dry patches", &mut grass.dry_amount, 0.0..=1.0, "");
                    color_row(ui, "Root", &mut grass.base_color);
                    color_row(ui, "Tip", &mut grass.tip_color);
                });
            }
            let mut remove = None;
            let plants = if vegetation.scatter.is_empty() {
                Vec::new()
            } else {
                plant_model_ids()
            };
            for (index, layer) in vegetation.scatter.iter_mut().enumerate() {
                ui.push_id(("scatter", index), |ui| {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&layer.name).strong());
                        if ui.small_button("Remove").clicked() {
                            remove = Some(index);
                        }
                    });
                    placement_ui(ui, &mut layer.placement, &channels, 20.0);
                    tool::slider(ui, "Min scale", &mut layer.scale[0], 0.2..=3.0, "");
                    tool::slider(ui, "Max scale", &mut layer.scale[1], 0.2..=3.0, "");
                    layer.scale[1] = layer.scale[1].max(layer.scale[0]);
                    plants_ui(ui, layer, &plants);
                });
            }
            if let Some(index) = remove {
                vegetation.scatter.remove(index);
            }
            if vegetation.scatter.len() < MAX_SCATTER {
                ui.horizontal(|ui| {
                    for kind in ScatterKind::ALL {
                        if ui.button(format!("+ {}", kind.label())).clicked() {
                            let exclude = default_exclude(&vegetation, channels.len());
                            let mut layer = ScatterLayer::new(&format!("{}s", kind.label()), kind);
                            layer.placement.exclude = exclude;
                            vegetation.scatter.push(layer);
                        }
                    }
                });
            }
        });
    if vegetation != terrain.vegetation && vegetation.validate(channels.len()).is_ok() {
        std::sync::Arc::make_mut(terrain).vegetation = vegetation;
        changed = true;
    }
    changed
}

/// Paint channel a new scatter layer avoids, so the brush that clears grass (the Path
/// channel in a new terrain) also clears ferns, flowers and bushes.
pub fn default_exclude(vegetation: &Vegetation, channels: usize) -> Option<usize> {
    vegetation
        .grass
        .and_then(|grass| grass.placement.exclude)
        .or_else(|| {
            vegetation
                .scatter
                .iter()
                .find_map(|layer| layer.placement.exclude)
        })
        .or((channels > 0).then_some(0))
        .filter(|&channel| channel < channels)
}

fn placement_ui(ui: &mut Ui, placement: &mut Placement, channels: &[String], max_density: f32) {
    tool::slider(
        ui,
        "Density",
        &mut placement.density,
        0.0..=max_density,
        " /m²",
    );
    tool::slider(ui, "Max slope", &mut placement.slope[1], 0.0..=90.0, "°");
    tool::slider(ui, "Clumping", &mut placement.clumping, 0.0..=1.0, "");
    for (label, slot) in [
        ("Only on", &mut placement.include),
        ("Not on", &mut placement.exclude),
    ] {
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).size(12.0).weak());
            let current = slot
                .and_then(|channel| channels.get(channel))
                .map_or("Nothing", String::as_str);
            egui::ComboBox::from_id_salt(label)
                .selected_text(current)
                .show_ui(ui, |ui| {
                    ui.selectable_value(slot, None, "Nothing");
                    for (index, name) in channels.iter().enumerate() {
                        ui.selectable_value(slot, Some(index), name);
                    }
                });
        });
    }
}

/// Most plant models one layer may list (matches `Vegetation::validate`).
const MAX_LAYER_MODELS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
enum PlantMode {
    Default,
    Custom,
    Procedural,
}

impl PlantMode {
    fn of(models: &Option<Vec<String>>) -> Self {
        match models {
            None => Self::Default,
            Some(ids) if ids.is_empty() => Self::Procedural,
            Some(_) => Self::Custom,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Default => "Default models",
            Self::Custom => "Custom models",
            Self::Procedural => "Procedural shapes",
        }
    }
}

/// Custom seeds its list from the kind's default models.
fn set_plant_mode(layer: &mut ScatterLayer, mode: PlantMode) {
    layer.models = match mode {
        PlantMode::Default => None,
        PlantMode::Custom => Some(
            default_models(layer.kind)
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
        ),
        PlantMode::Procedural => Some(Vec::new()),
    };
}

/// The plant source for one scatter layer: mode, model list and Tint or Color. A custom list
/// always keeps at least one model; clearing it means choosing another mode explicitly.
fn plants_ui(ui: &mut Ui, layer: &mut ScatterLayer, available: &[&'static str]) {
    let mode = PlantMode::of(&layer.models);
    let mut chosen = mode;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Plants").size(12.0).weak());
        egui::ComboBox::from_id_salt("plant_mode")
            .selected_text(mode.label())
            .show_ui(ui, |ui| {
                for option in [PlantMode::Default, PlantMode::Custom, PlantMode::Procedural] {
                    ui.selectable_value(&mut chosen, option, option.label());
                }
            });
    });
    if chosen != mode {
        set_plant_mode(layer, chosen);
    }
    match PlantMode::of(&layer.models) {
        PlantMode::Default => {
            ui.label(
                RichText::new(default_models(layer.kind).join(", "))
                    .size(11.0)
                    .weak(),
            );
        }
        PlantMode::Custom => {
            if let Some(ids) = &mut layer.models {
                let mut remove = None;
                let single = ids.len() == 1;
                ui.horizontal_wrapped(|ui| {
                    for (index, id) in ids.iter().enumerate() {
                        ui.label(RichText::new(id).size(12.0));
                        let button = ui.add_enabled(!single, egui::Button::new("x").small());
                        if button.clicked() {
                            remove = Some(index);
                        }
                        button
                            .on_hover_text("Remove this model")
                            .on_disabled_hover_text(
                                "A custom list keeps one model; pick Default models or Procedural shapes instead",
                            );
                    }
                });
                if let Some(index) = remove {
                    ids.remove(index);
                }
                let full = ids.len() >= MAX_LAYER_MODELS;
                let mut add = None;
                ui.add_enabled_ui(!full, |ui| {
                    egui::ComboBox::from_id_salt("add_plant")
                        .selected_text("Add plant")
                        .show_ui(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .max_height(240.0)
                                .show(ui, |ui| {
                                    for id in
                                        available.iter().filter(|id| !ids.iter().any(|c| c == *id))
                                    {
                                        if ui.selectable_label(false, *id).clicked() {
                                            add = Some((*id).to_owned());
                                        }
                                    }
                                });
                        })
                        .response
                        .on_disabled_hover_text("Up to 8 models per layer");
                });
                if let Some(id) = add {
                    ids.push(id);
                }
            }
        }
        PlantMode::Procedural => {}
    }
    if available.is_empty() {
        ui.label(
            RichText::new("Install the asset library for plant models (see docs/asset-library.md)")
                .size(11.0)
                .weak(),
        );
    }
    if PlantMode::of(&layer.models) == PlantMode::Procedural {
        color_row(ui, "Color", &mut layer.color);
    } else {
        color_row(ui, "Tint", &mut layer.tint);
    }
}

fn color_row(ui: &mut Ui, label: &str, color: &mut [f32; 3]) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).weak());
        ui.color_edit_button_rgb(color);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_scatter_and_procedural_override() {
        let mut layer: ScatterLayer =
            serde_json::from_str(r#"{"kind":"Fern","name":"Old","scale":[1,1],"color":[1,1,1]}"#)
                .unwrap();
        assert_eq!(layer.models, None);
        assert_eq!(layer.tint, white());
        layer.models = Some(vec![]);
        assert_eq!(
            serde_json::from_value::<ScatterLayer>(serde_json::to_value(&layer).unwrap()).unwrap(),
            layer
        );
        let mut veg = Vegetation {
            grass: None,
            scatter: vec![layer],
        };
        for ids in [vec![""; 1], vec!["A"], vec!["../bad"], vec!["fern"; 9]] {
            veg.scatter[0].models = Some(ids.into_iter().map(String::from).collect());
            assert!(veg.validate(0).is_err());
        }
        veg.scatter[0].models = Some(vec!["fern_02".into(); 8]);
        assert!(veg.validate(0).is_ok());
        veg.scatter[0].tint[1] = f32::NAN;
        assert!(veg.validate(0).is_err());
    }

    fn terrain_scene(layers: &[ScatterKind]) -> Scene {
        let field =
            crate::terrain::Heightfield::from_fn([65, 33], Vec2::splat(16.0), Vec2::ZERO, |_| 0.0);
        let mut terrain = Terrain::new(field, 16, 4, 9);
        terrain.vegetation.scatter = layers
            .iter()
            .map(|kind| ScatterLayer::new(kind.label(), *kind))
            .collect();
        let mut scene = Scene::empty();
        scene.terrain = Some(std::sync::Arc::new(terrain));
        scene
    }

    #[test]
    fn density_interpolates_baked_masks_and_sums_only_matching_layers() {
        let mut scene = terrain_scene(&[ScatterKind::Fern, ScatterKind::Bush, ScatterKind::Bush]);
        let terrain = std::sync::Arc::make_mut(scene.terrain.as_mut().unwrap());
        let path = terrain.add_paint("Path", |p| if p.x == 0.0 { 1.0 } else { 0.0 });
        for layer in &mut terrain.vegetation.scatter[1..] {
            layer.placement = Placement {
                density: 0.03,
                exclude: Some(path),
                ..Default::default()
            };
        }
        let vegetation = &terrain.vegetation;
        let query = |x| vegetation.density_at(terrain, x, 0.0, ScatterKind::Bush);
        assert_eq!(query(0.0), 0.0);
        assert!((query(0.125) - 0.03).abs() < 1e-6);
        assert!((query(16.0) - 0.06).abs() < 1e-6);
        assert_eq!(query(16.01), 0.0);
        assert_eq!(
            vegetation.density_at(terrain, 1.0, 0.0, ScatterKind::Flower),
            0.0
        );
    }

    fn run_panel(context: &egui::Context, scene: &mut Scene) -> bool {
        let mut changed = false;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(400.0, 900.0),
            )),
            ..Default::default()
        };
        let _ = context.run(input, |context| {
            egui::CentralPanel::default().show(context, |ui| {
                changed = scene_vegetation_ui(ui, scene);
            });
        });
        changed
    }

    #[test]
    fn plant_picker_is_idle_and_modes_validate() {
        let context = egui::Context::default();
        let mut scene = terrain_scene(&ScatterKind::ALL);
        for _ in 0..3 {
            assert!(!run_panel(&context, &mut scene));
        }
        for kind in ScatterKind::ALL {
            let mut layer = ScatterLayer::new("x", kind);
            assert_eq!(PlantMode::of(&layer.models), PlantMode::Default);
            set_plant_mode(&mut layer, PlantMode::Custom);
            let defaults: Vec<String> =
                default_models(kind).iter().map(|s| s.to_string()).collect();
            assert_eq!(layer.models, Some(defaults));
            assert_eq!(PlantMode::of(&layer.models), PlantMode::Custom);
            set_plant_mode(&mut layer, PlantMode::Procedural);
            assert_eq!(layer.models, Some(vec![]));
            set_plant_mode(&mut layer, PlantMode::Default);
            assert_eq!(layer.models, None);
            for mode in [PlantMode::Custom, PlantMode::Procedural, PlantMode::Default] {
                set_plant_mode(&mut layer, mode);
                let veg = Vegetation {
                    grass: None,
                    scatter: vec![layer.clone()],
                };
                assert!(veg.validate(0).is_ok());
            }
        }
        // Every mode draws without changing the scene.
        let mut scene = terrain_scene(&ScatterKind::ALL);
        {
            let terrain = std::sync::Arc::make_mut(scene.terrain.as_mut().unwrap());
            set_plant_mode(&mut terrain.vegetation.scatter[1], PlantMode::Custom);
            set_plant_mode(&mut terrain.vegetation.scatter[2], PlantMode::Procedural);
        }
        for _ in 0..3 {
            assert!(!run_panel(&context, &mut scene));
        }
    }

    #[test]
    fn tiers_scale_quality_monotonically() {
        let tiers: Vec<_> = (0..=4).map(VegetationSettings::for_tier).collect();
        for pair in tiers.windows(2) {
            assert!(pair[1].density >= pair[0].density);
            assert!(pair[1].grass_distance >= pair[0].grass_distance);
            assert!(pair[1].segments >= pair[0].segments);
            assert!(pair[1].field_size >= pair[0].field_size);
        }
        assert_eq!(VegetationSettings::for_tier(9), tiers[4]);
        assert_eq!(tiers[0].field_size, 0, "the lowest tier skips interaction");
    }

    #[test]
    fn density_keeps_everything_near_and_fades_out_far() {
        assert_eq!(keep(1.0, 8.0, 40.0), 1.0);
        assert_eq!(keep(8.0, 8.0, 40.0), 1.0);
        assert_eq!(keep(40.0, 8.0, 40.0), 0.0);
        let mut previous = 1.0;
        for step in 0..200 {
            let value = keep(step as f32 * 0.25, 8.0, 40.0);
            assert!(value <= previous + 1e-6);
            previous = value;
        }
        // Kept area per meter of distance stays roughly constant past `near`.
        let ring = |d: f32| keep(d, 8.0, 1000.0) * d;
        assert!(ring(16.0) < ring(8.0) && ring(16.0) > ring(8.0) * 0.6);
        assert_eq!(widen(4.0, 8.0), 1.0);
        assert!(widen(32.0, 8.0) > 2.0 && widen(1000.0, 8.0) == 3.0);
    }

    #[test]
    fn spring_recovers_half_way_in_one_half_life_without_overshoot() {
        let half_life = 1.5;
        let omega = spring_omega(half_life);
        let (mut offset, mut velocity) = (Vec2::new(0.8, 0.0), Vec2::ZERO);
        let dt = 1.0 / 60.0;
        let mut time = 0.0;
        while time < half_life - dt * 0.5 {
            (offset, velocity) = spring_step(offset, velocity, omega, dt);
            assert!(offset.x >= 0.0, "critically damped springs never overshoot");
            time += dt;
        }
        assert!((offset.x - 0.4).abs() < 0.01, "{}", offset.x);
        // The step is exact, so frame rate doesn't matter.
        let (coarse, _) = spring_step(Vec2::new(0.8, 0.0), Vec2::ZERO, omega, half_life);
        assert!((coarse.x - 0.4).abs() < 0.01);
    }

    #[test]
    fn stamping_pushes_up_to_the_target_and_holds() {
        let (offset, velocity) = stamp(Vec2::ZERO, Vec2::new(0.3, 0.1), Vec2::new(0.0, 0.7));
        assert_eq!(offset, Vec2::new(0.0, 0.7));
        assert_eq!(velocity, Vec2::ZERO);
        let (offset, _) = stamp(Vec2::new(0.0, 0.9), Vec2::ZERO, Vec2::new(0.0, 0.7));
        assert_eq!(offset, Vec2::new(0.0, 0.9), "a stronger push stays");
        let (offset, _) = stamp(Vec2::new(0.5, 0.0), Vec2::ZERO, Vec2::new(0.0, 0.4));
        assert_eq!(offset, Vec2::new(0.5, 0.4));
    }

    #[test]
    fn interactors_push_away_from_their_axis_and_fade_with_distance() {
        let ball = Interactor::sphere(Vec3::new(2.0, 0.2, 3.0), 0.5);
        let push = ball.push(Vec3::new(2.3, 0.1, 3.0));
        assert!(push.x > 0.99 && push.y.abs() < 1e-6);
        assert_eq!(ball.push(Vec3::new(2.0, 0.1, 3.0 - 0.81)), Vec2::ZERO);
        let partial = ball.push(Vec3::new(2.0, 0.2, 3.0 - 0.65)).length();
        assert!((partial - 0.5).abs() < 1e-4, "{partial}");
        assert_eq!(
            ball.push(Vec3::new(2.0, 1.5, 3.0)),
            Vec2::ZERO,
            "too high above"
        );

        let crate_bounds = Bounds {
            min: Vec3::new(-1.0, 0.0, -0.25),
            max: Vec3::new(1.0, 0.6, 0.25),
        };
        let capsule = Interactor::from_bounds(crate_bounds);
        assert!((capsule.radius - 0.25).abs() < 1e-6);
        assert!((capsule.start.y - 0.25).abs() < 1e-6);
        assert!(capsule.push(Vec3::new(0.9, 0.1, 0.1)).y > 0.5);
        assert!(capsule.push(Vec3::new(0.0, 0.1, -0.2)).y < -0.5);
    }

    #[test]
    fn field_window_snaps_to_texels_and_scrolls_by_whole_texels() {
        let a = FieldWindow::centered(Vec2::new(0.03, 0.0), 32.0, 256);
        let b = FieldWindow::centered(Vec2::new(1.03, -0.52), 32.0, 256);
        assert_eq!(a.texel, 0.125);
        for window in [a, b] {
            let snapped = window.origin / window.texel;
            assert!((snapped - snapped.round()).abs().max_element() < 1e-4);
        }
        let [dx, dy] = b.scroll_from(&a);
        assert_eq!([dx, dy], [8, -5]);
        // Texel p in `b` covers the same ground as texel p + offset in `a`.
        let p = b.texel_center(100, 100);
        let q = a.texel_center((100 + dx) as u32, (100 + dy) as u32);
        assert!(p.distance(q) < 1e-4);
        let resized = FieldWindow::centered(Vec2::ZERO, 32.0, 128);
        assert!(
            resized.scroll_from(&a)[0] > 1_000_000,
            "a resized field starts fresh"
        );
    }

    #[test]
    fn placement_masks_follow_slope_height_and_paint() {
        let placement = Placement {
            slope: [0.0, 30.0],
            slope_blend: 5.0,
            height: [0.0, 10.0],
            height_blend: 1.0,
            exclude: Some(0),
            ..Placement::default()
        };
        assert_eq!(placement.mask(5.0, 10.0, &[0.0], Vec2::ZERO), 1.0);
        assert_eq!(placement.mask(5.0, 40.0, &[0.0], Vec2::ZERO), 0.0);
        assert_eq!(placement.mask(12.0, 10.0, &[0.0], Vec2::ZERO), 0.0);
        assert_eq!(placement.mask(5.0, 10.0, &[1.0], Vec2::ZERO), 0.0);
        assert!((placement.mask(5.0, 10.0, &[0.25], Vec2::ZERO) - 0.75).abs() < 1e-6);
        let clumped = Placement {
            clumping: 1.0,
            ..placement
        };
        let values: Vec<f32> = (0..400)
            .map(|i| clumped.mask(5.0, 10.0, &[0.0], Vec2::new(i as f32 * 0.7, 3.0)))
            .collect();
        assert!(values.contains(&0.0) && values.contains(&1.0));
        assert!(placement.validate(1).is_ok() && placement.validate(0).is_err());
    }

    #[test]
    fn new_scatter_layers_avoid_the_grass_paint_channel() {
        let grass = GrassStyle {
            placement: Placement {
                exclude: Some(1),
                ..Placement::default()
            },
            ..GrassStyle::default()
        };
        let mut vegetation = Vegetation {
            grass: Some(grass),
            scatter: Vec::new(),
        };
        assert_eq!(default_exclude(&vegetation, 2), Some(1));
        assert_eq!(
            default_exclude(&vegetation, 1),
            None,
            "stale channel ignored"
        );
        vegetation.grass = None;
        assert_eq!(
            default_exclude(&vegetation, 2),
            Some(0),
            "first channel by default"
        );
        assert_eq!(default_exclude(&vegetation, 0), None, "no paint channels");
        let mut bush = ScatterLayer::new("Bushes", ScatterKind::Bush);
        bush.placement.exclude = default_exclude(&vegetation, 1);
        // A painted path (weight 1 on channel 0) clears the bush, an unpainted spot keeps it.
        assert_eq!(bush.placement.mask(0.0, 0.0, &[1.0], Vec2::ZERO), 0.0);
        assert_eq!(bush.placement.mask(0.0, 0.0, &[0.0], Vec2::ZERO), 1.0);
    }

    #[test]
    fn scatter_vertex_counts_are_whole_triangles() {
        for kind in ScatterKind::ALL {
            assert_eq!(kind.vertex_count() % 3, 0);
            assert_eq!(kind.reduced_vertex_count() % 3, 0);
            assert!(kind.reduced_vertex_count() <= kind.vertex_count());
            assert!(kind.vertex_count() < 1 << 12);
        }
    }
}
