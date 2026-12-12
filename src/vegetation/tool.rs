//! Terrain editing: sculpt and paint brushes applied from viewport rays, noise and erosion
//! generators, terrain creation, and chunk mesh resync after edits, undo and redo.
//!
//! Edits replace `scene.terrain` with a modified copy (`Arc::make_mut`), so History snapshots
//! keep the old heightfield and undo is a pointer swap. [`TerrainSync`] then rebuilds only the
//! chunk meshes whose samples changed.

use std::{ops::RangeInclusive, sync::Arc};

use eframe::egui::{self, Align, Layout, RichText, Ui};
use glam::{Vec2, Vec3};

use super::{GrassStyle, Vegetation, noise};
use crate::{
    assets::Asset,
    geometry::MeshKind,
    scene::{Entity, Material, Scene, Transform},
    terrain::{Brush, BrushKind, Heightfield, NoiseLayer, Terrain},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolMode {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Noise,
    Paint,
}

impl ToolMode {
    pub const ALL: [Self; 6] = [
        Self::Raise,
        Self::Lower,
        Self::Smooth,
        Self::Flatten,
        Self::Noise,
        Self::Paint,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Raise => "Raise",
            Self::Lower => "Lower",
            Self::Smooth => "Smooth",
            Self::Flatten => "Flatten",
            Self::Noise => "Noise",
            Self::Paint => "Paint",
        }
    }
}

/// One-shot terrain operations requested from the panel; see [`TerrainTool::apply_request`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainRequest {
    Create,
    AddNoise,
    Thermal,
    Hydraulic,
}

/// Editor state for the terrain panel and viewport brush.
pub struct TerrainTool {
    /// When on, primary drags in the viewport sculpt instead of selecting.
    pub enabled: bool,
    pub mode: ToolMode,
    pub radius: f32,
    /// Meters per second for Raise, Lower and Noise; blend rate for the others.
    pub strength: f32,
    pub falloff: f32,
    pub paint_channel: usize,
    pub erase: bool,
    pub generator: NoiseLayer,
    pub thermal_iterations: u32,
    pub talus_degrees: f32,
    pub droplets: u32,

    pub request: Option<TerrainRequest>,
    /// Paint channel names and whether the scene has terrain, refreshed by [`Self::observe`].
    channels: Vec<String>,
    has_terrain: bool,
    flatten_height: Option<f32>,
}

impl Default for TerrainTool {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: ToolMode::Raise,
            radius: 2.5,
            strength: 0.6,
            falloff: 0.6,
            paint_channel: 0,
            erase: false,
            generator: NoiseLayer {
                seed: 1,
                scale: 24.0,
                amplitude: 3.0,
                octaves: 5,
                ridged: false,
            },
            thermal_iterations: 20,
            talus_degrees: 33.0,
            droplets: 20_000,

            request: None,
            channels: Vec::new(),
            has_terrain: false,
            flatten_height: None,
        }
    }
}

impl TerrainTool {
    /// Copies what the panel shows from the scene.
    pub fn observe(&mut self, scene: &Scene) {
        self.has_terrain = scene.terrain.is_some();
        self.channels.clear();
        if let Some(terrain) = &scene.terrain {
            self.channels
                .extend(terrain.paint.iter().map(|channel| channel.name.clone()));
        }
    }

    /// Ends the current stroke, e.g. when the pointer is released.
    pub fn end_stroke(&mut self) {
        self.flatten_height = None;
    }

    /// Applies the brush where the ray hits the terrain, scaled by `dt` seconds.
    /// Returns whether the terrain changed.
    pub fn stroke(&mut self, scene: &mut Scene, origin: Vec3, direction: Vec3, dt: f32) -> bool {
        let Some(terrain) = scene.terrain.as_mut() else {
            return false;
        };
        let Some(hit) = ray_hit(&terrain.field, origin, direction) else {
            return false;
        };
        let center = Vec2::new(hit.x, hit.z);
        let dt = dt.clamp(0.0, 0.1);
        let rate = (self.strength * dt * 3.0).clamp(0.0, 1.0);
        if self.mode == ToolMode::Paint {
            let channel = self.paint_channel;
            if channel >= terrain.paint.len() {
                return false;
            }
            let target = if self.erase { 0.0 } else { 255.0 };
            let brush = self.brush(BrushKind::Raise, rate);
            let terrain = Arc::make_mut(terrain);
            return paint(terrain, channel, &brush, center, target, rate);
        }
        let kind = match self.mode {
            ToolMode::Raise => BrushKind::Raise,
            ToolMode::Lower => BrushKind::Lower,
            ToolMode::Smooth => BrushKind::Smooth,
            ToolMode::Flatten => BrushKind::Flatten {
                height: *self.flatten_height.get_or_insert(hit.y),
            },
            ToolMode::Noise => BrushKind::Noise {
                seed: self.generator.seed,
                scale: 1.5,
            },
            ToolMode::Paint => return false,
        };
        let amount = match kind {
            BrushKind::Smooth | BrushKind::Flatten { .. } => rate,
            _ => self.strength * dt,
        };
        let brush = self.brush(kind, amount);
        brush
            .apply(&mut Arc::make_mut(terrain).field, center)
            .is_some()
    }

    fn brush(&self, kind: BrushKind, strength: f32) -> Brush {
        Brush {
            kind,
            radius: self.radius,
            strength,
            falloff: self.falloff,
        }
    }

    /// Runs the pending panel request. New terrain assets are appended to `assets` and must be
    /// registered with the renderer. Returns the history label, or an error to show.
    pub fn apply_request(
        &mut self,
        scene: &mut Scene,
        assets: &mut Vec<Asset>,
    ) -> Option<Result<String, String>> {
        let request = self.request.take()?;
        if request == TerrainRequest::Create {
            return Some(
                create_terrain(scene, assets, &self.generator).map(|()| "Create terrain".into()),
            );
        }
        let Some(terrain) = scene.terrain.as_mut() else {
            return Some(Err("The scene has no terrain.".into()));
        };
        let field = &mut Arc::make_mut(terrain).field;
        let label = match request {
            TerrainRequest::AddNoise => {
                field.add_noise(&self.generator, |_| 1.0);
                "Terrain: add noise"
            }
            TerrainRequest::Thermal => {
                thermal_erosion(field, self.thermal_iterations, self.talus_degrees);
                "Terrain: thermal erosion"
            }
            TerrainRequest::Hydraulic => {
                hydraulic_erosion(field, self.droplets, self.generator.seed);
                "Terrain: hydraulic erosion"
            }
            TerrainRequest::Create => unreachable!("handled above"),
        };
        Some(Ok(label.into()))
    }
}

fn paint(
    terrain: &mut Terrain,
    channel: usize,
    brush: &Brush,
    center: Vec2,
    target: f32,
    rate: f32,
) -> bool {
    let Some(rect) = terrain.field.rect_around(center, brush.radius) else {
        return false;
    };
    let field = &terrain.field;
    let weights = &mut terrain.paint[channel].weights;
    let mut changed = false;
    for row in rect.min[1]..rect.max[1] {
        for column in rect.min[0]..rect.max[0] {
            let weight = brush.weight(field.position(column, row).distance(center));
            let index = field.index(column, row);
            let value = f32::from(weights[index]);
            let next = value + (target - value) * (rate * weight).min(1.0);
            // Always move at least one step so slow strokes still finish.
            let step = if weight > 0.0 && value != target && next.round() == value {
                value + (target - value).signum()
            } else {
                next
            };
            let next = step.round().clamp(0.0, 255.0) as u8;
            changed |= weights[index] != next;
            weights[index] = next;
        }
    }
    changed
}

/// First point where a ray meets the heightfield inside its extent.
pub fn ray_hit(field: &Heightfield, origin: Vec3, direction: Vec3) -> Option<Vec3> {
    let direction = direction.try_normalize()?;
    let step = field.spacing().min_element().max(0.05) * 0.5;
    let inside = |p: Vec3| {
        let local = Vec2::new(p.x, p.z) - field.origin;
        local.cmpge(Vec2::ZERO).all() && local.cmple(field.size).all()
    };
    let above = |p: Vec3| p.y - field.height(p.x, p.z);
    let mut previous = origin;
    let mut previous_gap = above(origin);
    let mut t = 0.0;
    while t < 2000.0 {
        t += step;
        let point = origin + direction * t;
        let gap = above(point);
        if gap <= 0.0 && previous_gap > 0.0 && inside(point) {
            let (mut low, mut high) = (previous, point);
            for _ in 0..24 {
                let middle = (low + high) * 0.5;
                if above(middle) > 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            return Some(high);
        }
        previous = point;
        previous_gap = gap;
    }
    None
}

/// Moves material downhill wherever the slope exceeds the talus angle.
pub fn thermal_erosion(field: &mut Heightfield, iterations: u32, talus_degrees: f32) {
    let [width, depth] = field.resolution;
    let spacing = field.spacing();
    let talus = talus_degrees.clamp(1.0, 89.0).to_radians().tan();
    let mut delta = vec![0.0; field.heights.len()];
    for _ in 0..iterations {
        delta.iter_mut().for_each(|value| *value = 0.0);
        for row in 0..depth {
            for column in 0..width {
                let index = field.index(column, row);
                let height = field.heights[index];
                for (dx, dz, distance) in [
                    (1_i32, 0_i32, spacing.x),
                    (-1, 0, spacing.x),
                    (0, 1, spacing.y),
                    (0, -1, spacing.y),
                ] {
                    let (x, z) = (column as i32 + dx, row as i32 + dz);
                    if x < 0 || z < 0 || x >= width as i32 || z >= depth as i32 {
                        continue;
                    }
                    let neighbor = field.index(x as u32, z as u32);
                    let excess = height - field.heights[neighbor] - talus * distance;
                    if excess > 0.0 {
                        let moved = excess * 0.125;
                        delta[index] -= moved;
                        delta[neighbor] += moved;
                    }
                }
            }
        }
        for (height, change) in field.heights.iter_mut().zip(&delta) {
            *height += change;
        }
    }
}

/// Particle-based hydraulic erosion: droplets carve along their paths and deposit sediment
/// where they slow down. Deterministic for a seed.
pub fn hydraulic_erosion(field: &mut Heightfield, droplets: u32, seed: u32) {
    let [width, depth] = field.resolution;
    if width < 3 || depth < 3 {
        return;
    }
    let spacing = field.spacing();
    let mut random = noise::Random::new(seed);
    let (inertia, capacity, deposition, erosion, evaporation) = (0.3, 4.0, 0.3, 0.3, 0.02);
    for _ in 0..droplets {
        let mut position = Vec2::new(
            random.unit() * (width - 2) as f32,
            random.unit() * (depth - 2) as f32,
        );
        let mut direction = Vec2::ZERO;
        let (mut speed, mut water, mut sediment) = (1.0_f32, 1.0_f32, 0.0_f32);
        for _ in 0..48 {
            let cell = position.floor();
            let (column, row) = (cell.x as u32, cell.y as u32);
            if column >= width - 1 || row >= depth - 1 {
                break;
            }
            let offset = position - cell;
            let (height, gradient) = sample_gradient(field, column, row, offset, spacing);
            direction = (direction * inertia - gradient * (1.0 - inertia)).normalize_or_zero();
            if direction == Vec2::ZERO {
                break;
            }
            let next = position + direction;
            if next.x < 0.0
                || next.y < 0.0
                || next.x >= (width - 1) as f32
                || next.y >= (depth - 1) as f32
            {
                break;
            }
            let next_cell = next.floor();
            let (next_height, _) = sample_gradient(
                field,
                next_cell.x as u32,
                next_cell.y as u32,
                next - next_cell,
                spacing,
            );
            let drop = next_height - height;
            let limit = (-drop).max(0.01) * speed * water * capacity;
            let corners = [
                (
                    field.index(column, row),
                    (1.0 - offset.x) * (1.0 - offset.y),
                ),
                (field.index(column + 1, row), offset.x * (1.0 - offset.y)),
                (field.index(column, row + 1), (1.0 - offset.x) * offset.y),
                (field.index(column + 1, row + 1), offset.x * offset.y),
            ];
            if sediment > limit || drop > 0.0 {
                let amount = if drop > 0.0 {
                    drop.min(sediment)
                } else {
                    (sediment - limit) * deposition
                };
                sediment -= amount;
                for (index, weight) in corners {
                    field.heights[index] += amount * weight;
                }
            } else {
                let amount = ((limit - sediment) * erosion).min(-drop);
                for (index, weight) in corners {
                    field.heights[index] -= amount * weight;
                }
                sediment += amount;
            }
            speed = (speed * speed + drop.abs() * 4.0).sqrt().min(8.0);
            water *= 1.0 - evaporation;
            position = next;
        }
    }
}

fn sample_gradient(
    field: &Heightfield,
    column: u32,
    row: u32,
    offset: Vec2,
    spacing: Vec2,
) -> (f32, Vec2) {
    let a = field.at(column, row);
    let b = field.at(column + 1, row);
    let c = field.at(column, row + 1);
    let d = field.at(column + 1, row + 1);
    let gradient = Vec2::new(
        ((b - a) * (1.0 - offset.y) + (d - c) * offset.y) / spacing.x,
        ((c - a) * (1.0 - offset.x) + (d - b) * offset.x) / spacing.y,
    );
    let height = a * (1.0 - offset.x) * (1.0 - offset.y)
        + b * offset.x * (1.0 - offset.y)
        + c * (1.0 - offset.x) * offset.y
        + d * offset.x * offset.y;
    (height, gradient)
}

/// Adds a 64 m procedural terrain with grass, its chunk asset and one entity per chunk.
pub fn create_terrain(
    scene: &mut Scene,
    assets: &mut Vec<Asset>,
    generator: &NoiseLayer,
) -> Result<(), String> {
    if scene.terrain.is_some() {
        return Err("The scene already has a terrain.".into());
    }
    let asset_id = assets
        .iter()
        .map(|asset| asset.id)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("No terrain asset ID available")?;
    let field = Heightfield::generate(
        [129, 129],
        Vec2::splat(64.0),
        Vec2::splat(-32.0),
        &[*generator],
    );
    let mut terrain = Terrain::new(field, 16, 4, asset_id);
    if scene
        .entities
        .iter()
        .map(|e| e.id)
        .max()
        .unwrap_or(0)
        .checked_add(1 + terrain.chunk_count())
        .is_none()
    {
        return Err("No terrain entity IDs available".into());
    }
    terrain.add_paint("Path", |_| 0.0);
    terrain.vegetation = Vegetation {
        grass: Some(GrassStyle {
            placement: super::Placement {
                exclude: Some(0),
                ..GrassStyle::default().placement
            },
            ..GrassStyle::default()
        }),
        scatter: Vec::new(),
    };
    let material = Material {
        color: [0.30, 0.36, 0.20],
        metallic: 0.0,
        roughness: 0.95,
    };
    let mut asset = terrain
        .build_asset(&[], "Terrain", material)
        .map_err(|error| error.to_string())?;
    // Sample a shared two-color ramp with the interpolated Path weight. Editing
    // changes vertex UVs without allocating new material textures per stroke.
    let ramp = image::RgbaImage::from_fn(2, 1, |x, _| {
        image::Rgba(if x == 0 {
            [210, 226, 175, 255]
        } else {
            [244, 172, 111, 255]
        })
    });
    let ramp = Arc::new(crate::assets::TextureImage::from_rgba(&ramp).map_err(|e| e.to_string())?);
    for part in &mut asset.parts {
        part.maps.base_color = Some(ramp.clone());
        for vertex in &mut Arc::get_mut(&mut part.mesh)
            .expect("new chunk mesh")
            .vertices
        {
            vertex.uv = [0.25, 0.5];
        }
    }
    spawn_chunks(scene, &terrain, "Terrain", material);
    scene.terrain = Some(Arc::new(terrain));
    assets.push(asset);
    Ok(())
}

/// One root entity and one entity per chunk, each starting at full detail.
pub fn spawn_chunks(scene: &mut Scene, terrain: &Terrain, name: &str, material: Material) -> u32 {
    let root = scene
        .entities
        .iter()
        .map(|entity| entity.id)
        .max()
        .unwrap_or(0)
        + 1;
    scene.entities.push(Entity {
        id: root,
        name: name.into(),
        locked: true,
        ..Default::default()
    });
    let columns = terrain.chunk_counts()[0];
    for chunk in 0..terrain.chunk_count() {
        scene.entities.push(Entity {
            id: root + 1 + chunk,
            parent: Some(root),
            components: [(
                crate::physics::components::COLLIDER.to_owned(),
                serde_json::json!({"shape":"mesh"}),
            )]
            .into_iter()
            .collect(),
            name: format!("Chunk {:02}·{:02}", chunk % columns, chunk / columns),
            transform: Transform::default(),
            mesh: Some(MeshKind::Imported {
                asset: terrain.asset,
                part: terrain.part(chunk, 0),
            }),
            material,
            ..Default::default()
        });
    }
    root
}

/// Keeps terrain chunk meshes in step with `scene.terrain` after sculpting, undo and redo.
#[derive(Default)]
pub struct TerrainSync {
    last: Option<Arc<Terrain>>,
}

impl TerrainSync {
    /// Adopts the scene's terrain as already built, e.g. after loading a scene.
    pub fn reset(&mut self, scene: &Scene) {
        self.last = scene.terrain.clone();
    }

    /// Rebuilds chunk meshes whose samples changed and returns the `(asset, part)` pairs to
    /// re-register with the renderer and geometry.
    pub fn update(&mut self, scene: &Scene, assets: &mut [Asset]) -> Vec<(u32, u32)> {
        let Some(terrain) = scene.terrain.clone() else {
            self.last = None;
            return Vec::new();
        };
        let last = self.last.replace(Arc::clone(&terrain));
        if last
            .as_ref()
            .is_some_and(|last| Arc::ptr_eq(last, &terrain))
        {
            return Vec::new();
        }
        let Some(asset) = assets.iter_mut().find(|asset| asset.id == terrain.asset) else {
            return Vec::new();
        };
        let needed = (terrain.chunk_count() * terrain.lod_count) as usize;
        if asset.parts.len() < needed {
            return Vec::new();
        }
        let comparable = last.as_ref().filter(|last| {
            last.field.resolution == terrain.field.resolution
                && last.chunk_cells == terrain.chunk_cells
                && last.lod_count == terrain.lod_count
        });
        let changed: Vec<u32> = (0..terrain.chunk_count())
            .filter(|&chunk| comparable.is_none_or(|last| chunk_changed(last, &terrain, chunk)))
            .collect();
        if changed.is_empty() {
            return Vec::new();
        }
        let normals = terrain.field.normal_grid();
        let mut rebuilt = Vec::new();
        for chunk in changed {
            for lod in 0..terrain.lod_count {
                let part = terrain.part(chunk, lod);
                let entry = &mut asset.parts[part as usize];
                let mut mesh = terrain.chunk_mesh(chunk, lod, &normals, &|point| {
                    [point.x / 2.1, point.y / 2.1]
                });
                // Keep the UV layout (baked page or tiled) of the existing mesh.
                if terrain.layers.is_empty()
                    && terrain.paint.first().is_some_and(|p| p.name == "Path")
                {
                    for vertex in &mut mesh.vertices {
                        let [x, _, z] = vertex.position;
                        vertex.uv = [0.25 + 0.5 * terrain.paint_weight(0, x, z), 0.5];
                    }
                } else if mesh.vertices.len() == entry.mesh.vertices.len() {
                    for (vertex, old) in mesh.vertices.iter_mut().zip(&entry.mesh.vertices) {
                        vertex.uv = old.uv;
                    }
                }
                entry.mesh = Arc::new(mesh);
                rebuilt.push((asset.id, part));
            }
        }
        rebuilt
    }
}

/// Whether any sample that shapes a chunk (including normals at its border) differs.
fn chunk_changed(old: &Terrain, new: &Terrain, chunk: u32) -> bool {
    let (min, max) = new.chunk_rect(chunk);
    let spacing = new.field.spacing();
    let Some(rect) = new.field.rect_around(
        (min + max) * 0.5,
        ((max - min) * 0.5 + spacing * 2.0).length(),
    ) else {
        return false;
    };
    (rect.min[1]..rect.max[1]).any(|row| {
        let start = new.field.index(rect.min[0], row);
        let end = new.field.index(rect.max[0] - 1, row) + 1;
        old.field.heights[start..end] != new.field.heights[start..end]
            || old
                .paint
                .iter()
                .zip(&new.paint)
                .any(|(a, b)| a.weights[start..end] != b.weights[start..end])
    })
}

/// Brush settings are local. Queue scene edits in [`TerrainTool::request`].
pub fn terrain_ui(ui: &mut Ui, tool: &mut TerrainTool) {
    egui::CollapsingHeader::new(RichText::new("Terrain").size(14.0).strong())
        .id_salt("terrain_tool")
        .default_open(true)
        .show(ui, |ui| {
            if !tool.has_terrain {
                ui.label(RichText::new("This scene has no terrain.").weak());
                generator_ui(ui, tool);
                if ui.button("Create terrain").clicked() {
                    tool.request = Some(TerrainRequest::Create);
                }
                return;
            }
            ui.checkbox(&mut tool.enabled, "Brush (drag in viewport)");
            ui.horizontal_wrapped(|ui| {
                for mode in ToolMode::ALL {
                    ui.selectable_value(&mut tool.mode, mode, mode.label());
                }
            });
            slider(ui, "Radius", &mut tool.radius, 0.25..=20.0, " m");
            slider(ui, "Strength", &mut tool.strength, 0.02..=4.0, "");
            slider(ui, "Falloff", &mut tool.falloff, 0.0..=1.0, "");
            if tool.mode == ToolMode::Paint {
                if tool.channels.is_empty() {
                    ui.label(RichText::new("No paint layers.").weak());
                } else {
                    tool.paint_channel = tool.paint_channel.min(tool.channels.len() - 1);
                    egui::ComboBox::from_id_salt("paint_channel")
                        .selected_text(&tool.channels[tool.paint_channel])
                        .show_ui(ui, |ui| {
                            for (index, name) in tool.channels.iter().enumerate() {
                                ui.selectable_value(&mut tool.paint_channel, index, name);
                            }
                        });
                    ui.checkbox(&mut tool.erase, "Erase");
                }
            }
            ui.separator();
            generator_ui(ui, tool);
            ui.horizontal(|ui| {
                if ui.button("Add noise").clicked() {
                    tool.request = Some(TerrainRequest::AddNoise);
                }
            });
            let mut iterations = tool.thermal_iterations as f32;
            slider(ui, "Thermal passes", &mut iterations, 1.0..=200.0, "");
            tool.thermal_iterations = iterations.round() as u32;
            slider(ui, "Talus", &mut tool.talus_degrees, 5.0..=60.0, "°");
            let mut droplets = tool.droplets as f32;
            slider(ui, "Droplets", &mut droplets, 1_000.0..=200_000.0, "");
            tool.droplets = droplets.round() as u32;
            ui.horizontal(|ui| {
                if ui.button("Thermal erosion").clicked() {
                    tool.request = Some(TerrainRequest::Thermal);
                }
                if ui.button("Hydraulic erosion").clicked() {
                    tool.request = Some(TerrainRequest::Hydraulic);
                }
            });
            ui.separator();
        });
}

fn generator_ui(ui: &mut Ui, tool: &mut TerrainTool) {
    let generator = &mut tool.generator;
    let mut seed = generator.seed as f32;
    slider(ui, "Seed", &mut seed, 0.0..=999.0, "");
    generator.seed = seed.round() as u32;
    slider(ui, "Scale", &mut generator.scale, 2.0..=200.0, " m");
    slider(ui, "Amplitude", &mut generator.amplitude, 0.0..=40.0, " m");
    let mut octaves = generator.octaves as f32;
    slider(ui, "Octaves", &mut octaves, 1.0..=8.0, "");
    generator.octaves = octaves.round() as u32;
    ui.checkbox(&mut generator.ridged, "Ridged");
}

/// Labeled slider row in the inspector style.
pub fn slider(ui: &mut Ui, label: &str, value: &mut f32, range: RangeInclusive<f32>, suffix: &str) {
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).size(12.0).weak());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let old = *value;
                ui.add(
                    egui::Slider::new(value, range)
                        .max_decimals(2)
                        .suffix(suffix),
                );
                if !value.is_finite() {
                    *value = old;
                }
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hills() -> Heightfield {
        Heightfield::generate(
            [65, 65],
            Vec2::splat(32.0),
            Vec2::splat(-16.0),
            &[NoiseLayer {
                seed: 3,
                scale: 10.0,
                amplitude: 6.0,
                octaves: 4,
                ridged: false,
            }],
        )
    }

    fn scene_with_terrain() -> (Scene, Vec<Asset>) {
        let mut scene = Scene::empty();
        let mut assets = Vec::new();
        create_terrain(&mut scene, &mut assets, &TerrainTool::default().generator).unwrap();
        (scene, assets)
    }

    #[test]
    fn rays_hit_the_surface_and_miss_outside() {
        let field = hills();
        let hit = ray_hit(&field, Vec3::new(1.3, 50.0, -2.1), Vec3::NEG_Y).unwrap();
        assert!((hit.y - field.height(1.3, -2.1)).abs() < 1e-3);
        let slanted = ray_hit(
            &field,
            Vec3::new(-14.0, 12.0, -14.0),
            Vec3::new(1.0, -0.8, 0.8),
        )
        .unwrap();
        assert!((slanted.y - field.height(slanted.x, slanted.z)).abs() < 1e-3);
        assert!(ray_hit(&field, Vec3::new(100.0, 50.0, 0.0), Vec3::NEG_Y).is_none());
        assert!(ray_hit(&field, Vec3::new(0.0, 50.0, 0.0), Vec3::Y).is_none());
    }

    #[test]
    fn create_terrain_builds_chunks_entities_and_grass() {
        let (scene, assets) = scene_with_terrain();
        let terrain = scene.terrain.as_ref().unwrap();
        assert_eq!(assets.len(), 1);
        assert!(terrain.validate(Some(assets[0].parts.len())).is_ok());
        assert_eq!(terrain.chunk_count(), 64);
        assert_eq!(scene.entities.len(), 65);
        assert!(terrain.vegetation.grass.is_some());
        let mut again = scene.clone();
        let mut more = assets.clone();
        assert!(create_terrain(&mut again, &mut more, &TerrainTool::default().generator).is_err());
    }

    #[test]
    fn strokes_sculpt_paint_and_leave_snapshots_untouched() {
        let (mut scene, mut assets) = scene_with_terrain();
        let snapshot = scene.clone();
        let mut sync = TerrainSync::default();
        sync.reset(&scene);
        let mut tool = TerrainTool {
            radius: 3.0,
            strength: 2.0,
            ..TerrainTool::default()
        };
        let eye = Vec3::new(0.0, 40.0, 0.0);
        let before = scene.terrain.as_ref().unwrap().height(0.0, 0.0);
        for _ in 0..10 {
            assert!(tool.stroke(&mut scene, eye, Vec3::NEG_Y, 1.0 / 60.0));
        }
        let raised = scene.terrain.as_ref().unwrap().height(0.0, 0.0);
        assert!(
            (raised - before - 2.0 * 10.0 / 60.0).abs() < 1e-3,
            "{raised} {before}"
        );
        // The history snapshot still holds the old heightfield.
        assert_eq!(snapshot.terrain.as_ref().unwrap().height(0.0, 0.0), before);

        let rebuilt = sync.update(&scene, &mut assets);
        assert!(
            !rebuilt.is_empty() && rebuilt.len() < 64 * 4,
            "{}",
            rebuilt.len()
        );
        let terrain = scene.terrain.as_ref().unwrap();
        let hit_part = rebuilt
            .iter()
            .map(|&(_, part)| part)
            .find(|part| part % 4 == 0)
            .unwrap();
        let mesh = &assets[0].parts[hit_part as usize].mesh;
        assert!(mesh.vertices.iter().take(17 * 17).all(|vertex| {
            (terrain.height(vertex.position[0], vertex.position[2]) - vertex.position[1]).abs()
                < 1e-4
        }));
        assert!(
            sync.update(&scene, &mut assets).is_empty(),
            "nothing new to rebuild"
        );

        // Undo: swapping back to the snapshot rebuilds the same chunks.
        let undone = sync.update(&snapshot, &mut assets);
        assert_eq!(undone.len(), rebuilt.len());

        tool.mode = ToolMode::Paint;
        tool.strength = 4.0;
        for _ in 0..30 {
            tool.stroke(&mut scene, eye, Vec3::NEG_Y, 1.0 / 30.0);
        }
        let terrain = scene.terrain.as_ref().unwrap();
        assert!(terrain.paint_weight(0, 0.0, 0.0) > 0.99);
        assert_eq!(terrain.paint_weight(0, 12.0, 12.0), 0.0);
        let masks = terrain.vegetation.masks(terrain);
        let center = terrain.field.index(64, 64);
        assert_eq!(masks[center][0], 0, "painted path removes grass");
    }

    #[test]
    fn flatten_holds_the_height_where_the_stroke_started() {
        let (mut scene, _) = scene_with_terrain();
        let mut tool = TerrainTool {
            mode: ToolMode::Flatten,
            radius: 4.0,
            strength: 4.0,
            falloff: 0.2,
            ..TerrainTool::default()
        };
        let start = scene.terrain.as_ref().unwrap().height(2.0, 2.0);
        for step in 0..60 {
            let x = 2.0 + step as f32 * 0.05;
            tool.stroke(&mut scene, Vec3::new(x, 40.0, 2.0), Vec3::NEG_Y, 1.0 / 30.0);
        }
        tool.end_stroke();
        let terrain = scene.terrain.as_ref().unwrap();
        assert!((terrain.height(3.5, 2.0) - start).abs() < 0.05);
    }

    #[test]
    fn erosion_is_deterministic_finite_and_softens_slopes() {
        let original = hills();
        let max_step = |field: &Heightfield| {
            field
                .heights
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f32::max)
        };
        let mut thermal = original.clone();
        thermal_erosion(&mut thermal, 50, 20.0);
        assert!(thermal.validate().is_ok());
        assert!(max_step(&thermal) < max_step(&original));
        let total = |field: &Heightfield| field.heights.iter().sum::<f32>();
        assert!(
            (total(&thermal) - total(&original)).abs() < 1e-1,
            "thermal conserves material"
        );

        let mut a = original.clone();
        let mut b = original.clone();
        hydraulic_erosion(&mut a, 3_000, 9);
        hydraulic_erosion(&mut b, 3_000, 9);
        assert_eq!(a, b);
        assert_ne!(a, original);
        assert!(a.validate().is_ok());
        let change = a
            .heights
            .iter()
            .zip(&original.heights)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(change < 2.0, "{change}");
    }

    #[test]
    fn requests_apply_once_with_history_labels() {
        let (mut scene, mut assets) = scene_with_terrain();
        let mut tool = TerrainTool {
            request: Some(TerrainRequest::Thermal),
            ..TerrainTool::default()
        };
        let label = tool.apply_request(&mut scene, &mut assets);
        assert_eq!(label, Some(Ok("Terrain: thermal erosion".into())));
        assert!(tool.apply_request(&mut scene, &mut assets).is_none());
        let mut empty = Scene::empty();
        tool.request = Some(TerrainRequest::AddNoise);
        assert!(matches!(
            tool.apply_request(&mut empty, &mut assets),
            Some(Err(_))
        ));
    }
}
