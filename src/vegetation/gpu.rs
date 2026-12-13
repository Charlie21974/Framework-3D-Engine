//! GPU side of vegetation: per-tile culling, the interaction field compute pass and the grass
//! and scatter draws. Draws inside the renderer's HDR forward pass, after opaque meshes and
//! before the sky, with its own pipelines (Rgba16Float, Depth32Float LessEqual, depth write).

mod cache;
mod scatter;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::wgpu;
use glam::{Mat4, Vec2, Vec3};

use super::{
    FieldWindow, GRASS_TILE, MAX_INTERACTORS, MAX_SCATTER, MAX_TILE_INSTANCES, SCATTER_TILE,
    ScatterKind, VegetationFrame, keep, spring_omega,
};
use crate::{
    geometry::MeshKind,
    scene::Scene,
    terrain::Terrain,
    visibility::{Bounds, Frustum},
    wind::WIND_WGSL,
};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const FIELD_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TERRAIN_WGSL: &str = include_str!("terrain.wgsl");
const COMMON_WGSL: &str = include_str!("common.wgsl");
/// Size of BladeShape in common.wgsl: one compacted grass blade.
const BLADE_BYTES: u64 = 80;

/// Wind clock of the previous frame, for motion vectors. Shaders evaluate the wind again at
/// this time; a paused clock or an implausible step gives zero vegetation motion.
fn previous_time(time: f32, delta: f32) -> f32 {
    if (0.0..=0.25).contains(&delta) {
        time - delta
    } else {
        time
    }
}

/// Curve segments for a grass tile: full detail within a quarter of the near distance, then
/// falling with projected size (at least two) until three near distances, then one.
fn blade_segments(full: u32, distance: f32, near: f32) -> u32 {
    if distance >= near * 3.0 {
        return 1;
    }
    let scale = (near * 0.25 / distance.max(0.01)).min(1.0).powf(0.7);
    ((full as f32 * scale).ceil() as u32).clamp(full.clamp(1, 2), full.clamp(1, 8))
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct InteractorGpu {
    start: [f32; 4],
    end: [f32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ScatterGpu {
    tile: [f32; 4],
    shape: [f32; 4],
    color: [f32; 4],
    lod: [f32; 4],
}

/// Mirrors `Vegetation` in `common.wgsl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Uniform {
    terrain: [f32; 4],
    terrain_size: [f32; 4],
    wind: [f32; 4],
    wind_ext: [f32; 4],
    grass_tile: [f32; 4],
    grass_shape: [f32; 4],
    grass_lod: [f32; 4],
    grass_base: [f32; 4],
    grass_tip: [f32; 4],
    grass_dry: [f32; 4],
    field: [f32; 4],
    field_ext: [f32; 4],
    counts: [f32; 4],
    eye: [f32; 4],
    interactors: [InteractorGpu; MAX_INTERACTORS],
    scatter: [ScatterGpu; MAX_SCATTER],
}

/// Counts from the last prepared frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VegetationStats {
    /// Grass blade instances submitted (an upper bound; masks hide some on the GPU).
    pub blades: u64,
    /// Fern, flower and bush instances submitted.
    pub plants: u64,
    pub procedural_triangles: u64,
    pub draws: u32,
    /// Interaction field compute passes this frame.
    pub field_passes: u32,
}

/// Inputs for [`VegetationRenderer::prepare`].
pub struct VegetationView<'a> {
    pub cascades: &'a [crate::shadow::Cascade],
    pub scene: &'a Scene,
    pub culling: bool,
    pub view_projection: Mat4,
    pub eye: Vec3,
    pub frame: &'a VegetationFrame<'a>,
}

#[derive(Clone, Copy)]
struct TileInfo {
    min_y: f32,
    max_y: f32,
    mask: [u8; 4],
}

struct TileGrid {
    origin: Vec2,
    size: f32,
    counts: [u32; 2],
    tiles: Vec<TileInfo>,
}

impl TileGrid {
    fn new(terrain: &Terrain, masks: &[[u8; 4]], size: f32) -> Self {
        let field = &terrain.field;
        let counts = [
            (field.size.x / size).ceil().max(1.0) as u32,
            (field.size.y / size).ceil().max(1.0) as u32,
        ];
        let mut tiles = Vec::with_capacity((counts[0] * counts[1]) as usize);
        let spacing = field.spacing();
        for z in 0..counts[1] {
            for x in 0..counts[0] {
                let min = Vec2::new(x as f32, z as f32) * size;
                let low = (min / spacing).floor();
                let high = ((min + size) / spacing).ceil();
                let mut info = TileInfo {
                    min_y: f32::INFINITY,
                    max_y: f32::NEG_INFINITY,
                    mask: [0; 4],
                };
                for row in low.y as u32..=(high.y as u32).min(field.resolution[1] - 1) {
                    for column in low.x as u32..=(high.x as u32).min(field.resolution[0] - 1) {
                        let index = field.index(column, row);
                        info.min_y = info.min_y.min(field.heights[index]);
                        info.max_y = info.max_y.max(field.heights[index]);
                        for (max, value) in info.mask.iter_mut().zip(masks[index]) {
                            *max = (*max).max(value);
                        }
                    }
                }
                tiles.push(info);
            }
        }
        Self {
            origin: field.origin,
            size,
            counts,
            tiles,
        }
    }

    fn rect(&self, tile: usize) -> (Vec2, Vec2) {
        let x = tile as u32 % self.counts[0];
        let z = tile as u32 / self.counts[0];
        let min = self.origin + Vec2::new(x as f32, z as f32) * self.size;
        (min, min + self.size)
    }
}

struct TerrainGpu {
    source: Arc<Terrain>,
    heightmap: wgpu::TextureView,
    mask: wgpu::TextureView,
    grass: TileGrid,
    scatter: TileGrid,
}

struct Field {
    size: u32,
    views: [wgpu::TextureView; 2],
    /// Index of the texture holding the latest state.
    current: usize,
    window: Option<FieldWindow>,
}

struct Draw {
    vertices: std::ops::Range<u32>,
    instances: std::ops::Range<u32>,
    scatter: bool,
    distance: f32,
}

struct Pipelines {
    compact: wgpu::RenderPipeline,
    grass: wgpu::RenderPipeline,
    scatter: wgpu::RenderPipeline,
}

struct BladeBuffers {
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    args: wgpu::Buffer,
    planes: wgpu::Buffer,
    group: wgpu::BindGroup,
}
struct Blades {
    pipeline: wgpu::ComputePipeline,
    buffers: Option<BladeBuffers>,
    chunks: Vec<[u32; 4]>,
    ranges: [(u32, u32); 8],
}
fn blade_source() -> String {
    format!(
        "{WIND_WGSL}\n{TERRAIN_WGSL}\n{COMMON_WGSL}\n{}",
        include_str!("../render/blades.wgsl")
    )
}
impl Blades {
    fn new(device: &wgpu::Device, vegetation: &wgpu::BindGroupLayout) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Grass compaction"),
            source: wgpu::ShaderSource::Wgsl(blade_source().into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Grass output"),
            entries: &[0, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding == 1,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Grass compaction"),
            bind_group_layouts: &[vegetation, &layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Grass compaction"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("compact_grass"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            buffers: None,
            chunks: vec![],
            ranges: Default::default(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        draws: &[Draw],
        frustum: &Frustum,
        stamps: &mut Option<crate::gpu_timer::FrameTimestamps<'_>>,
    ) {
        use wgpu::BufferUsages as U;
        self.ranges.fill((0, 0));
        let mut total = 0u64;
        let grass = draws.iter().filter(|d| !d.scatter);
        for d in grass.clone() {
            let count = d.instances.len() as u32;
            total += u64::from(count);
            if total * BLADE_BYTES > u64::from(device.limits().max_storage_buffer_binding_size) {
                return;
            }
            self.ranges[(d.vertices.start >> 8) as usize - 1].1 += count;
        }
        if total == 0 {
            return;
        }
        let mut args = [[0u32; 4]; 8];
        let mut base = 0;
        for (i, (start, count)) in self.ranges.iter_mut().enumerate() {
            *start = base;
            base += *count;
            let segments = i as u32 + 1;
            args[i] = [2 * segments + 1, 0, segments << 8, 0];
        }
        // One descriptor per 64 original blade IDs. Segment buckets reserve
        // worst-case capacity, so indirect first_instance is always zero.
        for d in grass {
            let slot = (d.vertices.start >> 8) - 1;
            for first in d.instances.clone().step_by(64) {
                self.chunks.push([
                    first,
                    (d.instances.end - first).min(64),
                    slot,
                    self.ranges[slot as usize].0,
                ]);
            }
        }
        if self.chunks.len() > device.limits().max_compute_workgroups_per_dimension as usize {
            self.chunks.clear();
            return;
        }
        let bytes = self.chunks.len() as u64 * 16;
        if self
            .buffers
            .as_ref()
            .is_none_or(|b| b.input.size() < bytes || b.output.size() < total * BLADE_BYTES)
        {
            let make = |size, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Grass strips"),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let input = make(bytes.next_power_of_two(), U::COPY_DST | U::STORAGE);
            let output = make(
                (total * BLADE_BYTES)
                    .next_power_of_two()
                    .min(u64::from(device.limits().max_storage_buffer_binding_size)),
                U::VERTEX | U::STORAGE,
            );
            let args = make(128, U::INDIRECT | U::STORAGE | U::COPY_DST);
            let planes = make(96, U::UNIFORM | U::COPY_DST);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Grass strips"),
                layout: &self.pipeline.get_bind_group_layout(1),
                entries: &[(0, &planes), (1, &input), (2, &args), (3, &output)].map(
                    |(binding, b)| wgpu::BindGroupEntry {
                        binding,
                        resource: b.as_entire_binding(),
                    },
                ),
            });
            self.buffers = Some(BladeBuffers {
                input,
                output,
                args,
                planes,
                group,
            });
        }
        let b = self.buffers.as_ref().unwrap();
        queue.write_buffer(
            &b.planes,
            0,
            bytemuck::cast_slice(&frustum.planes.map(|p| p.to_array())),
        );
        queue.write_buffer(&b.args, 0, bytemuck::cast_slice(&args));
        queue.write_buffer(&b.input, 0, bytemuck::cast_slice(&self.chunks));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Grass compaction"),
            timestamp_writes: crate::gpu_timer::compute_stamp(stamps, "Grass compaction"),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_bind_group(1, &b.group, &[]);
        pass.dispatch_workgroups(self.chunks.len() as u32, 1, 1);
    }
}

pub struct VegetationRenderer {
    blades: Option<Blades>,
    models: scatter::Models,
    single_sample: Pipelines,
    multisample: Option<Pipelines>,
    field_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    compute_layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    terrain: Option<TerrainGpu>,
    field: Option<Field>,
    group: Option<wgpu::BindGroup>,
    draws: Vec<Draw>,
    stats: VegetationStats,
}

impl VegetationRenderer {
    /// `frame`, `shadow` and `environment` are the renderer's groups 0 to 2; vegetation binds
    /// its own resources at group 3 so the forward pass's groups stay valid for the sky.
    pub fn new(
        device: &wgpu::Device,
        flags: wgpu::DownlevelFlags,
        caster: &wgpu::BindGroupLayout,
        frame: &wgpu::BindGroupLayout,
        shadow: &wgpu::BindGroupLayout,
        environment: &wgpu::BindGroupLayout,
        msaa: bool,
    ) -> Self {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let texture = |filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform_type = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let compute = wgpu::ShaderStages::COMPUTE;
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT | compute;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Vegetation resources"),
            entries: &[
                entry(0, both, uniform_type),
                entry(1, wgpu::ShaderStages::VERTEX | compute, texture(false)),
                entry(2, wgpu::ShaderStages::VERTEX | compute, texture(true)),
                entry(3, wgpu::ShaderStages::VERTEX | compute, texture(true)),
                entry(
                    4,
                    wgpu::ShaderStages::VERTEX | compute,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Grass interaction field"),
            entries: &[
                entry(0, compute, uniform_type),
                entry(1, compute, texture(false)),
                entry(2, compute, texture(false)),
                entry(
                    3,
                    compute,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FIELD_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Vegetation grass and scatter"),
            source: wgpu::ShaderSource::Wgsl(scatter::forward_source().into()),
        });
        let field_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Grass interaction field"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{TERRAIN_WGSL}\n{}", include_str!("field.wgsl")).into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Vegetation pipeline layout"),
            bind_group_layouts: &[frame, shadow, environment, &layout],
            push_constant_ranges: &[],
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Grass interaction field layout"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
        let field_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Grass interaction field"),
            layout: Some(&compute_pipeline_layout),
            module: &field_shader,
            entry_point: Some("field_cs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipelines = |samples| Pipelines {
            compact: plant_pipeline(
                device,
                &shader,
                &pipeline_layout,
                "compact_vs",
                wgpu::PrimitiveTopology::TriangleStrip,
                samples,
            ),
            grass: plant_pipeline(
                device,
                &shader,
                &pipeline_layout,
                "grass_vs",
                wgpu::PrimitiveTopology::TriangleStrip,
                samples,
            ),
            scatter: plant_pipeline(
                device,
                &shader,
                &pipeline_layout,
                "scatter_vs",
                wgpu::PrimitiveTopology::TriangleList,
                samples,
            ),
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Vegetation uniforms"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Vegetation masks"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            blades: (std::env::var("FRAMEWORK_GRASS_COMPACTION").as_deref() != Ok("off")
                && flags.contains(
                    wgpu::DownlevelFlags::COMPUTE_SHADERS
                        | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
                ))
            .then(|| Blades::new(device, &layout)),
            models: scatter::Models::new(
                device,
                [frame, shadow, environment, &layout],
                caster,
                msaa,
                &shader,
            ),
            single_sample: pipelines(1),
            multisample: msaa.then(|| pipelines(4)),
            field_pipeline,
            layout,
            compute_layout,
            uniform,
            sampler,
            terrain: None,
            field: None,
            group: None,
            draws: Vec::new(),
            stats: VegetationStats::default(),
        }
    }

    pub fn stats(&self) -> VegetationStats {
        self.stats
    }

    /// Uploads changed terrain data, runs the interaction field and culls tiles.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<crate::gpu_timer::FrameTimestamps<'_>>,
        view: &VegetationView<'_>,
    ) {
        self.draws.clear();
        if let Some(b) = &mut self.blades {
            b.chunks.clear();
        }
        self.models.reset(queue);
        self.stats = VegetationStats::default();
        let settings = view.frame.settings;
        let Some(terrain) = view.scene.terrain.as_ref() else {
            self.terrain = None;
            self.field = None;
            self.group = None;
            return;
        };
        let vegetation = &terrain.vegetation;
        if !settings.enabled
            || (vegetation.grass.is_none() && vegetation.scatter.is_empty())
            || !terrain_visible(view.scene, terrain.asset)
        {
            return;
        }
        let limit = device.limits().max_texture_dimension_2d;
        if terrain.field.resolution.iter().any(|&side| side > limit) {
            return;
        }
        if self
            .terrain
            .as_ref()
            .is_none_or(|gpu| !Arc::ptr_eq(&gpu.source, terrain))
        {
            if let Some(field) = &mut self.field {
                field.window = None;
            }
            self.upload_terrain(device, queue, terrain);
        }
        let field_size = settings.field_size.clamp(1, 1024);
        if self
            .field
            .as_ref()
            .is_none_or(|field| field.size != field_size)
        {
            self.field = Some(create_field(device, field_size));
            self.group = None;
        }
        let (Some(gpu), Some(field)) = (self.terrain.as_ref(), self.field.as_mut()) else {
            return;
        };

        let window = FieldWindow::centered(
            Vec2::new(view.frame.focus.x, view.frame.focus.z),
            settings.field_extent,
            field_size,
        );
        let offset = field
            .window
            .map_or([i32::MAX / 2; 2], |previous| window.scroll_from(&previous));
        field.window = Some(window);
        let interactive = settings.field_size > 0;

        let mut uniform = Uniform::zeroed();
        let spacing = terrain.field.spacing();
        uniform.terrain = [
            terrain.field.origin.x,
            terrain.field.origin.y,
            spacing.x,
            spacing.y,
        ];
        uniform.terrain_size = [
            terrain.field.resolution[0] as f32,
            terrain.field.resolution[1] as f32,
            terrain.field.size.x,
            terrain.field.size.y,
        ];
        let [wind, mut wind_ext] = view.scene.wind.gpu();
        wind_ext[1] = view.frame.time;
        wind_ext[2] = previous_time(view.frame.time, view.frame.delta);
        uniform.wind = wind;
        uniform.wind_ext = wind_ext;
        uniform.field = [
            window.origin.x,
            window.origin.y,
            window.texel,
            f32::from(interactive),
        ];
        uniform.field_ext = [
            offset[0] as f32,
            offset[1] as f32,
            spring_omega(settings.recovery_half_life),
            view.frame.delta.clamp(0.0, 0.25),
        ];
        let interactors =
            &view.frame.interactors[..view.frame.interactors.len().min(MAX_INTERACTORS)];
        uniform.counts = [interactors.len() as f32, field_size as f32, 0.0, 0.0];
        for (slot, interactor) in uniform.interactors.iter_mut().zip(interactors) {
            *slot = InteractorGpu {
                start: interactor.start.extend(interactor.radius).to_array(),
                end: interactor.end.extend(interactor.strength).to_array(),
            };
        }

        let frustum = Frustum::from_matrix(view.view_projection);
        let eye = view.eye;
        uniform.eye = eye.extend(settings.plant_shadow_distance).to_array();
        if let Some(grass) = &vegetation.grass {
            let area = GRASS_TILE * GRASS_TILE;
            let per_tile = (grass.placement.density * settings.density * area)
                .round()
                .clamp(0.0, MAX_TILE_INSTANCES as f32);
            uniform.grass_tile = [
                gpu.grass.origin.x,
                gpu.grass.origin.y,
                GRASS_TILE,
                gpu.grass.counts[0] as f32,
            ];
            uniform.grass_shape = [
                grass.height[0],
                grass.height[1],
                grass.width,
                grass.stiffness,
            ];
            uniform.grass_lod = [per_tile, settings.near, settings.grass_distance, grass.lean];
            uniform.grass_base = extend(grass.base_color, grass.dry_amount);
            uniform.grass_tip = extend(grass.tip_color, (grass.placement.seed % (1 << 24)) as f32);
            uniform.grass_dry = extend(grass.dry_color, 0.0);
            let reach = grass.height[1] * 1.1 + 0.1;
            for (tile, info) in gpu.grass.tiles.iter().enumerate() {
                if info.mask[0] == 0 || per_tile < 1.0 || tile >= 1 << 16 {
                    continue;
                }
                let Some(distance) = tile_distance(&gpu.grass, tile, info, reach, eye, &frustum)
                else {
                    continue;
                };
                let count = (per_tile * keep(distance, settings.near, settings.grass_distance))
                    .ceil()
                    .min(per_tile) as u32;
                if count == 0 {
                    continue;
                }
                let segments = blade_segments(settings.segments, distance, settings.near);
                let first = segments << 8;
                let base = (tile as u32) << 16;
                self.draws.push(Draw {
                    vertices: first..first + 2 * segments + 1,
                    instances: base..base + count,
                    scatter: false,
                    distance,
                });
                self.stats.blades += u64::from(count);
            }
        }
        let cascades: Vec<_> = view
            .cascades
            .iter()
            .map(|c| (Frustum::from_matrix(c.matrix), c.start))
            .collect();
        let sets: Vec<_> = vegetation
            .scatter
            .iter()
            .map(|layer| self.models.cache.resolve(layer))
            .collect();
        for (layer, scatter) in vegetation.scatter.iter().enumerate().take(MAX_SCATTER) {
            let area = SCATTER_TILE * SCATTER_TILE;
            let per_tile = (scatter.placement.density * settings.density * area)
                .round()
                .clamp(0.0, MAX_TILE_INSTANCES as f32);
            uniform.scatter[layer] = ScatterGpu {
                tile: [
                    gpu.scatter.origin.x,
                    gpu.scatter.origin.y,
                    SCATTER_TILE,
                    gpu.scatter.counts[0] as f32,
                ],
                shape: [
                    scatter.scale[0],
                    scatter.scale[1],
                    per_tile,
                    scatter.kind.index() as f32,
                ],
                color: extend(scatter.color, (scatter.placement.seed % (1 << 24)) as f32),
                lod: [
                    scatter.stiffness,
                    settings.near * 1.5,
                    settings.scatter_distance,
                    0.0,
                ],
            };
            let variants = &sets[layer];
            let model_reach = variants
                .iter()
                .map(|&i| self.models.cache.variants[i].reach)
                .fold(0., f32::max);
            if !variants.is_empty() {
                uniform.scatter[layer].color[..3].copy_from_slice(&scatter.tint);
            }
            let reach = scatter.scale[1]
                * model_reach.max(if scatter.kind == ScatterKind::Bush {
                    1.0
                } else {
                    0.8
                });
            for (tile, info) in gpu.scatter.tiles.iter().enumerate() {
                if info.mask[layer + 1] == 0 || per_tile < 1.0 || tile >= 1 << 16 {
                    continue;
                }
                let visible = tile_distance(&gpu.scatter, tile, info, reach, eye, &frustum);
                let mut distance = visible;
                let mut mask = 0;
                if !variants.is_empty() && settings.plant_shadow_distance > 0. {
                    for (i, (cascade, start)) in cascades.iter().enumerate() {
                        // Receivers within the plant shadow distance only sample cascades
                        // whose slice starts before it; skip redrawing plants into the rest.
                        if *start > settings.plant_shadow_distance {
                            break;
                        }
                        if let Some(d) =
                            tile_distance(&gpu.scatter, tile, info, reach, eye, cascade)
                            && d <= settings.plant_shadow_distance
                        {
                            mask |= 1 << i;
                            distance = Some(d);
                        }
                    }
                }
                let Some(distance) = distance else { continue };
                let count = (per_tile
                    * keep(distance, settings.near * 1.5, settings.scatter_distance))
                .ceil()
                .min(per_tile) as u32;
                if count == 0 {
                    continue;
                }
                if !variants.is_empty() {
                    self.models.tiles.push(scatter::Tile {
                        layer,
                        base: (tile as u32) << 16,
                        count,
                        distance,
                        visible: visible.is_some(),
                        cascades: mask,
                    });
                    continue;
                }
                let vertices = if distance < settings.scatter_distance * 0.4 {
                    scatter.kind.vertex_count()
                } else {
                    scatter.kind.reduced_vertex_count()
                };
                let first = (layer as u32) << 12;
                let base = (tile as u32) << 16;
                self.draws.push(Draw {
                    vertices: first..first + vertices,
                    instances: base..base + count,
                    scatter: true,
                    distance,
                });
                self.stats.plants += u64::from(count);
                self.stats.procedural_triangles += u64::from(count) * u64::from(vertices / 3);
            }
        }
        // Front to back, so near blades reject the hidden ones behind them early.
        self.draws.sort_by(|a, b| {
            (a.scatter, a.distance)
                .partial_cmp(&(b.scatter, b.distance))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.stats.draws = self.draws.len() as u32;
        self.models.build(
            &sets,
            &uniform,
            scatter::Culling {
                frustum: &frustum,
                terrain,
                settings,
            },
            &mut self.stats,
        );
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));

        if interactive {
            let source = field.current;
            let target = 1 - source;
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Grass interaction field step"),
                layout: &self.compute_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gpu.heightmap),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&field.views[source]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&field.views[target]),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Grass interaction field"),
                timestamp_writes: crate::gpu_timer::compute_stamp(stamps, "Vegetation"),
            });
            pass.set_pipeline(&self.field_pipeline);
            pass.set_bind_group(0, &group, &[]);
            let groups = field_size.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, 1);
            field.current = target;
            self.group = None;
            self.stats.field_passes = 1;
        }
        if self.group.is_none() {
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Vegetation resources"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gpu.heightmap),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gpu.mask),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&field.views[field.current]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
        }
        if let Some(group) = &self.group {
            // Sparse tiles cost less to draw directly than to dispatch
            // compaction and issue indirect draws for each strip length.
            if view.culling
                && self.stats.blades >= 4096
                && let Some(b) = &mut self.blades
            {
                b.dispatch(device, queue, encoder, group, &self.draws, &frustum, stamps);
            }
            self.models.dispatch(device, queue, encoder, group);
        }
    }

    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize) {
        self.models.draw(pass, 1, Some(cascade));
    }

    /// Records the draws; the renderer has bound groups 0 to 2 of the forward pass.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, sample_count: u32) {
        let Some(group) = &self.group else {
            return;
        };

        let pipelines = self
            .multisample
            .as_ref()
            .filter(|_| sample_count > 1)
            .unwrap_or(&self.single_sample);
        pass.set_bind_group(3, group, &[]);
        let compact = self.blades.as_ref().filter(|b| !b.chunks.is_empty());
        if let Some(b) = compact {
            pass.set_pipeline(&pipelines.compact);
            let buffers = b.buffers.as_ref().unwrap();
            for (i, &(offset, count)) in b.ranges.iter().enumerate() {
                if count != 0 {
                    pass.set_vertex_buffer(
                        0,
                        buffers.output.slice(u64::from(offset) * BLADE_BYTES..),
                    );
                    pass.draw_indirect(&buffers.args, i as u64 * 16);
                }
            }
        }
        let mut scatter = None;
        for draw in &self.draws {
            if compact.is_some() && !draw.scatter {
                continue;
            }
            if scatter != Some(draw.scatter) {
                pass.set_pipeline(if draw.scatter {
                    &pipelines.scatter
                } else {
                    &pipelines.grass
                });
                scatter = Some(draw.scatter);
            }
            pass.draw(draw.vertices.clone(), draw.instances.clone());
        }
        self.models.draw(pass, sample_count, None);
    }

    fn upload_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain: &Arc<Terrain>,
    ) {
        let [width, height] = terrain.field.resolution;
        let masks = terrain.vegetation.masks(terrain);
        let texture = |label, format, bytes: &[u8], texel: u32| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * texel),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            texture.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let heightmap = texture(
            "Vegetation heightmap",
            wgpu::TextureFormat::R32Float,
            bytemuck::cast_slice(&terrain.field.heights),
            4,
        );
        let mask = texture(
            "Vegetation masks",
            wgpu::TextureFormat::Rgba8Unorm,
            bytemuck::cast_slice(&masks),
            4,
        );
        self.terrain = Some(TerrainGpu {
            source: Arc::clone(terrain),
            heightmap,
            mask,
            grass: TileGrid::new(terrain, &masks, GRASS_TILE),
            scatter: TileGrid::new(terrain, &masks, SCATTER_TILE),
        });
        self.group = None;
    }
}

fn extend(color: [f32; 3], w: f32) -> [f32; 4] {
    [color[0], color[1], color[2], w]
}

/// Distance from the eye to a visible tile, or `None` when it is outside the frustum.
fn tile_distance(
    grid: &TileGrid,
    tile: usize,
    info: &TileInfo,
    reach: f32,
    eye: Vec3,
    frustum: &Frustum,
) -> Option<f32> {
    let (min, max) = grid.rect(tile);
    let bounds = Bounds {
        min: Vec3::new(min.x - reach, info.min_y - 0.05, min.y - reach),
        max: Vec3::new(max.x + reach, info.max_y + reach, max.y + reach),
    };
    if !frustum.intersects(bounds) {
        return None;
    }
    let closest = eye.clamp(
        Vec3::new(min.x, info.min_y, min.y),
        Vec3::new(max.x, info.max_y, max.y),
    );
    Some(eye.distance(closest))
}

/// Vegetation follows the terrain's chunk entities: hidden terrain hides it too.
fn terrain_visible(scene: &Scene, asset: u32) -> bool {
    scene.entities.iter().any(|entity| {
        matches!(entity.mesh, Some(MeshKind::Imported { asset: id, .. }) if id == asset)
            && scene.is_visible(entity.id)
    })
}

fn create_field(device: &wgpu::Device, size: u32) -> Field {
    let view = |label| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FIELD_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    };
    Field {
        size,
        views: [view("Grass field A"), view("Grass field B")],
        current: 0,
        window: None,
    }
}

fn plant_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    vertex: &str,
    topology: wgpu::PrimitiveTopology,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blade = [wgpu::VertexBufferLayout {
        array_stride: BLADE_BYTES,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Float32x4,4=>Float32x4
        ],
    }];
    let shadow = vertex == "shadow_vs";
    let mesh = shadow || vertex == "model_vs";
    let buffers = [
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<crate::geometry::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2],
        },
        wgpu::VertexBufferLayout {
            array_stride: scatter::INSTANCE_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                3=>Float32x4,4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4
            ],
        },
    ];
    // Single-sample forward passes also write object motion (wind sway).
    let targets = crate::render::forward_targets(samples, true);
    let motion = samples == 1;
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(vertex),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: if mesh {
                &buffers
            } else if vertex == "compact_vs" {
                &blade
            } else {
                &[]
            },
        },
        primitive: wgpu::PrimitiveState {
            topology,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(match (shadow, mesh, motion) {
                (true, _, _) => "shadow_fs",
                (false, true, true) => "model_motion_fs",
                (false, true, false) => "model_fs",
                (false, false, true) => "plant_motion_fs",
                (false, false, false) => "plant_fs",
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: if shadow { &[] } else { &targets },
        }),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blade_segments_fall_with_distance() {
        // Cinematic: six segments, 10 m near distance.
        assert_eq!(blade_segments(6, 1.0, 10.0), 6);
        assert_eq!(blade_segments(6, 2.5, 10.0), 6);
        let mut last = 6;
        for metres in [4.0, 8.0, 15.0, 25.0, 29.0] {
            let segments = blade_segments(6, metres, 10.0);
            assert!((2..=last).contains(&segments), "{metres} m: {segments}");
            last = segments;
        }
        assert_eq!(blade_segments(6, 30.0, 10.0), 1);
        // Low tiers never exceed their own count.
        assert_eq!(blade_segments(2, 1.0, 3.0), 2);
        assert_eq!(blade_segments(1, 1.0, 3.0), 1);
    }

    #[test]
    fn previous_wind_time_steps_back_one_frame_or_holds_still() {
        assert_eq!(previous_time(10.0, 0.25), 9.75);
        assert_eq!(previous_time(10.0, 0.0), 10.0);
        // A scene reload or a stalled frame must not sweep the grass across the screen.
        assert_eq!(previous_time(10.0, 3.0), 10.0);
        assert_eq!(previous_time(10.0, -1.0), 10.0);
    }

    #[test]
    fn uniform_layout_matches_the_wgsl_struct() {
        // 14 vec4 fields, 16 interactors of two vec4s and 3 scatter layers of four.
        assert_eq!(std::mem::size_of::<Uniform>(), (14 + 32 + 12) * 16);
    }

    #[test]
    fn frame_matches_forward_shader() {
        let frame = |source: &'static str| {
            source
                .split_once("struct Frame {")
                .unwrap()
                .1
                .split_once("};")
                .unwrap()
                .0
        };
        assert_eq!(
            frame(include_str!("grass.wgsl")),
            frame(include_str!("../scene.wgsl"))
        );
    }

    #[test]
    fn shaders_parse_and_validate() {
        let sources = [
            blade_source(),
            scatter::compact_source(),
            scatter::shadow_source(),
            scatter::forward_source(),
            format!("{TERRAIN_WGSL}\n{}", include_str!("field.wgsl")),
        ];
        for source in sources {
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .expect("vegetation shaders validate");
        }
    }
}
