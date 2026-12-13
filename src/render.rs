use std::{collections::HashMap, ops::Range, path::Path, time::Duration};

use bytemuck::{Pod, Zeroable};
use eframe::{
    egui::{self, TextureId},
    egui_wgpu::{RenderState, wgpu},
};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

mod cull;
pub(crate) mod fsr3;
mod graph;
mod motion;
mod skinned;
mod taa;
mod upscale;

use crate::{
    ao::{ScreenFrame, ScreenSpace},
    assets::{Asset, SurfaceMaps},
    environment::Environment,
    geometry::{Geometry, Mesh, MeshKind},
    gpu_timer::{GpuTimer, render_stamp},
    graphics::{AmbientOcclusion, RenderStats, Settings, ShadowFilter, Upscaler},
    lod::{self, LodChain, MAX_LEVELS},
    postfx::{DISPLAY_FORMAT, PostFrame, PostProcess},
    scene::Scene,
    shadow::{self, CameraFrustum, Cascade, MAX_CASCADES, StableRange},
    surface::Surfaces,
    visibility::{Bounds, Frustum, diameter, level},
};

/// Scene-linear color target of the forward pass.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Standard depth: 0 at the near plane, 1 at the far plane.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Per-pixel motion in render pixels: previous position minus current, +Y down, no jitter.
/// Single-sample forward passes bind it as color attachment 1 (see `forward_targets`).
pub const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The panoramas are not photometrically calibrated against the analytic sun. This keeps the
/// sky-to-sun ratio of the original look (see scene.wgsl indirect_light).
const HDRI_INTENSITY: f32 = 0.35;
/// Dynamic-offset stride of the per-cascade caster uniform.
const CASTER_STRIDE: u64 = 256;
const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 11 => Float32x2];
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 10] = wgpu::vertex_attr_array![
    2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4,
    6 => Float32x3, 7 => Float32x3, 8 => Float32x3, 9 => Float32x4, 10 => Float32x2,
    12 => Uint32
];
/// Vertex buffer layouts of scene meshes: slot 0 per vertex, slot 1 per instance.
pub const MESH_BUFFERS: [wgpu::VertexBufferLayout<'static>; 2] = [
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<crate::geometry::Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    },
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Instance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    },
];

/// Mirrors `Frame` in scene.wgsl. The first seven fields are a stable prefix.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct FrameUniform {
    view_projection: [[f32; 4]; 4],
    inverse_view_projection: [[f32; 4]; 4],
    light_view_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    shadow_options: [f32; 4],
    atmosphere: [f32; 4],
    view: [[f32; 4]; 4],
    cascades: [[[f32; 4]; 4]; MAX_CASCADES],
    cascade_texels: [f32; 4],
    cascade_depths: [f32; 4],
    shadow_filter: [f32; 4],
    shadow_range: [f32; 4],
    screen: [f32; 4],
    effects: [f32; 4],
    sun_color: [f32; 4],
    ambient_sh: [[f32; 4]; 9],
    cloud_shadow_map: [f32; 4],
    /// Unjittered camera of the previous frame, for object motion.
    previous_view_projection: [[f32; 4]; 4],
}

#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
#[repr(C)]
struct Instance {
    model: [[f32; 4]; 4],
    normal: [[f32; 3]; 3],
    color_metallic: [f32; 4],
    roughness_selected: [f32; 2],
    /// One plus the first vec4 of this instance's motion record (motion.rs), 0 when static.
    motion: u32,
}

struct MeshBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl MeshBuffers {
    fn new(device: &wgpu::Device, mesh: &Mesh) -> Self {
        Self {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scene mesh vertices"),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scene mesh indices"),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: mesh.indices.len() as u32,
        }
    }
}

// Concatenated ranges let one multi-draw share vertex/index bindings.
// Keep full.vertices individually addressable for imported skinning sources.
struct Levels {
    chain: LodChain,
    packed: MeshBuffers,
    ranges: Vec<Range<u32>>,
}

struct GpuMesh {
    kind: MeshKind,
    bounds: Bounds,
    full: MeshBuffers,
    reduced: Option<Levels>,
    material: wgpu::BindGroup,
    /// Alpha-masked materials need a fragment stage in depth-only passes.
    alpha_tested: bool,
}

impl GpuMesh {
    fn new(
        device: &wgpu::Device,
        kind: MeshKind,
        mesh: &std::sync::Arc<Mesh>,
        material: wgpu::BindGroup,
        alpha_tested: bool,
    ) -> Self {
        let chain = lod::lod_chain(kind, mesh);
        let mut bounds = Bounds::from_mesh(mesh).expect("GPU mesh has positions");
        let (full, reduced) = if chain.levels.len() > 1 {
            let mut all = Mesh::default();
            let mut ranges = Vec::with_capacity(chain.levels.len());
            // The skinning stream uses source vertex order. Meshopt can
            // reorder level zero, so retain the original indices at the front.
            for m in std::iter::once(mesh).chain(chain.levels.iter().skip(1)) {
                let base = all.vertices.len() as u32;
                let start = all.indices.len() as u32;
                all.vertices.extend_from_slice(&m.vertices);
                all.indices.extend(m.indices.iter().map(|i| i + base));
                ranges.push(start..all.indices.len() as u32);
                bounds = bounds.union(Bounds::from_mesh(m).unwrap());
            }
            let packed = MeshBuffers::new(device, &all);
            let vertices = if matches!(kind, MeshKind::Imported { .. }) {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Skin source"),
                    contents: bytemuck::cast_slice(&mesh.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            } else {
                packed.vertices.clone()
            };
            let full = MeshBuffers {
                vertices,
                indices: packed.indices.clone(),
                index_count: mesh.indices.len() as u32,
            };
            (
                full,
                Some(Levels {
                    chain,
                    packed,
                    ranges,
                }),
            )
        } else {
            (MeshBuffers::new(device, mesh), None)
        };
        Self {
            kind,
            bounds,
            full,
            reduced,
            material,
            alpha_tested,
        }
    }
    fn levels(&self) -> usize {
        self.reduced.as_ref().map_or(1, |l| l.ranges.len())
    }
    fn range(&self, i: usize) -> Range<u32> {
        self.reduced
            .as_ref()
            .map_or(0..self.full.index_count, |l| l.ranges[i].clone())
    }
    fn bind(&self, pass: &mut wgpu::RenderPass<'_>) {
        let buffers = self.reduced.as_ref().map_or(&self.full, |l| &l.packed);
        pass.set_vertex_buffer(0, buffers.vertices.slice(..));
        pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
    }
}

struct Pipelines {
    depth: wgpu::RenderPipeline,
    depth_alpha: wgpu::RenderPipeline,
    mesh: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
}

struct Targets {
    size: [u32; 2],
    output: [u32; 2],
    samples: u32,
    hdr: wgpu::TextureView,
    display: wgpu::TextureView,
    multisampled_color: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    /// Motion vectors, single-sample targets only (TAA never runs with MSAA).
    velocity: Option<wgpu::TextureView>,
    texture_id: TextureId,
}

struct ShadowTarget {
    size: u32,
    layers: u32,
    /// One depth attachment per cascade.
    slices: Vec<wgpu::TextureView>,
    array: wgpu::TextureView,
}

#[derive(Default)]
struct Batches {
    groups: Vec<Vec<Instance>>,
    ranges: Vec<Range<u32>>,
    graphs: graph::Draws,
}

impl Batches {
    fn clear(&mut self, len: usize) {
        self.graphs.clear();
        self.groups.resize_with(len, Vec::new);
        for group in &mut self.groups {
            group.clear();
        }
    }

    fn push(&mut self, graph: Option<graph::Key>, batch: usize, instance: Instance) {
        if let Some(key) = graph {
            self.graphs.push(key, batch, instance);
        } else {
            self.groups[batch].push(instance);
        }
    }

    fn flatten(&mut self, output: &mut Vec<Instance>) {
        self.ranges.clear();
        for group in &self.groups {
            let first = output.len() as u32;
            output.extend_from_slice(group);
            self.ranges.push(first..output.len() as u32);
        }
        self.graphs.flatten(output);
    }
}

fn parallel<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if items.len() < 2048 {
        for (i, item) in items.iter_mut().enumerate() {
            f(i, item);
        }
        return;
    }
    let chunk = items.len().div_ceil(4);
    std::thread::scope(|scope| {
        for (j, part) in items.chunks_mut(chunk).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, item) in part.iter_mut().enumerate() {
                    f(j * chunk + i, item);
                }
            });
        }
    });
}

#[derive(Clone, Copy)]
struct Candidate {
    root: bool,
    id: u32,
    /// Model matrix of the previous frame, equal to `model` without object motion.
    previous: Mat4,
    transform: crate::scene::Transform,
    local: Bounds,
    instance: Instance,
    casts: [bool; MAX_CASCADES],
    lod: usize,
    entity: usize,
    mesh: usize,
    model: Mat4,
    bounds: Bounds,
    /// Bounds in the sun's view space, for cascade fitting and caster culling.
    light_bounds: Bounds,
    visible: bool,
}

/// Sun shadow state of one frame.
struct ShadowFrame {
    cascades: Vec<Cascade>,
    fade: (f32, f32),
}

pub struct View<'a> {
    pub vegetation: crate::vegetation::VegetationFrame<'a>,
    pub size: [u32; 2],
    pub native_size: [u32; 2],
    pub view_projection: Mat4,
    pub eye: Vec3,
    pub focus_distance: f32,
    pub scene: &'a Scene,
    pub selected: Option<u32>,
    pub settings: Settings,
}

/// Camera and sun state handed to viewport hooks each frame.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct HookFrame {
    pub sky: crate::atmosphere::SkySettings,
    pub view_projection: Mat4,
    pub view: Mat4,
    pub projection: Mat4,
    pub eye: Vec3,
    /// Unit direction toward the sun.
    pub sun_direction: Vec3,
    /// Scene-linear tint before atmospheric transmittance.
    pub sun_color: Vec3,
    /// Sun illuminance scale as used by scene shading (`Scene::sun.intensity`).
    pub sun_intensity: f32,
    /// Render target size in pixels.
    pub size: [u32; 2],
    /// Sample count of the forward pass attachments (1 or 4).
    pub sample_count: u32,
    pub time: f32,
}

/// Extension point for systems that draw into the viewport's forward pass, such as the
/// atmosphere module's sky or vegetation. Pipelines must use `forward_targets` color targets
/// (HDR, plus velocity when single-sampled) and `DEPTH_FORMAT` depth with
/// `HookFrame::sample_count` samples. Group 0 is bound to the
/// frame uniform (`Renderer::frame_layout`) before every call.
pub trait ViewportHook {
    /// Called once per frame before any pass is encoded.
    fn prepare(&mut self, _device: &wgpu::Device, _queue: &wgpu::Queue, _frame: &HookFrame) {}
    /// Sky only. Read immediately after prepare, before this frame's uniform upload.
    fn lighting(&self) -> Option<SkyLighting> {
        None
    }
    /// Optional group 2 sky-view and cloud shadow textures, with shadow centre, extent and enable flag.
    fn sky_environment(&self) -> Option<(&wgpu::BindGroup, [f32; 4])> {
        None
    }
    /// Forward pass: draw scene-linear radiance (before exposure).
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>);
    /// Depth prepass, when one runs: write depth so ambient occlusion sees the geometry.
    fn draw_depth(&self, _pass: &mut wgpu::RenderPass<'_>) {}
    /// Shadow caster pass for one cascade. Group 0 holds the cascade's world-to-clip matrix
    /// (`Renderer::caster_layout`, see caster.wgsl).
    fn draw_caster(&self, _pass: &mut wgpu::RenderPass<'_>, _cascade: usize) {}
}

/// Lighting supplied by a sky model instead of the built-in procedural sky.
#[derive(Clone, Copy, Debug)]
pub struct SkyLighting {
    /// Multiplied by Scene sun color and intensity. (1, 1, 1) means no attenuation.
    pub sun_transmittance: Vec3,
    /// Sky irradiance / pi as order-2 spherical harmonics (same basis as
    /// `environment::evaluate_sh`), in the same units as sun radiance.
    pub ambient_sh: [Vec3; 9],
}

// Scene has no revision counter. Compare all render inputs, including
// the parent links, before reusing a hierarchy's transforms and bounds.
// Graphs and deformed meshes retain their per-frame update paths.
#[derive(PartialEq)]
struct EntityKey {
    parent: Option<u32>,
    id: u32,
    kind: Option<MeshKind>,
    hidden: bool,
    selected: bool,
    transform: crate::scene::Transform,
    material: crate::scene::Material,
}
impl EntityKey {
    fn read(e: &crate::scene::Entity, selected: Option<u32>) -> Self {
        Self {
            id: e.id,
            parent: e.parent,
            kind: e.mesh,
            hidden: e.hidden,
            selected: selected == Some(e.id),
            transform: e.transform,
            material: e.material,
        }
    }
}
pub struct Renderer {
    motion: motion::Motion,
    entity_keys: Vec<EntityKey>,
    last_light: Option<Mat4>,
    reuse_inputs: bool,
    vegetation: crate::vegetation::gpu::VegetationRenderer,
    state: RenderState,
    adapter_name: String,
    frame_uniform: wgpu::Buffer,
    frame_layout: wgpu::BindGroupLayout,
    frame_group: wgpu::BindGroup,
    shadow: ShadowTarget,
    lighting_layout: wgpu::BindGroupLayout,
    lighting_group: wgpu::BindGroup,
    lighting_dirty: bool,
    shadow_sampler: wgpu::Sampler,
    point_sampler: wgpu::Sampler,
    caster_layout: wgpu::BindGroupLayout,
    caster_uniform: wgpu::Buffer,
    caster_group: wgpu::BindGroup,
    caster_pipeline: wgpu::RenderPipeline,
    caster_alpha_pipeline: wgpu::RenderPipeline,
    single_sample: Pipelines,
    multisample: Option<Pipelines>,
    screen_space: ScreenSpace,
    post: PostProcess,
    temporal: taa::Temporal,
    reconstruction: upscale::Reconstruction,
    capture_mode: Option<Upscaler>,
    #[cfg(windows)]
    pub(crate) generate_frames: bool,
    #[cfg(windows)]
    pub(crate) generation_inputs: Option<fsr3::GenerationInputs>,
    meshes: Vec<GpuMesh>,
    mesh_indices: HashMap<MeshKind, usize>,
    skinned: HashMap<u32, usize>,
    graphs: graph::Cache,
    gpu_threshold: usize,
    gpu: Option<cull::Culling>,
    lod_history: HashMap<u32, usize>,
    candidates: Vec<Option<Candidate>>,
    caster_bounds: Vec<Bounds>,
    instances: Vec<Instance>,
    batches: Batches,
    cascade_batches: [Batches; MAX_CASCADES],
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    targets: Option<Targets>,
    stats: RenderStats,
    timer: Option<GpuTimer>,
    gpu_time: Option<Duration>,
    gpu_sample: Option<Duration>,
    environment: Environment,
    surfaces: Surfaces,
    shadow_range: StableRange,
    /// Cascades as last rendered, so far cascades can skip alternate frames.
    shadow_cache: Vec<Cascade>,
    shadow_tick: u64,
    sky: Option<Box<dyn ViewportHook>>,
    extras: Option<Box<dyn ViewportHook>>,
    sky_lighting: Option<SkyLighting>,
    clock: std::time::Instant,
}

impl Renderer {
    pub fn new(state: RenderState, geometry: &Geometry) -> Self {
        let device = &state.device;
        let descriptor = state.adapter.get_info();
        let adapter_name = format!("{} · {:?}", descriptor.name, descriptor.backend);
        let color_features = state.adapter.get_texture_format_features(HDR_FORMAT).flags;
        let depth_features = state
            .adapter
            .get_texture_format_features(DEPTH_FORMAT)
            .flags;
        let msaa = color_features.sample_count_supported(4)
            && depth_features.sample_count_supported(4)
            && color_features.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);

        let frame_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Viewport uniforms"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Viewport uniforms"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, false),
                // Previous transforms of moving instances (motion.rs).
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let motion = motion::Motion::new(device);
        let frame_group =
            motion::frame_group(device, &frame_layout, &frame_uniform, &motion.buffer);

        let fragment = wgpu::ShaderStages::FRAGMENT;
        let lighting_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun shadows and screen-space lighting"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fragment,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fragment,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Sun depth comparison"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let point_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Sun depth blocker search"),
            ..Default::default()
        });
        let shadow = shadow_target(device, 1, 1);
        let environment = Environment::new(device, &state.queue);
        let mut surfaces = Surfaces::new(device, &state.queue);
        let screen_space = ScreenSpace::new(device, msaa);
        let lighting_group = lighting_group(
            device,
            &lighting_layout,
            &shadow,
            &shadow_sampler,
            &point_sampler,
            screen_space.output(),
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Framework forward shading"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let forward_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Viewport forward pipeline layout"),
            bind_group_layouts: &[
                &frame_layout,
                &lighting_layout,
                &environment.layout,
                &surfaces.layout,
            ],
            push_constant_ranges: &[],
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Viewport sky pipeline layout"),
            bind_group_layouts: &[&frame_layout, &lighting_layout, &environment.layout],
            push_constant_ranges: &[],
        });

        let caster_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow cascade matrix"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX, true)],
        });
        let caster_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow cascade matrices"),
            size: CASTER_STRIDE * MAX_CASCADES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let caster_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow cascade matrix"),
            layout: &caster_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &caster_uniform,
                    offset: 0,
                    size: wgpu::BufferSize::new(64),
                }),
            }],
        });
        let caster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shadow casters"),
            source: wgpu::ShaderSource::Wgsl(include_str!("caster.wgsl").into()),
        });
        let caster_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Shadow caster pipeline layout"),
                bind_group_layouts: &[&caster_layout, &surfaces.layout],
                push_constant_ranges: &[],
            });
        let caster = |fragment: Option<&str>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if fragment.is_some() {
                    "Alpha-tested shadow casters"
                } else {
                    "Shadow casters"
                }),
                layout: Some(&caster_pipeline_layout),
                vertex: vertex_stage(&caster_shader, "caster_vs", &MESH_BUFFERS),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SHADOW_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    // Receivers apply normal-offset and slope bias scaled by texel size.
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: fragment.map(|entry| wgpu::FragmentState {
                    module: &caster_shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                multiview: None,
                cache: None,
            })
        };
        let caster_pipeline = caster(None);
        let caster_alpha_pipeline = caster(Some("caster_alpha_fs"));

        let pipelines = |samples| Pipelines {
            depth: depth_pipeline(device, &shader, &forward_layout, "depth_vs", None, samples),
            depth_alpha: depth_pipeline(
                device,
                &shader,
                &forward_layout,
                "depth_vs",
                Some("depth_alpha_fs"),
                samples,
            ),
            mesh: color_pipeline(
                device,
                &shader,
                &forward_layout,
                ["mesh_vs", "mesh_fs"],
                Some("mesh_motion_fs"),
                &MESH_BUFFERS,
                samples,
            ),
            sky: color_pipeline(
                device,
                &shader,
                &sky_layout,
                ["sky_vs", "sky_fs"],
                None,
                &[],
                samples,
            ),
        };
        let single_sample = pipelines(1);
        let multisample = msaa.then(|| pipelines(4));
        let post = PostProcess::new(device);
        let temporal = taa::Temporal::new(device);
        let reconstruction = upscale::Reconstruction::new(device);

        let default_maps = SurfaceMaps::default();
        let defaults = surfaces.material(device, &state.queue, &default_maps);
        let meshes: Vec<_> = geometry
            .meshes
            .iter()
            .map(|(kind, mesh)| GpuMesh::new(device, *kind, mesh, defaults.clone(), false))
            .collect();
        let mesh_indices = meshes
            .iter()
            .enumerate()
            .map(|(index, mesh)| (mesh.kind, index))
            .collect();
        let instance_capacity = 128;
        let instance_buffer = create_instance_buffer(device, instance_capacity);
        let vegetation = crate::vegetation::gpu::VegetationRenderer::new(
            device,
            state.adapter.get_downlevel_capabilities().flags,
            &caster_layout,
            &frame_layout,
            &lighting_layout,
            &environment.layout,
            msaa,
        );
        let timer = GpuTimer::new(device, &state.queue);

        Self {
            motion,
            entity_keys: vec![],
            last_light: None,
            reuse_inputs: false,
            vegetation,
            // At ~900 candidates direct was cheaper. At ~4,800 the
            // retained GPU path saved CPU time even with two depth passes.
            gpu_threshold: match std::env::var("FRAMEWORK_GPU_CULLING").as_deref() {
                Ok("off") => usize::MAX,
                Ok("on") => 1,
                _ => 2048,
            },
            gpu: None,
            state,
            adapter_name,
            frame_uniform,
            frame_layout,
            frame_group,
            shadow,
            lighting_layout,
            lighting_group,
            lighting_dirty: false,
            shadow_sampler,
            point_sampler,
            caster_layout,
            caster_uniform,
            caster_group,
            caster_pipeline,
            caster_alpha_pipeline,
            single_sample,
            multisample,
            screen_space,
            post,
            temporal,
            reconstruction,
            capture_mode: upscale::Reconstruction::capture_mode(),
            #[cfg(windows)]
            generate_frames: false,
            #[cfg(windows)]
            generation_inputs: None,
            meshes,
            mesh_indices,
            skinned: HashMap::new(),
            graphs: graph::Cache::default(),
            lod_history: HashMap::new(),
            candidates: Vec::new(),
            caster_bounds: Vec::new(),
            instances: Vec::with_capacity(instance_capacity),
            batches: Batches::default(),
            cascade_batches: Default::default(),
            instance_buffer,
            instance_capacity,
            targets: None,
            stats: RenderStats::default(),
            timer,
            gpu_time: None,
            gpu_sample: None,
            environment,
            surfaces,
            shadow_range: StableRange::default(),
            shadow_cache: Vec::new(),
            shadow_tick: 0,
            sky: None,
            extras: None,
            sky_lighting: None,
            clock: std::time::Instant::now(),
        }
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn supports_asset(&self, asset: &Asset) -> bool {
        let limits = self.state.device.limits();
        asset.parts.iter().all(|part| {
            (size_of_val(part.mesh.vertices.as_slice()) as u64) <= limits.max_buffer_size
                && (size_of_val(part.mesh.indices.as_slice()) as u64) <= limits.max_buffer_size
                && [
                    &part.maps.base_color,
                    &part.maps.normal,
                    &part.maps.metal_rough,
                    &part.maps.occlusion,
                ]
                .into_iter()
                .flatten()
                .all(|image| image.width.max(image.height) <= limits.max_texture_dimension_2d)
        })
    }

    pub fn register_mesh(&mut self, kind: MeshKind, mesh: &Mesh, maps: &SurfaceMaps) {
        self.entity_keys.clear();
        self.clear_skinned();

        let material = self
            .surfaces
            .material(&self.state.device, &self.state.queue, maps);
        let alpha_tested = maps.alpha_cutoff.is_some();
        let owned = std::sync::Arc::new(Mesh {
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
        });
        let gpu = GpuMesh::new(&self.state.device, kind, &owned, material, alpha_tested);
        if let Some(&index) = self.mesh_indices.get(&kind) {
            self.meshes[index] = gpu;
        } else {
            self.mesh_indices.insert(kind, self.meshes.len());
            self.meshes.push(gpu);
        }
    }

    /// Drops imported meshes and per-scene history, for example when another scene opens.
    pub fn clear_imported_meshes(&mut self) {
        self.entity_keys.clear();
        self.clear_skinned();
        self.meshes
            .retain(|mesh| !matches!(mesh.kind, MeshKind::Imported { .. }));
        self.mesh_indices.clear();
        self.mesh_indices.extend(
            self.meshes
                .iter()
                .enumerate()
                .map(|(index, mesh)| (mesh.kind, index)),
        );
        self.lod_history.clear();
        self.surfaces.clear();
        self.shadow_range = StableRange::default();
        self.post.reset_history();
        self.temporal.reset();
    }

    /// Loads an equirectangular HDR panorama for the backdrop and image-based lighting.
    /// Prefiltered results are cached by path, so swapping back to a panorama is instant.
    pub fn set_environment(
        &mut self,
        path: &Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.environment
            .load(&self.state.device, &self.state.queue, path)
    }

    pub fn load_environment(
        &mut self,
        path: &Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.set_environment(path)
    }

    pub fn has_environment(&self) -> bool {
        self.environment.available
    }

    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    pub fn gpu_time(&self) -> Option<Duration> {
        self.gpu_time
    }

    pub fn gpu_sample(&self) -> Option<Duration> {
        self.gpu_sample
    }

    /// GPU time of each viewport pass in the newest timed frame, in submission order.
    pub fn gpu_passes(&self) -> &[(&'static str, Duration)] {
        self.timer.as_ref().map_or(&[], |timer| timer.passes())
    }

    /// Read the most recently rendered, tone-mapped viewport image back to the CPU.
    /// The display target already holds sRGB-encoded 8-bit color.
    pub fn read_display(&self) -> Result<image::RgbaImage, String> {
        let targets = self
            .targets
            .as_ref()
            .ok_or("The viewport has not been rendered yet.")?;
        let texture = targets.display.texture();
        let [width, height] = targets.output;
        let unpadded = width * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let device = &self.state.device;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Viewport capture readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Viewport capture"),
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self.state.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .map_err(|error| format!("The GPU did not finish the capture: {error}"))?;
        receiver
            .recv()
            .map_err(|_| "The capture readback was cancelled.".to_string())?
            .map_err(|error| format!("Could not map the capture buffer: {error}"))?;
        let mapped = buffer.slice(..).get_mapped_range();
        let mut pixels = Vec::with_capacity(unpadded as usize * height as usize);
        for row in mapped.chunks_exact(padded as usize) {
            pixels.extend_from_slice(&row[..unpadded as usize]);
        }
        drop(mapped);
        buffer.unmap();
        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "The capture buffer has an unexpected size.".to_string())
    }

    pub fn render(&mut self, mut view: View<'_>) -> egui::TextureId {
        if let Some(mode) = self.capture_mode {
            view.settings.upscaler = mode;
        }
        if self.temporal.debug == taa::DebugView::Fxaa {
            view.settings.aa = crate::graphics::AntiAliasing::Fxaa;
        } else if self.temporal.debug == taa::DebugView::Motion {
            // The debug shader loads velocity at display pixel coordinates.
            view.settings.upscaler = Upscaler::Off;
        }
        // FSR 3.1 replaces TAA and needs its context before sizes are chosen. Without it, the
        // FSR 1 mode with the same ratio runs instead.
        let max_side = self.state.device.limits().max_texture_dimension_2d;
        let fsr3 = self.reconstruction.fsr3_ready(
            &self.state.device,
            view.settings.upscaler,
            view.native_size.map(|side| side.clamp(1, max_side)),
        );
        if fsr3 {
            view.settings.aa = crate::graphics::AntiAliasing::Taa;
        } else {
            view.settings.upscaler = view.settings.upscaler.fsr1_fallback();
        }
        #[cfg(windows)]
        if self.generate_frames {
            // TAA produces the same resolved camera/object velocity as FSR 3.1.
            view.settings.aa = crate::graphics::AntiAliasing::Taa;
            view.size = view.native_size;
        }
        self.surfaces
            .poll(&self.state.device, &self.state.queue, |old, new| {
                for mesh in &mut self.meshes {
                    if &mesh.material == old {
                        mesh.material = new.clone();
                    }
                }
            });
        let settings = view.settings;
        let (timing_slot, gpu_sample) = self
            .timer
            .as_mut()
            .map_or((None, None), |timer| timer.begin_frame(&self.state.device));
        self.gpu_time = gpu_sample.or(self.gpu_time);
        self.gpu_sample = gpu_sample;
        if self.capture_mode.is_some()
            && let Some(sample) = gpu_sample
            && std::env::var_os("FRAMEWORK_FSR_TIMINGS").is_some()
            && let Some((label, pass)) = self
                .gpu_passes()
                .iter()
                .find(|(name, _)| matches!(*name, "FSR 4" | "FSR 3.1"))
        {
            eprintln!(
                "GPU ms {:.4} {label} {:.4}",
                sample.as_secs_f64() * 1000.,
                pass.as_secs_f64() * 1000.
            );
        }
        let temporal = self.temporal.enabled(settings.aa);
        let sample_count = if !temporal && settings.aa.msaa() && self.multisample.is_some() {
            4
        } else {
            1
        };
        let output = if settings.upscaler == Upscaler::Off {
            view.size
        } else {
            view.native_size
        };
        view.size = settings.upscaler.render_size(view.size);
        let resized = self.resize(view.size, output, sample_count);
        let size = self.targets.as_ref().expect("viewport targets").size;
        self.temporal.fsr3_phases = self
            .targets
            .as_ref()
            .filter(|_| fsr3)
            .map(|targets| fsr3::jitter_phases(size[0], targets.output[0]));

        let camera = CameraFrustum::from_view_projection(view.view_projection);
        let camera_view = camera.map_or(Mat4::IDENTITY, |camera| {
            Mat4::look_to_rh(camera.eye, camera.forward, camera.up)
        });
        let frame = self.temporal.prepare(
            &self.state.device,
            &self.state.queue,
            self.targets.as_ref().unwrap(),
            &view,
            resized,
        );
        let render_vp = frame.jittered(size);
        let projection = render_vp * camera_view.inverse();
        let sun_settings = view.scene.sun;
        let azimuth = sun_settings.azimuth.to_radians();
        let elevation = sun_settings.elevation.to_radians();
        let sky = view.scene.sky.sanitized();
        let sun = if sky.enabled {
            sky.time_of_day.sun_direction()
        } else {
            Vec3::new(
                elevation.cos() * azimuth.cos(),
                elevation.sin(),
                elevation.cos() * azimuth.sin(),
            )
        };
        let light_view = shadow::light_view(sun);
        let receivers = self.prepare_candidates(&view, light_view);
        // Object motion only matters while temporal history is valid. Camera cuts, the first
        // frame and resets give every pixel zero motion, as the camera pass already does.
        let object_motion = frame.valid && sample_count == 1;
        self.assign_motion(object_motion);

        // Sun shadows: fit cascades to the visible receivers within the shadow distance.
        let wants_shadows = settings.shadows && sun_settings.intensity > 0.0 && sun.y > 0.0;
        let mut shadow_frame =
            camera
                .filter(|_| wants_shadows)
                .zip(receivers)
                .and_then(|(camera, receivers)| {
                    let (closest, farthest) = camera.depth_range(receivers);
                    let reach = settings.shadow_distance.max(view.focus_distance * 1.5);
                    let near = closest.max(camera.near).max(0.05);
                    let far = farthest.min(reach).min(camera.far);
                    (far > near).then(|| {
                        let (near, far) = self.shadow_range.update(near, far);
                        let count = settings.shadow_cascades.clamp(1, MAX_CASCADES as u32) as usize;
                        ShadowFrame {
                            cascades: shadow::fit_cascades(
                                light_view,
                                &camera,
                                (near, far),
                                count,
                                settings.shadow_size,
                                &self.caster_bounds,
                            ),
                            fade: (far * 0.85, far),
                        }
                    })
                });
        let (shadow_size, layers) = shadow_frame.as_ref().map_or((1, 1), |frame| {
            (settings.shadow_size.max(64), frame.cascades.len() as u32)
        });
        if self.shadow.size != shadow_size || self.shadow.layers != layers {
            self.shadow = shadow_target(&self.state.device, shadow_size, layers);
            self.lighting_dirty = true;
            self.shadow_cache.clear();
        }
        // Cascades past the second cover distant receivers at coarse texels, so each refreshes
        // every other frame (alternating) and keeps the matrix its depth slice was drawn with.
        let mut refresh = [true; MAX_CASCADES];
        if let Some(frame) = &mut shadow_frame {
            self.shadow_tick = self.shadow_tick.wrapping_add(1);
            if self.shadow_cache.len() == frame.cascades.len() {
                for index in 2..frame.cascades.len() {
                    if (self.shadow_tick + index as u64) % 2 == 1 {
                        frame.cascades[index] = self.shadow_cache[index];
                        refresh[index] = false;
                    }
                }
            }
            self.shadow_cache.clone_from(&frame.cascades);
        } else {
            self.shadow_cache.clear();
        }

        // Screen-space effects need the camera decomposition; contact shadows need the sun.
        let effects = Settings {
            ao: if camera.is_some() {
                settings.ao
            } else {
                AmbientOcclusion::Off
            },
            contact_shadows: settings.contact_shadows && wants_shadows && camera.is_some(),
            ..settings
        };
        let prepass = effects.screen_space_lighting();
        {
            let targets = self.targets.as_ref().expect("viewport targets");
            if self.screen_space.prepare(
                &self.state.device,
                &targets.depth,
                size,
                sample_count,
                &effects,
                resized,
            ) {
                self.lighting_dirty = true;
            }
            let hdr = self.temporal.output().unwrap_or(&targets.hdr);
            let (hdr, changed) = self.reconstruction.prepare(
                &self.state.device,
                &self.state.queue,
                &settings,
                hdr,
                targets.output,
                resized || frame.source_changed,
                fsr3,
            );
            self.post.prepare_targets(
                &self.state.device,
                hdr,
                targets.output,
                settings.bloom_mips,
                changed,
            );
        }

        if self.lighting_dirty {
            self.lighting_group = lighting_group(
                &self.state.device,
                &self.lighting_layout,
                &self.shadow,
                &self.shadow_sampler,
                &self.point_sampler,
                self.screen_space.output(),
            );
            self.lighting_dirty = false;
        }

        self.upload_instances(&view, shadow_frame.as_ref(), light_view);
        let occlusion = settings.culling && self.gpu.as_ref().is_some_and(|g| g.active());

        let device = &self.state.device;
        let queue = &self.state.queue;
        let hook_frame = HookFrame {
            sky,
            view_projection: render_vp,
            view: camera_view,
            projection,
            eye: view.eye,
            sun_direction: sun,
            sun_color: sun_settings.color,
            sun_intensity: sun_settings.intensity,
            size,
            sample_count,
            time: self.clock.elapsed().as_secs_f32(),
        };
        for hook in [self.sky.as_mut(), self.extras.as_mut()]
            .into_iter()
            .flatten()
        {
            hook.prepare(device, queue, &hook_frame);
        }

        // Lighting inputs: panorama, sky module, or the built-in procedural sky.
        let atmosphere = view.scene.atmosphere;
        let panorama = self.sky.is_none() && atmosphere.environment && self.environment.available;
        let (sun_color, ambient_source, ambient) = if panorama {
            (
                procedural_sun_color(sun),
                1.0,
                self.environment.irradiance(),
            )
        } else if let Some(sky) = self
            .sky
            .as_ref()
            .and_then(|sky| sky.lighting())
            .or(self.sky_lighting)
        {
            (sky.sun_transmittance, 2.0, sky.ambient_sh)
        } else {
            (procedural_sun_color(sun), 0.0, [Vec3::ZERO; 9])
        };
        let mut cascades = [[[0.0; 4]; 4]; MAX_CASCADES];
        let mut texels = [1.0; 4];
        let mut depths = [1.0; 4];
        if let Some(frame) = &shadow_frame {
            for (index, cascade) in frame.cascades.iter().enumerate() {
                cascades[index] = cascade.matrix.to_cols_array_2d();
                texels[index] = cascade.texel_size;
                depths[index] = cascade.depth_range;
            }
        }
        let first_cascade = shadow_frame
            .as_ref()
            .map_or(Mat4::IDENTITY, |frame| frame.cascades[0].matrix);
        let softness = settings.shadow_softness.max(0.1);
        let blocker_taps = if settings.shadow_filter == ShadowFilter::Pcss {
            (settings.shadow_samples / 2).clamp(4, 16)
        } else {
            0
        };
        let sky_environment = self.sky.as_ref().and_then(|hook| hook.sky_environment());
        let uniforms = FrameUniform {
            cloud_shadow_map: sky_environment.map_or([0.; 4], |(_, params)| params),
            view_projection: render_vp.to_cols_array_2d(),
            inverse_view_projection: render_vp.inverse().to_cols_array_2d(),
            light_view_projection: first_cascade.to_cols_array_2d(),
            eye: view.eye.extend(0.0).to_array(),
            sun: sun.extend(sun_settings.intensity).to_array(),
            shadow_options: [
                shadow_frame
                    .as_ref()
                    .map_or(0.0, |frame| frame.cascades.len() as f32),
                softness,
                0.0,
                f32::from(shadow_frame.is_some()),
            ],
            atmosphere: if sky_environment.is_some() {
                let bottom = crate::atmosphere::model::EARTH_RADIUS_KM;
                let radius = bottom + (view.eye.y.max(0.) + 2.) * 0.001;
                [
                    sky.fog_density,
                    sky.fog_falloff,
                    -1.,
                    std::f32::consts::PI - (bottom / radius).asin(),
                ]
            } else {
                [
                    atmosphere.fog_density,
                    atmosphere.haze,
                    f32::from(panorama),
                    atmosphere.environment_rotation.to_radians(),
                ]
            },
            view: camera_view.to_cols_array_2d(),
            cascades,
            cascade_texels: texels,
            cascade_depths: depths,
            shadow_filter: [
                settings.shadow_samples.clamp(1, 64) as f32,
                blocker_taps as f32,
                // Angular radius of the sun disc widened by the softness preference.
                0.0093 * softness,
                0.012 * softness,
            ],
            shadow_range: shadow_frame
                .as_ref()
                .map_or([1.0e6, 1.0e6, 0.0, 0.0], |frame| {
                    [frame.fade.0, frame.fade.1, 0.06, 0.0]
                }),
            screen: [
                size[0] as f32,
                size[1] as f32,
                1.0 / size[0] as f32,
                1.0 / size[1] as f32,
            ],
            effects: [
                f32::from(prepass),
                HDRI_INTENSITY,
                view.vegetation.time,
                f32::from(object_motion),
            ],
            sun_color: (sun_color * sun_settings.color)
                .extend(ambient_source)
                .to_array(),
            ambient_sh: ambient.map(|coefficient| coefficient.extend(0.0).to_array()),
            previous_view_projection: frame.previous.to_cols_array_2d(),
        };
        queue.write_buffer(&self.frame_uniform, 0, bytemuck::bytes_of(&uniforms));
        if let Some(frame) = &shadow_frame {
            let mut matrices = vec![0u8; CASTER_STRIDE as usize * frame.cascades.len()];
            for (index, cascade) in frame.cascades.iter().enumerate() {
                let start = index * CASTER_STRIDE as usize;
                matrices[start..start + 64]
                    .copy_from_slice(bytemuck::bytes_of(&cascade.matrix.to_cols_array()));
            }
            queue.write_buffer(&self.caster_uniform, 0, &matrices);
        }
        if prepass {
            self.screen_space.write(
                queue,
                &ScreenFrame {
                    projection,
                    sun: camera_view.transform_vector3(sun).normalize_or_zero(),
                    radius: view.scene.post.ao_radius,
                    intensity: view.scene.post.ao_intensity,
                },
                &effects,
            );
        }
        let targets = self.targets.as_ref().expect("viewport targets");
        let fxaa = settings.aa.fxaa() || (settings.aa.msaa() && sample_count == 1);
        let scale = targets.output[1] as f32 / view.native_size[1].max(1) as f32;
        let sharpen = (1.0 - scale).clamp(0.0, 0.5) * 0.29;
        self.post.prepare(
            queue,
            &PostFrame {
                look: view.scene.post,
                bloom_mips: settings.bloom_mips,
                fxaa,
                sharpen,
            },
        );

        self.stats.size = size;
        self.stats.native_size = view.native_size;
        self.stats.msaa = sample_count;
        self.stats.cascades = shadow_frame
            .as_ref()
            .map_or(0, |frame| frame.cascades.len() as u32);

        let pipelines = self
            .multisample
            .as_ref()
            .filter(|_| sample_count > 1)
            .unwrap_or(&self.single_sample);
        let mut stamps = timing_slot
            .zip(self.timer.as_ref())
            .map(|(slot, timer)| timer.timestamps(slot));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Framework viewport"),
        });
        if let Some(gpu) = &mut self.gpu {
            gpu.encode(&mut encoder, targets, false, &mut stamps);
        }
        self.vegetation.prepare(
            device,
            queue,
            &mut encoder,
            &mut stamps,
            &crate::vegetation::gpu::VegetationView {
                culling: settings.culling,
                cascades: shadow_frame
                    .as_ref()
                    .map_or(&[], |frame| frame.cascades.as_slice()),
                scene: view.scene,
                view_projection: render_vp,
                eye: view.eye,
                frame: &view.vegetation,
            },
        );

        if let Some(frame) = &shadow_frame {
            for index in (0..frame.cascades.len()).filter(|&index| refresh[index]) {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Sun shadow cascade"),
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow.slices[index],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: render_stamp(&mut stamps, "Shadow cascades"),
                    ..Default::default()
                });
                pass.set_bind_group(
                    0,
                    &self.caster_group,
                    &[(index as u64 * CASTER_STRIDE) as u32],
                );
                self.draw_meshes(
                    &mut pass,
                    &self.cascade_batches[index],
                    index + 1,
                    1,
                    Some([&self.caster_pipeline, &self.caster_alpha_pipeline]),
                );
                self.draw_graphs(
                    &mut pass,
                    &self.cascade_batches[index],
                    graph::Pass::Caster(index),
                );
                if let Some(extras) = &self.extras {
                    pass.set_bind_group(
                        0,
                        &self.caster_group,
                        &[(index as u64 * CASTER_STRIDE) as u32],
                    );
                    extras.draw_caster(&mut pass, index);
                }
                pass.set_bind_group(
                    0,
                    &self.caster_group,
                    &[(index as u64 * CASTER_STRIDE) as u32],
                );
                self.vegetation.draw_shadow(&mut pass, index);
            }
        }

        if prepass || occlusion {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Depth prepass"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: render_stamp(&mut stamps, "Depth prepass"),
                ..Default::default()
            });
            self.bind_forward_groups(&mut pass);
            self.draw_meshes(
                &mut pass,
                &self.batches,
                0,
                3,
                Some([&pipelines.depth, &pipelines.depth_alpha]),
            );
            self.draw_graphs(&mut pass, &self.batches, graph::Pass::Depth(pipelines));
            if let Some(extras) = &self.extras {
                pass.set_bind_group(0, &self.frame_group, &[]);
                extras.draw_depth(&mut pass);
            }
        }
        if occlusion {
            let gpu = self.gpu.as_mut().unwrap();
            gpu.encode(&mut encoder, targets, true, &mut stamps);
            // History is only a prediction. Fill newly exposed pixels before
            // screen-space lighting, using this frame's transforms and LODs.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Disocclusion depth"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: render_stamp(&mut stamps, "Disocclusion depth"),
                ..Default::default()
            });
            self.bind_forward_groups(&mut pass);
            let late_stage = 1 + shadow_frame.as_ref().map_or(0, |f| f.cascades.len());
            self.gpu.as_ref().unwrap().draw(
                &mut pass,
                &self.meshes,
                late_stage,
                3,
                Some([&pipelines.depth, &pipelines.depth_alpha]),
            );
        }
        if prepass {
            self.screen_space.encode(&mut encoder, &mut stamps);
        }

        self.encode_motion(&mut encoder);
        {
            let color = targets.multisampled_color.as_ref().unwrap_or(&targets.hdr);
            let resolve = targets.multisampled_color.as_ref().map(|_| &targets.hdr);
            // Object motion; the TAA motion pass adds the camera reprojection afterwards.
            let velocity = targets
                .velocity
                .as_ref()
                .map(|view| wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: if temporal {
                            wgpu::StoreOp::Store
                        } else {
                            wgpu::StoreOp::Discard
                        },
                    },
                });
            let attachments = [Some(color_attachment(color, resolve)), velocity];
            let count = if attachments[1].is_some() { 2 } else { 1 };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HDR viewport forward pass"),
                color_attachments: &attachments[..count],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: if prepass || occlusion {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(1.0)
                        },
                        store: if temporal {
                            wgpu::StoreOp::Store
                        } else {
                            wgpu::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: render_stamp(&mut stamps, "Forward"),
                ..Default::default()
            });
            self.bind_forward_groups(&mut pass);
            pass.set_pipeline(&pipelines.mesh);
            self.draw_meshes(&mut pass, &self.batches, 0, 3, None);
            self.draw_graphs(&mut pass, &self.batches, graph::Pass::Forward);
            self.vegetation.draw(&mut pass, sample_count);
            if let Some(extras) = &self.extras {
                pass.set_bind_group(0, &self.frame_group, &[]);
                extras.draw(&mut pass);
            }
            match &self.sky {
                Some(sky) if !panorama => {
                    pass.set_bind_group(0, &self.frame_group, &[]);
                    sky.draw(&mut pass);
                }
                _ => {
                    self.bind_forward_groups(&mut pass);
                    pass.set_pipeline(&pipelines.sky);
                    pass.draw(0..3, 0..1);
                }
            }
        }

        self.temporal
            .encode(&mut encoder, &mut stamps, &targets.display);
        // Command buffers submitted before `encoder`: FSR 3.1 records outside wgpu's encoder.
        let mut earlier = Vec::new();
        if self.temporal.debug != taa::DebugView::Motion {
            if let Some(velocity) = self.temporal.velocity().filter(|_| fsr3) {
                let (near, far, fov_y) = camera.map_or((0.1, 1000.0, 1.0), |camera| {
                    (camera.near, camera.far, 2.0 * camera.tan_half.y.atan())
                });
                earlier = self.reconstruction.encode_fsr3(
                    device,
                    &mut encoder,
                    &mut stamps,
                    &fsr3::Inputs {
                        color: targets.hdr.texture(),
                        depth: targets.depth.texture(),
                        velocity: velocity.texture(),
                        exposure: self.post.exposure_state(),
                        jitter: frame.jitter,
                        history: frame.valid,
                        near,
                        far,
                        fov_y,
                        sharpness: settings.fsr_sharpness,
                    },
                );
            } else {
                self.reconstruction.encode(&mut encoder, &mut stamps);
            }
            self.post
                .encode(&mut encoder, &mut stamps, &targets.display);
        }

        let timing = stamps
            .zip(self.timer.as_ref())
            .map(|(stamps, timer)| timer.finish(&mut encoder, stamps));
        #[cfg(windows)]
        if self.generate_frames
            && let Some(velocity) = self.temporal.velocity()
        {
            let depth = targets.depth.texture();
            let velocity = velocity.texture();
            encoder.transition_resources(
                std::iter::empty(),
                [
                    (depth, wgpu::TextureUses::COPY_SRC),
                    (velocity, wgpu::TextureUses::RESOURCE),
                ]
                .into_iter()
                .map(|(texture, state)| wgpu::TextureTransition {
                    texture,
                    selector: None,
                    state,
                }),
            );
            self.generation_inputs = Some(fsr3::GenerationInputs {
                depth: depth.clone(),
                velocity: velocity.clone(),
                camera,
                jitter: frame.jitter,
                reset: !frame.valid,
            });
        }
        earlier.push(encoder.finish());
        queue.submit(earlier);
        let texture_id = targets.texture_id;
        if let Some(((slot, labels), timer)) = timing.zip(self.timer.as_mut()) {
            timer.read_result(slot, labels);
        }
        texture_id
    }

    fn bind_forward_groups(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.frame_group, &[]);
        pass.set_bind_group(1, &self.lighting_group, &[]);
        let environment = self
            .sky
            .as_ref()
            .and_then(|hook| hook.sky_environment())
            .map_or(&self.environment.group, |(group, _)| group);
        pass.set_bind_group(2, environment, &[]);
    }

    pub fn vegetation_stats(&self) -> crate::vegetation::gpu::VegetationStats {
        self.vegetation.stats()
    }

    pub fn set_physical_sky(&mut self, enabled: bool) {
        if enabled && self.sky.is_none() {
            let sky = crate::atmosphere::Atmosphere::new(
                &self.state.device,
                self.frame_layout(),
                self.environment_layout(),
            );
            self.set_sky(Some(Box::new(sky)));
        } else if !enabled
            && self
                .sky
                .as_ref()
                .is_some_and(|s| s.sky_environment().is_some())
        {
            self.set_sky(None);
        }
    }

    /// Returns whether the size-dependent targets were recreated.
    fn resize(&mut self, size: [u32; 2], output: [u32; 2], samples: u32) -> bool {
        let device = &self.state.device;
        let max_side = device.limits().max_texture_dimension_2d;
        let size = size.map(|side| side.clamp(1, max_side));
        let output = output.map(|side| side.clamp(1, max_side));
        if self.targets.as_ref().is_some_and(|targets| {
            targets.size == size && targets.output == output && targets.samples == samples
        }) {
            return false;
        }

        // The 1x1 bootstrap render is not a representative exposure sample.
        if self
            .targets
            .as_ref()
            .is_some_and(|targets| targets.size == [1, 1])
        {
            self.post.reset_history();
        }
        let hdr = attachment(
            device,
            "Linear viewport HDR",
            size,
            HDR_FORMAT,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let display = attachment(
            device,
            "Viewport display color",
            output,
            DISPLAY_FORMAT,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let multisampled_color = (samples > 1).then(|| {
            attachment(
                device,
                "Multisampled viewport HDR",
                size,
                HDR_FORMAT,
                samples,
                wgpu::TextureUsages::empty(),
            )
        });
        let depth = attachment(
            device,
            "Viewport depth",
            size,
            DEPTH_FORMAT,
            samples,
            // FSR 3.1 receives depth in the transfer-source layout (see `fsr3.rs`).
            if samples == 1 {
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::TEXTURE_BINDING
            },
        );
        let velocity = (samples == 1).then(|| {
            attachment(
                device,
                "Motion vectors",
                size,
                VELOCITY_FORMAT,
                1,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
        });
        let mut egui_renderer = self.state.renderer.write();
        let texture_id = if let Some(targets) = &self.targets {
            egui_renderer.update_egui_texture_from_wgpu_texture(
                device,
                &display,
                wgpu::FilterMode::Linear,
                targets.texture_id,
            );
            targets.texture_id
        } else {
            egui_renderer.register_native_texture(device, &display, wgpu::FilterMode::Linear)
        };
        self.targets = Some(Targets {
            size,
            output,
            samples,
            hdr,
            display,
            multisampled_color,
            depth,
            velocity,
            texture_id,
        });
        true
    }

    /// Collects drawable entities and returns the world bounds of the camera-visible ones.
    fn prepare_candidates(&mut self, view: &View<'_>, light_view: Mat4) -> Option<Bounds> {
        let scene = view.scene;
        // Skip pipeline creation and all indirect dispatch/readback for light scenes.
        if self.gpu.is_none() && scene.entities.len() >= self.gpu_threshold && view.settings.culling
        {
            self.gpu = cull::Culling::new(&self.state);
            if self.gpu.is_none() {
                self.gpu_threshold = usize::MAX;
            }
        }
        let cacheable = self.skinned.is_empty()
            && scene.entities.iter().all(|e| {
                !e.components
                    .contains_key(crate::material_graph::component::KEY)
            });
        // After a frame with object motion, rebuild once so every instance returns to static.
        let unchanged = cacheable
            && !self.motion.active
            && !self.entity_keys.is_empty()
            && self.entity_keys.len() == scene.entities.len()
            && self
                .entity_keys
                .iter()
                .zip(&scene.entities)
                .all(|(key, e)| *key == EntityKey::read(e, view.selected));
        self.reuse_inputs =
            unchanged && view.settings.culling && self.gpu.as_ref().is_some_and(|g| g.active());
        let same_light = self.last_light == Some(light_view);
        self.last_light = Some(light_view);
        if unchanged && same_light {
            let frustum = Frustum::from_matrix(view.view_projection);
            let mut receivers: Option<Bounds> = None;
            for c in self.candidates.iter_mut().flatten() {
                let visible = frustum.intersects(c.bounds);
                if visible {
                    receivers = Some(receivers.map_or(c.bounds, |b| b.union(c.bounds)));
                }
                if !self.reuse_inputs {
                    c.visible = visible;
                    c.casts.fill(false);
                    c.lod = 0;
                }
            }
            return receivers;
        }
        self.entity_keys.clear();
        if cacheable {
            self.entity_keys.extend(
                scene
                    .entities
                    .iter()
                    .map(|e| EntityKey::read(e, view.selected)),
            );
        }
        self.candidates.resize(scene.entities.len(), None);
        let frustum = Frustum::from_matrix(view.view_projection);
        let meshes = &self.meshes;
        let skinned = &self.skinned;
        let indices = &self.mesh_indices;
        let selected = view.selected;
        parallel(&mut self.candidates, |entity, slot| {
            let node = &scene.entities[entity];
            let old = slot.take();
            if node.hidden || (node.parent.is_some() && !scene.is_visible(node.id)) {
                return;
            }
            let Some(mesh) = node
                .mesh
                .and_then(|kind| {
                    skinned
                        .get(&node.id)
                        .filter(|&&i| meshes[i].kind == kind)
                        .or_else(|| indices.get(&kind))
                })
                .copied()
            else {
                return;
            };
            let local = meshes[mesh].bounds;
            let (model, bounds, normal) = if let Some(c) = old.filter(|c| {
                node.parent.is_none() && c.transform == node.transform && c.local == local && c.root
            }) {
                (c.model, c.bounds, c.instance.normal)
            } else {
                let model = if node.parent.is_none() {
                    node.transform.matrix()
                } else {
                    scene.world_matrix(node.id)
                };
                let linear = Mat3::from_mat4(model);
                if !model.is_finite() || linear.determinant().abs() <= 1e-8 {
                    return;
                }
                (
                    model,
                    local.transformed(model),
                    linear.inverse().transpose().to_cols_array_2d(),
                )
            };
            let [r, g, b] = node.material.color;
            let highlight = if node.parent.is_none() {
                selected == Some(node.id)
            } else {
                is_selected(scene, node.id, selected)
            };
            let instance = Instance {
                model: model.to_cols_array_2d(),
                normal,
                color_metallic: [r, g, b, node.material.metallic],
                roughness_selected: [node.material.roughness, f32::from(highlight)],
                motion: 0,
            };
            // Newly shown or spawned entities start without motion.
            let previous = old
                .filter(|c| c.id == node.id)
                .map_or(model, |c| motion::previous_model(c.model, model));
            *slot = Some(Candidate {
                root: node.parent.is_none(),
                id: node.id,
                previous,
                transform: node.transform,
                local,
                entity,
                mesh,
                model,
                bounds,
                visible: frustum.intersects(bounds),
                light_bounds: bounds.transformed(light_view),
                instance,
                casts: [false; MAX_CASCADES],
                lod: 0,
            });
        });
        self.caster_bounds.clear();
        let mut receivers: Option<Bounds> = None;
        for c in self.candidates.iter().flatten() {
            self.caster_bounds.push(c.light_bounds);
            if c.visible {
                receivers = Some(receivers.map_or(c.bounds, |b| b.union(c.bounds)));
            }
        }
        receivers
    }

    fn upload_instances(&mut self, view: &View<'_>, shadows: Option<&ShadowFrame>, light: Mat4) {
        let settings = view.settings;
        let groups = self.meshes.len() * MAX_LEVELS;
        self.graphs.begin_frame();
        self.batches.clear(groups);
        for batches in &mut self.cascade_batches {
            batches.clear(groups);
        }
        self.stats = RenderStats::default();
        let projection_scale = view.view_projection.row(1).truncate().length();
        let cascades = shadows.map_or(&[][..], |frame| frame.cascades.as_slice());
        if self.reuse_inputs {
            self.graphs.end_frame();
            self.gpu.as_mut().unwrap().prepare(
                &self.state,
                self.targets.as_ref().unwrap(),
                &self.meshes,
                view,
                light,
                cascades,
                &mut self.stats,
            );
            return;
        }
        let scene = view.scene;
        let gpu = self.gpu.as_mut();
        let enabled = gpu.is_some_and(|g| {
            g.begin(
                self.caster_bounds.len(),
                self.meshes.len(),
                &self.state.device,
                settings.culling && self.caster_bounds.len() >= self.gpu_threshold,
            )
        });
        let meshes = &self.meshes;
        let history = &self.lod_history;
        let scale = projection_scale * view.native_size[1] as f32;
        let eye = view.eye;
        let frustum = Frustum::from_matrix(view.view_projection);
        let sun = light.row(2).truncate();
        let margin = cascades
            .iter()
            .map(|c| shadow_margin(c, settings.shadow_softness))
            .fold(0.0, f32::max);
        if !enabled || self.entity_keys.is_empty() {
            parallel(&mut self.candidates, |_, slot| {
                let Some(candidate) = slot else {
                    return;
                };
                let entity = &scene.entities[candidate.entity];
                if enabled
                    && !entity
                        .components
                        .contains_key(crate::material_graph::component::KEY)
                {
                    return;
                }
                let extent = candidate.light_bounds.extent();
                let footprint = extent.x.max(extent.y) * 2.;
                if settings.culling
                    && !candidate.visible
                    && !cascades.is_empty()
                    && !frustum.can_shadow(candidate.bounds, sun, margin)
                {
                    return;
                }
                for (index, cascade) in cascades.iter().enumerate() {
                    candidate.casts[index] = footprint >= cascade.texel_size * 0.5
                        && (!settings.culling || cascade.receives_from(candidate.light_bounds));
                }
                let pixels = diameter(candidate.bounds, eye, scale);
                if candidate.instance.roughness_selected[1] == 0. {
                    if settings.culling && pixels < 1.25 {
                        candidate.visible = false;
                    }
                    if settings.lod
                        && let Some(lods) = &meshes[candidate.mesh].reduced
                    {
                        candidate.lod = level(
                            &lods.chain,
                            pixels,
                            history.get(&entity.id).copied().unwrap_or_default(),
                        );
                    }
                }
            });
        }
        for candidate in self.candidates.iter().flatten() {
            let entity = &scene.entities[candidate.entity];
            let mesh = &self.meshes[candidate.mesh];
            if enabled
                && !entity
                    .components
                    .contains_key(crate::material_graph::component::KEY)
            {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .inputs
                    .push(cull::Input::new(candidate, mesh, entity.id));
                continue;
            }
            let casts = candidate.casts;
            let camera_visible = candidate.visible || !settings.culling;
            if !camera_visible {
                self.stats.culled += 1;
            }
            if !camera_visible && !casts.contains(&true) {
                continue;
            }
            let lod = candidate.lod;
            self.lod_history.insert(entity.id, lod);
            let instance = candidate.instance;
            let batch = candidate.mesh * MAX_LEVELS + lod;
            let graph = if entity.components.is_empty() {
                None
            } else {
                entity
                    .components
                    .get(crate::material_graph::component::KEY)
                    .and_then(|value| value["path"].as_str())
                    .filter(|path| !path.is_empty())
                    .and_then(|path| {
                        self.graphs.resolve(
                            path,
                            &graph::Host {
                                state: &self.state,
                                frame: &self.frame_layout,
                                lighting: &self.lighting_layout,
                                environment: &self.environment.layout,
                                caster: &self.caster_layout,
                                sampler: &self.surfaces.sampler,
                                msaa: self.multisample.is_some(),
                            },
                        )
                    })
            };
            if camera_visible {
                self.batches.push(graph, batch, instance);
                self.stats.visible += 1;
                self.stats.lod += usize::from(lod > 0);
                self.stats.triangles += (mesh.range(lod).len() / 3) as u64;
            }
            for (index, casts) in casts.into_iter().enumerate() {
                if casts {
                    self.cascade_batches[index].push(graph, batch, instance);
                    self.stats.shadow_instances += 1;
                }
            }
        }

        self.graphs.end_frame();
        self.instances.clear();
        self.batches.flatten(&mut self.instances);
        for batches in &mut self.cascade_batches {
            batches.flatten(&mut self.instances);
        }
        self.stats.draws = self
            .batches
            .ranges
            .iter()
            .filter(|range| !range.is_empty())
            .count()
            + self.batches.graphs.len();
        if let Some(gpu) = &mut self.gpu {
            gpu.prepare(
                &self.state,
                self.targets.as_ref().unwrap(),
                &self.meshes,
                view,
                light,
                cascades,
                &mut self.stats,
            );
        }
        if self.instances.len() > self.instance_capacity {
            self.instance_capacity = self.instances.len().next_power_of_two();
            self.instance_buffer =
                create_instance_buffer(&self.state.device, self.instance_capacity);
        }
        if !self.instances.is_empty() {
            self.state.queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&self.instances),
            );
        }
    }

    /// Draws batched instances. `pipelines` holds the opaque and alpha-tested variants of a
    /// depth-only pass; without it the caller's pipeline stays bound.
    fn draw_meshes(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        batches: &Batches,
        stage: usize,
        material_group: u32,
        pipelines: Option<[&wgpu::RenderPipeline; 2]>,
    ) {
        if let Some(gpu) = &self.gpu {
            gpu.draw(pass, &self.meshes, stage, material_group, pipelines);
        }
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        let mut bound = None;
        for (index, batch) in batches.ranges.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            let asset = &self.meshes[index / MAX_LEVELS];
            if let Some(pipelines) = pipelines {
                let alpha = asset.alpha_tested;
                if bound != Some(alpha) {
                    pass.set_pipeline(pipelines[usize::from(alpha)]);
                    bound = Some(alpha);
                }
            }
            pass.set_bind_group(material_group, &asset.material, &[]);
            asset.bind(pass);
            pass.draw_indexed(asset.range(index % MAX_LEVELS), 0, batch.clone());
        }
    }
}

/// Integration points for the atmosphere and vegetation modules, which live outside this
/// crate's current call graph.
#[allow(dead_code)]
impl Renderer {
    /// Overrides both the panorama and built-in sky until removed with None.
    /// Draw at far depth (LessEqual, depth writes off). Return world-space SH and
    /// RGB transmittance from ViewportHook::lighting for same-frame illumination.
    pub fn set_sky(&mut self, sky: Option<Box<dyn ViewportHook>>) {
        self.sky = sky;
    }

    /// External lighting fallback when neither a panorama nor a hook supplies it.
    pub fn set_sky_lighting(&mut self, lighting: Option<SkyLighting>) {
        self.sky_lighting = lighting;
    }

    /// Extra geometry drawn in the forward pass after scene meshes and before the sky.
    pub fn set_forward_extras(&mut self, extras: Option<Box<dyn ViewportHook>>) {
        self.extras = extras;
    }

    /// Group 0 layout of every forward-pass pipeline: the frame uniform (see scene.wgsl).
    pub fn frame_layout(&self) -> &wgpu::BindGroupLayout {
        &self.frame_layout
    }

    /// Group 1 layout of forward shading: shadow cascades, samplers and screen-space lighting.
    pub fn lighting_layout(&self) -> &wgpu::BindGroupLayout {
        &self.lighting_layout
    }

    /// Group 2 layout of forward shading: the HDR panorama and its prefiltered levels.
    pub fn environment_layout(&self) -> &wgpu::BindGroupLayout {
        &self.environment.layout
    }

    /// Group 0 layout of shadow caster pipelines: one cascade matrix.
    pub fn caster_layout(&self) -> &wgpu::BindGroupLayout {
        &self.caster_layout
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        if let Some(targets) = &self.targets {
            self.state
                .renderer
                .write()
                .free_texture(&targets.texture_id);
        }
    }
}

/// Sun color before intensity: warmer and dimmer as the sun nears the horizon.
fn procedural_sun_color(sun: Vec3) -> Vec3 {
    let t = sun.y.clamp(0.0, 1.0);
    let daylight = {
        let x = ((t - 0.05) / 0.75).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    Vec3::new(1.0, 0.58, 0.29).lerp(Vec3::new(1.0, 0.88, 0.73), daylight)
}

// Covers maximum PCSS search distance, normal bias and filter footprint.
fn shadow_margin(c: &Cascade, softness: f32) -> f32 {
    8. * c.texel_size + 0.075 * softness.max(0.1) + 0.01
}
fn is_selected(scene: &Scene, id: u32, selected: Option<u32>) -> bool {
    let Some(selected) = selected else {
        return false;
    };
    let mut current = Some(id);
    for _ in 0..scene.entities.len() {
        let Some(id) = current else {
            break;
        };
        if id == selected {
            return true;
        }
        current = scene.entity(id).and_then(|entity| entity.parent);
    }
    false
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn shadow_target(device: &wgpu::Device, size: u32, layers: u32) -> ShadowTarget {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Sun shadow cascades"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let slices = (0..layers)
        .map(|layer| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Sun shadow cascade"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    let array = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("Sun shadow cascades"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    ShadowTarget {
        size,
        layers,
        slices,
        array,
    }
}

fn lighting_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shadow: &ShadowTarget,
    comparison: &wgpu::Sampler,
    points: &wgpu::Sampler,
    screen_lighting: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sun shadows and screen-space lighting"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&shadow.array),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(comparison),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(points),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(screen_lighting),
            },
        ],
    })
}

fn color_attachment<'a>(
    view: &'a wgpu::TextureView,
    resolve: Option<&'a wgpu::TextureView>,
) -> wgpu::RenderPassColorAttachment<'a> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: resolve,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: if resolve.is_some() {
                wgpu::StoreOp::Discard
            } else {
                wgpu::StoreOp::Store
            },
        },
    }
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Viewport mesh instances"),
        size: (capacity * std::mem::size_of::<Instance>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn attachment(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    sample_count: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn vertex_stage<'a>(
    module: &'a wgpu::ShaderModule,
    entry: &'a str,
    buffers: &'a [wgpu::VertexBufferLayout<'a>],
) -> wgpu::VertexState<'a> {
    wgpu::VertexState {
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        buffers,
    }
}

fn depth_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    vertex: &str,
    fragment: Option<&str>,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Depth prepass"),
        layout: Some(layout),
        vertex: vertex_stage(shader, vertex, &MESH_BUFFERS),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        fragment: fragment.map(|entry| wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview: None,
        cache: None,
    })
}

/// Color targets of a forward pass pipeline. Single-sample passes also bind the velocity
/// target; pipelines without object motion (sky, translucent hooks) leave it unwritten.
pub fn forward_targets(
    sample_count: u32,
    writes_motion: bool,
) -> Vec<Option<wgpu::ColorTargetState>> {
    let mut targets = vec![Some(wgpu::ColorTargetState {
        format: HDR_FORMAT,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    if sample_count == 1 {
        targets.push(Some(wgpu::ColorTargetState {
            format: VELOCITY_FORMAT,
            blend: None,
            write_mask: if writes_motion {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            },
        }));
    }
    targets
}

/// `motion` is the fragment entry that also writes object motion, used for single-sample
/// pipelines. Without it the velocity target is left untouched.
fn color_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    [vertex, fragment]: [&str; 2],
    motion: Option<&str>,
    buffers: &[wgpu::VertexBufferLayout<'_>],
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let draws_geometry = !buffers.is_empty();
    let motion = motion.filter(|_| sample_count == 1);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(layout),
        vertex: vertex_stage(shader, vertex, buffers),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: draws_geometry,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(motion.unwrap_or(fragment)),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &forward_targets(sample_count, motion.is_some()),
        }),
        multiview: None,
        cache: None,
    })
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &'static str,
    formats: &[wgpu::TextureFormat],
) -> wgpu::RenderPipeline {
    let targets = formats
        .iter()
        .map(|&format| Some(format.into()))
        .collect::<Vec<_>>();
    fullscreen_targets(device, shader, entry, &targets)
}

fn fullscreen_targets(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &'static str,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets,
        }),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_uniform_matches_the_wgsl_layout() {
        // 3 mat4 + 4 vec4 prefix, view, 4 cascades, 7 vec4, 9 SH coefficients, cloud
        // shadow map.
        // Previous view projection appended for object motion.
        assert_eq!(
            size_of::<FrameUniform>(),
            192 + 64 + 64 + 256 + 112 + 144 + 16 + 64
        );
        assert_eq!(size_of::<Instance>(), 128);
        assert_eq!(size_of::<FrameUniform>() % 16, 0);
    }

    #[test]
    fn sun_color_warms_toward_the_horizon() {
        let noon = procedural_sun_color(Vec3::Y);
        let dusk = procedural_sun_color(Vec3::new(1.0, 0.02, 0.0).normalize());
        assert!(dusk.z < noon.z && dusk.y < noon.y);
        assert_eq!(noon.x, 1.0);
    }
}
