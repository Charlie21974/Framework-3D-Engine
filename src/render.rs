use std::{collections::HashMap, ops::Range, path::Path, time::Duration};

use bytemuck::{Pod, Zeroable};
use eframe::{
    egui::{self, TextureId},
    egui_wgpu::{RenderState, wgpu},
};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::{
    assets::{Asset, SurfaceMaps},
    environment::Environment,
    geometry::{Geometry, Mesh, MeshKind, reduced_mesh},
    gpu_timer::GpuTimer,
    graphics::{RenderStats, Settings},
    scene::Scene,
    shadow,
    surface::Surfaces,
    visibility::{Bounds, Frustum, low_detail},
};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DISPLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 11 => Float32x2];
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
    2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4,
    6 => Float32x3, 7 => Float32x3, 8 => Float32x3, 9 => Float32x4, 10 => Float32x2
];
const MESH_BUFFERS: [wgpu::VertexBufferLayout<'static>; 2] = [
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
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Instance {
    model: [[f32; 4]; 4],
    normal: [[f32; 3]; 3],
    color_metallic: [f32; 4],
    roughness_selected: [f32; 2],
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

struct GpuMesh {
    kind: MeshKind,
    bounds: Bounds,
    full: MeshBuffers,
    reduced: Option<MeshBuffers>,
    material: wgpu::BindGroup,
}

impl GpuMesh {
    fn new(device: &wgpu::Device, kind: MeshKind, mesh: &Mesh, material: wgpu::BindGroup) -> Self {
        Self {
            kind,
            bounds: Bounds::from_mesh(mesh).expect("GPU mesh has positions"),
            full: MeshBuffers::new(device, mesh),
            reduced: reduced_mesh(kind, mesh).map(|lod| MeshBuffers::new(device, &lod)),
            material,
        }
    }

    fn buffers(&self, low: bool) -> &MeshBuffers {
        if low && let Some(reduced) = &self.reduced {
            reduced
        } else {
            &self.full
        }
    }
}

struct Pipelines {
    mesh: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
}

struct Targets {
    size: [u32; 2],
    samples: u32,
    hdr: wgpu::TextureView,
    display: wgpu::TextureView,
    multisampled_color: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    texture_id: TextureId,
    resolve_group: wgpu::BindGroup,
}

struct ShadowTarget {
    size: u32,
    depth: wgpu::TextureView,
    group: wgpu::BindGroup,
}

#[derive(Default)]
struct Batches {
    groups: Vec<Vec<Instance>>,
    ranges: Vec<Range<u32>>,
}

impl Batches {
    fn clear(&mut self, len: usize) {
        self.groups.resize_with(len, Vec::new);
        for group in &mut self.groups {
            group.clear();
        }
    }

    fn flatten(&mut self, output: &mut Vec<Instance>) {
        self.ranges.clear();
        for group in &self.groups {
            let first = output.len() as u32;
            output.extend_from_slice(group);
            self.ranges.push(first..output.len() as u32);
        }
    }
}

struct Candidate {
    entity: usize,
    mesh: usize,
    model: Mat4,
    bounds: Bounds,
    visible: bool,
}

pub struct View<'a> {
    pub size: [u32; 2],
    pub native_size: [u32; 2],
    pub view_projection: Mat4,
    pub eye: Vec3,
    pub focus_distance: f32,
    pub scene: &'a Scene,
    pub selected: Option<u32>,
    pub settings: Settings,
}

pub struct Renderer {
    state: RenderState,
    adapter_name: String,
    frame_uniform: wgpu::Buffer,
    frame_group: wgpu::BindGroup,
    shadow: ShadowTarget,
    shadow_layout: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    shadow_pipeline: wgpu::RenderPipeline,
    single_sample: Pipelines,
    multisample: Option<Pipelines>,
    resolve_pipeline: wgpu::RenderPipeline,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_sampler: wgpu::Sampler,
    resolve_options: wgpu::Buffer,
    meshes: Vec<GpuMesh>,
    mesh_indices: HashMap<MeshKind, usize>,
    lod_history: HashMap<u32, bool>,
    candidates: Vec<Candidate>,
    instances: Vec<Instance>,
    batches: Batches,
    shadow_batches: Batches,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    targets: Option<Targets>,
    stats: RenderStats,
    timer: Option<GpuTimer>,
    gpu_time: Option<Duration>,
    gpu_sample: Option<Duration>,
    environment: Environment,
    surfaces: Surfaces,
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
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Viewport uniforms"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform.as_entire_binding(),
            }],
        });

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun shadow sampling"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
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
        let shadow = shadow_target(device, &shadow_layout, &shadow_sampler, 1);
        let environment = Environment::new(device, &state.queue);
        let mut surfaces = Surfaces::new(device, &state.queue);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Framework forward and shadow shading"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let frame_only = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Viewport frame pipeline layout"),
            bind_group_layouts: &[&frame_layout],
            push_constant_ranges: &[],
        });
        let forward_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Viewport forward pipeline layout"),
            bind_group_layouts: &[
                &frame_layout,
                &shadow_layout,
                &environment.layout,
                &surfaces.layout,
            ],
            push_constant_ranges: &[],
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Viewport sky pipeline layout"),
            bind_group_layouts: &[&frame_layout, &shadow_layout, &environment.layout],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sun depth"),
            layout: Some(&frame_only),
            vertex: vertex_stage(&shader, "shadow_vs", &MESH_BUFFERS),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 1,
                    slope_scale: 0.6,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview: None,
            cache: None,
        });
        let pipelines = |samples| Pipelines {
            mesh: color_pipeline(
                device,
                &shader,
                &forward_layout,
                ["mesh_vs", "mesh_fs"],
                &MESH_BUFFERS,
                samples,
            ),
            sky: color_pipeline(
                device,
                &shader,
                &sky_layout,
                ["sky_vs", "sky_fs"],
                &[],
                samples,
            ),
        };
        let single_sample = pipelines(1);
        let multisample = msaa.then(|| pipelines(4));
        let resolve_layout = resolve_layout(device);
        let resolve_pipeline = resolve_pipeline(device, &resolve_layout);
        let resolve_options = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Viewport display options"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resolve_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Viewport HDR sampler"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let defaults = surfaces.material(device, &state.queue, &SurfaceMaps::default());
        let meshes: Vec<_> = geometry
            .meshes
            .iter()
            .map(|(kind, mesh)| GpuMesh::new(device, *kind, mesh, defaults.clone()))
            .collect();
        let mesh_indices = meshes
            .iter()
            .enumerate()
            .map(|(index, mesh)| (mesh.kind, index))
            .collect();
        let instance_capacity = 128;
        let instance_buffer = create_instance_buffer(device, instance_capacity);
        let timer = GpuTimer::new(device, &state.queue);

        Self {
            state,
            adapter_name,
            frame_uniform,
            frame_group,
            shadow,
            shadow_layout,
            shadow_sampler,
            shadow_pipeline,
            single_sample,
            multisample,
            resolve_pipeline,
            resolve_layout,
            resolve_sampler,
            resolve_options,
            meshes,
            mesh_indices,
            lod_history: HashMap::new(),
            candidates: Vec::new(),
            instances: Vec::with_capacity(instance_capacity),
            batches: Batches::default(),
            shadow_batches: Batches::default(),
            instance_buffer,
            instance_capacity,
            targets: None,
            stats: RenderStats::default(),
            timer,
            gpu_time: None,
            gpu_sample: None,
            environment,
            surfaces,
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
        self.mesh_indices.insert(kind, self.meshes.len());
        let material = self
            .surfaces
            .material(&self.state.device, &self.state.queue, maps);
        self.meshes
            .push(GpuMesh::new(&self.state.device, kind, mesh, material));
    }

    pub fn clear_imported_meshes(&mut self) {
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
    }

    pub fn load_environment(
        &mut self,
        path: &Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.environment
            .load(&self.state.device, &self.state.queue, path)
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

    /// Read the most recently rendered, tone-mapped viewport image back to the CPU.
    /// The display target already holds sRGB-encoded 8-bit color.
    pub fn read_display(&self) -> Result<image::RgbaImage, String> {
        let targets = self
            .targets
            .as_ref()
            .ok_or("The viewport has not been rendered yet.")?;
        let texture = targets.display.texture();
        let [width, height] = targets.size;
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

    pub fn render(&mut self, view: View<'_>) -> egui::TextureId {
        let settings = view.settings;
        let (timing_slot, gpu_sample) = self
            .timer
            .as_mut()
            .map_or((None, None), |timer| timer.begin_frame(&self.state.device));
        self.gpu_time = gpu_sample.or(self.gpu_time);
        self.gpu_sample = gpu_sample;
        let sample_count = if settings.aa.msaa() && self.multisample.is_some() {
            4
        } else {
            1
        };
        self.resize(view.size, sample_count);

        let azimuth = view.scene.sun.azimuth.to_radians();
        let elevation = view.scene.sun.elevation.to_radians();
        let sun = Vec3::new(
            elevation.cos() * azimuth.cos(),
            elevation.sin(),
            elevation.cos() * azimuth.sin(),
        );
        let receiver = self.prepare_candidates(&view);
        let shadow = if settings.shadows && view.scene.sun.intensity > 0.0 {
            receiver.map(|bounds| {
                shadow::fit(
                    sun,
                    bounds,
                    self.candidates.iter().map(|item| item.bounds),
                    settings.shadow_size,
                )
            })
        } else {
            None
        };
        let shadow_size = if settings.shadows {
            settings.shadow_size
        } else {
            1
        };
        if shadow_size != self.shadow.size {
            self.shadow = shadow_target(
                &self.state.device,
                &self.shadow_layout,
                &self.shadow_sampler,
                shadow_size,
            );
        }
        let shadow_matrix = shadow
            .as_ref()
            .map_or(Mat4::IDENTITY, |shadow| shadow.matrix);
        self.upload_instances(
            &view,
            shadow.as_ref().map(|_| Frustum::from_matrix(shadow_matrix)),
        );
        let atmosphere = view.scene.atmosphere;
        let uniforms = FrameUniform {
            view_projection: view.view_projection.to_cols_array_2d(),
            inverse_view_projection: view.view_projection.inverse().to_cols_array_2d(),
            light_view_projection: shadow_matrix.to_cols_array_2d(),
            eye: view.eye.extend(0.0).to_array(),
            sun: sun.extend(view.scene.sun.intensity).to_array(),
            shadow_options: shadow.as_ref().map_or([0.0; 4], |shadow| {
                [
                    shadow.texel_size,
                    settings.shadow_softness,
                    shadow.inverse_depth,
                    1.0,
                ]
            }),
            atmosphere: [
                atmosphere.fog_density,
                atmosphere.haze,
                f32::from(atmosphere.environment && self.environment.available),
                atmosphere.environment_rotation.to_radians(),
            ],
        };
        let targets = self
            .targets
            .as_ref()
            .expect("viewport attachments are ready");
        self.stats.size = targets.size;
        self.stats.native_size = view.native_size;
        self.stats.msaa = sample_count;
        let device = &self.state.device;
        let queue = &self.state.queue;
        queue.write_buffer(&self.frame_uniform, 0, bytemuck::bytes_of(&uniforms));
        let fxaa = settings.aa.fxaa() || (settings.aa.msaa() && sample_count == 1);
        let scale = targets.size[1] as f32 / view.native_size[1].max(1) as f32;
        let sharpen = (1.0 - scale).clamp(0.0, 0.5) * 0.29;
        queue.write_buffer(
            &self.resolve_options,
            0,
            bytemuck::cast_slice(&[f32::from(fxaa), sharpen, 0.0, 0.0]),
        );
        let timer = timing_slot.and(self.timer.as_ref());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Framework viewport"),
        });

        if shadow.is_some() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Fitted sun shadow pass"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.map(|timer| timer.stamp(true)),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.frame_group, &[]);
            self.draw_meshes(&mut pass, &self.shadow_batches, false);
        }

        {
            let color = targets.multisampled_color.as_ref().unwrap_or(&targets.hdr);
            let resolve = targets.multisampled_color.as_ref().map(|_| &targets.hdr);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HDR viewport forward pass"),
                color_attachments: &[Some(color_attachment(color, resolve))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer
                    .filter(|_| shadow.is_none())
                    .map(|timer| timer.stamp(true)),
                ..Default::default()
            });
            let pipelines = self
                .multisample
                .as_ref()
                .filter(|_| sample_count > 1)
                .unwrap_or(&self.single_sample);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.shadow.group, &[]);
            pass.set_bind_group(2, &self.environment.group, &[]);
            pass.set_pipeline(&pipelines.mesh);
            self.draw_meshes(&mut pass, &self.batches, true);
            pass.set_pipeline(&pipelines.sky);
            pass.draw(0..3, 0..1);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Viewport tone mapping and post anti-aliasing"),
                color_attachments: &[Some(color_attachment(&targets.display, None))],
                timestamp_writes: timer.map(|timer| timer.stamp(false)),
                ..Default::default()
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &targets.resolve_group, &[]);
            pass.draw(0..3, 0..1);
        }

        if let Some((timer, slot)) = timer.zip(timing_slot) {
            timer.copy_result(&mut encoder, slot);
        }
        queue.submit([encoder.finish()]);
        if let Some((timer, slot)) = self.timer.as_mut().zip(timing_slot) {
            timer.read_result(slot);
        }
        targets.texture_id
    }

    fn resize(&mut self, size: [u32; 2], samples: u32) {
        let device = &self.state.device;
        let max_side = device.limits().max_texture_dimension_2d;
        let size = size.map(|side| side.clamp(1, max_side));
        if self
            .targets
            .as_ref()
            .is_some_and(|targets| targets.size == size && targets.samples == samples)
        {
            return;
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
            size,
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
            wgpu::TextureUsages::empty(),
        );
        let resolve_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Viewport post process"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.resolve_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.resolve_options.as_entire_binding(),
                },
            ],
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
            samples,
            hdr,
            display,
            multisampled_color,
            depth,
            texture_id,
            resolve_group,
        });
    }

    fn prepare_candidates(&mut self, view: &View<'_>) -> Option<Bounds> {
        self.candidates.clear();
        let frustum = Frustum::from_matrix(view.view_projection);
        let mut receiver = None;
        let mut nearby_receiver = None;
        let shadow_distance = (view.focus_distance * 1.65).max(16.0);
        let shadow_radius = Vec3::splat(shadow_distance);
        let shadow_region = Bounds {
            min: view.eye - shadow_radius,
            max: view.eye + shadow_radius,
        };
        for (entity, node) in view.scene.entities.iter().enumerate() {
            let Some(mesh) = node
                .mesh
                .and_then(|kind| self.mesh_indices.get(&kind))
                .copied()
            else {
                continue;
            };
            let model = view.scene.world_matrix(node.id);
            if !model.is_finite() || Mat3::from_mat4(model).determinant().abs() <= 1e-8 {
                continue;
            }
            let bounds = self.meshes[mesh].bounds.transformed(model);
            let visible = frustum.intersects(bounds);
            if visible {
                receiver = Some(receiver.map_or(bounds, |previous: Bounds| previous.union(bounds)));
                let min = bounds.min.max(shadow_region.min);
                let max = bounds.max.min(shadow_region.max);
                if min.cmple(max).all() {
                    let clipped = Bounds { min, max };
                    nearby_receiver = Some(
                        nearby_receiver.map_or(clipped, |previous: Bounds| previous.union(clipped)),
                    );
                }
            }
            self.candidates.push(Candidate {
                entity,
                mesh,
                model,
                bounds,
                visible,
            });
        }
        nearby_receiver.or(receiver)
    }

    fn upload_instances(&mut self, view: &View<'_>, shadow_view: Option<Frustum>) {
        let settings = view.settings;
        let groups = self.meshes.len() * 2;
        self.batches.clear(groups);
        self.shadow_batches.clear(groups);
        self.stats = RenderStats::default();
        let projection_scale = view.view_projection.row(1).truncate().length();
        for candidate in &self.candidates {
            let camera_visible = candidate.visible || !settings.culling;
            let casts_shadow = shadow_view
                .as_ref()
                .is_some_and(|frustum| !settings.culling || frustum.intersects(candidate.bounds));
            if !camera_visible {
                self.stats.culled += 1;
            }
            if !camera_visible && !casts_shadow {
                continue;
            }
            let entity = &view.scene.entities[candidate.entity];
            let mesh = &self.meshes[candidate.mesh];
            let selected = is_selected(view.scene, entity.id, view.selected);
            let reduced = if settings.lod && !selected && mesh.reduced.is_some() {
                let previous = self.lod_history.entry(entity.id).or_default();
                *previous = low_detail(
                    candidate.bounds,
                    view.eye,
                    projection_scale,
                    view.native_size[1],
                    *previous,
                );
                *previous
            } else {
                false
            };
            let normal = Mat3::from_mat4(candidate.model)
                .inverse()
                .transpose()
                .to_cols_array_2d();
            let material = &entity.material;
            let [r, g, b] = material.color;
            let instance = Instance {
                model: candidate.model.to_cols_array_2d(),
                normal,
                color_metallic: [r, g, b, material.metallic],
                roughness_selected: [material.roughness, f32::from(selected)],
            };
            let batch = candidate.mesh * 2 + usize::from(reduced);
            if camera_visible {
                self.batches.groups[batch].push(instance);
                self.stats.visible += 1;
                self.stats.lod += usize::from(reduced);
                self.stats.triangles += u64::from(mesh.buffers(reduced).index_count / 3);
            }
            if casts_shadow {
                self.shadow_batches.groups[batch].push(instance);
            }
        }

        self.instances.clear();
        self.batches.flatten(&mut self.instances);
        self.shadow_batches.flatten(&mut self.instances);
        self.stats.draws = self
            .batches
            .ranges
            .iter()
            .filter(|range| !range.is_empty())
            .count();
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

    fn draw_meshes(&self, pass: &mut wgpu::RenderPass<'_>, batches: &Batches, materials: bool) {
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        for (index, batch) in batches.ranges.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            let asset = &self.meshes[index / 2];
            if materials {
                pass.set_bind_group(3, &asset.material, &[]);
            }
            let mesh = asset.buffers(index % 2 == 1);
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, batch.clone());
        }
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

fn shadow_target(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    size: u32,
) -> ShadowTarget {
    let depth = attachment(
        device,
        "Directional shadow depth",
        [size; 2],
        DEPTH_FORMAT,
        1,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Directional shadow map"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    ShadowTarget { size, depth, group }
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

fn resolve_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        ty,
        count: None,
        visibility: wgpu::ShaderStages::FRAGMENT,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Viewport display resolve resources"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(
                1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(
                2,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ],
    })
}

fn resolve_pipeline(
    device: &wgpu::Device,
    resolve_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Viewport HDR resolve shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("resolve.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Viewport HDR resolve pipeline resources"),
        bind_group_layouts: &[resolve_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Viewport HDR resolve pipeline"),
        layout: Some(&layout),
        vertex: vertex_stage(&module, "resolve_vs", &[]),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("resolve_fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: DISPLAY_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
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

fn color_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    [vertex, fragment]: [&str; 2],
    buffers: &[wgpu::VertexBufferLayout<'_>],
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let draws_geometry = !buffers.is_empty();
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
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}
