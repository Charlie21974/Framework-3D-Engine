use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use crate::{
    gpu_timer::{FrameTimestamps, render_stamp},
    graphics::{AmbientOcclusion, Settings},
};

const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// r: ambient occlusion, g: sun contact shadow. Read by the forward pass at its own pixel.
pub const SCREEN_LIGHTING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    projection: [[f32; 4]; 4],
    target_size: [f32; 4],
    ao: [f32; 4],
    contact: [f32; 4],
    depth: [f32; 4],
}

/// Per-frame screen-space lighting inputs.
pub struct ScreenFrame {
    pub projection: Mat4,
    /// View-space direction toward the sun.
    pub sun: Vec3,
    pub radius: f32,
    pub intensity: f32,
}

struct Variant {
    layout: wgpu::BindGroupLayout,
    ao: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
}

struct Targets {
    size: [u32; 2],
    samples: u32,
    scale: u32,
    ao: wgpu::TextureView,
    output: wgpu::TextureView,
    ao_group: wgpu::BindGroup,
    group: wgpu::BindGroup,
}

/// Ambient occlusion and contact shadows computed from the depth prepass.
pub struct ScreenSpace {
    single: Variant,
    multisample: Option<Variant>,
    params: wgpu::Buffer,
    placeholder: wgpu::TextureView,
    targets: Option<Targets>,
    ao: bool,
}

impl ScreenSpace {
    pub fn new(device: &wgpu::Device, msaa: bool) -> Self {
        let placeholder = texture(
            device,
            "Screen lighting placeholder",
            [1, 1],
            SCREEN_LIGHTING_FORMAT,
        );
        Self {
            single: variant(device, 1),
            multisample: msaa.then(|| variant(device, 4)),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Screen-space lighting parameters"),
                size: size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            placeholder,
            targets: None,
            ao: false,
        }
    }

    /// The texture the forward pass reads; a placeholder while the effects are off.
    pub fn output(&self) -> &wgpu::TextureView {
        self.targets
            .as_ref()
            .map_or(&self.placeholder, |targets| &targets.output)
    }

    /// Allocates or releases targets. Returns true when `output()` changed.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
        size: [u32; 2],
        samples: u32,
        settings: &Settings,
        depth_changed: bool,
    ) -> bool {
        self.ao = settings.ao != AmbientOcclusion::Off;
        if !settings.screen_space_lighting() {
            return self.targets.take().is_some();
        }
        let scale = if settings.ao == AmbientOcclusion::Half {
            2
        } else {
            1
        };
        if !depth_changed
            && self.targets.as_ref().is_some_and(|targets| {
                targets.size == size && targets.samples == samples && targets.scale == scale
            })
        {
            return false;
        }
        let variant = self
            .multisample
            .as_ref()
            .filter(|_| samples > 1)
            .unwrap_or(&self.single);
        let ao_size = size.map(|side| side.div_ceil(scale).max(1));
        let ao = texture(device, "Ambient occlusion", ao_size, AO_FORMAT);
        let output = texture(
            device,
            "Screen-space lighting",
            size,
            SCREEN_LIGHTING_FORMAT,
        );
        // The AO pass writes `ao`, so it binds a stand-in where the resolve reads it.
        let unused_ao = texture(device, "Ambient occlusion stand-in", [1, 1], AO_FORMAT);
        let inputs = |ao: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Screen-space lighting inputs"),
                layout: &variant.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(ao),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.params.as_entire_binding(),
                    },
                ],
            })
        };
        let ao_group = inputs(&unused_ao);
        let group = inputs(&ao);
        self.targets = Some(Targets {
            size,
            samples,
            scale,
            ao,
            output,
            ao_group,
            group,
        });
        true
    }

    pub fn write(&self, queue: &wgpu::Queue, frame: &ScreenFrame, settings: &Settings) {
        let Some(targets) = &self.targets else {
            return;
        };
        let projection = frame.projection;
        // Linear depth d solves ndc_z = (b - r d) / d for the matrix's z row.
        let r = -projection.z_axis.z;
        let b = projection.w_axis.z;
        let ao_size = targets.size.map(|side| side.div_ceil(targets.scale).max(1));
        let params = Params {
            projection: projection.to_cols_array_2d(),
            target_size: [
                targets.size[0] as f32,
                targets.size[1] as f32,
                ao_size[0] as f32,
                ao_size[1] as f32,
            ],
            ao: [
                frame.radius,
                frame.intensity,
                settings.ao_directions.max(1) as f32,
                settings.ao_steps.max(1) as f32,
            ],
            contact: frame
                .sun
                .extend(if settings.contact_shadows {
                    settings.contact_steps as f32
                } else {
                    0.0
                })
                .to_array(),
            depth: [b, -r, targets.scale as f32, f32::from(self.ao)],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    pub fn encode<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'a>>,
    ) {
        let Some(targets) = &self.targets else {
            return;
        };
        let variant = self
            .multisample
            .as_ref()
            .filter(|_| targets.samples > 1)
            .unwrap_or(&self.single);
        if self.ao {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Ambient occlusion"),
                color_attachments: &[Some(overwrite(&targets.ao))],
                timestamp_writes: render_stamp(stamps, "Ambient occlusion"),
                ..Default::default()
            });
            pass.set_pipeline(&variant.ao);
            pass.set_bind_group(0, &targets.ao_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("AO denoise and contact shadows"),
            color_attachments: &[Some(overwrite(&targets.output))],
            timestamp_writes: render_stamp(stamps, "AO denoise + contact shadows"),
            ..Default::default()
        });
        pass.set_pipeline(&variant.resolve);
        pass.set_bind_group(0, &targets.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn variant(device: &wgpu::Device, samples: u32) -> Variant {
    let multisampled = samples > 1;
    let source = include_str!("ao.wgsl").replace(
        "DEPTH_TEXTURE",
        if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        },
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Screen-space ambient occlusion"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Screen-space lighting inputs"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: fragment,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Screen-space lighting pipeline layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = |entry: &str, format| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("fullscreen_vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        })
    };
    Variant {
        ao: pipeline("ao_fs", AO_FORMAT),
        resolve: pipeline("resolve_fs", SCREEN_LIGHTING_FORMAT),
        layout,
    }
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height]: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn overwrite(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
            store: wgpu::StoreOp::Store,
        },
    }
}
