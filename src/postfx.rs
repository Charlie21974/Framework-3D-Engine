use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::wgpu;

use crate::{
    gpu_timer::{FrameTimestamps, compute_stamp, render_stamp},
    post::{self, ExposureMode, NITS_PER_UNIT, PostSettings},
};

/// Display-encoded 8-bit color written by tone mapping and FXAA.
pub const DISPLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Log2 scene luminance covered by histogram bins 1..=255. Bin 0 collects darker pixels.
const HISTOGRAM_MIN_LOG: f32 = -14.0;
const HISTOGRAM_MAX_LOG: f32 = 6.0;
/// Metering ignores the darkest and brightest fractions of the weighted histogram.
const METER_LOW: f32 = 0.45;
const METER_HIGH: f32 = 0.96;
/// Extra metering weight at the centre of the view relative to the corners.
const CENTRE_WEIGHT: f32 = 3.0;
const MAX_FRAME_SECONDS: f32 = 0.25;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ExposureParams {
    histogram: [f32; 4],
    adaptation: [f32; 4],
    limits: [f32; 4],
    control: [f32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GradeUniform {
    white_balance: [[f32; 4]; 3],
    lift: [f32; 4],
    gamma: [f32; 4],
    gain: [f32; 4],
    options: [f32; 4],
}

/// Per-frame inputs of the post chain.
pub struct PostFrame {
    pub look: PostSettings,
    pub bloom_mips: u32,
    pub fxaa: bool,
    pub sharpen: f32,
}

struct PostTargets {
    size: [u32; 2],
    levels: u32,
    bloom_views: Vec<wgpu::TextureView>,
    hdr_group: wgpu::BindGroup,
    mip_groups: Vec<wgpu::BindGroup>,
    ldr: wgpu::TextureView,
    exposure_group: wgpu::BindGroup,
    tonemap_group: wgpu::BindGroup,
    resolve_group: wgpu::BindGroup,
}

/// Exposure, bloom, tone mapping with grading, and FXAA from scene-linear HDR to display.
pub struct PostProcess {
    exposure_layout: wgpu::BindGroupLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    adapt_pipeline: wgpu::ComputePipeline,
    histogram: wgpu::Buffer,
    exposure_state: wgpu::Buffer,
    exposure_params: wgpu::Buffer,
    bloom_layout: wgpu::BindGroupLayout,
    bloom_first: wgpu::RenderPipeline,
    bloom_down: wgpu::RenderPipeline,
    bloom_up: wgpu::RenderPipeline,
    tonemap_layout: wgpu::BindGroupLayout,
    tonemap_pipeline: wgpu::RenderPipeline,
    grade: wgpu::Buffer,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    resolve_options: wgpu::Buffer,
    sampler: wgpu::Sampler,
    placeholder: wgpu::TextureView,
    targets: Option<PostTargets>,
    clock: Option<Instant>,
    reset: bool,
    auto_exposure: bool,
    bloom_spread: f32,
    finish_pass: bool,
}

impl PostProcess {
    pub fn new(device: &wgpu::Device) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Exposure metering"),
            entries: &[
                texture_entry(0, compute),
                buffer_entry(1, compute, storage(false)),
                buffer_entry(2, compute, wgpu::BufferBindingType::Uniform),
                buffer_entry(3, compute, storage(false)),
            ],
        });
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bloom level"),
            entries: &[texture_entry(0, fragment), sampler_entry(1)],
        });
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tone mapping and grading"),
            entries: &[
                texture_entry(0, fragment),
                sampler_entry(1),
                texture_entry(2, fragment),
                buffer_entry(3, fragment, storage(true)),
                buffer_entry(4, fragment, wgpu::BufferBindingType::Uniform),
            ],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Viewport display resolve resources"),
            entries: &[
                texture_entry(0, fragment),
                sampler_entry(1),
                buffer_entry(2, fragment, wgpu::BufferBindingType::Uniform),
            ],
        });

        let exposure_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Auto exposure"),
            source: wgpu::ShaderSource::Wgsl(include_str!("exposure.wgsl").into()),
        });
        let post_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Bloom and tone mapping"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });
        let resolve_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Viewport FXAA and sharpening"),
            source: wgpu::ShaderSource::Wgsl(include_str!("resolve.wgsl").into()),
        });

        let exposure_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Exposure pipeline layout"),
                bind_group_layouts: &[&exposure_layout],
                push_constant_ranges: &[],
            });
        let compute_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&exposure_pipeline_layout),
                module: &exposure_module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let histogram_pipeline = compute_pipeline("histogram_cs");
        let adapt_pipeline = compute_pipeline("adapt_cs");

        let bloom_pipeline_layout = pipeline_layout(device, "Bloom pipeline layout", &bloom_layout);
        let constant_blend = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        let bloom_first = fullscreen_pipeline(
            device,
            &bloom_pipeline_layout,
            &post_module,
            ["fullscreen_vs", "bloom_first_fs"],
            BLOOM_FORMAT,
            None,
        );
        let bloom_down = fullscreen_pipeline(
            device,
            &bloom_pipeline_layout,
            &post_module,
            ["fullscreen_vs", "bloom_down_fs"],
            BLOOM_FORMAT,
            None,
        );
        let bloom_up = fullscreen_pipeline(
            device,
            &bloom_pipeline_layout,
            &post_module,
            ["fullscreen_vs", "bloom_up_fs"],
            BLOOM_FORMAT,
            Some(wgpu::BlendState {
                color: constant_blend,
                alpha: constant_blend,
            }),
        );
        let tonemap_pipeline = fullscreen_pipeline(
            device,
            &pipeline_layout(device, "Tone mapping pipeline layout", &tonemap_layout),
            &post_module,
            ["fullscreen_vs", "tonemap_fs"],
            DISPLAY_FORMAT,
            None,
        );
        let resolve_pipeline = fullscreen_pipeline(
            device,
            &pipeline_layout(device, "Viewport resolve pipeline layout", &resolve_layout),
            &resolve_module,
            ["resolve_vs", "resolve_fs"],
            DISPLAY_FORMAT,
            None,
        );

        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let placeholder = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Disabled bloom"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLOOM_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            exposure_layout,
            histogram_pipeline,
            adapt_pipeline,
            histogram: buffer("Luminance histogram", 256 * 4, wgpu::BufferUsages::STORAGE),
            exposure_state: buffer("Adapted exposure", 16, wgpu::BufferUsages::STORAGE),
            exposure_params: buffer(
                "Exposure parameters",
                size_of::<ExposureParams>() as u64,
                uniform,
            ),
            bloom_layout,
            bloom_first,
            bloom_down,
            bloom_up,
            tonemap_layout,
            tonemap_pipeline,
            grade: buffer("Color grading", size_of::<GradeUniform>() as u64, uniform),
            resolve_layout,
            resolve_pipeline,
            resolve_options: buffer("Viewport display options", 16, uniform),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Post-process linear clamp"),
                min_filter: wgpu::FilterMode::Linear,
                mag_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            placeholder,
            targets: None,
            clock: None,
            reset: true,
            auto_exposure: true,
            bloom_spread: 0.65,
            finish_pass: true,
        }
    }

    /// Restarts eye adaptation, for example when another scene opens.
    pub fn reset_history(&mut self) {
        self.reset = true;
    }

    /// Rebuilds size-dependent resources. `hdr_changed` signals a new HDR texture.
    pub fn prepare_targets(
        &mut self,
        device: &wgpu::Device,
        hdr: &wgpu::TextureView,
        size: [u32; 2],
        bloom_mips: u32,
        hdr_changed: bool,
    ) {
        let levels = bloom_levels(size, bloom_mips);
        if !hdr_changed
            && self
                .targets
                .as_ref()
                .is_some_and(|targets| targets.size == size && targets.levels == levels)
        {
            return;
        }
        let bloom_views: Vec<wgpu::TextureView> = if levels == 0 {
            Vec::new()
        } else {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Bloom mip chain"),
                size: wgpu::Extent3d {
                    width: size[0].div_ceil(2),
                    height: size[1].div_ceil(2),
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLOOM_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            (0..levels)
                .map(|level| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("Bloom level"),
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let sampled = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Bloom source"),
                layout: &self.bloom_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            })
        };
        let hdr_group = sampled(hdr);
        let mip_groups = bloom_views.iter().map(sampled).collect();
        let ldr = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Tone-mapped viewport"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DISPLAY_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let exposure_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Exposure metering"),
            layout: &self.exposure_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.histogram.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.exposure_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_state.as_entire_binding(),
                },
            ],
        });
        let tonemap_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tone mapping and grading"),
            layout: &self.tonemap_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        bloom_views.first().unwrap_or(&self.placeholder),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.exposure_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.grade.as_entire_binding(),
                },
            ],
        });
        let resolve_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Viewport post process"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ldr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.resolve_options.as_entire_binding(),
                },
            ],
        });
        self.targets = Some(PostTargets {
            size,
            levels,
            bloom_views,
            hdr_group,
            mip_groups,
            ldr,
            exposure_group,
            tonemap_group,
            resolve_group,
        });
    }

    /// Adapted exposure state (`exposure.wgsl` `Exposure`; the linear multiplier at byte 4),
    /// written by the exposure pass each frame. FSR 3.1 reads the previous frame's value.
    pub fn exposure_state(&self) -> &wgpu::Buffer {
        &self.exposure_state
    }

    /// Uploads this frame's exposure, grading and display options.
    pub fn prepare(&mut self, queue: &wgpu::Queue, frame: &PostFrame) {
        let now = Instant::now();
        let seconds = self
            .clock
            .replace(now)
            .map_or(0.0, |previous| now.duration_since(previous).as_secs_f32())
            .min(MAX_FRAME_SECONDS);
        let look = frame.look.sanitized();
        let manual = look.exposure == ExposureMode::Manual;
        let params = ExposureParams {
            histogram: [
                HISTOGRAM_MIN_LOG,
                255.0 / (HISTOGRAM_MAX_LOG - HISTOGRAM_MIN_LOG),
                METER_LOW,
                METER_HIGH,
            ],
            adaptation: [
                seconds,
                look.adapt_brighter,
                look.adapt_darker,
                f32::from(manual),
            ],
            limits: [
                look.min_ev100,
                look.max_ev100,
                look.compensation,
                look.ev100,
            ],
            control: [
                f32::from(self.reset),
                post::ev100_from_luminance(1.0),
                (NITS_PER_UNIT / 1.2).log2(),
                CENTRE_WEIGHT,
            ],
        };
        self.reset = false;
        self.auto_exposure = !manual;
        queue.write_buffer(&self.exposure_params, 0, bytemuck::bytes_of(&params));

        let (size, levels) = self
            .targets
            .as_ref()
            .map_or(([1, 1], 0), |targets| (targets.size, targets.levels));
        let bloom = levels > 0 && frame.bloom_mips > 0 && look.bloom > 0.0;
        let white_balance = post::white_balance(look.temperature, look.tint);
        let grade = GradeUniform {
            white_balance: [
                white_balance.x_axis,
                white_balance.y_axis,
                white_balance.z_axis,
            ]
            .map(|column| column.extend(0.0).to_array()),
            lift: [look.lift[0], look.lift[1], look.lift[2], look.vignette],
            gamma: [
                look.gamma[0].recip(),
                look.gamma[1].recip(),
                look.gamma[2].recip(),
                look.contrast,
            ],
            gain: [look.gain[0], look.gain[1], look.gain[2], look.saturation],
            options: [
                look.tonemapper.shader_id(),
                if bloom { look.bloom } else { 0.0 },
                1.0,
                size[0] as f32 / size[1].max(1) as f32,
            ],
        };
        queue.write_buffer(&self.grade, 0, bytemuck::bytes_of(&grade));
        self.bloom_spread = look.bloom_radius;
        self.finish_pass = frame.fxaa || frame.sharpen > 0.0;
        queue.write_buffer(
            &self.resolve_options,
            0,
            bytemuck::cast_slice(&[f32::from(frame.fxaa), frame.sharpen, 0.0, 0.0]),
        );
    }

    pub fn encode<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'a>>,
        display: &wgpu::TextureView,
    ) {
        let Some(targets) = &self.targets else {
            return;
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Exposure metering and adaptation"),
                timestamp_writes: compute_stamp(stamps, "Exposure"),
            });
            pass.set_bind_group(0, &targets.exposure_group, &[]);
            if self.auto_exposure {
                let [width, height] = targets.size;
                pass.set_pipeline(&self.histogram_pipeline);
                pass.dispatch_workgroups(width.div_ceil(32), height.div_ceil(32), 1);
            }
            pass.set_pipeline(&self.adapt_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        }

        for level in 0..targets.levels as usize {
            let (pipeline, source) = if level == 0 {
                (&self.bloom_first, &targets.hdr_group)
            } else {
                (&self.bloom_down, &targets.mip_groups[level - 1])
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Bloom downsample"),
                color_attachments: &[Some(overwrite(&targets.bloom_views[level]))],
                timestamp_writes: render_stamp(stamps, "Bloom"),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, source, &[]);
            pass.draw(0..3, 0..1);
        }
        for level in (0..(targets.levels as usize).saturating_sub(1)).rev() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Bloom upsample"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.bloom_views[level],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                timestamp_writes: render_stamp(stamps, "Bloom"),
                ..Default::default()
            });
            pass.set_pipeline(&self.bloom_up);
            let spread = f64::from(self.bloom_spread);
            pass.set_blend_constant(wgpu::Color {
                r: spread,
                g: spread,
                b: spread,
                a: spread,
            });
            pass.set_bind_group(0, &targets.mip_groups[level + 1], &[]);
            pass.draw(0..3, 0..1);
        }

        {
            let output = if self.finish_pass {
                &targets.ldr
            } else {
                display
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tone mapping and color grading"),
                color_attachments: &[Some(overwrite(output))],
                timestamp_writes: render_stamp(stamps, "Tone map"),
                ..Default::default()
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &targets.tonemap_group, &[]);
            pass.draw(0..3, 0..1);
        }
        if self.finish_pass {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Viewport FXAA and sharpening"),
                color_attachments: &[Some(overwrite(display))],
                timestamp_writes: render_stamp(stamps, "FXAA + sharpen"),
                ..Default::default()
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &targets.resolve_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// Bloom levels for a viewport. The chain starts at half resolution and stops above 2 px.
fn bloom_levels(size: [u32; 2], requested: u32) -> u32 {
    let shortest = size[0].min(size[1]).div_ceil(2).max(1);
    requested.min(shortest.ilog2())
}

fn overwrite(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: wgpu::StoreOp::Store,
        },
    }
}

fn storage(read_only: bool) -> wgpu::BufferBindingType {
    wgpu::BufferBindingType::Storage { read_only }
}

fn texture_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    })
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    [vertex, fragment]: [&str; 2],
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vertex),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_chain_starts_at_half_resolution_and_stops_above_two_pixels() {
        assert_eq!(bloom_levels([1280, 720], 6), 6);
        assert_eq!(bloom_levels([1280, 720], 0), 0);
        // 360 px at the first level allows eight halvings down to 2 px.
        assert_eq!(bloom_levels([1280, 720], 12), 8);
        assert_eq!(bloom_levels([1, 1], 6), 0);
    }

    #[test]
    fn histogram_covers_the_metering_range_used_by_the_shader() {
        let bins_per_stop = 255.0 / (HISTOGRAM_MAX_LOG - HISTOGRAM_MIN_LOG);
        assert!(bins_per_stop > 10.0, "at least ten bins per stop");
        // Daylight scenes meter between 0.01 and 10 units, well inside the histogram.
        for luminance in [0.01_f32, 10.0] {
            let position = (luminance.log2() - HISTOGRAM_MIN_LOG) * bins_per_stop;
            assert!((1.0..254.0).contains(&position));
        }
        let (low, high) = (METER_LOW, METER_HIGH);
        assert!(low < high && high < 1.0);
    }
}
