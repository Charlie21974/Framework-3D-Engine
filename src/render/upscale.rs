//! Output reconstruction between scene AA and display post-processing.
use super::{
    HDR_FORMAT, attachment,
    fsr3::{self, Fsr3},
    fullscreen_pipeline,
};
use crate::{
    gpu_timer::{FrameTimestamps, render_stamp},
    graphics::{Settings, Upscaler},
};
use eframe::egui_wgpu::wgpu;

pub(super) struct Reconstruction {
    fsr: Option<Fsr>,
    passes: Vec<Pass>,
    /// FSR 3.1, when the library loaded on this device.
    fsr3: Option<Fsr3>,
    /// The previous frame used FSR 3.1.
    fsr3_active: bool,
}

struct Fsr {
    easu: wgpu::RenderPipeline,
    rcas: wgpu::RenderPipeline,
    params: wgpu::Buffer,
}

struct Pass {
    label: &'static str,
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    output: wgpu::TextureView,
}

impl Fsr {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../fsr.wgsl"));
        let pipeline = |entry| fullscreen_pipeline(device, &shader, entry, &[HDR_FORMAT]);
        Self {
            easu: pipeline("easu"),
            rcas: pipeline("rcas"),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FSR parameters"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
}

impl Reconstruction {
    /// Loads FSR 3.1 if this device can run it; [`fsr3::status`] records why not otherwise.
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            fsr: None,
            passes: Vec::new(),
            fsr3: Fsr3::new(device),
            fsr3_active: false,
        }
    }

    /// Whether `upscaler` can run as FSR 3.1 at this output size this frame. Creates or
    /// resizes the FSR 3.1 context; false means the FSR 1 fallback runs instead.
    pub fn fsr3_ready(
        &mut self,
        device: &wgpu::Device,
        upscaler: Upscaler,
        output: [u32; 2],
    ) -> bool {
        upscaler.fsr3()
            && self
                .fsr3
                .as_mut()
                .is_some_and(|fsr3| fsr3.ensure(device, output, upscaler.ml()))
    }

    /// Capture and benchmark runs have no interactive settings menu.
    pub fn capture_mode() -> Option<Upscaler> {
        if !std::env::args_os().any(|a| a == "--capture" || a == "--benchmark") {
            return None;
        }
        let value = std::env::var("FRAMEWORK_UPSCALER").ok()?;
        serde_json::from_value(serde_json::Value::String(value))
            .map_err(|e| {
                eprintln!("Invalid FRAMEWORK_UPSCALER: {e}");
            })
            .ok()
    }

    /// Returns the HDR source for post and whether its bindings need refreshing. `fsr3` is the
    /// result of [`Self::fsr3_ready`] for this frame.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &Settings,
        input: &'a wgpu::TextureView,
        output: [u32; 2],
        changed: bool,
        fsr3: bool,
    ) -> (&'a wgpu::TextureView, bool) {
        let switched = fsr3 != self.fsr3_active;
        self.fsr3_active = fsr3;
        let changed = changed || switched;
        // Checked first and unwrapped after: returning a borrow from an `if let` would keep
        // `self.fsr3` borrowed on the fall-through path (a borrow checker limitation).
        if fsr3 && self.fsr3.is_some() {
            self.passes.clear();
            #[allow(clippy::unnecessary_unwrap)]
            let (view, new) = self.fsr3.as_mut().unwrap().output(device, output);
            return (view, changed || new);
        }
        if let Some(upscaler) = &mut self.fsr3 {
            upscaler.release_output();
        }
        if settings.upscaler == Upscaler::Off {
            let active = !self.passes.is_empty();
            self.passes.clear();
            return (input, changed || active);
        }
        let fsr = self.fsr.get_or_insert_with(|| Fsr::new(device));
        let size = [input.texture().width(), input.texture().height()];
        let params = [
            size[0] as f32 / output[0] as f32,
            size[1] as f32 / output[1] as f32,
            settings.fsr_sharpness.clamp(0.0, 1.0),
            0.0,
        ];
        queue.write_buffer(&fsr.params, 0, bytemuck::bytes_of(&params));
        let rebuild = changed || self.passes.is_empty();
        if rebuild {
            self.passes.clear();
            let mut add = |label, pipeline: &wgpu::RenderPipeline| {
                let source = self.passes.last().map_or(input, |p| &p.output);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fsr.params.as_entire_binding(),
                        },
                    ],
                });
                self.passes.push(Pass {
                    label,
                    pipeline: pipeline.clone(),
                    group,
                    output: attachment(
                        device,
                        label,
                        output,
                        HDR_FORMAT,
                        1,
                        wgpu::TextureUsages::TEXTURE_BINDING,
                    ),
                });
            };
            if size != output {
                add("FSR EASU", &fsr.easu);
            }
            add("FSR RCAS", &fsr.rcas);
        }
        (&self.passes.last().unwrap().output, rebuild)
    }

    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'_>>,
    ) {
        for stage in &self.passes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(stage.label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &stage.output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations::default(),
                })],
                timestamp_writes: render_stamp(stamps, stage.label),
                ..Default::default()
            });
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Records FSR 3.1 for a frame prepared with `fsr3` set. See [`Fsr3::encode`]: `encoder`
    /// is finished and replaced, and the returned buffers are submitted before it.
    pub fn encode_fsr3<'a>(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'a>>,
        inputs: &fsr3::Inputs<'_>,
    ) -> Vec<wgpu::CommandBuffer> {
        match &mut self.fsr3 {
            Some(upscaler) if self.fsr3_active => upscaler.encode(device, encoder, stamps, inputs),
            _ => Vec::new(),
        }
    }
}

#[test]
fn fsr_shader_validates() {
    use wgpu::naga::{front::wgsl, valid};
    let source = include_str!("../fsr.wgsl");
    let module = wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
}
