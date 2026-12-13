use super::{HDR_FORMAT, Targets, View, attachment};
use crate::{
    gpu_timer::{FrameTimestamps, render_stamp},
    graphics::{AntiAliasing, Quality},
    postfx::DISPLAY_FORMAT,
};
use eframe::egui_wgpu::wgpu;
use glam::{Mat4, Vec2, Vec3};

const VELOCITY: wgpu::TextureFormat = super::VELOCITY_FORMAT;

fn halton(mut i: u32, base: u32) -> f32 {
    let mut result = 0.0;
    let mut weight = 1.0;
    while i != 0 {
        weight /= base as f32;
        result += weight * (i % base) as f32;
        i /= base;
    }
    result
}

/// Halton (2, 3) offset for `index` in a sequence of `phases`, the pattern FSR also uses.
fn jitter(index: u32, phases: u32) -> Vec2 {
    let i = index % phases.max(1) + 1;
    Vec2::new(halton(i, 2), halton(i, 3)) - Vec2::splat(0.5)
}

/// Unjittered camera pair and image displacement in pixels (+Y down).
pub(super) struct Frame {
    pub current: Mat4,
    pub previous: Mat4,
    pub jitter: Vec2,
    pub source_changed: bool,
    /// History is continuous, so motion vectors (camera and object) are meaningful.
    pub valid: bool,
}

impl Frame {
    pub fn jittered(&self, size: [u32; 2]) -> Mat4 {
        let offset = self.jitter * Vec2::new(2.0, -2.0) / Vec2::from(size.map(|x| x as f32));
        Mat4::from_translation(offset.extend(0.0)) * self.current
    }
}

struct Camera {
    vp: Mat4,
    eye: Vec3,
    quality: Quality,
}

impl Camera {
    fn continuous(&self, next: &Self) -> bool {
        // Perspective clip W is signed forward distance.
        let forward = |m: Mat4| m.row(3).truncate().normalize_or_zero();
        self.quality == next.quality
            && self.eye.distance(next.eye) < 2.0
            && forward(self.vp).dot(forward(next.vp)) > 0.95
            && (self.vp.row(1).truncate().length() / next.vp.row(1).truncate().length() - 1.0).abs()
                < 0.1
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    reprojection: [[f32; 4]; 4],
    inverse_w: [f32; 4],
    previous_eye_clip: [f32; 4],
    jitter: [f32; 2],
    valid: u32,
    _pad: u32,
}

struct Buffers {
    velocity: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    output: wgpu::TextureView,
    motion: wgpu::BindGroup,
    resolve: [wgpu::BindGroup; 2],
    debug: wgpu::BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DebugView {
    Off,
    Motion,
    Fxaa,
}

pub(super) struct Temporal {
    motion: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
    visualize: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    buffers: Option<Buffers>,
    previous: Option<Camera>,
    index: u32,
    /// Set while FSR 3.1 resolves the image instead of TAA: the jitter sequence length. The
    /// TAA resolve is skipped and motion vectors are still written.
    pub fsr3_phases: Option<u32>,
    pub debug: DebugView,
}

impl Temporal {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../taa.wgsl"));
        let pipeline = |entry, formats: &[wgpu::TextureFormat]| {
            super::fullscreen_pipeline(device, &shader, entry, formats)
        };
        Self {
            // Adds the camera reprojection to the object motion written by the forward pass.
            motion: super::fullscreen_targets(
                device,
                &shader,
                "motion",
                &[Some(wgpu::ColorTargetState {
                    format: VELOCITY,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            ),
            resolve: pipeline("resolve", &[HDR_FORMAT, HDR_FORMAT]),
            visualize: pipeline("visualize", &[DISPLAY_FORMAT]),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Temporal camera"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            buffers: None,
            previous: None,
            index: 0,
            fsr3_phases: None,
            debug: match std::env::var("FRAMEWORK_DEBUG_VIEW").as_deref() {
                Ok("motion") => DebugView::Motion,
                Ok("fxaa") => DebugView::Fxaa,
                _ => DebugView::Off,
            },
        }
    }

    fn allocate(&self, device: &wgpu::Device, targets: &Targets) -> Buffers {
        let texture = |name, format| {
            attachment(
                device,
                name,
                targets.size,
                format,
                1,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
        };
        let velocity = targets
            .velocity
            .clone()
            .expect("TAA runs on single-sample targets");
        let history = std::array::from_fn(|_| texture("TAA history", HDR_FORMAT));
        let output = texture("Resolved HDR", HDR_FORMAT);
        let group =
            |pipeline: &wgpu::RenderPipeline, views: &[(u32, &wgpu::TextureView)], camera: bool| {
                let mut entries = Vec::new();
                if camera {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    });
                }
                entries.extend(views.iter().map(|&(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }));
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Temporal inputs"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
        Buffers {
            motion: group(&self.motion, &[(1, &targets.depth)], true),
            resolve: std::array::from_fn(|i| {
                group(
                    &self.resolve,
                    &[
                        (1, &targets.depth),
                        (2, &velocity),
                        (3, &targets.hdr),
                        (4, &history[1 - i]),
                    ],
                    true,
                )
            }),
            debug: group(&self.visualize, &[(2, &velocity)], false),
            velocity,
            history,
            output,
        }
    }

    pub fn enabled(&self, aa: AntiAliasing) -> bool {
        self.debug == DebugView::Motion || aa == AntiAliasing::Taa
    }

    fn phases(&self) -> u32 {
        self.fsr3_phases.unwrap_or(16)
    }

    /// Camera motion in render pixels, written each frame while temporal AA or FSR 3.1 runs.
    pub fn velocity(&self) -> Option<&wgpu::TextureView> {
        self.buffers.as_ref().map(|b| &b.velocity)
    }

    pub fn reset(&mut self) {
        self.previous = None;
    }

    pub fn output(&self) -> Option<&wgpu::TextureView> {
        // FSR 3.1 reads the unresolved colour itself.
        self.buffers
            .as_ref()
            .filter(|_| self.fsr3_phases.is_none())
            .map(|b| &b.output)
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        targets: &Targets,
        view: &View<'_>,
        resized: bool,
    ) -> Frame {
        let enabled = self.enabled(view.settings.aa);
        let mut frame = Frame {
            current: view.view_projection,
            previous: view.view_projection,
            jitter: Vec2::ZERO,
            source_changed: enabled != self.buffers.is_some(),
            valid: false,
        };
        if !enabled {
            self.buffers = None;
            self.reset();
            return frame;
        }
        if resized || self.buffers.is_none() {
            self.buffers = Some(self.allocate(device, targets));
            self.reset();
        }
        let camera = Camera {
            vp: frame.current,
            eye: view.eye,
            quality: view.settings.quality,
        };
        let previous = self.previous.take().filter(|p| p.continuous(&camera));
        frame.valid = previous.is_some();
        self.index = if previous.is_some() {
            (self.index + 1) % self.phases()
        } else {
            0
        };
        if view.settings.aa == AntiAliasing::Taa {
            frame.jitter = jitter(self.index, self.phases());
        }
        frame.previous = previous.as_ref().unwrap_or(&camera).vp;
        // Compose in double precision to avoid cancellation at distant world coordinates.
        let inverse = frame.current.as_dmat4().inverse();
        let prev = frame.previous.as_dmat4();
        let uniform = Uniform {
            reprojection: (prev * inverse).as_mat4().to_cols_array_2d(),
            inverse_w: inverse.row(3).as_vec4().to_array(),
            previous_eye_clip: (prev * camera.eye.as_dvec3().extend(1.0))
                .as_vec4()
                .to_array(),
            jitter: frame.jitter.to_array(),
            valid: u32::from(frame.valid),
            _pad: 0,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        self.previous = Some(camera);
        frame
    }

    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'_>>,
        display: &wgpu::TextureView,
    ) {
        let Some(b) = &self.buffers else { return };
        let mut draw = |label: &'static str,
                        pipeline: &wgpu::RenderPipeline,
                        group: &wgpu::BindGroup,
                        outputs: &[&wgpu::TextureView]| {
            let colors = outputs
                .iter()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        // The motion pass accumulates onto the forward pass's object motion.
                        ops: wgpu::Operations {
                            load: if label == "Motion vectors" {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                            },
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect::<Vec<_>>();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &colors,
                timestamp_writes: render_stamp(stamps, label),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        draw("Motion vectors", &self.motion, &b.motion, &[&b.velocity]);
        if self.debug == DebugView::Motion {
            draw("Motion debug", &self.visualize, &b.debug, &[display]);
        } else if self.fsr3_phases.is_none() {
            let i = self.index as usize % 2;
            draw(
                "TAA",
                &self.resolve,
                &b.resolve[i],
                &[&b.output, &b.history[i]],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_displaces_pixels_independently_of_depth() {
        let size = [1280, 720];
        let vp = Mat4::perspective_rh(0.9, 1280.0 / 720.0, 0.01, 500.0);
        for i in 0..16 {
            let frame = Frame {
                current: vp,
                previous: vp,
                jitter: jitter(i, 16),
                source_changed: false,
                valid: true,
            };
            assert!(frame.jitter.abs().max_element() < 0.5);
            assert_eq!(frame.jitter, jitter(i + 16, 16));
            for distance in [1.0, 90.0] {
                let p = -Vec3::Z * distance;
                let displacement =
                    frame.jittered(size).project_point3(p).truncate() * Vec2::new(640.0, -360.0);
                assert!(displacement.abs_diff_eq(frame.jitter, 1e-5));
            }
        }
        assert!(jitter(0, 16).abs_diff_eq(Vec2::new(0.0, -1.0 / 6.0), 1e-6));
        // FSR 3.1 sequences use the same points over a different length.
        assert_eq!(jitter(5, 18), jitter(5, 16));
        assert_eq!(jitter(18, 18), jitter(0, 18));
    }

    #[test]
    fn history_rejects_cuts_and_preset_changes() {
        let mut next = Camera {
            vp: Mat4::perspective_rh(0.8, 1.0, 0.01, 250.0),
            eye: Vec3::ZERO,
            quality: Quality::High,
        };
        let previous = Camera {
            eye: Vec3::X * 0.05,
            ..next
        };
        assert!(previous.continuous(&next));
        next.quality = Quality::Ultra;
        assert!(!previous.continuous(&next));
        next.quality = Quality::High;
        next.eye = Vec3::Z * 5.0;
        assert!(!previous.continuous(&next));
        next.eye = Vec3::ZERO;
        next.vp *= Mat4::from_rotation_y(1.0);
        assert!(!previous.continuous(&next));
    }

    #[test]
    fn temporal_shader_validates() {
        use wgpu::naga::{front::wgsl, valid};
        let source = include_str!("../taa.wgsl");
        let module =
            wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
        let camera = module
            .global_variables
            .iter()
            .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.binding == 0))
            .unwrap()
            .1;
        let wgpu::naga::TypeInner::Struct { span, .. } = module.types[camera.ty].inner else {
            panic!()
        };
        assert_eq!(span as usize, size_of::<Uniform>());
    }
}
