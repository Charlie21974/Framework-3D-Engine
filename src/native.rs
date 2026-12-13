//! Single-window game loop. All GPU work stays on this thread, including ash calls.
mod present;

use super::{FrameworkEngine, Launch, UiArgs};
use eframe::{
    egui,
    egui_wgpu::{self, RenderState, WgpuSetup, WgpuSetupExisting},
};
use egui_winit::winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
use std::sync::Arc;

type Error = Box<dyn std::error::Error + Send + Sync>;
type Result<T> = std::result::Result<T, Error>;

struct Start {
    viewport: egui::ViewportBuilder,
    gpu: WgpuSetupExisting,
    launch: Launch,
    ui: UiArgs,
    vsync: bool,
}

#[derive(Default)]
struct Runner {
    start: Option<Start>,
    game: Option<Game>,
    error: Option<Error>,
}

pub(super) fn run(
    viewport: egui::ViewportBuilder,
    setup: WgpuSetup,
    launch: Launch,
    ui: UiArgs,
    vsync: bool,
) -> Result<()> {
    let WgpuSetup::Existing(gpu) = setup else {
        return Err("native presentation requires a Vulkan device from gpu::setup".into());
    };
    let mut runner = Runner {
        start: Some(Start {
            viewport,
            gpu,
            launch,
            ui,
            vsync,
        }),
        ..Default::default()
    };
    EventLoop::new()?.run_app(&mut runner)?;
    runner.error.map_or(Ok(()), Err)
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(start) = self.start.take() {
            match Game::new(events, start) {
                Ok(game) => {
                    game.window.request_redraw();
                    self.game = Some(game);
                }
                Err(error) => {
                    self.error = Some(error);
                    events.exit();
                }
            }
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event
            && let Some(game) = &mut self.game
        {
            game.input.on_mouse_motion(delta);
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(game) = &mut self.game else { return };
        let response = game.input.on_window_event(&game.window, &event);
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => events.exit(),
            WindowEvent::RedrawRequested => match game.draw() {
                Ok(true) => events.exit(),
                Ok(false) => {}
                Err(error) => {
                    self.error = Some(error);
                    events.exit();
                }
            },
            WindowEvent::Resized(_) | WindowEvent::Occluded(false) => game.window.request_redraw(),
            _ if response.repaint => game.window.request_redraw(),
            _ => {}
        }
    }
}

struct Game {
    presenter: present::Presenter,
    engine: FrameworkEngine,
    state: RenderState,
    ctx: egui::Context,
    input: egui_winit::State,
    window: Arc<Window>,
}

impl Game {
    fn new(events: &ActiveEventLoop, start: Start) -> Result<Self> {
        let ctx = egui::Context::default();
        let window = Arc::new(egui_winit::create_window(&ctx, events, &start.viewport)?);
        let gpu = start.gpu;
        let surface = gpu.instance.create_surface(window.clone())?;
        let presenter = present::Presenter::new(surface, &gpu.device, start.vsync)?;
        let target_format = presenter.format();
        let renderer = egui_wgpu::Renderer::new(&gpu.device, target_format, Default::default());
        let state = RenderState {
            available_adapters: vec![gpu.adapter.clone()],
            adapter: gpu.adapter,
            device: gpu.device,
            queue: gpu.queue,
            target_format,
            renderer: Arc::new(egui::epaint::mutex::RwLock::new(renderer)),
        };
        let mut input = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(state.device.limits().max_texture_dimension_2d as usize),
        );
        egui_winit::update_viewport_info(
            input
                .egui_input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default(),
            &ctx,
            &window,
            true,
        );
        let engine = FrameworkEngine::new(&ctx, &state, start.launch, start.ui)?;
        Ok(Self {
            presenter,
            engine,
            state,
            ctx,
            input,
            window,
        })
    }

    fn draw(&mut self) -> Result<bool> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        #[cfg(windows)]
        {
            self.engine.renderer.generate_frames = self.presenter.generate;
            self.engine.renderer.generation_inputs = None;
        }
        self.engine.pacing.before_input();
        let root = egui::ViewportId::ROOT;
        egui_winit::update_viewport_info(
            self.input
                .egui_input_mut()
                .viewports
                .entry(root)
                .or_default(),
            &self.ctx,
            &self.window,
            false,
        );
        let raw = self.input.take_egui_input(&self.window);
        let mut output = self
            .ctx
            .run(raw, |ctx| self.engine.update_engine(ctx, None));
        self.input
            .handle_platform_output(&self.window, output.platform_output);
        if let Some(viewport) = output.viewport_output.remove(&root) {
            if viewport
                .commands
                .iter()
                .any(|cmd| matches!(cmd, egui::ViewportCommand::Close))
            {
                return Ok(true);
            }
            egui_winit::process_viewport_commands(
                &self.ctx,
                self.input
                    .egui_input_mut()
                    .viewports
                    .entry(root)
                    .or_default(),
                viewport.commands,
                &self.window,
                &mut Vec::new(),
            );
        }
        let jobs = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        #[cfg(windows)]
        let inputs = self.engine.renderer.generation_inputs.take();
        #[cfg(windows)]
        let ready = inputs.is_some();
        #[cfg(not(windows))]
        let ready = false;
        let Some((target, ui)) = self.presenter.target(size.into(), ready)? else {
            return Ok(false);
        };
        let mut delta = output.textures_delta;
        if let Some(ui) = ui {
            // The game viewport is a dedicated egui texture. Keep every other mesh
            // and paint callback in the premultiplied HUD, including text and icons.
            let (scene, hud) = split_jobs(jobs, self.engine.viewport);
            let free = std::mem::take(&mut delta.free);
            paint(
                &self.state,
                target,
                &scene,
                delta,
                output.pixels_per_point,
                false,
            );
            paint(
                &self.state,
                ui,
                &hud,
                egui::TexturesDelta { set: vec![], free },
                output.pixels_per_point,
                true,
            );
        } else {
            paint(
                &self.state,
                target,
                &jobs,
                delta,
                output.pixels_per_point,
                false,
            );
        }
        self.window.pre_present_notify();
        self.presenter.present(
            &self.engine.pacing,
            #[cfg(windows)]
            inputs.as_ref(),
        )?;
        // A minimized window instead waits for Resized or Occluded(false).
        self.window.request_redraw();
        Ok(false)
    }
}

fn split_jobs(
    jobs: Vec<egui::ClippedPrimitive>,
    viewport: egui::TextureId,
) -> (Vec<egui::ClippedPrimitive>, Vec<egui::ClippedPrimitive>) {
    jobs.into_iter().partition(|job| {
        matches!(&job.primitive, egui::epaint::Primitive::Mesh(mesh) if mesh.texture_id == viewport)
    })
}

fn paint(
    state: &RenderState,
    target: &wgpu::Texture,
    jobs: &[egui::ClippedPrimitive],
    textures: egui::TexturesDelta,
    pixels_per_point: f32,
    transparent: bool,
) {
    let mut renderer = state.renderer.write();
    let device = &state.device;
    let queue = &state.queue;
    for (id, delta) in textures.set {
        renderer.update_texture(device, queue, id, &delta);
    }
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [target.width(), target.height()],
        pixels_per_point,
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let extra = renderer.update_buffers(device, queue, &mut encoder, jobs, &screen);
    let view = target.create_view(&Default::default());
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if transparent {
                        wgpu::Color::TRANSPARENT
                    } else {
                        wgpu::Color::BLACK
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), jobs, &screen);
    }
    // wgpu must track the actual layout across the external copy.
    encoder.transition_resources(
        std::iter::empty(),
        std::iter::once(wgpu::TextureTransition {
            texture: target,
            selector: None,
            state: wgpu::TextureUses::COPY_SRC,
        }),
    );
    queue.submit(extra.into_iter().chain([encoder.finish()]));
    for id in textures.free {
        renderer.free_texture(&id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_viewport_meshes_enter_interpolation() {
        let viewport = egui::TextureId::User(3);
        let mesh = |id| egui::ClippedPrimitive {
            clip_rect: egui::Rect::EVERYTHING,
            primitive: egui::epaint::Primitive::Mesh(egui::Mesh::with_texture(id)),
        };
        let (scene, hud) = split_jobs(
            vec![
                mesh(egui::TextureId::Managed(0)),
                mesh(viewport),
                mesh(egui::TextureId::User(4)),
            ],
            viewport,
        );
        assert_eq!(scene.len(), 1);
        assert!(
            matches!(&scene[0].primitive,egui::epaint::Primitive::Mesh(m) if m.texture_id==viewport)
        );
        assert_eq!(hud.len(), 2);
    }
}
