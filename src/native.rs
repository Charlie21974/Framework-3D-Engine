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
        let Some(target) = self.presenter.target(size.into())? else {
            return Ok(false);
        };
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
        paint(
            &self.state,
            target,
            &jobs,
            output.textures_delta,
            output.pixels_per_point,
        );
        self.window.pre_present_notify();
        self.presenter.present(&self.engine.pacing)?;
        // A minimized window instead waits for Resized or Occluded(false).
        self.window.request_redraw();
        Ok(false)
    }
}

fn paint(
    state: &RenderState,
    target: &wgpu::Texture,
    jobs: &[egui::ClippedPrimitive],
    textures: egui::TexturesDelta,
    pixels_per_point: f32,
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
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
