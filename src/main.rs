mod ai;
mod animation;
mod ao;
mod assets;
mod atmosphere;
mod audio;
mod behaviours;
mod camera;
mod components;
mod edit;
mod editor;
mod environment;
pub mod export;
mod geometry;
mod gizmo;
mod gpu;
mod gpu_timer;
mod graphics;
mod history;
mod latency;
mod launch;
mod library;
mod lod;
mod material_graph;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod native;
mod performance;
mod physics;
mod post;
mod postfx;
mod project;
mod quality;
mod render;
mod runtime;
mod scene;
mod scripting;
mod shadow;
mod showcase;
mod storage;
mod surface;
mod terrain;
mod ui;
mod vegetation;
mod visibility;
mod wind;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use eframe::egui::{self, PointerButton, TextureId};
use glam::{Vec2, Vec3};

use crate::{
    assets::Asset,
    camera::Camera,
    edit::NewEntity,
    editor::{EditCommand, Editor, PlayCommand},
    geometry::{Geometry, MeshKind},
    gizmo::{Gizmo, Mode},
    graphics::Settings,
    history::{History, edit_key},
    launch::Launch,
    performance::{Benchmark, FrameHistory},
    project::{Action, Project, display_name},
    quality::{Resolution, render_size},
    render::{Renderer, View},
    runtime::{Input, Runtime, World},
    scene::{Material, Scene, Transform},
    ui::{console::Severity, content::ContentBrowser, workspace::Preset},
    vegetation::{
        Interactor, VegetationFrame, VegetationSettings,
        tool::{TerrainSync, TerrainTool},
    },
};

/// Window-capture options handled here so `launch.rs` stays untouched.
#[derive(Default)]
struct UiArgs {
    /// `--capture-ui OUT.png`: save the whole window (UI included) and exit.
    capture: Option<PathBuf>,
    /// `--layout NAME`: start from a workspace preset.
    layout: Option<Preset>,
    /// `--library`: open the Content Browser on its Library tab.
    library: bool,
}

impl UiArgs {
    /// Remove this module's flags from `args`. None if one is malformed.
    fn extract(args: &mut Vec<String>) -> Option<Self> {
        let mut parsed = Self::default();
        let mut rest = Vec::new();
        let mut iter = std::mem::take(args).into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--capture-ui" => parsed.capture = Some(PathBuf::from(iter.next()?)),
                "--library" => parsed.library = true,
                "--layout" => parsed.layout = Some(Preset::parse(&iter.next()?)?),
                _ => rest.push(arg),
            }
        }
        *args = rest;
        Some(parsed)
    }
}

struct FrameworkEngine {
    game: bool,
    editor: Editor,
    geometry: Geometry,
    scene: Scene,
    camera: Camera,
    home_camera: Camera,
    selection: Option<u32>,
    renderer: Renderer,
    skinned: animation::system::SharedOutput,
    anim_panel: ui::anim_preview::AnimationPanel,
    viewport: TextureId,
    frames: FrameHistory,
    benchmark: Option<Benchmark>,
    benchmark_orbit: bool,
    terrain_tool: TerrainTool,
    terrain_sync: TerrainSync,
    stroke: Option<&'static str>,
    export_wizard: ui::export_wizard::ExportWizard,
    /// Right button held with WASD: fly the editor camera (see `navigate`).
    flying: bool,
    /// Right button held on the viewport: WASD belongs to the camera, not the shortcuts.
    looking: bool,
    fly_speed: f32,
    terrain_visible: bool,
    grass_tier: Option<u8>,
    no_grass: bool,
    debug_interactor: Option<[f32; 3]>,
    feed: vegetation::PhysicsFeed,
    vegetation_time: f32,
    project: Project,
    browser: ContentBrowser,
    gizmo: Gizmo,
    gizmo_mode: Mode,
    closing: bool,
    graphics: Settings,
    resolution: Resolution,
    asset_pack: Option<PathBuf>,
    loaded_hdri: Option<library::LibrarySource>,
    capture: Option<launch::Capture>,
    captured_frames: u32,
    history: History,
    /// The scene as of the last recorded edit; the "before" state for the next one.
    baseline: Scene,
    runtime: Runtime,
    input: Input,
    /// The editor camera from before Play, restored on Stop.
    play_camera: Option<Camera>,
    last_tick: Option<Instant>,
    ui_capture: Option<PathBuf>,
    ui_frames: u32,
    audio: audio::AudioMixer,
    /// The project folder scripts are loaded from, shared with the script system.
    script_root: scripting::ScriptRoot,
    /// The Script Editor panel's open file, buffer and runtime error lines.
    script_panel: scripting::ScriptPanel,
    material_project: Option<PathBuf>,
    material_editor: material_graph::MaterialEditor,
    /// The live AI bridge and the AI panel's state.
    ai: ai::Live,
    pacing: latency::FramePacing,
}

impl FrameworkEngine {
    fn new(
        ctx: &egui::Context,
        state: &eframe::egui_wgpu::RenderState,
        launch: Launch,
        ui_args: UiArgs,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let geometry = Geometry::new();
        let mut scene = if launch.stress {
            Scene::visibility_benchmark()
        } else {
            Scene::demo()
        };
        if launch.physics_demo {
            physics::demo::add_falling_objects(&mut scene);
        }
        let camera = Camera::default();
        let script_root = scripting::ScriptRoot::new(scripting::project_root(None));
        let mut renderer = Renderer::new(state.clone(), &geometry);
        let audio = audio::AudioMixer::with_default_device();
        let viewport = renderer.render(View {
            size: [1, 1],
            native_size: [1, 1],
            view_projection: camera.view_projection(1.0),
            eye: camera.eye(),
            focus_distance: camera.focus_distance(),
            scene: &scene,
            selected: None,
            vegetation: VegetationFrame::disabled(),
            settings: launch.settings,
        });
        let animation = animation::system::Animation::default();
        let skinned = animation.output();
        let feed = vegetation::PhysicsFeed::default();
        let mut runtime = runtime_with_animation(&audio, &script_root, animation);
        runtime.register(Box::new(feed.clone()));
        let game = launch.game.is_some();
        if let Some(name) = &launch.game {
            runtime.set_game_name(name);
        }
        let mut app = Self {
            game,
            feed,
            terrain_tool: TerrainTool::default(),
            terrain_sync: TerrainSync::default(),
            stroke: None,
            export_wizard: Default::default(),
            flying: false,
            looking: false,
            fly_speed: 8.0,
            terrain_visible: false,
            grass_tier: launch.grass_tier,
            no_grass: launch.no_grass,
            debug_interactor: launch.grass_interactor,
            vegetation_time: 0.0,
            editor: Editor::new(
                ctx,
                editor::Options {
                    // Captures and benchmarks must not read or overwrite the user's layout.
                    persist_layout: !game
                        && !launch.benchmark
                        && launch.capture.is_none()
                        && ui_args.capture.is_none()
                        && ui_args.layout.is_none(),
                    preset: ui_args.layout,
                },
            ),
            geometry,
            scene,
            camera,
            home_camera: camera,
            selection: None,
            skinned,
            anim_panel: Default::default(),
            renderer,
            viewport,
            frames: FrameHistory::default(),
            benchmark: launch.benchmark.then(Benchmark::default),
            benchmark_orbit: !launch.showcase,
            project: Project::default(),
            browser: ContentBrowser::default(),
            gizmo: Gizmo::default(),
            gizmo_mode: Mode::Translate,
            closing: false,
            graphics: launch.settings,
            resolution: Resolution::default(),
            asset_pack: if game {
                Some("assets/woodland".into())
            } else {
                find_asset_pack()
            },
            ai: ai::Live::start(ctx, !game && launch.capture.is_none() && !launch.benchmark),
            pacing: latency::FramePacing::new(&state.device),
            loaded_hdri: None,
            capture: launch.capture,
            captured_frames: 0,
            history: History::default(),
            baseline: Scene::empty(),
            runtime,
            input: Input::default(),
            play_camera: None,
            last_tick: None,
            ui_capture: ui_args.capture,
            ui_frames: 0,
            audio,
            script_root,
            script_panel: scripting::ScriptPanel::default(),
            material_project: None,
            material_editor: material_graph::MaterialEditor::new(Some(state)),
        };
        app.renderer.set_material_project(app.script_root.get());
        material_graph::component::set_project(ctx, app.script_root.get());
        app.baseline = app.scene.clone();
        let default_scene = !launch.benchmark
            && !launch.demo
            && !launch.stress
            && launch.scene.is_none()
            && app.asset_pack.is_some();
        // opt/threads: defer launch overrides until scene installation.
        let startup = project::Startup {
            view: launch.view,
            play: launch.play,
            library: ui_args.library,
            required: launch.showcase || launch.scene.is_some(),
        };
        if startup.required || default_scene {
            app.project
                .open_scene(launch.scene, app.asset_pack.as_deref(), Some(startup))?;
        } else {
            app.finish_startup(startup);
        }
        Ok(app)
    }

    fn finish_startup(&mut self, startup: project::Startup) {
        if (self.capture.is_some() || self.benchmark.is_some())
            && std::env::var("FRAMEWORK_PHYSICAL_SKY").as_deref() == Ok("1")
        {
            self.scene.sky.enabled = true;
        }
        if let Some((eye, target)) = startup.view {
            self.camera = Camera::look_at(eye, target);
        }
        if startup.library {
            self.browser.show_library();
        }
        if self.ui_capture.is_some() {
            self.selection = self
                .scene
                .entities
                .iter()
                .find(|entity| entity.mesh.is_some())
                .map(|entity| entity.id);
        }
        // opt/threads: Play starts only after the launch scene is installed.
        if startup.play {
            self.play_command(PlayCommand::Play);
            if self.game && !self.runtime.is_running() {
                eprintln!("Failed to start game: {:?}", self.project.notice);
                std::process::exit(1)
            }
        }
    }

    fn play_command(&mut self, command: PlayCommand) {
        match (command, self.runtime.state()) {
            (PlayCommand::Play, runtime::PlayState::Editing) => {
                self.finish_stroke();
                terrain::full_detail(&mut self.scene);
                self.play_camera = Some(self.camera);
                self.script_root
                    .set(material_project_root(self.project.path.as_deref()));
                let world = World {
                    scene: &mut self.scene,
                    assets: &self.project.assets,
                    geometry: &self.geometry,
                    camera: &mut self.camera,
                    input: &self.input,
                };
                match self.runtime.play(world) {
                    Ok(()) => self.project.notice = Some(("Playing".into(), false)),
                    Err(error) => {
                        self.play_camera = None;
                        self.project.error(error);
                    }
                }
                self.last_tick = None;
            }
            (PlayCommand::Play, runtime::PlayState::Paused) | (PlayCommand::Pause, _) => {
                self.runtime.toggle_pause();
                self.audio
                    .engine()
                    .borrow_mut()
                    .set_paused(self.runtime.state() == runtime::PlayState::Paused);
                self.last_tick = None;
            }
            (PlayCommand::Stop, _) => self.stop_play(),
            (PlayCommand::Play, runtime::PlayState::Playing) => {}
        }
    }

    fn stop_play(&mut self) {
        if !self.runtime.is_running() {
            return;
        }
        self.runtime.stop(&mut self.scene);
        if let Some(camera) = self.play_camera.take() {
            self.camera = camera;
        }
        if self
            .selection
            .is_some_and(|id| self.scene.entity(id).is_none())
        {
            self.selection = None;
        }
        self.project.notice = Some(("Stopped".into(), false));
    }

    /// Advance gameplay systems by the real time since the previous frame.
    fn tick(&mut self, ctx: &egui::Context, now: Instant) {
        if !self.runtime.is_running() {
            return;
        }
        let typing = ctx
            .memory(|memory| memory.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some());
        self.input = if typing {
            Input::default()
        } else {
            sample_input(ctx)
        };
        let dt = self
            .last_tick
            .replace(now)
            .map_or(0.0, |last| now.duration_since(last).as_secs_f32());
        let dt = if self.capture.is_some() && self.scene.terrain.is_some() {
            1.0 / 60.0
        } else {
            dt
        };
        let world = World {
            scene: &mut self.scene,
            assets: &self.project.assets,
            geometry: &self.geometry,
            camera: &mut self.camera,
            input: &self.input,
        };
        self.runtime.update(world, dt);
        for message in self.runtime.take_log() {
            self.script_panel.record_log(&message);
            let severity = Severity::of_message(&message);
            self.editor.console.log(severity, "Runtime", message);
        }
    }

    /// Move editor notices and errors into the console, where they are kept and filterable.
    fn flush_notices(&mut self) {
        if let Some((message, is_error)) = self.project.notice.take() {
            if is_error {
                self.editor.console.error("Editor", message);
            } else {
                self.editor.console.info("Editor", message);
            }
        }
    }

    /// Apply AI tool calls from the live bridge on the UI thread. Scene edits are recorded
    /// in History as "AI: <tool>" by the tool layer.
    fn serve_ai(&mut self, egui_ctx: &egui::Context) {
        for call in self.ai.take_calls() {
            let previous_count = self.project.assets.len();
            let renderer = &self.renderer;
            let mut capture = || renderer.read_display();
            let supports = |asset: &Asset| renderer.supports_asset(asset);
            let mut context = ai::EngineContext {
                scene: &mut self.scene,
                assets: &mut self.project.assets,
                history: &mut self.history,
                baseline: &mut self.baseline,
                graphics: Some(&mut self.graphics),
                runtime: &mut self.runtime,
                geometry: &self.geometry,
                camera: &mut self.camera,
                play_camera: &mut self.play_camera,
                scene_path: &mut self.project.path,
                dirty: &mut self.project.dirty,
                root: self.ai.root.clone(),
                live: true,
                capture: Some(&mut capture),
                asset_check: Some(&supports),
                effects: Vec::new(),
                authorized: false,
            };
            self.ai.serve(&mut context, call);
            let effects = std::mem::take(&mut context.effects);
            if !effects
                .iter()
                .any(|e| matches!(e, ai::Effect::SceneReplaced))
            {
                for index in previous_count..self.project.assets.len() {
                    self.register_asset(&self.project.assets[index].clone());
                }
                self.sync_terrain();
            }
            for effect in effects {
                match effect {
                    ai::Effect::SceneReplaced => {
                        let scene = std::mem::replace(&mut self.scene, Scene::empty());
                        let assets = std::mem::take(&mut self.project.assets);
                        let path = self.project.path.take();
                        self.replace_scene(egui_ctx, scene, path, assets);
                    }
                    ai::Effect::PlayStarted => self.last_tick = None,
                    ai::Effect::AtmosphereChanged => {
                        let sky = self.scene.hdri.clone();
                        if self.scene.atmosphere.environment
                            && let Err(error) = self.load_sky(sky.as_ref())
                        {
                            self.project.error(format!("Panorama unavailable: {error}"));
                        }
                    }
                }
            }
            if self
                .selection
                .is_some_and(|id| self.scene.entity(id).is_none())
            {
                self.selection = None;
            }
        }
    }

    fn load_sky(&mut self, source: Option<&library::LibrarySource>) -> library::Result<()> {
        if self.renderer.has_environment() && self.loaded_hdri.as_ref() == source {
            return Ok(());
        }
        if let Some(source) = source {
            let path = library::installed_status()?.hdri_path(&source.id, &source.resolution)?;
            self.renderer.load_environment(&path)?;
            self.loaded_hdri = Some(source.clone());
            return Ok(());
        }
        // The woodland pack, or (in exported games, which ship only the panorama) the
        // assets/woodland folder beside the executable.
        let beside_exe = std::env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.join("assets").join("woodland")));
        let hdr = self
            .asset_pack
            .iter()
            .cloned()
            .chain(beside_exe)
            .flat_map(|root| {
                ["forest_slope_2k.hdr", "forest_slope_1k.hdr"].map(|name| root.join(name))
            })
            .find(|path| path.is_file())
            .ok_or("The Forest Slope HDR panorama is missing.")?;
        self.renderer.load_environment(&hdr)?;
        self.loaded_hdri = None;
        Ok(())
    }

    fn use_library(&mut self, id: String, resolution: String) -> library::Result<()> {
        if self.runtime.is_running() || self.project.importing() {
            return Err("Stop Play and finish any import before using the library.".into());
        }
        let lib = library::installed_status()?;
        let entry = lib.entry(&id).ok_or("Unknown library entry")?;
        let options = library::LoadOptions::at(&resolution);
        let mut source = library::LibrarySource {
            id,
            resolution,
            mesh: None,
        };
        let target = match entry.kind {
            library::Kind::Hdri => {
                self.load_sky(Some(&source))?;
                self.scene.hdri = Some(source);
                self.scene.atmosphere.environment = true;
                self.commit(format!("Use sky {}", entry.name), None);
                return Ok(());
            }
            library::Kind::Material => {
                let entity = self
                    .selection
                    .and_then(|id| self.scene.entity(id))
                    .ok_or("Select a mesh to apply this material.")?;
                if self.scene.is_locked(entity.id) {
                    return Err("Unlock the selection before changing its material.".into());
                }
                let kind = entity.mesh.ok_or("Select a mesh part inside the group.")?;
                let (origin, mesh, name) = library::variant_mesh(kind, &self.project.assets)?;
                source.mesh = Some(origin);
                Some((entity.id, origin, mesh, name))
            }
            library::Kind::Model => None,
        };
        let index = if let Some(index) = self
            .project
            .assets
            .iter()
            .position(|a| a.source.as_ref() == Some(&source))
        {
            index
        } else {
            let next = self
                .project
                .assets
                .iter()
                .map(|a| a.id)
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or("No more asset IDs available.")?;
            let asset = match &target {
                Some((_, origin, mesh, name)) => lib.material_variant(
                    &source.id,
                    &options,
                    (*origin, Arc::clone(mesh)),
                    next,
                    name,
                )?,
                // opt/threads: decode library models off the UI thread.
                None => {
                    self.project
                        .load_model(lib, &entry.name, source.id, options, next)?;
                    return Ok(());
                }
            };
            if !self.renderer.supports_asset(&asset) {
                return Err("Library asset exceeds this GPU's buffer limit.".into());
            }
            self.register_asset(&asset);
            self.project.assets.push(asset);
            self.project.assets.len() - 1
        };
        let asset = &self.project.assets[index];
        if let Some((id, ..)) = target {
            let entity = self
                .scene
                .entity_mut(id)
                .ok_or("Selection no longer exists.")?;
            entity.mesh = Some(MeshKind::Imported {
                asset: asset.id,
                part: 0,
            });
            entity.material = asset.parts[0].material;
            self.commit(format!("Apply {}", entry.name), None);
        } else {
            self.place_asset(asset.id);
        }
        Ok(())
    }

    fn register_asset(&mut self, asset: &Asset) {
        for (part, entry) in asset.parts.iter().enumerate() {
            let kind = MeshKind::Imported {
                asset: asset.id,
                part: part as u32,
            };
            self.renderer.register_mesh(kind, &entry.mesh, &entry.maps);
            self.geometry.meshes.push((kind, Arc::clone(&entry.mesh)));
        }
    }

    fn receive_import(&mut self) {
        let Some(result) = self.project.poll_import() else {
            return;
        };
        match result {
            Ok(asset) if self.renderer.supports_asset(&asset) => {
                self.register_asset(&asset);
                self.browser.select(asset.id);
                self.project.notice = Some((format!("Imported {}", asset.name), false));
                self.project.assets.push(asset);
                self.project.dirty = true;
            }
            Ok(_) => self
                .project
                .error("The model exceeds this GPU's buffer limit."),
            Err(error) => self.project.error(error),
        }
    }

    // opt/threads: install on the editor thread, then reuse the single history commit.
    fn poll_placement(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.project.placement else {
            return;
        };
        egui::Area::new("model_loading".into())
            .anchor(egui::Align2::CENTER_TOP, [0., 36.])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(&job.label);
                });
            });
        if self.runtime.is_running() || self.project.pending.is_some() || self.stroke.is_some() {
            return;
        }
        let Some(result) = self.project.poll_placement() else {
            return;
        };
        match result {
            Ok(asset) if self.renderer.supports_asset(&asset) => {
                let id = asset.id;
                self.register_asset(&asset);
                self.project.assets.push(asset);
                self.place_asset(id);
            }
            Ok(_) => self
                .project
                .error("Library asset exceeds this GPU's buffer limit."),
            Err(error) => self.project.error(format!("Library: {error}")),
        }
    }

    fn place_asset(&mut self, id: u32) {
        let Some(asset) = self.project.assets.iter().find(|asset| asset.id == id) else {
            return;
        };
        if let Some(entity) = self.scene.place_model(asset) {
            let label = format!("Place {}", asset.name);
            self.selection = Some(entity);
            self.project.notice = Some((label.clone(), false));
            self.commit(label, None);
        } else {
            self.project
                .error("No more object IDs are available in this scene.");
        }
    }

    fn replace_scene(
        &mut self,
        _ctx: &egui::Context,
        scene: Scene,
        path: Option<PathBuf>,
        assets: Vec<Asset>,
    ) {
        self.runtime.halt();
        self.play_camera = None;
        self.geometry
            .meshes
            .retain(|(kind, _)| !matches!(kind, MeshKind::Imported { .. }));
        self.renderer.clear_imported_meshes();
        for asset in &assets {
            self.register_asset(asset);
        }
        self.project = Project::with_document(path, assets);
        self.scene = scene;
        self.terrain_sync.reset(&self.scene);
        self.terrain_tool = TerrainTool::default();
        self.stroke = None;
        self.editor.reset_scene();
        self.browser.reset_project();
        self.gizmo = Gizmo::default();
        self.home_camera = if self.scene.name == showcase::NAME {
            showcase::camera()
        } else {
            Camera::default()
        };
        self.camera = self.home_camera;
        self.resolution.reset();
        self.selection = None;
        self.history.clear();
        self.baseline = self.scene.clone();
    }

    /// Rebuilds terrain chunk meshes changed by sculpting, undo or redo.
    fn sync_terrain(&mut self) {
        for (asset, part) in self
            .terrain_sync
            .update(&self.scene, &mut self.project.assets)
        {
            let Some(entry) = self
                .project
                .assets
                .iter()
                .find(|item| item.id == asset)
                .and_then(|item| item.parts.get(part as usize))
            else {
                continue;
            };
            let kind = MeshKind::Imported { asset, part };
            self.renderer.register_mesh(kind, &entry.mesh, &entry.maps);
            if let Some(slot) = self.geometry.meshes.iter_mut().find(|(k, _)| *k == kind) {
                slot.1 = Arc::clone(&entry.mesh);
            }
        }
    }

    fn apply_terrain_request(&mut self) {
        let before = self.project.assets.len();
        let Some(result) = self
            .terrain_tool
            .apply_request(&mut self.scene, &mut self.project.assets)
        else {
            return;
        };
        match result {
            Ok(label) => {
                let added: Vec<Asset> = self.project.assets[before..].to_vec();
                for asset in &added {
                    self.register_asset(asset);
                }
                if !added.is_empty() {
                    self.terrain_sync.reset(&self.scene);
                }
                self.project.notice = Some((label.clone(), false));
                self.commit(label, None);
            }
            Err(error) => self.project.error(error),
        }
    }

    fn finish_stroke(&mut self) {
        self.terrain_tool.end_stroke();
        if let Some(label) = self.stroke.take() {
            self.commit(label, None);
        }
    }

    /// Record the edit that turned `baseline` into the current scene as one undo step.
    fn commit(&mut self, label: impl Into<String>, key: Option<u64>) {
        if self.runtime.is_running() {
            // Play-time changes are discarded on Stop and never enter the history.
            return;
        }
        let before = std::mem::replace(&mut self.baseline, self.scene.clone());
        self.history.record(label, key, before, Instant::now());
        self.project.dirty = true;
    }

    fn undo(&mut self, redo: bool) {
        let step = if redo {
            self.history.redo(&mut self.scene)
        } else {
            self.history.undo(&mut self.scene)
        };
        let Some(label) = step else {
            return;
        };
        self.baseline = self.scene.clone();
        self.project.dirty = true;
        if self
            .selection
            .is_some_and(|id| self.scene.entity(id).is_none())
        {
            self.selection = None;
        }
        let verb = if redo { "Redo" } else { "Undo" };
        self.project.notice = Some((format!("{verb} {label}"), false));
    }

    fn delete_selection(&mut self) {
        let Some(id) = self.selection else {
            return;
        };
        if let Ok(removed) = self.scene.remove_subtree(id) {
            let name = removed.first().map_or("object", |entity| &entity.name);
            let label = format!("Delete {name}");
            self.selection = None;
            self.project.notice = Some((label.clone(), false));
            self.commit(label, None);
        }
    }

    fn apply_command(&mut self, command: EditCommand) {
        match command {
            EditCommand::Undo => self.undo(false),
            EditCommand::Redo => self.undo(true),
            EditCommand::Duplicate => self.duplicate_selection(),
            EditCommand::Delete => self.delete_selection(),
            EditCommand::Group => self.group_selection(),
            EditCommand::Unparent => {
                let Some(id) = self.selection else {
                    return;
                };
                match self.scene.reparent(id, None, true) {
                    Ok(()) => self.commit("Move to root", None),
                    Err(error) => self.project.error(error.to_string()),
                }
            }
            EditCommand::UndoSteps(steps) => (0..steps).for_each(|_| self.undo(false)),
            EditCommand::RedoSteps(steps) => (0..steps).for_each(|_| self.undo(true)),
            EditCommand::Create(mesh) => {
                // Rest primitives on the focus point instead of burying half of them.
                let lift = if mesh.is_some() { 0.5 } else { 0.0 };
                let position = self.camera.target() + Vec3::Y * lift;
                let name = mesh.map_or("Group", MeshKind::label);
                self.create_object(name, mesh, None, position);
            }
            EditCommand::CreateChild(mesh) => {
                let name = mesh.map_or("Group", MeshKind::label);
                let parent = self.selection.filter(|id| self.scene.entity(*id).is_some());
                match parent {
                    Some(_) => self.create_object(name, mesh, parent, Vec3::ZERO),
                    None => {
                        let position = self.camera.target() + Vec3::Y * 0.5;
                        self.create_object(name, mesh, None, position);
                    }
                }
            }
            EditCommand::CreateFolder => self.create_object("Folder", None, None, Vec3::ZERO),
            EditCommand::SetHidden(id, hidden) => {
                if let Some(entity) = self.scene.entity_mut(id) {
                    entity.hidden = hidden;
                    let verb = if hidden { "Hide" } else { "Show" };
                    let label = format!("{verb} {}", entity.name);
                    self.commit(label, None);
                }
            }
            EditCommand::SetLocked(id, locked) => {
                if let Some(entity) = self.scene.entity_mut(id) {
                    entity.locked = locked;
                    let verb = if locked { "Lock" } else { "Unlock" };
                    let label = format!("{verb} {}", entity.name);
                    self.commit(label, None);
                }
            }
            EditCommand::Rename(id, name) => {
                if let Some(entity) = self.scene.entity_mut(id)
                    && entity.name != name
                {
                    let label = format!("Rename {} to {name}", entity.name);
                    entity.name = name;
                    self.commit(label, None);
                }
            }
            EditCommand::Reparent(id, parent) => {
                let name = self
                    .scene
                    .entity(id)
                    .map_or_else(|| "object".to_owned(), |entity| entity.name.clone());
                match self.scene.reparent(id, parent, true) {
                    Ok(()) => self.commit(format!("Move {name}"), None),
                    Err(error) => self.project.error(error.to_string()),
                }
            }
        }
    }

    fn create_object(
        &mut self,
        name: &str,
        mesh: Option<MeshKind>,
        parent: Option<u32>,
        position: Vec3,
    ) {
        let created = self.scene.add_entity(NewEntity {
            parent,
            name: name.to_owned(),
            transform: Transform {
                position,
                ..Transform::default()
            },
            mesh,
            material: Material::default(),
        });
        match created {
            Ok(id) => {
                self.selection = Some(id);
                self.commit(format!("Create {name}"), None);
            }
            Err(error) => self.project.error(error.to_string()),
        }
    }

    /// Wrap the selection in a new group at its position, keeping its world placement.
    fn group_selection(&mut self) {
        let Some(id) = self.selection else {
            return;
        };
        let Some(parent) = self.scene.entity(id).map(|entity| entity.parent) else {
            return;
        };
        let world = self.scene.world_matrix(id).transform_point3(Vec3::ZERO);
        let position = parent.map_or(world, |parent| {
            self.scene
                .world_matrix(parent)
                .inverse()
                .transform_point3(world)
        });
        let group = NewEntity {
            parent,
            name: "Group".into(),
            transform: Transform {
                position,
                ..Transform::default()
            },
            mesh: None,
            material: Material::default(),
        };
        let grouped = self.scene.add_entity(group).and_then(|group| {
            self.scene
                .reparent(id, Some(group), true)
                .map(|()| group)
                .inspect_err(|_| {
                    let _ = self.scene.remove_subtree(group);
                })
        });
        match grouped {
            Ok(group) => {
                self.selection = Some(group);
                self.commit("Group", None);
            }
            Err(error) => self.project.error(error.to_string()),
        }
    }

    fn duplicate_selection(&mut self) {
        let Some(id) = self.selection else {
            return;
        };
        match self.scene.duplicate_subtree(id) {
            Ok(copy) => {
                self.selection = Some(copy);
                let name = self.scene.entity(copy).map_or("object", |e| &e.name);
                let label = format!("Duplicate {name}");
                self.project.notice = Some((label.clone(), false));
                self.commit(label, None);
            }
            Err(error) => self.project.error(error.to_string()),
        }
    }

    // opt/threads: keep the current document intact until the complete scene is ready.
    fn loading_scene(&mut self, ctx: &egui::Context) -> bool {
        let Some(opening) = &self.project.opening else {
            return false;
        };
        if self.project.dirty && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.project.opening = None;
            self.project.pending = Some(Action::Close);
            return false;
        }
        let Some(result) = opening.job.poll() else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(&opening.job.label);
                });
            });
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
            return true;
        };
        let opening = self.project.opening.take().unwrap();
        let installed = result.and_then(|(scene, assets)| {
            if !assets
                .iter()
                .all(|asset| self.renderer.supports_asset(asset))
            {
                return Err("A model exceeds this GPU's resource limits.".into());
            }
            if scene.atmosphere.environment {
                let sky = self.load_sky(scene.hdri.as_ref());
                if opening.path.is_none() || scene.hdri.is_some() {
                    sky.map_err(|error| error.to_string())?;
                }
            }
            let name = opening.path.as_deref().map(display_name);
            self.replace_scene(ctx, scene, opening.path, assets);
            if let Some(name) = name {
                self.project.notice = Some((format!("Opened {name}"), false));
            }
            Ok(())
        });
        if let Err(error) = installed {
            if opening.startup.as_ref().is_some_and(|s| s.required) {
                eprintln!("{error}");
                std::process::exit(1);
            }
            self.project.error(error);
        }
        if let Some(startup) = opening.startup {
            self.finish_startup(startup);
        }
        false
    }

    fn execute(&mut self, action: Action, ctx: &egui::Context, frame: &eframe::Frame) {
        // File operations always act on the edited scene, never on play-time state.
        self.stop_play();
        match action {
            Action::New => self.replace_scene(ctx, Scene::empty(), None, Vec::new()),
            Action::Demo => self.replace_scene(ctx, Scene::demo(), None, Vec::new()),
            // opt/threads: file and showcase loading share the same polling path.
            Action::Showcase | Action::Open => {
                let path = if matches!(action, Action::Open) {
                    let Some(path) = self.project.open_dialog(frame).pick_file() else {
                        return;
                    };
                    Some(path)
                } else {
                    None
                };
                if let Err(error) = self
                    .project
                    .open_scene(path, self.asset_pack.as_deref(), None)
                {
                    self.project.error(error);
                }
            }
            Action::Export => {
                let root = material_project_root(self.project.path.as_deref());
                let input = ui::export_wizard::Input {
                    project_root: &root,
                    scene_path: self.project.path.as_deref(),
                    scene_name: &self.scene.name,
                    dirty: self.project.dirty,
                    library_root: crate::library::installed().map(|l| l.root()),
                };
                self.export_wizard.open(ctx, &input);
            }
            Action::Save | Action::SaveAs => {
                self.project
                    .save(frame, &mut self.scene, matches!(action, Action::SaveAs));
            }
            Action::Import if !self.project.importing() => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_parent(frame)
                    .set_title("Import 3D Model")
                    .add_filter("3D Models", &["gltf", "glb", "obj"])
                    .pick_file()
                {
                    self.project.start_import(path, ctx);
                }
            }
            Action::Import => {}
            Action::Close => {
                self.closing = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        self.frames = FrameHistory::default();
    }

    fn confirm_pending(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(action) = self.project.pending else {
            return;
        };
        let modal = egui::Modal::new(egui::Id::new("unsaved_scene")).show(ctx, |ui| {
            ui.heading("Save changes?");
            ui.label(format!("{} has unsaved changes.", self.scene.name));
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let save = ui.button("Save").clicked();
                let discard = ui.button("Discard").clicked();
                let cancel = ui.button("Cancel").clicked();
                (save, discard, cancel)
            })
            .inner
        });
        let (save, discard, cancel) = modal.inner;
        if (save && self.project.save(frame, &mut self.scene, false)) || discard {
            self.project.pending = None;
            self.execute(action, ctx, frame);
        } else if cancel || modal.should_close() {
            self.project.pending = None;
        }
    }

    fn frame_selection(&mut self, aspect: f32) {
        let Some(selected) = self.selection else {
            self.camera = self.home_camera;
            return;
        };
        let mut lower = Vec3::splat(f32::INFINITY);
        let mut upper = Vec3::splat(f32::NEG_INFINITY);
        for entity in &self.scene.entities {
            let mut ancestor = Some(entity.id);
            for _ in 0..self.scene.entities.len() {
                let Some(id) = ancestor else {
                    break;
                };
                if id == selected {
                    if let Some(mesh) = entity.mesh.and_then(|kind| self.geometry.mesh(kind)) {
                        let transform = self.scene.world_matrix(entity.id);
                        for vertex in &mesh.vertices {
                            let point =
                                transform.transform_point3(Vec3::from_array(vertex.position));
                            lower = lower.min(point);
                            upper = upper.max(point);
                        }
                    }
                    break;
                }
                ancestor = self.scene.entity(id).and_then(|entity| entity.parent);
            }
        }
        if lower.is_finite() {
            self.camera.frame(
                (lower + upper) * 0.5,
                (upper - lower).length() * 0.5,
                aspect,
            );
        } else {
            let center = self
                .scene
                .world_matrix(selected)
                .transform_point3(Vec3::ZERO);
            self.camera.frame(center, 0.5, aspect);
        }
    }

    fn navigate(&mut self, ctx: &egui::Context, viewport: &editor::Viewport, aspect: f32) {
        // Home, F, W/E/R, Ctrl+P and the edit shortcuts live in the editor's command registry
        // (src/ui/commands.rs); they arrive here as `viewport.reset`, `viewport.focus`,
        // `viewport.play` and `viewport.command`.
        if viewport.reset {
            self.camera = self.home_camera;
        }
        if viewport.focus {
            self.frame_selection(aspect);
        }
        // The Viewport tab can be hidden behind another tab in its group.
        let Some(response) = &viewport.response else {
            return;
        };
        let transform = |scene: &Scene, selected: Option<u32>| {
            selected
                .and_then(|id| scene.entity(id))
                .map(|entity| entity.transform)
        };
        let before = transform(&self.scene, self.selection);
        let brush = self.terrain_visible
            && self.terrain_tool.enabled
            && self.scene.terrain.is_some()
            && !self.runtime.is_running();
        if brush {
            self.gizmo.cancel();
        }
        let consumed = !brush
            && self.gizmo.interact(
                response,
                &self.camera,
                &mut self.scene,
                self.selection,
                self.gizmo_mode,
            );
        if before != transform(&self.scene, self.selection) {
            let verb = match self.gizmo_mode {
                Mode::Translate => "Move",
                Mode::Rotate => "Rotate",
                Mode::Scale => "Scale",
            };
            let name = self
                .selection
                .and_then(|id| self.scene.entity(id))
                .map_or_else(String::new, |entity| format!(" {}", entity.name));
            self.commit(
                format!("{verb}{name}"),
                Some(edit_key(verb, self.selection)),
            );
        }
        if consumed {
            return;
        }
        // Hold the right button: drag looks around; WASD (Q/E down/up, Shift faster) switches to fly
        // mode for the rest of the hold, where the mouse looks around the eye and the wheel
        // sets the fly speed. Characters own WASD while playing.
        let held = ctx.input(|i| i.pointer.secondary_down())
            && (self.looking || response.is_pointer_button_down_on())
            && self.runtime.state() != runtime::PlayState::Playing;
        let keys = ctx.input(|i| {
            let axis = |plus: egui::Key, minus: egui::Key| {
                f32::from(u8::from(i.key_down(plus))) - f32::from(u8::from(i.key_down(minus)))
            };
            (
                Vec3::new(
                    axis(egui::Key::D, egui::Key::A),
                    axis(egui::Key::E, egui::Key::Q),
                    axis(egui::Key::W, egui::Key::S),
                ),
                i.modifiers.shift,
                i.stable_dt.min(0.1),
            )
        });
        self.looking = held;
        self.flying = held && (self.flying || keys.0 != Vec3::ZERO);
        if self.flying {
            let delta = ctx.input(|i| i.pointer.delta());
            self.camera.look(Vec2::new(delta.x, delta.y));
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            self.fly_speed = (self.fly_speed * (scroll * 0.002).exp()).clamp(0.5, 500.0);
            let boost = if keys.1 { 4.0 } else { 1.0 };
            self.camera
                .fly(keys.0.normalize_or_zero() * self.fly_speed * boost * keys.2);
            ctx.request_repaint();
        } else if response.dragged_by(PointerButton::Secondary) {
            // Free look: the camera turns in place instead of orbiting a pivot.
            let delta = response.drag_delta();
            self.camera.look(Vec2::new(delta.x, delta.y));
        }
        if response.dragged_by(PointerButton::Middle) {
            let delta = response.drag_delta();
            self.camera
                .pan(Vec2::new(delta.x, delta.y), response.rect.height());
        }
        if response.hovered() && !self.flying {
            let scroll = ctx.input(|input| input.smooth_scroll_delta.y);
            self.camera.zoom(scroll);
        }
        if brush {
            let tap = response.clicked_by(PointerButton::Primary)
                && ctx.input(|i| i.pointer.button_pressed(PointerButton::Primary));
            if !ctx.will_discard()
                && (tap
                    || response.is_pointer_button_down_on()
                        && ctx.input(|i| i.pointer.primary_down()))
                && ctx.input(|i| !i.pointer.secondary_down() && !i.pointer.middle_down())
                && let Some(pointer) = response
                    .interact_pointer_pos()
                    .filter(|p| response.rect.contains(*p))
            {
                let local = (pointer - response.rect.min) / response.rect.size();
                let (origin, direction) = self.camera.ray(Vec2::new(local.x, local.y), aspect);
                if self.terrain_tool.stroke(
                    &mut self.scene,
                    origin,
                    direction,
                    ctx.input(|i| i.stable_dt),
                ) {
                    self.stroke = Some(
                        if self.terrain_tool.mode == vegetation::tool::ToolMode::Paint {
                            "Paint terrain"
                        } else {
                            "Sculpt terrain"
                        },
                    );
                    if tap {
                        self.finish_stroke();
                    }
                }
            }
            return;
        }
        if response.clicked_by(PointerButton::Primary)
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let local = (pointer - response.rect.min) / response.rect.size();
            let (origin, direction) = self.camera.ray(Vec2::new(local.x, local.y), aspect);
            self.selection = self.scene.pick(&self.geometry, origin, direction);
        }
    }
}

impl FrameworkEngine {
    fn editor_frame(&mut self, ctx: &egui::Context) -> editor::Viewport {
        self.poll_placement(ctx);
        if ctx.input(|i| {
            !i.pointer.primary_down() || i.pointer.button_released(PointerButton::Primary)
        }) {
            self.finish_stroke();
        }
        self.terrain_visible = false;
        self.receive_import();
        if self.stroke.is_none() {
            self.serve_ai(ctx);
        }
        // Follow Open, Save As and AI scene changes even before Play.
        if self.material_project != self.project.path {
            let root = material_project_root(self.project.path.as_deref());
            self.script_root.set(root.clone());
            material_graph::component::set_project(ctx, root.clone());
            self.renderer.set_material_project(root);
            self.material_project.clone_from(&self.project.path);
        }
        let metrics = self.frames.metrics(
            self.renderer.adapter_name(),
            self.renderer.stats(),
            self.renderer.gpu_time(),
        );
        let has_environment = self.asset_pack.is_some() || self.scene.hdri.is_some();
        // opt/threads: UI timing
        let ui_start = Instant::now();
        let mut viewport = self.editor.draw(
            ctx,
            &mut self.scene,
            &mut self.selection,
            self.viewport,
            metrics,
            editor::Tools {
                mode: &mut self.gizmo_mode,
                history: &self.history,
                play_state: self.runtime.state(),
                play_time: self.runtime.time(),
                browser: self.benchmark.is_none().then_some(&mut self.browser),
                assets: &self.project.assets,
                dirty: self.project.dirty,
                importing: self.project.importing(),
                // A terrain brush stroke in progress also silences shortcuts until it commits.
                modal_open: self.project.pending.is_some() || self.stroke.is_some() || self.looking,
                graphics: &mut self.graphics,
                has_environment,
                camera: &self.camera,
                geometry: &self.geometry,
                gpu_sample: self.renderer.gpu_sample(),
                gpu_passes: self.renderer.gpu_passes(),
                extensions: vec![
                    ui::Extension::new("terrain", "Terrain", |ui, scene, _| {
                        self.terrain_visible = true;
                        self.terrain_tool.observe(scene);
                        vegetation::tool::terrain_ui(ui, &mut self.terrain_tool);
                        let changed = wind::wind_ui(ui, &mut scene.wind)
                            | vegetation::scene_vegetation_ui(ui, scene);
                        if scene.terrain.is_some() {
                            let stats = self.renderer.vegetation_stats();
                            ui.label(format!(
                                "{} blades · {} plants · {} draws",
                                stats.blades, stats.plants, stats.draws
                            ));
                        }
                        changed
                    }),
                    ui::Extension::new("sky", "Sky", |ui, scene, _| {
                        atmosphere::sky_ui(ui, &mut scene.sky)
                    }),
                    ui::Extension::new("audio", "Audio Mixer", |ui, _, _| {
                        audio::mixer_ui(ui, &mut self.audio);
                        ui.separator();
                        audio::clip_preview_ui(ui, &mut self.audio);
                        // Bus volumes are project state, not scene edits.
                        false
                    }),
                    ui::Extension::new("script_editor", "Script Editor", |ui, scene, selected| {
                        self.script_panel.ui(ui, &self.script_root, scene, selected)
                    }),
                    ui::Extension::new(
                        "material_editor",
                        "Material Editor",
                        |ui, scene, selected| {
                            // Graph edits are file edits (.fwmat); only Assign and Clear change
                            // the scene, and they report it so History records one step.
                            self.material_editor
                                .ui(ui, &self.script_root.get(), scene, selected)
                        },
                    ),
                    ui::Extension::new("animation", "Animation", |ui, scene, selected| {
                        let env = ui::anim_preview::Env {
                            assets: &self.project.assets,
                            root: &self.script_root,
                            output: &self.skinned,
                            playing: self.runtime.is_running(),
                        };
                        self.anim_panel.ui(ui, scene, selected, &env)
                    }),
                    ui::Extension::new("ai", "AI Operations", |ui, _, _| {
                        // The panel only reports; AI edits reach the scene through History.
                        ai::ai_ui(ui, &mut self.ai.panel);
                        false
                    }),
                ],
            },
        );
        // A hidden or closed Animation tab never runs its closure: drop its preview here.
        self.anim_panel.end_frame(&self.skinned);
        // opt/threads: UI timing
        performance::begin_frame(ui_start.elapsed());
        if !self.runtime.is_running() {
            self.apply_terrain_request();
        } else {
            self.terrain_tool.request = None;
        }
        if let Some(command) = viewport.play {
            self.play_command(command);
        }
        if let Some(command) = viewport.command.take() {
            if self.runtime.is_running() {
                self.project
                    .error("Stop play mode before changing the scene structure.");
            } else {
                self.apply_command(command);
            }
        }
        if let Some((label, key)) = viewport.edit.take() {
            self.commit(label, key);
        }
        if self.project.pending.is_none()
            && let Some(id) = viewport.place_asset
        {
            self.place_asset(id);
            viewport.focus = true;
        }
        if let Some((id, tier)) = self.browser.request.take()
            && self.project.pending.is_none()
            && let Err(error) = self.use_library(id, tier)
        {
            self.project.error(format!("Library: {error}"));
        }
        let close = ctx.input(|input| input.viewport().close_requested());
        if close && self.export_wizard.is_running() {
            // A half-written export is cleaned up by the exporter, but do not cut it short.
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.project
                .error("An export is running. Wait for it to finish before closing.".to_owned());
        } else if close && self.project.dirty && !self.closing {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.project.pending = Some(Action::Close);
        }
        viewport
    }
}

impl eframe::App for FrameworkEngine {
    /// eframe calls this once per painted frame, after tessellation and immediately before
    /// egui-wgpu records, submits and presents. It is the closest hook to `vkQueuePresentKHR`
    /// that eframe exposes, so the Anti-Lag 2 PRESENT marker goes here. The colour is
    /// eframe's default.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        self.pacing.before_present();
        egui::Color32::from_rgba_unmultiplied(12, 12, 12, 180).to_normalized_gamma_f32()
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Frame limiter and Anti-Lag 2 INPUT marker, before the frame's input is used.
        self.pacing.before_input();
        self.update_engine(ctx, Some(frame));
    }
}

impl FrameworkEngine {
    fn update_engine(&mut self, ctx: &egui::Context, frame: Option<&eframe::Frame>) {
        let _update_timer = performance::begin_update();
        if self.loading_scene(ctx) {
            return;
        }
        let now = Instant::now();
        let viewport = if self.game {
            if self.material_project != self.project.path {
                self.renderer.set_material_project(self.script_root.get());
                self.material_project.clone_from(&self.project.path);
            }
            let response = egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    let rect = ui.max_rect();
                    ui.painter().image(
                        self.viewport,
                        rect,
                        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                        egui::Color32::WHITE,
                    );
                    ui.allocate_rect(rect, egui::Sense::hover())
                })
                .inner;
            editor::Viewport {
                response: Some(response),
                focus: false,
                reset: false,
                action: None,
                command: None,
                play: None,
                place_asset: None,
                edit: None,
            }
        } else {
            self.editor_frame(ctx)
        };
        let rect = viewport
            .response
            .as_ref()
            .map_or(egui::Rect::NOTHING, |response| response.rect);
        let action = viewport.action;
        let modal_open = self.project.pending.is_some();
        let size = if let Some(capture) = &self.capture {
            Some(capture.size)
        } else if rect.width() >= 1.0 && rect.height() >= 1.0 {
            let pixels = rect.size() * ctx.pixels_per_point();
            Some([pixels.x.round() as u32, pixels.y.round() as u32])
        } else {
            None
        };
        if let Some(size) = size {
            let aspect = size[0] as f32 / size[1] as f32;
            if !self.game && self.benchmark.is_none() && self.capture.is_none() && !modal_open {
                self.navigate(ctx, &viewport, aspect);
            }
            // opt/threads: terrain timing
            let terrain_start = Instant::now();
            self.sync_terrain();
            performance::record(performance::Stage::Terrain, terrain_start.elapsed());
            self.tick(ctx, now);
            if ctx.will_discard() {
                return;
            }
            if !self.game
                && std::env::var_os("FRAMEWORK_PHYSICS_DEBUG").is_some()
                && let Some(response) = &viewport.response
            {
                physics::paint_wireframes(
                    &ctx.layer_painter(response.layer_id)
                        .with_clip_rect(response.rect),
                    self.camera.view_projection(aspect),
                    physics::debug_lines(&self.scene, &self.geometry),
                );
            }
            let interval = self.frames.update(now);
            if self.benchmark.is_some() && self.benchmark_orbit {
                let seconds = interval.map_or(0.0, |time| time.as_secs_f32());
                self.camera.orbit(Vec2::new(54.0 * seconds, 0.0));
            }
            let scale = self.resolution.update(
                self.renderer.gpu_time().or(interval),
                self.graphics.adaptive,
                self.graphics.target_fps,
                self.graphics.resolution,
            );
            if self.scene.atmosphere.environment
                && (!self.renderer.has_environment() || self.loaded_hdri != self.scene.hdri)
                && let Err(error) = self.load_sky(self.scene.hdri.clone().as_ref())
            {
                self.project.error(format!("Could not load sky: {error}"));
                self.scene.atmosphere.environment = false;
            }
            if let Some(parts) = self.skinned.borrow_mut().take() {
                self.renderer.update_skinned(parts);
            }
            if self.scene.sky.enabled
                && self
                    .scene
                    .sky
                    .time_of_day
                    .advance(interval.map_or(0.0, |time| time.as_secs_f32()))
                && !self.runtime.is_running()
            {
                // A running day cycle is not an edit: keep it out of the next undo step.
                self.baseline.sky.time_of_day = self.scene.sky.time_of_day;
            }
            self.renderer.set_physical_sky(self.scene.sky.enabled);
            if self.graphics.lod {
                terrain::update_lods(&mut self.scene, self.camera.eye());
            } else {
                terrain::full_detail(&mut self.scene);
            }
            let delta = if self.capture.is_some() {
                1.0 / 60.0
            } else {
                interval.map_or(0.0, |t| t.as_secs_f32()).min(0.25)
            };
            self.vegetation_time += delta;
            let mut settings = VegetationSettings::for_tier(
                self.grass_tier
                    .unwrap_or_else(|| self.graphics.quality.vegetation_tier()),
            );
            settings.enabled = !self.no_grass;
            let mut interactors = self.feed.0.borrow().clone();
            if interactors.len() > vegetation::MAX_INTERACTORS {
                let focus = self.camera.target();
                interactors.sort_by(|a, b| {
                    a.start
                        .distance_squared(focus)
                        .total_cmp(&b.start.distance_squared(focus))
                });
            }
            if let (Some([x, z, radius]), Some(terrain)) =
                (self.debug_interactor, &self.scene.terrain)
            {
                interactors.push(Interactor::sphere(
                    Vec3::new(x, terrain.height(x, z), z),
                    radius,
                ));
            }
            // opt/threads: renderer timing
            let render_start = Instant::now();
            self.renderer.render(View {
                vegetation: VegetationFrame {
                    settings,
                    time: self.vegetation_time,
                    delta,
                    focus: self.camera.target(),
                    interactors: &interactors,
                },
                size: render_size(size, scale),
                native_size: size,
                view_projection: self.camera.view_projection(aspect),
                eye: self.camera.eye(),
                focus_distance: self.camera.focus_distance(),
                scene: &self.scene,
                selected: self.selection,
                settings: self.graphics,
            });
            // opt/threads: renderer timing
            performance::record(performance::Stage::Renderer, render_start.elapsed());
            if let Some(capture) = &self.capture {
                self.captured_frames += 1;
                if self.captured_frames >= capture.frames {
                    // eframe can run one more update before the window closes.
                    let capture = self.capture.take().expect("capture is active");
                    let saved = self.renderer.read_display().and_then(|image| {
                        image
                            .save(&capture.path)
                            .map(|()| image.dimensions())
                            .map_err(|error| error.to_string())
                    });
                    match saved {
                        Ok((width, height)) => {
                            println!("Captured {} ({width}x{height})", capture.path.display());
                        }
                        Err(error) => {
                            eprintln!("Capture failed: {error}");
                            std::process::exit(1);
                        }
                    }
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }
            }
            if self.benchmark.as_mut().is_some_and(|benchmark| {
                benchmark.update(
                    now,
                    interval,
                    self.renderer.adapter_name(),
                    self.renderer.stats(),
                    self.renderer.gpu_sample(),
                    self.renderer.gpu_passes(),
                )
            }) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                return;
            }
        } else {
            // The Viewport tab is hidden: gameplay still advances.
            self.tick(ctx, now);
        }
        if self.game {
            ctx.request_repaint();
            return;
        }
        let frame = frame.expect("editor dialogs require an eframe window");
        if modal_open {
            self.confirm_pending(ctx, frame);
        } else if let Some(action) = action {
            if self.project.dirty && action.replaces_scene() {
                self.project.pending = Some(action);
            } else {
                self.execute(action, ctx, frame);
            }
        }
        if self.export_wizard.is_open() {
            let root = material_project_root(self.project.path.as_deref());
            let input = ui::export_wizard::Input {
                project_root: &root,
                scene_path: self.project.path.as_deref(),
                scene_name: &self.scene.name,
                dirty: self.project.dirty,
                library_root: crate::library::installed().map(|l| l.root()),
            };
            if let Some(ui::export_wizard::Event::Save) =
                self.export_wizard.show(ctx, frame, &input)
            {
                self.project.save(frame, &mut self.scene, false);
            }
        }
        self.flush_notices();
        self.capture_window(ctx);
        ctx.request_repaint();
    }
}

impl FrameworkEngine {
    /// `--capture-ui`: after the interface settles, save the whole window and exit.
    fn capture_window(&mut self, ctx: &egui::Context) {
        const SETTLE_FRAMES: u32 = 60;
        let Some(path) = self.ui_capture.clone() else {
            return;
        };
        self.ui_frames += 1;
        let shot = ctx.input(|input| {
            input.events.iter().find_map(|event| match event {
                egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                _ => None,
            })
        });
        if self.ui_frames == SETTLE_FRAMES {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        }
        let Some(shot) = shot else {
            return;
        };
        let [width, height] = shot.size;
        let Some(mut image) =
            image::RgbaImage::from_raw(width as u32, height as u32, shot.as_raw().to_vec())
        else {
            eprintln!("UI capture failed: unexpected image size");
            std::process::exit(1);
        };
        // Normalise display scaling so captures are comparable across machines.
        if (width, height) != (1600, 900) {
            image =
                image::imageops::resize(&image, 1600, 900, image::imageops::FilterType::Lanczos3);
        }
        match image.save(&path) {
            Ok(()) => println!("Captured {} (1600x900)", path.display()),
            Err(error) => {
                eprintln!("UI capture failed: {error}");
                std::process::exit(1);
            }
        }
        self.ui_capture = None;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

// Bare scene filenames have an empty parent path.
fn material_project_root(scene: Option<&std::path::Path>) -> PathBuf {
    let root = scripting::project_root(scene);
    if root.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        root
    }
}

/// The play-mode runtime with every gameplay system, in update order.
fn builtin_runtime(audio: &audio::AudioMixer, script_root: &scripting::ScriptRoot) -> Runtime {
    runtime_with_animation(audio, script_root, animation::system::Animation::default())
}

fn runtime_with_animation(
    audio: &audio::AudioMixer,
    script_root: &scripting::ScriptRoot,
    mut animation: animation::system::Animation,
) -> Runtime {
    // Scene-relative animation library paths resolve from the project root.
    animation.project_root = Some(script_root.clone());
    let (script_events, scripts) = scripting::systems(script_root);
    let mut runtime = Runtime::default();
    // First, so scripts can tell this frame's events from the previous frame's.
    runtime.register(Box::new(script_events));
    runtime.register(Box::new(behaviours::Behaviours));
    // Scripts send requests that physics and audio handle in the same frame.
    runtime.register(Box::new(scripts));
    // Physics first, then animation reads character speed and ground contact (foot IK).
    runtime.register(Box::new((physics::Physics::default(), animation)));
    // Last, so it sees the PlaySound requests other systems made this frame.
    runtime.register(Box::new(audio::AudioSystem::new(audio.engine())));
    runtime
}

/// Gameplay input from egui: lowercase key names plus "shift", "ctrl" and "alt".
fn sample_input(ctx: &egui::Context) -> Input {
    ctx.input(|input| {
        let mut held: std::collections::HashSet<String> = input
            .keys_down
            .iter()
            .map(|key| key.name().to_ascii_lowercase())
            .collect();
        for (down, name) in [
            (input.modifiers.shift, "shift"),
            (input.modifiers.ctrl, "ctrl"),
            (input.modifiers.alt, "alt"),
        ] {
            if down {
                held.insert(name.into());
            }
        }
        let pressed = input
            .events
            .iter()
            .filter_map(|event| match event {
                egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    ..
                } => Some(key.name().to_ascii_lowercase()),
                _ => None,
            })
            .collect();
        let delta = input.pointer.delta();
        Input {
            held,
            pressed,
            mouse_delta: Vec2::new(delta.x, delta.y),
            mouse_buttons: [
                PointerButton::Primary,
                PointerButton::Secondary,
                PointerButton::Middle,
            ]
            .map(|button| input.pointer.button_down(button)),
            scroll: input.smooth_scroll_delta.y,
        }
    })
}

fn find_asset_pack() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("FRAMEWORK3D_ASSET_PACK")
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
    {
        return Some(path);
    }
    let exe = std::env::current_exe().ok()?;
    let candidates = exe
        .ancestors()
        .skip(1)
        .chain(std::iter::once(Path::new(".")));
    candidates
        .map(|directory| directory.join("assets").join("woodland"))
        .find(|pack| pack.join("rock_moss_set_01").is_dir())
}

fn window_icon() -> egui::IconData {
    let rows = [
        "................",
        "..############..",
        ".##############.",
        ".##############.",
        ".######++######.",
        ".#####++++#####.",
        ".####++##++####.",
        ".###++####++###.",
        ".##++##++##++##.",
        ".#####++++#####.",
        ".####++##++####.",
        ".###++####++###.",
        ".##############.",
        ".##############.",
        "..############..",
        "................",
    ];
    let rgba = rows
        .iter()
        .flat_map(|row| row.bytes())
        .flat_map(|pixel| match pixel {
            b'+' => [151, 218, 172, 255],
            b'#' => [41, 66, 53, 255],
            _ => [0, 0, 0, 0],
        })
        .collect();
    egui::IconData {
        rgba,
        width: 16,
        height: 16,
    }
}

fn main() -> eframe::Result {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let detected = std::env::current_exe()
        .map_err(Into::into)
        .and_then(|exe| launch::detect_game(&exe, &args))
        .unwrap_or_else(|e| {
            eprintln!("Game launch failed: {e}");
            std::process::exit(2)
        });
    if let Some((dir, _)) = &detected {
        std::env::set_current_dir(dir).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
        // SAFETY: single-threaded startup, before eframe, audio or any workers.
        unsafe {
            std::env::set_var(library::LIBRARY_ENV, dir.join("assets/library"));
        }
        args.clear();
    } else if let Some(code) = ai::cli::run(args.iter().cloned()) {
        std::process::exit(code);
    }
    let ui_args = UiArgs::extract(&mut args);
    let launch = ui_args.is_some().then(|| Launch::parse(args)).flatten();
    let (Some(mut launch), Some(ui_args)) = (launch, ui_args) else {
        eprintln!("{}", launch::USAGE);
        eprintln!(
            "       [--layout default|level-design|lighting|scripting] [--capture-ui OUT.png] [--library]"
        );
        std::process::exit(2);
    };
    if ui_args.capture.is_some() {
        if launch.benchmark || launch.capture.is_some() {
            eprintln!("--capture-ui cannot be combined with --benchmark or --capture");
            std::process::exit(2);
        }
        launch.size = [1600.0, 900.0];
    }
    let mut title = "Framework 3D Engine".to_owned();
    let mut fullscreen = false;
    // Benchmarks run uncapped; exported games use their manifest, the editor its preferences.
    let latency = if launch.benchmark {
        latency::Settings::default()
    } else if let Some((_, game)) = &detected {
        game.latency
    } else {
        ui::preferences::Preferences::load().latency
    };
    latency::set_running(latency);
    let generation_mode = detected
        .as_ref()
        .map(|(_, game)| game.frame_generation)
        .unwrap_or_default();
    let frame_generation = generation_mode != export::FrameGeneration::Off;
    if let Some((dir, game)) = detected {
        title = game.name;
        fullscreen = game.fullscreen;
        launch.game = Some(title.clone());
        launch.scene = Some(dir.join(game.start_scene));
        launch.play = true;
        launch.size = game.window_size.map(|n| n as f32);
        launch.settings = graphics::Settings::preset(game.graphics);
    }
    let mut options = eframe::NativeOptions {
        persist_window: launch.game.is_none(),
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(launch.size)
            .with_fullscreen(fullscreen)
            .with_min_inner_size(if launch.game.is_some() {
                [1., 1.]
            } else {
                [900.0, 600.0]
            })
            .with_resizable(!launch.benchmark)
            .with_icon(window_icon()),
        ..Default::default()
    };
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        let defaults = Arc::clone(&setup.device_descriptor);
        setup.device_descriptor = Arc::new(move |adapter| {
            let mut descriptor = defaults(adapter);
            // Optional features: GPU timers, 16-bit shaders (FSR 3.1 needs them where supported), and BC texture compression where the adapter has it
            // (uncompressed RGBA8 is the fallback). Indirect multi-draw for GPU-driven culling.
            descriptor.required_features |= adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TEXTURE_COMPRESSION_BC
                    | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                    | wgpu::Features::INDIRECT_FIRST_INSTANCE
                    | wgpu::Features::SHADER_F16);
            descriptor
        });
        // On Vulkan, open the device ourselves to enable optional extensions (Anti-Lag 2).
        if let Some(existing) = gpu::setup(
            setup,
            generation_mode,
            launch.game.is_none() && launch.capture.is_none() && !launch.benchmark,
        ) {
            options.wgpu_options.wgpu_setup = existing;
        }
    }
    // Benchmarks always run uncapped; otherwise the saved preference decides.
    let vsync = !launch.benchmark && ui::preferences::Preferences::load().vsync;
    ui::preferences::set_running_vsync(vsync);
    if !vsync {
        options.wgpu_options.present_mode = wgpu::PresentMode::AutoNoVsync;
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if frame_generation && !gpu::capabilities().vulkan {
        eprintln!("Frame generation disabled: Vulkan initialization failed; using eframe");
    } else if launch.game.is_some()
        && (frame_generation || std::env::var("FRAMEWORK3D_RUNNER").as_deref() == Ok("native"))
    {
        return native::run(
            options.viewport.with_title(title),
            options.wgpu_options.wgpu_setup,
            launch,
            ui_args,
            vsync,
        )
        .map_err(eframe::Error::AppCreation);
    }
    eframe::run_native(
        &title,
        options,
        Box::new(move |cc| {
            let state = cc
                .wgpu_render_state
                .as_ref()
                .ok_or("Framework 3D Engine requires the wgpu renderer")?;
            Ok(Box::new(FrameworkEngine::new(
                &cc.egui_ctx,
                state,
                launch,
                ui_args,
            )?))
        }),
    )
}
