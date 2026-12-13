//! The editor shell: menu bar, status bar and the docking workspace that hosts every panel.

use std::{ops::RangeInclusive, time::Duration};

use eframe::egui::{
    self, Align, Button, DragValue, Frame, Id, Layout, Margin, Response, RichText, Sense, TextEdit,
    TextureId, Ui, WidgetText, vec2,
};
use egui_dock::{DockArea, TabViewer};

use crate::{
    assets::Asset,
    camera::Camera,
    components,
    geometry::{Geometry, MeshKind},
    gizmo::Mode,
    graphics::Settings,
    history::{History, edit_key},
    performance::Metrics,
    project::Action,
    runtime::PlayState,
    scene::{Atmosphere, Entity, Scene, Sun},
    ui::{
        Extension,
        commands::{self, CommandState, Do, PLAY_REASON, PanelInfo, Registry},
        console::{Console, Severity},
        content::ContentBrowser,
        history::history_ui,
        icons::{self, Icon},
        inspect,
        outliner::{Hints, Outliner},
        overlay as perf_overlay,
        palette::{Palette, ShortcutsWindow},
        profiler::Profiler,
        settings::{graphics_ui, project_settings_ui},
        theme,
        viewport::{self, Overlay},
        workspace::{self, Panel, Preset, Workspace},
    },
};
use commands::id;

/// Scene edits requested by menus and panels; the app applies them through the undo history.
#[derive(Clone, Debug, PartialEq)]
pub enum EditCommand {
    Undo,
    Redo,
    UndoSteps(usize),
    RedoSteps(usize),
    Duplicate,
    Delete,
    Group,
    Unparent,
    /// Create an empty group (None) or a primitive at the camera focus.
    Create(Option<MeshKind>),
    /// Create an empty group or primitive under the selection.
    CreateChild(Option<MeshKind>),
    /// An empty group at the scene root, for organizing.
    CreateFolder,
    SetHidden(u32, bool),
    SetLocked(u32, bool),
    Rename(u32, String),
    /// Move under a new parent (None = scene root), keeping the world placement.
    Reparent(u32, Option<u32>),
}

#[derive(Clone, Copy)]
pub enum PlayCommand {
    Play,
    Pause,
    Stop,
}

/// Objects the Create menus offer.
pub const PRIMITIVES: [(&str, Option<MeshKind>); 7] = [
    ("Empty Group", None),
    ("Box", Some(MeshKind::Cube)),
    ("Sphere", Some(MeshKind::Sphere)),
    ("Cylinder", Some(MeshKind::Cylinder)),
    ("Cone", Some(MeshKind::Cone)),
    ("Torus", Some(MeshKind::Torus)),
    ("Rock", Some(MeshKind::Rock)),
];

pub struct Options {
    /// Restore and save layouts in the user's config directory.
    pub persist_layout: bool,
    /// Start from this preset instead of the saved layout.
    pub preset: Option<Preset>,
}

pub struct Editor {
    workspace: Workspace,
    outliner: Outliner,
    pub console: Console,
    profiler: Profiler,
    overlay: Overlay,
    commands: Registry,
    palette: Palette,
    shortcuts: ShortcutsWindow,
    /// A startup preset, applied on the first frame once subsystem panels are known.
    startup_preset: Option<Preset>,
}

pub struct Viewport {
    /// The viewport's response, when its tab is visible this frame.
    pub response: Option<Response>,
    pub focus: bool,
    pub reset: bool,
    pub action: Option<Action>,
    pub command: Option<EditCommand>,
    pub play: Option<PlayCommand>,
    pub place_asset: Option<u32>,
    /// A direct property edit to record: label and merge key.
    pub edit: Option<(String, Option<u64>)>,
}

pub struct Tools<'a> {
    pub mode: &'a mut Mode,
    pub history: &'a History,
    pub play_state: PlayState,
    /// Simulated seconds since Play.
    pub play_time: f64,
    pub browser: Option<&'a mut ContentBrowser>,
    pub assets: &'a [Asset],
    pub dirty: bool,
    pub importing: bool,
    /// A confirmation dialog is open, a terrain brush stroke is in progress or the right button is
    /// held on the viewport (camera fly keys): shortcuts and the
    /// palette stay quiet.
    pub modal_open: bool,
    pub graphics: &'a mut Settings,
    pub has_environment: bool,
    pub camera: &'a Camera,
    pub geometry: &'a Geometry,
    /// A GPU timing that arrived this frame, for the profiler.
    pub gpu_sample: Option<Duration>,
    /// Per-pass GPU timings for the performance overlay.
    pub gpu_passes: &'a [(&'static str, Duration)],
    /// Subsystem panels; see [`Extension`].
    pub extensions: Vec<Extension<'a>>,
}

#[derive(Default)]
struct Toolbar {
    focus: bool,
    reset: bool,
    action: Option<Action>,
    command: Option<EditCommand>,
    play: Option<PlayCommand>,
    rename: bool,
    /// A command chosen from a menu.
    triggered: Option<String>,
}

impl Editor {
    pub fn new(ctx: &egui::Context, options: Options) -> Self {
        theme::apply(ctx);
        let mut console = Console::default();
        let mut workspace = match options
            .persist_layout
            .then(workspace::default_path)
            .flatten()
        {
            Some(path) => {
                let (workspace, warning) = Workspace::load(path);
                if let Some(warning) = warning {
                    console.log(Severity::Warning, "Layout", warning);
                }
                workspace
            }
            None => Workspace::new(Preset::Default),
        };
        if let Some(preset) = options.preset {
            workspace.apply_preset(preset, &[]);
        }
        let (commands, warning) = Registry::new(
            options
                .persist_layout
                .then(commands::default_path)
                .flatten(),
        );
        if let Some(warning) = warning {
            console.log(Severity::Warning, "Keybindings", warning);
        }
        Self {
            commands,
            palette: Palette::default(),
            shortcuts: ShortcutsWindow::default(),
            workspace,
            outliner: Outliner::default(),
            console,
            profiler: Profiler::default(),
            overlay: Overlay::default(),
            // Presets built around a subsystem panel are rebuilt once its key is known.
            startup_preset: options.preset.filter(|&preset| preset != Preset::Default),
        }
    }

    /// Forget per-scene panel state after a different scene is opened.
    pub fn reset_scene(&mut self) {
        self.outliner.reset();
        self.overlay.reset();
    }

    #[allow(
        dead_code,
        reason = "for the lead and AI tools that switch presets programmatically"
    )]
    pub fn apply_preset(&mut self, preset: Preset) {
        self.workspace.apply_preset(preset, &[]);
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        scene: &mut Scene,
        selected: &mut Option<u32>,
        texture: TextureId,
        metrics: Metrics<'_>,
        mut tools: Tools<'_>,
    ) -> Viewport {
        self.profiler.record(tools.gpu_sample);
        let keys: Vec<&'static str> = tools.extensions.iter().map(|e| e.key).collect();
        if let Some(preset) = self.startup_preset.take() {
            // Presets built around a subsystem panel (Sky, Script Editor) need its key.
            self.workspace.apply_preset(preset, &keys);
        }
        let unregistered =
            |tab: &Panel| matches!(tab, Panel::Extension(key) if !keys.contains(&key.as_str()));
        if self
            .workspace
            .dock
            .iter_all_tabs()
            .any(|(_, tab)| unregistered(tab))
        {
            self.workspace.dock.retain_tabs(|tab| !unregistered(tab));
        }

        let panels: Vec<PanelInfo> = tools
            .extensions
            .iter()
            .map(|extension| (extension.key, extension.title))
            .collect();
        self.commands.sync(&panels);
        let state = CommandState {
            has_selection: selected.is_some(),
            play: tools.play_state,
            can_undo: tools.history.undo_label().is_some(),
            can_redo: tools.history.redo_label().is_some(),
            importing: tools.importing,
        };
        let quiet = tools.modal_open || self.shortcuts.capturing() || self.palette.is_open();
        let typing = ctx
            .memory(|memory| memory.focused())
            .is_some_and(|id| TextEdit::load_state(ctx, id).is_some());
        let shortcut = (!quiet)
            .then(|| self.commands.poll(ctx, &state, typing))
            .flatten();
        self.outliner.playing = state.play != PlayState::Editing;
        self.outliner.hints = Hints {
            rename: self.commands.hint(commands::id::RENAME),
            duplicate: self.commands.hint(commands::id::DUPLICATE),
            delete: self.commands.hint(commands::id::DELETE),
            frame: self.commands.hint(commands::id::FRAME),
        };

        let mut toolbar = self.toolbar(ctx, scene, &state, &mut tools, &metrics, &keys);
        let chosen = if tools.modal_open {
            None
        } else {
            self.palette.ui(ctx, &self.commands, &state)
        };
        for id in [shortcut, toolbar.triggered.take(), chosen]
            .into_iter()
            .flatten()
        {
            self.dispatch(ctx, &id, &state, &mut toolbar, &mut tools, &keys);
        }
        if let Some(warning) = self.shortcuts.ui(ctx, &mut self.commands) {
            self.console.log(Severity::Warning, "Keybindings", warning);
        }
        if toolbar.rename
            && let Some(id) = *selected
        {
            self.outliner.start_rename(scene, id);
            self.workspace.focus(Panel::Outliner);
        }
        self.status_bar(ctx, &metrics);

        let style = theme::dock_style(&ctx.style());
        let mut tabs = Tabs {
            scene,
            selected,
            texture,
            metrics: &metrics,
            tools: &mut tools,
            outliner: &mut self.outliner,
            console: &mut self.console,
            profiler: &mut self.profiler,
            overlay: &mut self.overlay,
            out: TabOutput::default(),
        };
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(theme::CHROME)
                    .inner_margin(Margin::symmetric(4, 2)),
            )
            .show(ctx, |ui| {
                DockArea::new(&mut self.workspace.dock)
                    .id(Id::new("framework3d_dock"))
                    .style(style)
                    .show_leaf_close_all_buttons(false)
                    .show_leaf_collapse_buttons(false)
                    .show_secondary_button_hint(false)
                    .show_inside(ui, &mut tabs);
            });
        let out = tabs.out;
        if let Some(panel) = out.focus_panel {
            self.workspace.focus(panel);
        }
        self.workspace.ensure_viewport();
        if let Some(error) = self.workspace.persist(std::time::Instant::now()) {
            self.console.log(Severity::Warning, "Layout", error);
        }

        Viewport {
            response: out.response,
            focus: toolbar.focus || out.frame,
            reset: toolbar.reset,
            action: toolbar.action,
            command: out.command.or(toolbar.command),
            play: toolbar.play,
            place_asset: out.place_asset,
            edit: out.edit,
        }
    }

    /// Carry out a command from a shortcut, menu or the palette.
    fn dispatch(
        &mut self,
        ctx: &egui::Context,
        id: &str,
        state: &CommandState,
        toolbar: &mut Toolbar,
        tools: &mut Tools<'_>,
        keys: &[&'static str],
    ) {
        let Some(command) = self.commands.command(id) else {
            return;
        };
        if command.gate.disabled(state).is_some() {
            return;
        }
        match command.action.clone() {
            Do::Action(action) => toolbar.action = Some(action),
            Do::Edit(edit) => toolbar.command = Some(edit),
            Do::Rename => toolbar.rename = true,
            Do::Frame => toolbar.focus = true,
            Do::ResetView => toolbar.reset = true,
            Do::CyclePerfOverlay => {
                perf_overlay::cycle_overlay_level(ctx);
            }
            Do::Tool(mode) => *tools.mode = mode,
            Do::Play(play) => toolbar.play = Some(play),
            Do::TogglePlay => {
                toolbar.play = Some(if state.play == PlayState::Editing {
                    PlayCommand::Play
                } else {
                    PlayCommand::Stop
                });
            }
            Do::ShowPanel(panel) => self.workspace.focus(panel),
            Do::Layout(preset) => self.workspace.apply_preset(preset, keys),
            Do::OpenPalette => self.palette.open(),
            Do::OpenShortcuts => self.shortcuts.open(),
        }
        ctx.request_repaint();
    }

    fn toolbar(
        &mut self,
        ctx: &egui::Context,
        scene: &Scene,
        state: &CommandState,
        tools: &mut Tools<'_>,
        metrics: &Metrics<'_>,
        extensions: &[&'static str],
    ) -> Toolbar {
        let mut toolbar = Toolbar::default();
        egui::TopBottomPanel::top("toolbar")
            .exact_height(40.0)
            .frame(
                Frame::new()
                    .fill(theme::CHROME)
                    .inner_margin(Margin::symmetric(10, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let (mark, _) = ui.allocate_exact_size(vec2(26.0, 26.0), Sense::hover());
                    ui.painter().rect_filled(mark, theme::RADIUS, theme::FIELD);
                    icons::mark(ui.painter(), mark.center(), theme::ACCENT);
                    ui.label(RichText::new("Framework").size(theme::SIZE_TITLE).strong());
                    ui.add_space(theme::SPACE_XS);

                    let commands = &self.commands;
                    ui.menu_button("File", |ui| {
                        ui.set_min_width(220.0);
                        for id in [id::NEW, id::OPEN, id::SAVE, id::SAVE_AS] {
                            toolbar.triggered = menu_item(ui, commands, state, id, None)
                                .or(toolbar.triggered.take());
                        }
                        ui.separator();
                        for id in [id::IMPORT, id::EXPORT] {
                            toolbar.triggered = menu_item(ui, commands, state, id, None)
                                .or(toolbar.triggered.take());
                        }
                        ui.separator();
                        for id in [id::DEMO, id::SHOWCASE] {
                            toolbar.triggered = menu_item(ui, commands, state, id, None)
                                .or(toolbar.triggered.take());
                        }
                    });
                    ui.menu_button("Edit", |ui| {
                        let chosen = edit_menu(ui, commands, state, tools.history);
                        toolbar.triggered = chosen.or(toolbar.triggered.take());
                    });
                    ui.menu_button("Window", |ui| {
                        self.window_menu(ui, &tools.extensions, extensions);
                    });
                    ui.menu_button("Help", |ui| {
                        ui.set_min_width(220.0);
                        for id in [id::PALETTE, id::SHORTCUTS] {
                            toolbar.triggered = menu_item(ui, &self.commands, state, id, None)
                                .or(toolbar.triggered.take());
                        }
                    });
                    let _ = scene;

                    toolbar_divider(ui);
                    if ui
                        .add_enabled(!tools.importing, Button::new("Import"))
                        .on_hover_text("Import a glTF, GLB or OBJ model")
                        .clicked()
                    {
                        toolbar.action = Some(Action::Import);
                    }
                    toolbar_divider(ui);
                    for (value, label, tip, shortcut) in [
                        (
                            Mode::Translate,
                            "Move",
                            "Translate along world axes",
                            id::TOOL_MOVE,
                        ),
                        (
                            Mode::Rotate,
                            "Rotate",
                            "Rotate around local axes",
                            id::TOOL_ROTATE,
                        ),
                        (
                            Mode::Scale,
                            "Scale",
                            "Scale along local axes",
                            id::TOOL_SCALE,
                        ),
                    ] {
                        if ui
                            .selectable_label(*tools.mode == value, label)
                            .on_hover_text(self.commands.tip(tip, shortcut))
                            .clicked()
                        {
                            *tools.mode = value;
                        }
                    }
                    toolbar_divider(ui);
                    toolbar.play = play_controls(
                        ui,
                        tools.play_state,
                        tools.play_time,
                        &self.commands.hint(id::PLAY_TOGGLE),
                    );
                    toolbar_divider(ui);
                    egui::containers::menu::MenuButton::new("Graphics")
                        .config(
                            egui::containers::menu::MenuConfig::default()
                                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                        )
                        .ui(ui, |ui| {
                            ui.set_min_width(300.0);
                            graphics_ui(ui, tools.graphics, metrics);
                        });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        toolbar.reset = ui
                            .button("Reset View")
                            .on_hover_text(
                                self.commands
                                    .tip("Restore the starting view", id::RESET_VIEW),
                            )
                            .clicked();
                        toolbar.focus = ui
                            .add_enabled(state.has_selection, Button::new("Frame Selection"))
                            .on_hover_text(
                                self.commands
                                    .tip("Center the camera on the selection", id::FRAME),
                            )
                            .clicked();
                    });
                });
            });
        toolbar
    }

    fn window_menu(
        &mut self,
        ui: &mut Ui,
        registered: &[Extension<'_>],
        extension_keys: &[&'static str],
    ) {
        ui.set_min_width(230.0);
        ui.label(
            RichText::new("Panels")
                .font(theme::small())
                .color(theme::TEXT_MUTED),
        );
        let panels = Panel::BUILTIN
            .into_iter()
            .map(|panel| {
                let title = panel.title().to_owned();
                (panel, title)
            })
            .chain(registered.iter().map(|extension| {
                (
                    Panel::Extension(extension.key.to_owned()),
                    extension.title.to_owned(),
                )
            }));
        for (panel, title) in panels {
            let mut open = self.workspace.is_open(&panel);
            let toggle = ui.add_enabled(
                panel != Panel::Viewport,
                egui::Checkbox::new(&mut open, title),
            );
            if toggle.changed() {
                if open {
                    self.workspace.focus(panel);
                } else {
                    self.workspace.close(&panel);
                }
            }
        }
        ui.separator();
        ui.label(
            RichText::new("Layouts")
                .font(theme::small())
                .color(theme::TEXT_MUTED),
        );
        for preset in Preset::ALL {
            if ui.button(preset.label()).clicked() {
                self.workspace.apply_preset(preset, extension_keys);
                ui.close();
            }
        }
        let saved: Vec<String> = self.workspace.saved_names().map(str::to_owned).collect();
        if !saved.is_empty() {
            ui.separator();
            ui.label(
                RichText::new("Saved")
                    .font(theme::small())
                    .color(theme::TEXT_MUTED),
            );
            for name in saved {
                ui.horizontal(|ui| {
                    if ui.button(&name).clicked() {
                        self.workspace.load_saved(&name);
                        ui.close();
                    }
                    if ui
                        .small_button("×")
                        .on_hover_text(format!("Delete the {name} layout"))
                        .clicked()
                    {
                        self.workspace.delete_saved(&name);
                    }
                });
            }
        }
        ui.separator();
        ui.horizontal(|ui| {
            let field = ui.add(
                TextEdit::singleline(&mut self.workspace.new_name)
                    .hint_text("Layout name")
                    .desired_width(140.0),
            );
            let enter = field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            if ui
                .add_enabled(
                    !self.workspace.new_name.trim().is_empty(),
                    Button::new("Save"),
                )
                .on_hover_text("Save the current layout under this name")
                .clicked()
                || enter
            {
                let name = std::mem::take(&mut self.workspace.new_name);
                match self.workspace.save_as(&name) {
                    Ok(()) => self
                        .console
                        .info("Layout", format!("Saved layout {}", name.trim())),
                    Err(error) => self.console.log(Severity::Warning, "Layout", error),
                }
            }
        });
    }

    fn status_bar(&mut self, ctx: &egui::Context, metrics: &Metrics<'_>) {
        let mut open_console = false;
        egui::TopBottomPanel::bottom("status")
            .exact_height(26.0)
            .frame(
                Frame::new()
                    .fill(theme::CHROME)
                    .inner_margin(Margin::symmetric(10, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let (dot, _) = ui.allocate_exact_size(vec2(6.0, 6.0), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 3.0, theme::ACCENT);
                    ui.add(
                        egui::Label::new(
                            RichText::new(metrics.adapter)
                                .font(theme::small())
                                .color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    );
                    if let Some(entry) = self.console.latest() {
                        ui.separator();
                        let color = match entry.severity {
                            Severity::Info => theme::TEXT_MUTED,
                            severity => severity.color(),
                        };
                        let width = (ui.available_width() - 330.0).clamp(80.0, 520.0);
                        let response = ui
                            .allocate_ui(vec2(width, 20.0), |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&entry.message)
                                            .font(theme::small())
                                            .color(color),
                                    )
                                    .truncate()
                                    .sense(Sense::click()),
                                )
                            })
                            .inner;
                        if response.on_hover_text("Open the console").clicked() {
                            open_console = true;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let fps = metrics
                            .fps
                            .map_or_else(|| "— fps".into(), |value| format!("{value:.0} fps"));
                        let frame = metrics
                            .frame_ms
                            .map_or_else(|| "— ms".into(), |value| format!("{value:.1} ms"));
                        ui.label(RichText::new(fps).font(theme::mono()).color(theme::ACCENT));
                        ui.label(RichText::new(frame).font(theme::mono()))
                            .on_hover_text("Mean time between editor frames");
                        if let Some(gpu) = metrics.gpu_ms {
                            ui.label(
                                RichText::new(format!("GPU {gpu:.2} ms"))
                                    .font(theme::mono())
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        let stats = metrics.rendering;
                        ui.label(
                            RichText::new(format!("{} draws", stats.draws))
                                .font(theme::mono())
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            });
        if open_console {
            self.workspace.focus(Panel::Console);
        }
    }
}

/// A tinted frame and a badge on the viewport while the simulation runs, so Play mode is
/// obvious and the locked scene structure is explained.
fn paint_play_state(ui: &Ui, rect: egui::Rect, state: PlayState) {
    let (color, label) = match state {
        PlayState::Editing => return,
        PlayState::Playing => (theme::ACCENT, "PLAYING"),
        PlayState::Paused => (theme::WARNING, "PAUSED"),
    };
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, color.gamma_multiply(0.04));
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(2.0_f32, color.gamma_multiply(0.75)),
        egui::StrokeKind::Inside,
    );
    if rect.width() < 260.0 {
        return;
    }
    let text = format!("{label}  ·  stop to edit the scene structure");
    let galley = painter.layout_no_wrap(text, theme::small(), color);
    let pill = egui::Rect::from_center_size(
        egui::pos2(rect.center().x, rect.top() + 18.0),
        galley.size() + vec2(18.0, 8.0),
    );
    painter.rect_filled(pill, 10.0, theme::CHROME.gamma_multiply(0.85));
    painter.rect_stroke(
        pill,
        10.0,
        egui::Stroke::new(1.0_f32, color.gamma_multiply(0.6)),
        egui::StrokeKind::Inside,
    );
    painter.galley(pill.center() - galley.size() / 2.0, galley, color);
}

fn toolbar_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(9.0, 18.0), Sense::hover());
    ui.painter().vline(
        rect.center().x,
        rect.y_range(),
        egui::Stroke::new(1.0_f32, theme::LINE_STRONG),
    );
}

#[derive(Default)]
struct TabOutput {
    response: Option<Response>,
    command: Option<EditCommand>,
    edit: Option<(String, Option<u64>)>,
    place_asset: Option<u32>,
    frame: bool,
    focus_panel: Option<Panel>,
}

struct Tabs<'a, 't> {
    scene: &'a mut Scene,
    selected: &'a mut Option<u32>,
    texture: TextureId,
    metrics: &'a Metrics<'a>,
    tools: &'a mut Tools<'t>,
    outliner: &'a mut Outliner,
    console: &'a mut Console,
    profiler: &'a mut Profiler,
    overlay: &'a mut Overlay,
    out: TabOutput,
}

impl Tabs<'_, '_> {
    fn command(&mut self, command: Option<EditCommand>) {
        if command.is_some() {
            self.out.command = command;
        }
    }
}

impl TabViewer for Tabs<'_, '_> {
    type Tab = Panel;

    fn title(&mut self, tab: &mut Panel) -> WidgetText {
        match tab {
            Panel::Extension(key) => self
                .tools
                .extensions
                .iter()
                .find(|extension| extension.key == key)
                .map_or(key.as_str(), |extension| extension.title)
                .into(),
            Panel::Console => {
                let errors = self.console.count(Severity::Error);
                if errors > 0 {
                    format!("Console · {errors}").into()
                } else {
                    "Console".into()
                }
            }
            panel => panel.title().into(),
        }
    }

    fn id(&mut self, tab: &mut Panel) -> Id {
        Id::new(("framework3d_panel", &*tab))
    }

    fn is_closeable(&self, tab: &Panel) -> bool {
        *tab != Panel::Viewport
    }

    fn clear_background(&self, tab: &Panel) -> bool {
        *tab != Panel::Viewport
    }

    fn scroll_bars(&self, tab: &Panel) -> [bool; 2] {
        let scrolls = matches!(tab, Panel::Extension(_));
        [false, scrolls]
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Panel) {
        match tab {
            Panel::Viewport => {
                let response = self.overlay.ui(
                    ui,
                    viewport::Frame {
                        texture: self.texture,
                        camera: self.tools.camera,
                        scene: self.scene,
                        geometry: self.tools.geometry,
                        selected: *self.selected,
                        metrics: self.metrics,
                        play_state: self.tools.play_state,
                    },
                );
                paint_play_state(ui, response.rect, self.tools.play_state);
                let ctx = ui.ctx().clone();
                perf_overlay::overlay_ui(
                    &ctx,
                    response.rect,
                    self.metrics,
                    perf_overlay::overlay_level(&ctx),
                    self.tools.graphics.upscaler,
                    self.tools.gpu_passes,
                );
                self.out.response = Some(response);
            }
            Panel::Outliner => {
                let output = self
                    .outliner
                    .ui(ui, self.scene, self.selected, self.tools.dirty);
                self.command(output.command);
                self.out.frame |= output.frame;
            }
            Panel::Inspector => {
                if let Some(edit) =
                    inspector(ui, self.scene, *self.selected, self.tools.has_environment)
                {
                    self.out.edit = Some(edit);
                }
            }
            Panel::ContentBrowser => match self.tools.browser.as_deref_mut() {
                Some(browser) => {
                    if let Some(id) = browser.ui(
                        ui,
                        self.tools.assets,
                        self.tools.play_state == PlayState::Editing,
                    ) {
                        self.out.place_asset = Some(id);
                    }
                }
                None => {
                    ui.label(
                        RichText::new("The content browser is off during benchmark runs.")
                            .color(theme::TEXT_FAINT),
                    );
                }
            },
            Panel::Console => self.console.ui(ui),
            Panel::Profiler => self.profiler.ui(ui, self.metrics),
            Panel::ProjectSettings => {
                project_settings_ui(ui, self.tools.graphics, self.metrics);
            }
            Panel::History => {
                let command = history_ui(ui, self.tools.history);
                self.command(command);
            }
            Panel::Extension(key) => {
                let selected = *self.selected;
                if let Some(extension) = self
                    .tools
                    .extensions
                    .iter_mut()
                    .find(|extension| extension.key == key)
                    && (extension.ui)(ui, self.scene, selected)
                {
                    self.out.edit = Some((
                        format!("Edit {}", extension.title),
                        Some(edit_key(extension.key, selected)),
                    ));
                }
            }
        }
    }

    fn context_menu(
        &mut self,
        ui: &mut Ui,
        tab: &mut Panel,
        _surface: egui_dock::SurfaceIndex,
        _node: egui_dock::NodeIndex,
    ) {
        if *tab == Panel::Console && ui.button("Clear Console").clicked() {
            self.console.clear();
            ui.close();
        }
        if *tab != Panel::Console && ui.button("Show Console").clicked() {
            self.out.focus_panel = Some(Panel::Console);
            ui.close();
        }
    }
}

fn play_controls(ui: &mut Ui, state: PlayState, time: f64, shortcut: &str) -> Option<PlayCommand> {
    let mut command = None;
    let running = state != PlayState::Editing;
    let suffix = if shortcut.is_empty() {
        String::new()
    } else {
        format!(" ({shortcut})")
    };
    let (label, tip) = match state {
        PlayState::Paused => ("▶ Resume", "Resume the simulation".to_owned()),
        _ => (
            "▶ Play",
            format!("Simulate the scene; Stop restores it{suffix}"),
        ),
    };
    if ui
        .add_enabled(state != PlayState::Playing, Button::new(label))
        .on_hover_text(tip)
        .clicked()
    {
        command = Some(PlayCommand::Play);
    }
    if ui
        .add_enabled(state == PlayState::Playing, Button::new("⏸"))
        .on_hover_text("Pause the simulation")
        .clicked()
    {
        command = Some(PlayCommand::Pause);
    }
    let stop = Button::new("⏹").fill(if running {
        theme::SELECTED
    } else {
        theme::FIELD
    });
    if ui
        .add_enabled(running, stop)
        .on_hover_text(format!("Stop and restore the edited scene{suffix}"))
        .clicked()
    {
        command = Some(PlayCommand::Stop);
    }
    if running {
        let seconds = time.max(0.0);
        let clock = format!("{}:{:04.1}", (seconds / 60.0) as u64, seconds % 60.0);
        ui.label(
            RichText::new(clock)
                .font(theme::mono())
                .color(theme::TEXT_MUTED),
        )
        .on_hover_text("Simulated time since Play");
    }
    command
}

/// One menu entry for a registered command: label, shortcut and enabled state come from the
/// registry. Returns the command's id when clicked.
fn menu_item(
    ui: &mut Ui,
    commands: &Registry,
    state: &CommandState,
    id: &str,
    label: Option<String>,
) -> Option<String> {
    let command = commands.command(id)?;
    let reason = command.gate.disabled(state);
    let button = Button::new(label.unwrap_or_else(|| command.label.clone()))
        .shortcut_text(commands.hint(id));
    let response = ui.add_enabled(reason.is_none(), button);
    if let Some(reason) = reason {
        response.on_disabled_hover_text(reason);
        return None;
    }
    response.clicked().then(|| {
        ui.close();
        id.to_owned()
    })
}

/// The Edit menu. Returns the id of the command chosen.
fn edit_menu(
    ui: &mut Ui,
    commands: &Registry,
    state: &CommandState,
    history: &History,
) -> Option<String> {
    ui.set_min_width(220.0);
    let mut chosen = None;
    let mut item = |ui: &mut Ui, id: &str, label: Option<String>| {
        if let Some(id) = menu_item(ui, commands, state, id, label) {
            chosen = Some(id);
        }
    };
    let step = |verb: &str, label: Option<&str>| {
        label.map_or_else(|| verb.to_owned(), |label| format!("{verb} {label}"))
    };
    item(ui, id::UNDO, Some(step("Undo", history.undo_label())));
    item(ui, id::REDO, Some(step("Redo", history.redo_label())));
    ui.separator();
    for id in [
        id::RENAME,
        id::DUPLICATE,
        id::DELETE,
        id::GROUP,
        id::UNPARENT,
    ] {
        item(ui, id, None);
    }
    ui.separator();
    if state.play == PlayState::Editing {
        ui.menu_button("Create", |ui| {
            for (label, _) in PRIMITIVES {
                item(ui, &commands::create_id(label), Some(label.to_owned()));
            }
            ui.separator();
            item(ui, id::CREATE_FOLDER, Some("Folder".to_owned()));
        });
    } else {
        ui.add_enabled(false, Button::new("Create"))
            .on_disabled_hover_text(PLAY_REASON);
    }
    item(ui, id::SHOW_HISTORY, None);
    chosen
}

/// The Inspector panel. Returns an edit to record when anything changed.
fn inspector(
    ui: &mut Ui,
    scene: &mut Scene,
    selected: Option<u32>,
    has_environment: bool,
) -> Option<(String, Option<u64>)> {
    let mut edited = false;
    let locked = selected.is_some_and(|id| scene.is_locked(id));
    egui::ScrollArea::vertical()
        .id_salt("inspector_fields")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if let Some(entity) = scene
                .entities
                .iter_mut()
                .find(|entity| Some(entity.id) == selected)
            {
                let before = (entity.name.clone(), entity.transform, entity.material);
                let components_changed = ui
                    .push_id(entity.id, |ui| inspect_entity(ui, entity, locked))
                    .inner;
                edited |= components_changed
                    || before.0 != entity.name
                    || before.1 != entity.transform
                    || before.2 != entity.material;
            } else {
                ui.add_space(theme::SPACE_S);
                ui.label(RichText::new("Select an object to inspect it.").color(theme::TEXT_MUTED));
            }
            ui.add_space(theme::SPACE_L);
            let before = scene.sun;
            inspect_sun(ui, &mut scene.sun);
            edited |= before != scene.sun;
            let before = scene.atmosphere;
            inspect_atmosphere(ui, &mut scene.atmosphere, has_environment);
            edited |= before != scene.atmosphere;
            edited |= crate::post::post_ui(ui, &mut scene.post);
        });
    edited.then(|| {
        (
            "Edit properties".to_owned(),
            Some(edit_key("inspector", selected)),
        )
    })
}

/// Returns true when a component changed.
fn inspect_entity(ui: &mut Ui, entity: &mut Entity, locked: bool) -> bool {
    let (icon, kind) = entity
        .mesh
        .map_or((Icon::Folder, "Group"), |mesh| (Icon::Mesh, mesh.label()));
    ui.horizontal(|ui| {
        icons::paint(ui, icon, theme::ACCENT);
        ui.label(
            RichText::new(kind)
                .font(theme::small())
                .color(theme::ACCENT),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if entity.hidden {
                ui.label(
                    RichText::new("Hidden")
                        .font(theme::small())
                        .color(theme::TEXT_MUTED),
                );
            }
            if locked {
                ui.label(
                    RichText::new("Locked")
                        .font(theme::small())
                        .color(theme::WARNING),
                );
            }
        });
    });
    ui.add(
        TextEdit::singleline(&mut entity.name)
            .desired_width(ui.available_width())
            .font(egui::FontId::proportional(14.0))
            .hint_text("Object name")
            .char_limit(64),
    )
    .on_hover_text("Object name");

    section_heading(ui, "Transform");
    ui.add_enabled_ui(!locked, |ui| {
        let transform = &mut entity.transform;
        transform_row(
            ui,
            "Position",
            &mut transform.position,
            -1_000.0..=1_000.0,
            0.04,
            " m",
        );
        transform_row(
            ui,
            "Rotation",
            &mut transform.rotation,
            -360.0..=360.0,
            0.5,
            "°",
        );
        transform_row(ui, "Scale", &mut transform.scale, 0.005..=100.0, 0.01, "");
    });
    if locked {
        ui.label(
            RichText::new("Unlock the object in the Outliner to move it.")
                .font(theme::small())
                .color(theme::TEXT_FAINT),
        );
    }

    if entity.mesh.is_some() {
        section_heading(ui, "Material");
        ui.horizontal(|ui| {
            ui.label(RichText::new("Base Color").color(theme::TEXT_MUTED));
            let mut srgb = entity
                .material
                .color
                .map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.color_edit_button_srgb(&mut srgb).changed() {
                    entity.material.color = srgb.map(|channel| f32::from(channel) / 255.0);
                }
            });
        });
        slider_field(ui, "Metallic", &mut entity.material.metallic, 0.0..=1.0, "");
        slider_field(
            ui,
            "Roughness",
            &mut entity.material.roughness,
            0.04..=1.0,
            "",
        );
    }
    inspect_components(ui, entity)
}

/// Generic editor for a component with no hand-written inspector: typed widgets built from the
/// data (and any schema registered for `key`), with a raw JSON toggle for power users.
fn inspect_fallback(ui: &mut Ui, key: &str, value: &mut serde_json::Value) -> bool {
    let raw_id = ui.make_persistent_id(("raw_json_mode", key));
    let mut raw: bool = ui.data_mut(|data| data.get_temp(raw_id).unwrap_or(false));
    if ui
        .selectable_label(raw, "Raw JSON")
        .on_hover_text("Edit this component as JSON text. Invalid JSON is not applied.")
        .clicked()
    {
        raw = !raw;
        ui.data_mut(|data| data.insert_temp(raw_id, raw));
    }
    if raw {
        inspect::raw_json_editor(ui, value)
    } else {
        inspect::value_editor(ui, value, &inspect::schema_for(key))
    }
}

fn inspect_components(ui: &mut Ui, entity: &mut Entity) -> bool {
    section_heading(ui, "Components");
    let mut changed = false;
    let mut removed = None;
    for (key, value) in &mut entity.components {
        let info = components::info(key);
        ui.push_id(key.as_str(), |ui| {
            ui.horizontal(|ui| {
                let label = info.map_or(key.as_str(), |info| info.label);
                ui.label(RichText::new(label).strong());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("Remove")
                        .on_hover_text(format!("Remove {label}"))
                        .clicked()
                    {
                        removed = Some(key.clone());
                    }
                });
            });
            match info.and_then(|info| info.inspector) {
                Some(inspector) => changed |= inspector(ui, value),
                None => changed |= inspect_fallback(ui, key, value),
            }
        });
    }
    if let Some(key) = removed {
        entity.components.remove(&key);
        changed = true;
    }
    let available: Vec<_> = components::registry()
        .filter(|info| !entity.has_component(info.key))
        .collect();
    ui.add_enabled_ui(!available.is_empty(), |ui| {
        ui.menu_button("Add Component", |ui| {
            for info in available {
                if ui
                    .button(info.label)
                    .on_hover_text(info.description)
                    .clicked()
                {
                    entity
                        .components
                        .insert(info.key.to_owned(), (info.default)());
                    changed = true;
                    ui.close();
                }
            }
        })
        .response
        .on_disabled_hover_text("No more component types are available");
    });
    changed
}

fn section_heading(ui: &mut Ui, title: &str) {
    ui.add_space(theme::SPACE_S);
    ui.separator();
    ui.label(RichText::new(title).size(theme::SIZE_TITLE).strong());
}

fn transform_row(
    ui: &mut Ui,
    label: &str,
    value: &mut glam::Vec3,
    range: RangeInclusive<f32>,
    speed: f32,
    suffix: &str,
) {
    ui.label(RichText::new(label).color(theme::TEXT_MUTED));
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = theme::SPACE_XS;
            let width = ((ui.available_width() - 8.0) / 3.0).floor();
            for (index, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                let old_value = value[index];
                ui.add_sized(
                    vec2(width, 22.0),
                    DragValue::new(&mut value[index])
                        .range(range.clone())
                        .speed(speed)
                        .fixed_decimals(2)
                        .prefix(format!("{axis} "))
                        .suffix(suffix),
                )
                .on_hover_text(format!("{label} along {axis}"));
                if !value[index].is_finite() {
                    value[index] = old_value;
                }
            }
        });
    });
}

fn inspect_sun(ui: &mut Ui, sun: &mut Sun) {
    ui.separator();
    egui::CollapsingHeader::new(
        RichText::new("Scene Lighting")
            .size(theme::SIZE_TITLE)
            .strong(),
    )
    .id_salt("sun")
    .show(ui, |ui| {
        ui.horizontal(|ui| {
            icons::paint(ui, Icon::Sun, theme::ACCENT);
            ui.label(
                RichText::new("Directional Light")
                    .font(theme::small())
                    .color(theme::ACCENT),
            );
        });
        slider_field(ui, "Azimuth", &mut sun.azimuth, -180.0..=180.0, "°");
        slider_field(ui, "Elevation", &mut sun.elevation, 5.0..=85.0, "°");
        slider_field(ui, "Intensity", &mut sun.intensity, 0.0..=8.0, "");
    });
}

fn inspect_atmosphere(ui: &mut Ui, atmosphere: &mut Atmosphere, has_environment: bool) {
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Atmosphere").size(theme::SIZE_TITLE).strong())
        .id_salt("atmosphere")
        .show(ui, |ui| {
            slider_field(
                ui,
                "Fog Density",
                &mut atmosphere.fog_density,
                0.0..=0.10,
                "",
            );
            slider_field(ui, "Sky Haze", &mut atmosphere.haze, 1.0..=8.0, "");
            if has_environment {
                ui.checkbox(&mut atmosphere.environment, "HDR panorama");
                if atmosphere.environment {
                    slider_field(
                        ui,
                        "Panorama Angle",
                        &mut atmosphere.environment_rotation,
                        -180.0..=180.0,
                        "°",
                    );
                }
            }
        });
}

fn slider_field(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    suffix: &str,
) {
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).color(theme::TEXT_MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let old_value = *value;
                ui.add(
                    egui::Slider::new(value, range)
                        .max_decimals(2)
                        .suffix(suffix),
                )
                .on_hover_text(label);
                if !value.is_finite() {
                    *value = old_value;
                }
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use eframe::egui::{Pos2, RawInput, Rect};

    use super::*;
    use crate::graphics::RenderStats;

    fn metrics() -> Metrics<'static> {
        Metrics {
            fps: Some(120.0),
            frame_ms: Some(8.3),
            history_ms: &[8.0, 8.5, 9.0],
            adapter: "Test adapter",
            rendering: RenderStats::default(),
            gpu_ms: Some(1.5),
        }
    }

    /// Draw the whole editor for one frame at 1600×900 and return its output and the text shown.
    fn draw_editor(
        editor: &mut Editor,
        ctx: &egui::Context,
        extensions: Vec<Extension<'_>>,
    ) -> (Viewport, Vec<String>) {
        draw_with(editor, ctx, extensions, Vec::new(), PlayState::Editing)
    }

    fn draw_with(
        editor: &mut Editor,
        ctx: &egui::Context,
        extensions: Vec<Extension<'_>>,
        events: Vec<egui::Event>,
        play_state: PlayState,
    ) -> (Viewport, Vec<String>) {
        let mut scene = Scene::demo();
        let mut selected = Some(1);
        let mut mode = Mode::Translate;
        let history = History::default();
        let mut graphics = Settings::default();
        let geometry = Geometry::new();
        let camera = Camera::default();
        let mut browser = ContentBrowser::default();
        let mut result = None;
        let mut extensions = Some(extensions);
        let output = ctx.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 900.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                result = Some(editor.draw(
                    ctx,
                    &mut scene,
                    &mut selected,
                    TextureId::default(),
                    metrics(),
                    Tools {
                        mode: &mut mode,
                        history: &history,
                        play_state,
                        play_time: 0.0,
                        browser: Some(&mut browser),
                        assets: &[],
                        dirty: false,
                        importing: false,
                        modal_open: false,
                        graphics: &mut graphics,
                        has_environment: false,
                        camera: &camera,
                        geometry: &geometry,
                        gpu_sample: None,
                        gpu_passes: &[],
                        extensions: extensions.take().unwrap_or_default(),
                    },
                ));
            },
        );
        let texts = output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect();
        (result.expect("editor drew"), texts)
    }

    fn press(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    #[test]
    fn shortcuts_route_through_the_registry_and_play_mode_blocks_structure_changes() {
        let ctx = egui::Context::default();
        let mut editor = Editor::new(
            &ctx,
            Options {
                persist_layout: false,
                preset: None,
            },
        );
        let ctrl = egui::Modifiers::COMMAND;
        let none = egui::Modifiers::NONE;
        let run = |editor: &mut Editor, key, modifiers, play| {
            draw_with(editor, &ctx, Vec::new(), vec![press(key, modifiers)], play).0
        };

        let viewport = run(&mut editor, egui::Key::D, ctrl, PlayState::Editing);
        assert_eq!(viewport.command, Some(EditCommand::Duplicate));
        let viewport = run(&mut editor, egui::Key::Delete, none, PlayState::Editing);
        assert_eq!(viewport.command, Some(EditCommand::Delete));
        let viewport = run(
            &mut editor,
            egui::Key::S,
            ctrl.plus(egui::Modifiers::SHIFT),
            PlayState::Editing,
        );
        assert!(matches!(viewport.action, Some(Action::SaveAs)));
        let viewport = run(&mut editor, egui::Key::F, none, PlayState::Editing);
        assert!(viewport.focus);
        let viewport = run(&mut editor, egui::Key::P, ctrl, PlayState::Editing);
        assert!(matches!(viewport.play, Some(PlayCommand::Play)));
        let viewport = run(&mut editor, egui::Key::P, ctrl, PlayState::Playing);
        assert!(matches!(viewport.play, Some(PlayCommand::Stop)));

        // Structure edits do nothing during Play, but the viewport and file commands still work.
        for (key, modifiers) in [
            (egui::Key::D, ctrl),
            (egui::Key::Delete, none),
            (egui::Key::Z, ctrl),
        ] {
            let viewport = run(&mut editor, key, modifiers, PlayState::Playing);
            assert_eq!(viewport.command, None, "{key:?}");
        }
        let viewport = run(&mut editor, egui::Key::S, ctrl, PlayState::Playing);
        assert!(matches!(viewport.action, Some(Action::Save)));

        // Rebinding moves the shortcut and the old key goes quiet.
        editor.commands.assign(
            commands::id::DELETE,
            commands::Shortcut::key(egui::Key::Backspace),
            false,
        );
        let viewport = run(&mut editor, egui::Key::Delete, none, PlayState::Editing);
        assert_eq!(viewport.command, None);
        let viewport = run(&mut editor, egui::Key::Backspace, none, PlayState::Editing);
        assert_eq!(viewport.command, Some(EditCommand::Delete));

        // The palette opens on F1 and ignores shortcuts until it closes.
        draw_with(
            &mut editor,
            &ctx,
            Vec::new(),
            vec![press(egui::Key::F1, none)],
            PlayState::Editing,
        );
        assert!(editor.palette.is_open());
        let viewport = run(&mut editor, egui::Key::D, ctrl, PlayState::Editing);
        assert_eq!(viewport.command, None);
        run(&mut editor, egui::Key::Escape, none, PlayState::Editing);
        assert!(!editor.palette.is_open());
    }

    #[test]
    fn every_preset_draws_a_viewport_and_registered_extensions_dock_like_builtins() {
        let ctx = egui::Context::default();
        for preset in Preset::ALL {
            let mut editor = Editor::new(
                &ctx,
                Options {
                    persist_layout: false,
                    preset: Some(preset),
                },
            );
            draw_editor(&mut editor, &ctx, Vec::new());
            let (viewport, texts) = draw_editor(&mut editor, &ctx, Vec::new());
            let response = viewport.response.expect("viewport tab is visible");
            assert!(
                response.rect.width() > 600.0 && response.rect.height() > 300.0,
                "{preset:?}"
            );
            assert!(texts.iter().any(|text| text == "Outliner"));
        }

        let mut editor = Editor::new(
            &ctx,
            Options {
                persist_layout: false,
                preset: Some(Preset::Default),
            },
        );
        editor.workspace.focus(Panel::Extension("mixer".into()));
        let mut calls = 0;
        let (viewport, texts) = draw_editor(
            &mut editor,
            &ctx,
            vec![Extension::new("mixer", "Audio Mixer", |ui, _, _| {
                calls += 1;
                ui.label("Mixer body");
                true
            })],
        );
        assert!(texts.iter().any(|text| text == "Audio Mixer"));
        assert!(texts.iter().any(|text| text == "Mixer body"));
        assert_eq!(
            viewport.edit.as_ref().map(|(label, _)| label.as_str()),
            Some("Edit Audio Mixer")
        );
        assert_eq!(calls, 1);

        // Without the subsystem the tab is dropped instead of showing an empty panel.
        draw_editor(&mut editor, &ctx, Vec::new());
        assert!(!editor.workspace.is_open(&Panel::Extension("mixer".into())));
    }
}
