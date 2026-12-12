use std::{collections::HashSet, ops::RangeInclusive};

use eframe::egui::{
    self, Align, Align2, Button, Color32, CornerRadius, DragValue, FontId, Frame, Layout, Margin,
    Pos2, Rect, Response, RichText, Sense, Shape, Stroke, TextEdit, TextureId, Ui, Vec2,
    WidgetInfo, WidgetType, pos2, vec2,
};

use crate::{
    asset_browser::AssetBrowser,
    assets::Asset,
    components,
    geometry::MeshKind,
    gizmo::Mode,
    graphics::{AntiAliasing, Settings},
    history::History,
    performance::Metrics,
    project::Action,
    runtime::PlayState,
    scene::{Atmosphere, Entity, Scene, Sun},
};

/// Scene edits requested from menus; the app applies them through the undo history.
#[derive(Clone, Copy)]
pub enum EditCommand {
    Undo,
    Redo,
    Duplicate,
    Delete,
    Group,
    Unparent,
    /// Create an empty group (None) or a primitive at the camera focus.
    Create(Option<MeshKind>),
}

#[derive(Clone, Copy)]
pub enum PlayCommand {
    Play,
    Pause,
    Stop,
}

const CHROME: Color32 = Color32::from_rgb(18, 24, 23);
const PANEL: Color32 = Color32::from_rgb(23, 30, 28);
const FIELD: Color32 = Color32::from_rgb(29, 38, 35);
const HOVER: Color32 = Color32::from_rgb(37, 49, 44);
const LINE: Color32 = Color32::from_rgb(47, 61, 55);
const TEXT: Color32 = Color32::from_rgb(224, 233, 227);
const MUTED: Color32 = Color32::from_rgb(158, 177, 166);
const ACCENT: Color32 = Color32::from_rgb(151, 218, 172);
const SELECTED: Color32 = Color32::from_rgb(41, 66, 53);

pub struct Editor {
    collapsed: HashSet<u32>,
    last_selection: Option<u32>,
    initialized: bool,
}

pub struct Viewport {
    pub response: Response,
    pub focus: bool,
    pub reset: bool,
    pub action: Option<Action>,
    pub command: Option<EditCommand>,
    pub play: Option<PlayCommand>,
    pub place_asset: Option<u32>,
    pub edited: bool,
}

pub struct Tools<'a> {
    pub mode: &'a mut Mode,
    pub history: &'a History,
    pub play_state: PlayState,
    /// Simulated seconds since Play.
    pub play_time: f64,
    pub browser: Option<&'a mut AssetBrowser>,
    pub assets: &'a [Asset],
    pub dirty: bool,
    pub importing: bool,
    pub notice: Option<&'a (String, bool)>,
    pub graphics: &'a mut Settings,
    pub has_environment: bool,
}

#[derive(Default)]
struct Toolbar {
    focus: bool,
    reset: bool,
    action: Option<Action>,
    command: Option<EditCommand>,
    play: Option<PlayCommand>,
}

impl Editor {
    pub fn new(ctx: &egui::Context) -> Self {
        let mut style = egui::Style {
            visuals: egui::Visuals::dark(),
            ..Default::default()
        };
        style.visuals.panel_fill = PANEL;
        style.visuals.window_fill = PANEL;
        style.visuals.extreme_bg_color = CHROME;
        style.visuals.faint_bg_color = FIELD;
        style.visuals.text_edit_bg_color = Some(FIELD);
        style.visuals.weak_text_color = Some(MUTED);
        style.visuals.override_text_color = Some(TEXT);
        style.visuals.slider_trailing_fill = true;
        style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, LINE);
        style.visuals.widgets.inactive.weak_bg_fill = FIELD;
        style.visuals.widgets.inactive.bg_fill = FIELD;
        style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, LINE);
        style.visuals.widgets.hovered.weak_bg_fill = HOVER;
        style.visuals.widgets.hovered.bg_fill = HOVER;
        style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, MUTED);
        style.visuals.widgets.active.weak_bg_fill = SELECTED;
        style.visuals.widgets.active.bg_fill = SELECTED;
        style.visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
        style.visuals.selection.bg_fill = SELECTED;
        style.visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
        style.spacing.item_spacing = vec2(7.0, 7.0);
        style.spacing.interact_size = vec2(38.0, 26.0);
        style.spacing.slider_width = 92.0;
        ctx.set_style(style);

        Self {
            collapsed: HashSet::new(),
            last_selection: None,
            initialized: false,
        }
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
        if !self.initialized {
            self.collapsed
                .extend(scene.entities.iter().filter_map(|entity| {
                    let children = scene
                        .entities
                        .iter()
                        .filter(|child| child.parent == Some(entity.id))
                        .count();
                    let limit = if entity.parent.is_some() { 3 } else { 10 };
                    (children > limit).then_some(entity.id)
                }));
            self.initialized = true;
        }
        let reveal = selected.filter(|id| Some(*id) != self.last_selection);
        if let Some(id) = reveal {
            let mut cursor = id;
            for _ in 0..scene.entities.len() {
                let Some(parent) = scene
                    .entities
                    .iter()
                    .find(|entity| entity.id == cursor)
                    .and_then(|entity| entity.parent)
                else {
                    break;
                };
                self.collapsed.remove(&parent);
                cursor = parent;
            }
        }
        let compact = ctx.content_rect().width() < 1100.0;
        let toolbar = toolbar(ctx, selected.is_some(), &mut tools, &metrics);
        status_bar(ctx, metrics, compact, tools.notice);
        let place_asset = tools
            .browser
            .and_then(|browser| browser.draw(ctx, tools.assets));

        egui::SidePanel::left("hierarchy")
            .resizable(false)
            .exact_width(if compact { 192.0 } else { 216.0 })
            .frame(panel_frame())
            .show(ctx, |ui| {
                panel_heading(ui, "Scene Hierarchy");
                ui.horizontal(|ui| {
                    draw_icon(ui, Icon::Scene, ACCENT);
                    ui.add(
                        egui::Label::new(RichText::new(&scene.name).strong().size(13.0)).truncate(),
                    )
                    .on_hover_text(&scene.name);
                    if tools.dirty {
                        let (dot, response) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot.center(), 2.5, ACCENT);
                        response.on_hover_text("Unsaved changes");
                    }
                });
                ui.add_space(7.0);
                egui::ScrollArea::vertical()
                    .id_salt("hierarchy_tree")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        self.draw_branch(ui, &scene.entities, None, 0, selected, reveal);
                    });
            });
        self.last_selection = *selected;

        let mut edited = false;
        egui::SidePanel::right("inspector")
            .resizable(false)
            .exact_width(if compact { 254.0 } else { 278.0 })
            .frame(panel_frame())
            .show(ctx, |ui| {
                panel_heading(ui, "Inspector");
                egui::ScrollArea::vertical()
                    .id_salt("inspector_fields")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if let Some(entity) = scene
                            .entities
                            .iter_mut()
                            .find(|entity| Some(entity.id) == *selected)
                        {
                            let before = (entity.name.clone(), entity.transform, entity.material);
                            let components_changed =
                                ui.push_id(entity.id, |ui| inspect_entity(ui, entity)).inner;
                            edited |= components_changed
                                || before.0 != entity.name
                                || before.1 != entity.transform
                                || before.2 != entity.material;
                        } else {
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new("Select a scene object to inspect it.").color(MUTED),
                            );
                        }
                        ui.add_space(16.0);
                        let before = scene.sun;
                        inspect_sun(ui, &mut scene.sun);
                        edited |= before != scene.sun;
                        let before = scene.atmosphere;
                        inspect_atmosphere(ui, &mut scene.atmosphere, tools.has_environment);
                        edited |= before != scene.atmosphere;
                    });
            });

        let response = egui::CentralPanel::default()
            .frame(Frame::new().fill(CHROME))
            .show(ctx, |ui| draw_viewport(ui, texture))
            .inner;

        Viewport {
            response,
            focus: toolbar.focus,
            reset: toolbar.reset,
            action: toolbar.action,
            command: toolbar.command,
            play: toolbar.play,
            place_asset,
            edited,
        }
    }

    fn draw_branch(
        &mut self,
        ui: &mut Ui,
        entities: &[Entity],
        parent: Option<u32>,
        depth: usize,
        selected: &mut Option<u32>,
        reveal: Option<u32>,
    ) {
        for entity in entities.iter().filter(|entity| entity.parent == parent) {
            let active = *selected == Some(entity.id);
            let branch = entities.iter().any(|child| child.parent == Some(entity.id));
            let closed = self.collapsed.contains(&entity.id);
            let (row, _) = ui.allocate_exact_size(vec2(ui.available_width(), 26.0), Sense::hover());
            let indent = (depth as f32 * 13.0).min((row.width() - 70.0).max(0.0));
            let caret = Rect::from_min_size(row.min + vec2(indent, 0.0), vec2(19.0, row.height()));
            let label = Rect::from_min_max(pos2(caret.right(), row.top()), row.max);
            let row_id = ui.make_persistent_id(("entity", entity.id));
            let item = ui.interact(if branch { label } else { row }, row_id, Sense::click());
            item.widget_info(|| {
                WidgetInfo::selected(WidgetType::SelectableLabel, true, active, &entity.name)
            });
            if item.clicked() {
                *selected = Some(entity.id);
            }

            let painter = ui.painter_at(row);
            if reveal == Some(entity.id) {
                ui.scroll_to_rect(row, None);
            }
            if active {
                painter.rect_filled(row, 5, SELECTED);
                let marker = Rect::from_min_max(
                    row.min + vec2(0.0, 4.0),
                    pos2(row.left() + 2.0, row.bottom() - 4.0),
                );
                painter.rect_filled(marker, 1, ACCENT);
            } else if item.hovered() || item.has_focus() {
                painter.rect_filled(row, 5, HOVER);
            }

            if branch {
                let disclosure = ui.interact(caret, row_id.with("disclosure"), Sense::click());
                disclosure.widget_info(|| {
                    WidgetInfo::labeled(
                        WidgetType::Button,
                        true,
                        if closed {
                            "Expand group"
                        } else {
                            "Collapse group"
                        },
                    )
                });
                if disclosure.clicked() {
                    if closed {
                        self.collapsed.remove(&entity.id);
                    } else {
                        self.collapsed.insert(entity.id);
                    }
                }
                let center = caret.center();
                let offsets = if closed {
                    [vec2(-1.5, -3.0), vec2(1.5, 0.0), vec2(-1.5, 3.0)]
                } else {
                    [vec2(-3.0, -1.5), vec2(0.0, 1.5), vec2(3.0, -1.5)]
                };
                painter.line(
                    offsets.map(|offset| center + offset).to_vec(),
                    Stroke::new(1.2_f32, MUTED),
                );
            }

            let icon = if entity.mesh.is_some() {
                Icon::Mesh
            } else {
                Icon::Group
            };
            let tint = if active { ACCENT } else { MUTED };
            paint_icon(
                &painter,
                pos2(label.left() + 8.0, row.center().y),
                icon,
                tint,
            );
            painter.text(
                pos2(label.left() + 22.0, row.center().y),
                Align2::LEFT_CENTER,
                &entity.name,
                FontId::proportional(13.0),
                if active { ACCENT } else { TEXT },
            );

            if branch && !self.collapsed.contains(&entity.id) {
                self.draw_branch(ui, entities, Some(entity.id), depth + 1, selected, reveal);
            }
        }
    }
}

fn panel_frame() -> Frame {
    Frame::new()
        .fill(PANEL)
        .inner_margin(Margin::symmetric(12, 14))
}

fn panel_heading(ui: &mut Ui, title: &str) {
    ui.label(RichText::new(title).size(15.0).strong());
    ui.add_space(2.0);
    ui.separator();
    ui.add_space(4.0);
}

fn toolbar(
    ctx: &egui::Context,
    has_selection: bool,
    tools: &mut Tools<'_>,
    metrics: &Metrics<'_>,
) -> Toolbar {
    egui::TopBottomPanel::top("toolbar")
        .exact_height(60.0)
        .frame(
            Frame::new()
                .fill(CHROME)
                .inner_margin(Margin::symmetric(16, 0)),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                let mut toolbar = Toolbar::default();
                let (mark, _) = ui.allocate_exact_size(vec2(34.0, 34.0), Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(mark, 8, SELECTED);
                paint_mark(painter, mark.center());
                ui.add_space(3.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(RichText::new("FRAMEWORK").size(17.0).strong());
                    ui.label(
                        RichText::new("3D ENGINE")
                            .size(9.0)
                            .color(MUTED)
                            .monospace(),
                    );
                });

                ui.add_space(12.0);
                ui.separator();
                ui.menu_button("File", |ui| {
                    for (label, action) in [
                        ("New Scene", Action::New),
                        ("Open Scene…", Action::Open),
                        ("Save Scene", Action::Save),
                        ("Save Scene As…", Action::SaveAs),
                        ("Open Pinewatch Demo", Action::Demo),
                        ("Open Fernbrook Woodland", Action::Showcase),
                    ] {
                        if ui.button(label).clicked() {
                            toolbar.action = Some(action);
                            ui.close();
                        }
                    }
                })
                .response
                .on_hover_text("Scene files");
                ui.menu_button("Edit", |ui| {
                    toolbar.command = edit_menu(ui, has_selection, tools.history);
                })
                .response
                .on_hover_text("Undo, organize and create objects");
                if ui
                    .add_enabled(!tools.importing, Button::new("Import Model…"))
                    .on_hover_text("Import a glTF, GLB, or OBJ asset")
                    .clicked()
                {
                    toolbar.action = Some(Action::Import);
                }
                ui.separator();
                for (value, label, tip) in [
                    (Mode::Translate, "Move", "Translate along world axes (W)"),
                    (Mode::Rotate, "Rotate", "Rotate around local axes (E)"),
                    (Mode::Scale, "Scale", "Scale along local axes (R)"),
                ] {
                    if ui
                        .selectable_label(*tools.mode == value, label)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        *tools.mode = value;
                    }
                }
                ui.separator();
                toolbar.play = play_controls(ui, tools.play_state, tools.play_time);
                ui.separator();
                egui::containers::menu::MenuButton::new("Graphics")
                    .config(
                        egui::containers::menu::MenuConfig::default()
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                    )
                    .ui(ui, |ui| graphics_menu(ui, tools.graphics, metrics));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    toolbar.reset = ui
                        .add(Button::new("Reset View").min_size(vec2(89.0, 29.0)))
                        .on_hover_text("Restore the starting view (Home)")
                        .clicked();
                    toolbar.focus = ui
                        .add_enabled(
                            has_selection,
                            Button::new("Frame Selection").min_size(vec2(110.0, 29.0)),
                        )
                        .on_hover_text("Center the camera on the selection (F)")
                        .clicked();
                });
                toolbar
            })
            .inner
        })
        .inner
}

fn play_controls(ui: &mut Ui, state: PlayState, time: f64) -> Option<PlayCommand> {
    let mut command = None;
    let running = state != PlayState::Editing;
    let (label, tip) = match state {
        PlayState::Paused => ("▶ Resume", "Resume the simulation"),
        _ => ("▶ Play", "Simulate the scene; Stop restores it (Ctrl+P)"),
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
    let stop = Button::new("⏹").fill(if running { SELECTED } else { FIELD });
    if ui
        .add_enabled(running, stop)
        .on_hover_text("Stop and restore the edited scene (Ctrl+P)")
        .clicked()
    {
        command = Some(PlayCommand::Stop);
    }
    if running {
        let seconds = time.max(0.0);
        let clock = format!("{}:{:04.1}", (seconds / 60.0) as u64, seconds % 60.0);
        ui.label(RichText::new(clock).monospace().size(12.0).color(MUTED))
            .on_hover_text("Simulated time since Play");
    }
    command
}

fn edit_menu(ui: &mut Ui, has_selection: bool, history: &History) -> Option<EditCommand> {
    ui.set_min_width(220.0);
    let (undo, redo) = (history.undo_label(), history.redo_label());
    let mut command = None;
    let mut item = |ui: &mut Ui, enabled: bool, label: String, shortcut: &str, value| {
        let button = Button::new(label).shortcut_text(shortcut);
        if ui.add_enabled(enabled, button).clicked() {
            command = Some(value);
            ui.close();
        }
    };
    let step = |verb: &str, label: Option<&str>| {
        label.map_or_else(|| verb.to_owned(), |label| format!("{verb} {label}"))
    };
    item(
        ui,
        undo.is_some(),
        step("Undo", undo),
        "Ctrl+Z",
        EditCommand::Undo,
    );
    item(
        ui,
        redo.is_some(),
        step("Redo", redo),
        "Ctrl+Y",
        EditCommand::Redo,
    );
    ui.separator();
    for (label, shortcut, value) in [
        ("Duplicate", "Ctrl+D", EditCommand::Duplicate),
        ("Delete", "Del", EditCommand::Delete),
        ("Group", "", EditCommand::Group),
        ("Move to Root", "", EditCommand::Unparent),
    ] {
        item(ui, has_selection, label.into(), shortcut, value);
    }
    ui.separator();
    ui.menu_button("Create", |ui| {
        let options = [
            ("Empty Group", None),
            ("Box", Some(MeshKind::Cube)),
            ("Sphere", Some(MeshKind::Sphere)),
            ("Cylinder", Some(MeshKind::Cylinder)),
            ("Cone", Some(MeshKind::Cone)),
            ("Torus", Some(MeshKind::Torus)),
            ("Rock", Some(MeshKind::Rock)),
        ];
        for (label, mesh) in options {
            item(ui, true, label.into(), "", EditCommand::Create(mesh));
        }
    });
    ui.add_enabled_ui(undo.is_some(), |ui| {
        ui.menu_button("History", |ui| {
            for label in history.labels().take(16) {
                ui.label(RichText::new(label).size(12.0).color(MUTED));
            }
        });
    });
    command
}

fn graphics_menu(ui: &mut Ui, graphics: &mut Settings, metrics: &Metrics<'_>) {
    ui.set_min_width(296.0);
    ui.label(RichText::new("Anti-aliasing").strong());
    ui.horizontal(|ui| {
        for aa in [
            AntiAliasing::Off,
            AntiAliasing::Fxaa,
            AntiAliasing::Msaa,
            AntiAliasing::Hybrid,
        ] {
            ui.selectable_value(&mut graphics.aa, aa, aa.label());
        }
    });
    ui.separator();
    ui.checkbox(&mut graphics.shadows, "Directional shadows");
    ui.add_enabled_ui(graphics.shadows, |ui| {
        ui.horizontal(|ui| {
            ui.label("Shadow map");
            ui.selectable_value(&mut graphics.shadow_size, 1024, "1024");
            ui.selectable_value(&mut graphics.shadow_size, 2048, "2048");
            ui.selectable_value(&mut graphics.shadow_size, 4096, "4096");
        });
        ui.add(egui::Slider::new(&mut graphics.shadow_softness, 0.6..=3.0).text("Softness"));
    });
    ui.separator();
    ui.checkbox(&mut graphics.culling, "Frustum culling");
    ui.checkbox(&mut graphics.lod, "Distance LOD");
    ui.separator();
    ui.checkbox(&mut graphics.adaptive, "Dynamic resolution");
    let mut percent = graphics.resolution * 100.0;
    let label = if graphics.adaptive {
        "Maximum scale"
    } else {
        "Render scale"
    };
    if ui
        .add(
            egui::Slider::new(&mut percent, 50.0..=100.0)
                .step_by(5.0)
                .suffix("%")
                .text(label),
        )
        .changed()
    {
        graphics.resolution = percent / 100.0;
    }
    if graphics.adaptive {
        ui.add(
            egui::Slider::new(&mut graphics.target_fps, 30.0..=360.0)
                .step_by(5.0)
                .suffix(" FPS")
                .text("Target"),
        );
        let source = if metrics.gpu_ms.is_some() {
            "GPU viewport timing"
        } else {
            "Editor frame timing"
        };
        ui.label(RichText::new(source).small().color(MUTED));
    }
    ui.separator();
    let RenderSummary {
        dimensions,
        geometry,
    } = render_summary(metrics);
    ui.label(RichText::new(dimensions).small().color(MUTED));
    ui.label(RichText::new(geometry).small().color(MUTED));
}

struct RenderSummary {
    dimensions: String,
    geometry: String,
}

fn render_summary(metrics: &Metrics<'_>) -> RenderSummary {
    let stats = metrics.rendering;
    let [width, height] = stats.size;
    RenderSummary {
        dimensions: format!("{width} × {height} px · {}× samples", stats.msaa),
        geometry: format!(
            "{} submitted · {} culled · {} LOD · {} triangles",
            stats.visible, stats.culled, stats.lod, stats.triangles
        ),
    }
}

fn status_bar(
    ctx: &egui::Context,
    metrics: Metrics<'_>,
    compact: bool,
    notice: Option<&(String, bool)>,
) {
    egui::TopBottomPanel::bottom("status")
        .exact_height(32.0)
        .frame(
            Frame::new()
                .fill(CHROME)
                .inner_margin(Margin::symmetric(12, 0)),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.5, ACCENT);
                ui.add(
                    egui::Label::new(RichText::new(metrics.adapter).size(11.0).color(MUTED))
                        .truncate(),
                );
                if let Some((message, failure)) = notice {
                    ui.separator();
                    let color = if *failure {
                        Color32::from_rgb(248, 157, 145)
                    } else {
                        MUTED
                    };
                    ui.allocate_ui(vec2(ui.available_width().min(300.0), 24.0), |ui| {
                        ui.add(
                            egui::Label::new(RichText::new(message).size(12.0).color(color))
                                .truncate(),
                        )
                        .on_hover_text(message);
                    });
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let fps = metrics
                        .fps
                        .map_or_else(|| "— FPS".into(), |value| format!("{value:.0} FPS"));
                    let frame = metrics
                        .frame_ms
                        .map_or_else(|| "— ms".into(), |value| format!("{value:.1} ms"));
                    ui.allocate_ui_with_layout(
                        vec2(65.0, 20.0),
                        Layout::centered_and_justified(egui::Direction::LeftToRight),
                        |ui| {
                            ui.label(RichText::new(fps).monospace().size(12.0).color(ACCENT));
                        },
                    );
                    ui.label(RichText::new(frame).monospace().size(11.0).color(TEXT))
                        .on_hover_text("Mean time between editor frames");
                    frame_graph(ui, metrics.history_ms);
                    if !compact {
                        if let Some(gpu) = metrics.gpu_ms {
                            ui.label(
                                RichText::new(format!("{gpu:.2} ms GPU"))
                                    .monospace()
                                    .size(11.0)
                                    .color(MUTED),
                            )
                            .on_hover_text(
                                "Latest GPU timestamp for shadow, scene and resolve passes",
                            );
                        }
                        let stats = metrics.rendering;
                        let height = stats.size[1];
                        let percent = 100.0 * height as f32 / stats.native_size[1].max(1) as f32;
                        let RenderSummary {
                            dimensions,
                            geometry,
                        } = render_summary(&metrics);
                        ui.label(
                            RichText::new(format!("{percent:.0}% · {} draws", stats.draws))
                                .monospace()
                                .size(11.0)
                                .color(MUTED),
                        )
                        .on_hover_text(format!("{dimensions}\n{geometry}"));
                    }
                });
            });
        });
}

fn frame_graph(ui: &mut Ui, history: &[f32]) {
    let (rect, response) = ui.allocate_exact_size(vec2(94.0, 16.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3, FIELD);
    if history.len() >= 2 {
        let high = history.iter().copied().fold(33.33, f32::max);
        let plot = rect.shrink(2.0);
        let y = plot.bottom() - plot.height() * 16.67 / high;
        painter.hline(plot.x_range(), y, Stroke::new(1.0_f32, LINE));
        let points = history
            .iter()
            .enumerate()
            .map(|(index, ms)| {
                let x = plot.left() + plot.width() * index as f32 / (history.len() - 1) as f32;
                pos2(x, plot.bottom() - plot.height() * ms / high)
            })
            .collect();
        painter.add(Shape::line(points, Stroke::new(1.2_f32, ACCENT)));
    }
    response.on_hover_text("Recent frame times. Reference line at 16.7 ms.");
}

/// Returns true when a component changed.
fn inspect_entity(ui: &mut Ui, entity: &mut Entity) -> bool {
    let (icon, kind) = entity
        .mesh
        .map_or((Icon::Group, "Group"), |mesh| (Icon::Mesh, mesh.label()));
    ui.horizontal(|ui| {
        draw_icon(ui, icon, ACCENT);
        ui.label(RichText::new(kind).size(12.0).color(ACCENT));
    });
    ui.add(
        TextEdit::singleline(&mut entity.name)
            .desired_width(ui.available_width())
            .font(FontId::proportional(15.0))
            .hint_text("Object name")
            .char_limit(64),
    )
    .on_hover_text("Object name");

    section_heading(ui, "Transform");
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

    if entity.mesh.is_some() {
        section_heading(ui, "Material");
        ui.horizontal(|ui| {
            ui.label(RichText::new("Base Color").size(12.0).color(MUTED));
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

fn inspect_components(ui: &mut Ui, entity: &mut Entity) -> bool {
    section_heading(ui, "Components");
    let mut changed = false;
    let mut removed = None;
    for (key, value) in &mut entity.components {
        let info = components::info(key);
        ui.push_id(key.as_str(), |ui| {
            ui.horizontal(|ui| {
                let label = info.map_or(key.as_str(), |info| info.label);
                ui.label(RichText::new(label).size(12.5).strong());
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
                None => {
                    let text = serde_json::to_string(value).unwrap_or_default();
                    ui.add(egui::Label::new(RichText::new(text).monospace().size(11.0)).wrap())
                        .on_hover_text("No editor is registered for this component; AI tools and scripts can still edit it.");
                }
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
    ui.add_space(9.0);
    ui.separator();
    ui.add_space(2.0);
    ui.label(RichText::new(title).size(14.0).strong());
}

fn transform_row(
    ui: &mut Ui,
    label: &str,
    value: &mut glam::Vec3,
    range: RangeInclusive<f32>,
    speed: f32,
    suffix: &str,
) {
    ui.label(RichText::new(label).size(12.0).color(MUTED));
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let width = ((ui.available_width() - 8.0) / 3.0).floor();
            for (index, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                let old_value = value[index];
                ui.add_sized(
                    vec2(width, 25.0),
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
    egui::CollapsingHeader::new(RichText::new("Scene Lighting").size(14.0).strong())
        .id_salt("sun")
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                draw_icon(ui, Icon::Sun, ACCENT);
                ui.label(RichText::new("Directional Light").size(12.0).color(ACCENT));
            });
            slider_field(ui, "Azimuth", &mut sun.azimuth, -180.0..=180.0, "°");
            slider_field(ui, "Elevation", &mut sun.elevation, 5.0..=85.0, "°");
            slider_field(ui, "Intensity", &mut sun.intensity, 0.0..=8.0, "");
        });
}

fn inspect_atmosphere(ui: &mut Ui, atmosphere: &mut Atmosphere, has_environment: bool) {
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Atmosphere").size(14.0).strong())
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
                ui.checkbox(&mut atmosphere.environment, "Forest HDR panorama");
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
            ui.label(RichText::new(label).size(12.0).color(MUTED));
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

fn draw_viewport(ui: &mut Ui, texture: TextureId) -> Response {
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.image(
        texture,
        rect,
        Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    if rect.width() >= 180.0 && rect.height() >= 100.0 {
        viewport_caption(
            &painter,
            rect.left_top() + vec2(14.0, 14.0),
            "Perspective",
            Align2::LEFT_TOP,
        );
        let controls = if rect.width() >= 410.0 {
            "RMB Orbit  ·  MMB Pan  ·  Scroll Zoom"
        } else {
            "RMB Orbit  ·  Scroll Zoom"
        };
        viewport_caption(
            &painter,
            rect.left_bottom() + vec2(14.0, -14.0),
            controls,
            Align2::LEFT_BOTTOM,
        );
    }
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Other, true, "3D scene viewport"));
    response
}

fn viewport_caption(painter: &egui::Painter, anchor: Pos2, text: &str, align: Align2) {
    let galley = painter.layout_no_wrap(text.into(), FontId::proportional(11.5), TEXT);
    let bounds = align.anchor_size(anchor, galley.size() + vec2(16.0, 10.0));
    painter.rect(
        bounds,
        CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(15, 23, 23, 224),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 178, 165, 59)),
        egui::StrokeKind::Inside,
    );
    painter.galley(bounds.min + vec2(8.0, 5.0), galley, TEXT);
}

#[derive(Clone, Copy)]
enum Icon {
    Group,
    Mesh,
    Scene,
    Sun,
}

fn draw_icon(ui: &mut Ui, icon: Icon, tint: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
    paint_icon(ui.painter(), rect.center(), icon, tint);
}

fn paint_mark(painter: &egui::Painter, center: Pos2) {
    let stroke = Stroke::new(1.7_f32, ACCENT);
    for points in [
        [vec2(-8.0, 2.0), vec2(0.0, -8.0), vec2(8.0, 2.0)],
        [vec2(-8.0, 7.0), vec2(0.0, -2.0), vec2(8.0, 7.0)],
    ] {
        painter.line(points.map(|offset| center + offset).to_vec(), stroke);
    }
}

fn paint_icon(painter: &egui::Painter, center: Pos2, kind: Icon, tint: Color32) {
    let stroke = Stroke::new(1.15_f32, tint);
    let line = |points: &[[f32; 2]]| {
        painter.line(
            points.iter().map(|[x, y]| center + vec2(*x, *y)).collect(),
            stroke,
        );
    };
    match kind {
        Icon::Group => {
            line(&[
                [-5.5, 4.0],
                [-5.5, -4.0],
                [-1.4, -4.0],
                [0.0, -2.5],
                [5.5, -2.5],
                [5.5, 4.0],
                [-5.5, 4.0],
            ]);
        }
        Icon::Mesh => {
            line(&[
                [0.0, -6.0],
                [5.0, -3.0],
                [5.0, 3.0],
                [0.0, 6.0],
                [-5.0, 3.0],
                [-5.0, -3.0],
                [0.0, -6.0],
            ]);
            line(&[[-5.0, -3.0], [0.0, 0.0], [5.0, -3.0]]);
            line(&[[0.0, 0.0], [0.0, 6.0]]);
        }
        Icon::Scene => {
            line(&[
                [-7.0, 4.0],
                [-1.8, -4.8],
                [1.1, 0.0],
                [3.4, -2.3],
                [7.0, 4.0],
                [-7.0, 4.0],
            ]);
        }
        Icon::Sun => {
            painter.circle_stroke(center, 3.3, stroke);
            for axis in [Vec2::X, Vec2::Y, vec2(0.707, 0.707), vec2(0.707, -0.707)] {
                painter.line_segment([center + axis * 5.0, center + axis * 6.8], stroke);
                painter.line_segment([center - axis * 5.0, center - axis * 6.8], stroke);
            }
        }
    }
}
