//! The node canvas: pan and zoom, node boxes with typed pins, wiring, inline value
//! editors, the add-node menu and the error strip.
//!
//! The canvas mutates the graph in place; the editor compares the graph before and after
//! the frame to decide about undo steps and recompiling.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use eframe::egui::{
    self, Align, Align2, Color32, FontId, Layout, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui,
    UiBuilder, Vec2, pos2, vec2,
};

use super::{
    compile::output_types,
    graph::{
        Endpoint, InputDefault, MaterialGraph, Node, NodeId, NodeKind, PinKind, PinType,
        SampleMode, TEMPLATES, ValueEditor,
    },
};
use crate::ui::theme;

const NODE_WIDTH: f32 = 196.0;
const HEADER: f32 = 24.0;
const ROW: f32 = 24.0;
const PADDING: f32 = 6.0;
const LABEL_WIDTH: f32 = 62.0;
const MIN_ZOOM: f32 = 0.4;
const MAX_ZOOM: f32 = 1.6;
/// Below this zoom the inline editors are hidden to keep the boxes readable.
const EDITOR_ZOOM: f32 = 0.5;
const GRID: f32 = 32.0;
const FEEDBACK: Duration = Duration::from_secs(4);
const MAX_STRIP_LINES: usize = 4;

/// What the editor tells the canvas about the graph's health.
#[derive(Default)]
pub struct Diagnostics {
    /// The first problem found for each offending node.
    pub node_errors: HashMap<NodeId, String>,
    /// Everything to list in the strip: (is_error, text).
    pub lines: Vec<(bool, String)>,
}

/// The pin a wire is being dragged from.
#[derive(Clone, Debug)]
enum Held {
    /// An output pin; the wire ends on an input.
    Output(Endpoint),
    /// An input pin; the wire ends on an output.
    Input(Endpoint),
}

pub struct Canvas {
    /// Offset of the canvas origin from the canvas rectangle's top-left, in points.
    pan: Vec2,
    zoom: f32,
    selected: Vec<NodeId>,
    held: Option<Held>,
    feedback: Option<(String, Instant)>,
    fit: bool,
    /// Where the add-node menu was opened, in canvas units.
    menu_at: Vec2,
    search: String,
    focus_search: bool,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            pan: vec2(40.0, 40.0),
            zoom: 1.0,
            selected: Vec::new(),
            held: None,
            feedback: None,
            fit: false,
            menu_at: Vec2::ZERO,
            search: String::new(),
            focus_search: false,
        }
    }
}

/// Where the rows of a node box are, in screen points.
struct Geometry {
    rect: Rect,
    params: usize,
    outputs: usize,
    zoom: f32,
}

impl Geometry {
    fn new(node: &Node, origin: Pos2, zoom: f32) -> Self {
        let size = node_size(node);
        let min = origin + vec2(node.position[0], node.position[1]) * zoom;
        Self {
            rect: Rect::from_min_size(min, size * zoom),
            params: param_rows(&node.kind),
            outputs: node.kind.outputs().len(),
            zoom,
        }
    }

    fn header(&self) -> Rect {
        Rect::from_min_size(self.rect.min, vec2(self.rect.width(), HEADER * self.zoom))
    }

    fn row(&self, index: usize) -> Rect {
        let top = self.rect.top() + (HEADER + ROW * index as f32) * self.zoom;
        Rect::from_min_size(
            pos2(self.rect.left(), top),
            vec2(self.rect.width(), ROW * self.zoom),
        )
    }

    fn param_row(&self, index: usize) -> Rect {
        self.row(index)
    }

    fn output_row(&self, index: usize) -> Rect {
        self.row(self.params + index)
    }

    fn input_row(&self, index: usize) -> Rect {
        self.row(self.params + self.outputs + index)
    }

    fn output_pin(&self, index: usize) -> Pos2 {
        let row = self.output_row(index);
        pos2(row.right(), row.center().y)
    }

    fn input_pin(&self, index: usize) -> Pos2 {
        let row = self.input_row(index);
        pos2(row.left(), row.center().y)
    }
}

fn param_rows(kind: &NodeKind) -> usize {
    match kind {
        NodeKind::Float { .. }
        | NodeKind::Vector2 { .. }
        | NodeKind::Vector3 { .. }
        | NodeKind::Vector4 { .. }
        | NodeKind::Color { .. }
        | NodeKind::Texture { .. }
        | NodeKind::TextureSample { .. }
        | NodeKind::Triplanar { .. } => 1,
        NodeKind::Uv { .. } => 2,
        _ => 0,
    }
}

/// The node box size in canvas units.
fn node_size(node: &Node) -> Vec2 {
    let rows = param_rows(&node.kind) + node.kind.outputs().len() + node.kind.inputs().len();
    vec2(NODE_WIDTH, HEADER + ROW * rows as f32 + PADDING)
}

pub fn pin_color(ty: Option<PinType>) -> Color32 {
    match ty {
        Some(PinType::Float) => Color32::from_rgb(176, 182, 192),
        Some(PinType::Vec2) => Color32::from_rgb(118, 204, 160),
        Some(PinType::Vec3) => Color32::from_rgb(232, 198, 104),
        Some(PinType::Vec4) => Color32::from_rgb(190, 152, 232),
        Some(PinType::Texture) => Color32::from_rgb(234, 124, 124),
        None => theme::TEXT_FAINT,
    }
}

fn font(zoom: f32) -> FontId {
    FontId::proportional(theme::SIZE_SMALL * zoom.clamp(0.7, 1.5))
}

/// Points along the wire from `a` (an output) to `b` (an input).
fn wire(a: Pos2, b: Pos2, zoom: f32) -> Vec<Pos2> {
    let reach = ((b.x - a.x).abs() * 0.5).max(48.0 * zoom);
    let (c1, c2) = (a + vec2(reach, 0.0), b - vec2(reach, 0.0));
    (0..=24)
        .map(|step| {
            let t = step as f32 / 24.0;
            let u = 1.0 - t;
            let x =
                u * u * u * a.x + 3.0 * u * u * t * c1.x + 3.0 * u * t * t * c2.x + t * t * t * b.x;
            let y =
                u * u * u * a.y + 3.0 * u * u * t * c1.y + 3.0 * u * t * t * c2.y + t * t * t * b.y;
            pos2(x, y)
        })
        .collect()
}

fn distance_to_polyline(points: &[Pos2], p: Pos2) -> f32 {
    points
        .windows(2)
        .map(|pair| {
            let (a, b) = (pair[0], pair[1]);
            let ab = b - a;
            let t = if ab.length_sq() > 0.0 {
                ((p - a).dot(ab) / ab.length_sq()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (a + ab * t).distance(p)
        })
        .fold(f32::INFINITY, f32::min)
}

/// One pin, for hit testing while a wire is held.
struct PinInfo {
    endpoint: Endpoint,
    output: bool,
    pos: Pos2,
}

#[derive(Default)]
struct MenuActions {
    delete: Option<NodeId>,
    disconnect: Option<NodeId>,
}

impl Canvas {
    pub fn request_fit(&mut self) {
        self.fit = true;
    }

    pub fn reset(&mut self) {
        self.selected.clear();
        self.held = None;
        self.feedback = None;
    }

    pub fn has_selection(&self) -> bool {
        !self.selected.is_empty()
    }

    pub fn selection(&self) -> Vec<NodeId> {
        self.selected.clone()
    }

    /// Drop selection and held wires that point at nodes no longer in the graph.
    pub fn forget_missing(&mut self, graph: &MaterialGraph) {
        self.selected.retain(|id| graph.node(*id).is_some());
        self.held = None;
    }

    fn say(&mut self, message: impl Into<String>) {
        self.feedback = Some((message.into(), Instant::now()));
    }

    fn fit_view(&mut self, rect: Rect, graph: &MaterialGraph) {
        let mut bounds: Option<Rect> = None;
        for node in &graph.nodes {
            let node_rect =
                Rect::from_min_size(pos2(node.position[0], node.position[1]), node_size(node));
            bounds = Some(bounds.map_or(node_rect, |b| b.union(node_rect)));
        }
        let Some(bounds) = bounds else {
            return;
        };
        let margin = 48.0;
        // Keep clear of the message strip along the bottom.
        let usable = vec2(rect.width(), rect.height() - 84.0);
        let zoom = ((usable.x - margin) / bounds.width())
            .min((usable.y - margin) / bounds.height())
            .clamp(MIN_ZOOM, 1.0);
        self.zoom = zoom;
        self.pan = usable * 0.5 - bounds.center().to_vec2() * zoom;
    }

    /// Draw the canvas into `rect` and apply the user's edits to `graph`.
    pub fn show(
        &mut self,
        parent: &mut Ui,
        rect: Rect,
        graph: &mut MaterialGraph,
        diagnostics: &Diagnostics,
    ) {
        if self.fit {
            self.fit = false;
            self.fit_view(rect, graph);
        }
        let mut ui = parent.new_child(UiBuilder::new().max_rect(rect));
        ui.set_clip_rect(rect.intersect(parent.clip_rect()));
        let painter = ui.painter().clone();
        let canvas_id = ui.id();

        painter.rect_filled(rect, theme::RADIUS, theme::CHROME);
        self.paint_grid(&painter, rect);

        let background = ui.interact(rect, canvas_id.with("background"), Sense::click_and_drag());
        let pointer = ui.input(|input| input.pointer.hover_pos());
        let pointer_inside = pointer.is_some_and(|p| rect.contains(p));
        self.navigate(&ui, rect, &background, pointer_inside);
        let origin = rect.min + self.pan;
        let zoom = self.zoom;
        if background.secondary_clicked()
            && let Some(at) = background.interact_pointer_pos()
        {
            self.menu_at = (at - origin) / zoom;
            self.search.clear();
            self.focus_search = true;
        }

        // Selected nodes draw (and receive clicks) last, on top.
        let ids: Vec<NodeId> = graph.nodes.iter().map(|node| node.id).collect();
        let mut order: Vec<NodeId> = ids
            .iter()
            .copied()
            .filter(|id| !self.selected.contains(id))
            .collect();
        order.extend(ids.iter().copied().filter(|id| self.selected.contains(id)));

        // Node bodies take clicks and drags; widgets and pins come later and win.
        let mut bodies = HashMap::new();
        for &id in &order {
            let Some(node) = graph.node(id) else {
                continue;
            };
            let geometry = Geometry::new(node, origin, zoom);
            bodies.insert(
                id,
                ui.interact(
                    geometry.rect,
                    canvas_id.with(("node", id)),
                    Sense::click_and_drag(),
                ),
            );
        }
        let mut menu = MenuActions::default();
        for &id in &order {
            let body = &bodies[&id];
            if body.drag_started_by(egui::PointerButton::Primary) && !self.selected.contains(&id) {
                if !ui.input(|input| input.modifiers.shift) {
                    self.selected.clear();
                }
                self.selected.push(id);
            }
            if body.dragged_by(egui::PointerButton::Primary) {
                let delta = body.drag_delta() / zoom;
                for selected in self.selected.clone() {
                    if let Some(node) = graph.node_mut(selected) {
                        node.position[0] += delta.x;
                        node.position[1] += delta.y;
                    }
                }
            }
            if body.clicked_by(egui::PointerButton::Primary) {
                if ui.input(|input| input.modifiers.shift) {
                    if let Some(at) = self.selected.iter().position(|s| *s == id) {
                        self.selected.remove(at);
                    } else {
                        self.selected.push(id);
                    }
                } else {
                    self.selected = vec![id];
                }
            }
            if body.secondary_clicked() && !self.selected.contains(&id) {
                self.selected = vec![id];
            }
            let is_output = graph
                .node(id)
                .is_some_and(|node| node.kind == NodeKind::Output);
            body.context_menu(|ui| {
                if ui
                    .add_enabled(!is_output, egui::Button::new("Delete node"))
                    .clicked()
                {
                    menu.delete = Some(id);
                }
                if ui.button("Disconnect all wires").clicked() {
                    menu.disconnect = Some(id);
                }
            });
        }

        // Geometry after this frame's moves.
        let geometry: HashMap<NodeId, Geometry> = graph
            .nodes
            .iter()
            .map(|node| (node.id, Geometry::new(node, origin, zoom)))
            .collect();
        let types = output_types(graph);
        let output_type = |graph: &MaterialGraph, endpoint: &Endpoint| -> Option<PinType> {
            let node = graph.node(endpoint.node)?;
            let index = node.kind.output_index(&endpoint.pin)?;
            match node.kind.outputs()[index].kind {
                PinKind::Fixed(ty) => Some(ty),
                PinKind::Generic => types.get(&(endpoint.node, index)).copied(),
            }
        };
        let mut pins = Vec::new();
        for node in &graph.nodes {
            let geo = &geometry[&node.id];
            for (index, spec) in node.kind.outputs().iter().enumerate() {
                pins.push(PinInfo {
                    endpoint: Endpoint::new(node.id, spec.id),
                    output: true,
                    pos: geo.output_pin(index),
                });
            }
            for (index, spec) in node.kind.inputs().iter().enumerate() {
                pins.push(PinInfo {
                    endpoint: Endpoint::new(node.id, spec.id),
                    output: false,
                    pos: geo.input_pin(index),
                });
            }
        }
        let pin_pos = |endpoint: &Endpoint, output: bool| -> Option<Pos2> {
            pins.iter()
                .find(|pin| pin.output == output && &pin.endpoint == endpoint)
                .map(|pin| pin.pos)
        };

        // Wires, under the nodes.
        let over_node = bodies.values().any(|body| body.hovered());
        let mut hovered_link = None;
        let wires: Vec<(usize, Vec<Pos2>, Color32)> = graph
            .links
            .iter()
            .enumerate()
            .filter_map(|(index, link)| {
                let a = pin_pos(&link.from, true)?;
                let b = pin_pos(&link.to, false)?;
                let ty = output_type(graph, &link.from);
                Some((index, wire(a, b, zoom), pin_color(ty)))
            })
            .collect();
        if let Some(p) = pointer
            && pointer_inside
            && !over_node
            && self.held.is_none()
        {
            hovered_link = wires
                .iter()
                .map(|(index, points, _)| (*index, distance_to_polyline(points, p)))
                .filter(|(_, distance)| *distance < 7.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(index, _)| index);
        }
        for (index, points, color) in &wires {
            let hot = hovered_link == Some(*index);
            let width = if hot { 3.5 } else { 2.0 } * zoom.clamp(0.8, 1.3);
            painter.add(Shape::line(
                points.clone(),
                Stroke::new(width, if hot { theme::ERROR } else { *color }),
            ));
        }
        if hovered_link.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            if let Some(p) = pointer {
                painter.text(
                    p + vec2(14.0, 14.0),
                    Align2::LEFT_TOP,
                    "Click to disconnect",
                    font(1.0),
                    theme::TEXT,
                );
            }
        }
        if background.clicked_by(egui::PointerButton::Primary) {
            if let Some(index) = hovered_link {
                let to = graph.links[index].to.clone();
                graph.disconnect(&to);
            } else {
                self.selected.clear();
            }
        }

        // Nodes.
        let mut started: Option<Held> = None;
        let mut clicked_pin: Option<(Endpoint, bool)> = None;
        for (position, &id) in order.iter().enumerate() {
            let covers: Vec<Rect> = order[position + 1..]
                .iter()
                .filter_map(|later| geometry.get(later).map(|geo| geo.rect))
                .collect();
            let covered = pointer.is_some_and(|p| covers.iter().any(|r| r.contains(p)));
            let error = diagnostics.node_errors.get(&id);
            let selected = self.selected.contains(&id);
            let Some(index) = graph.nodes.iter().position(|node| node.id == id) else {
                continue;
            };
            let geo = &geometry[&id];
            self.paint_node_frame(
                &painter,
                &graph.nodes[index],
                geo,
                selected,
                error.is_some(),
            );
            if let (Some(message), Some(body)) = (error, bodies.get(&id)) {
                body.clone()
                    .on_hover_text(egui::RichText::new(message).color(theme::ERROR));
            }
            // Parameter rows.
            if zoom >= EDITOR_ZOOM {
                let node = &mut graph.nodes[index];
                param_editors(&mut ui, canvas_id, node, geo, covered);
            }
            // Outputs.
            let node = &graph.nodes[index];
            for (slot, spec) in node.kind.outputs().iter().enumerate() {
                let row = geo.output_row(slot);
                let endpoint = Endpoint::new(id, spec.id);
                let ty = output_type(graph, &endpoint);
                painter.text(
                    pos2(row.right() - 12.0 * zoom, row.center().y),
                    Align2::RIGHT_CENTER,
                    spec.label,
                    font(zoom),
                    theme::TEXT,
                );
                let linked = graph.links.iter().any(|link| link.from == endpoint);
                let response = pin_widget(
                    &mut ui,
                    &painter,
                    canvas_id.with(("pin", id, true, spec.id)),
                    geo.output_pin(slot),
                    zoom,
                    pin_color(ty),
                    linked,
                );
                response.clone().on_hover_text(format!(
                    "{} output: {}",
                    spec.label,
                    ty.map_or("generic", PinType::label)
                ));
                if response.drag_started_by(egui::PointerButton::Primary) {
                    started = Some(Held::Output(endpoint.clone()));
                } else if response.clicked_by(egui::PointerButton::Primary) {
                    clicked_pin = Some((endpoint, true));
                }
            }
            // Inputs.
            let specs = graph.nodes[index].kind.inputs();
            let is_output_node = graph.nodes[index].kind == NodeKind::Output;
            for (slot, spec) in specs.iter().enumerate() {
                let row = geo.input_row(slot);
                let endpoint = Endpoint::new(id, spec.id);
                let link_from = graph.link_into(&endpoint).map(|link| link.from.clone());
                let linked = link_from.is_some();
                let ty = match (spec.kind, &link_from) {
                    (PinKind::Fixed(ty), _) => Some(ty),
                    (PinKind::Generic, Some(from)) => output_type(graph, from),
                    (PinKind::Generic, None) => None,
                };
                painter.text(
                    pos2(row.left() + 12.0 * zoom, row.center().y),
                    Align2::LEFT_CENTER,
                    spec.label,
                    font(zoom),
                    theme::TEXT_MUTED,
                );
                if !linked {
                    let editor_rect = Rect::from_min_max(
                        pos2(row.left() + (12.0 + LABEL_WIDTH) * zoom, row.top() + 2.0),
                        pos2(row.right() - 8.0 * zoom, row.bottom() - 2.0),
                    );
                    match (spec.default, spec.editor) {
                        (InputDefault::Value(_), editor) if editor != ValueEditor::None => {
                            if zoom >= EDITOR_ZOOM {
                                let node = &mut graph.nodes[index];
                                input_editor(
                                    &mut ui,
                                    node,
                                    slot,
                                    editor_rect,
                                    covered,
                                    is_output_node,
                                    zoom,
                                );
                            }
                        }
                        (default, _) => {
                            let (hint, color) = match default {
                                InputDefault::Uv => ("mesh UV", theme::TEXT_FAINT),
                                InputDefault::WorldNormal => ("world normal", theme::TEXT_FAINT),
                                InputDefault::FlatNormal => ("flat", theme::TEXT_FAINT),
                                InputDefault::Required => ("required", theme::WARNING),
                                InputDefault::Value(_) => ("", theme::TEXT_FAINT),
                            };
                            painter.text(
                                pos2(row.right() - 10.0 * zoom, row.center().y),
                                Align2::RIGHT_CENTER,
                                hint,
                                font(zoom),
                                color,
                            );
                        }
                    }
                }
                let response = pin_widget(
                    &mut ui,
                    &painter,
                    canvas_id.with(("pin", id, false, spec.id)),
                    geo.input_pin(slot),
                    zoom,
                    pin_color(ty),
                    linked,
                );
                response.clone().on_hover_text(format!(
                    "{} input: {}{}",
                    spec.label,
                    match spec.kind {
                        PinKind::Fixed(ty) => ty.label(),
                        PinKind::Generic => "float or vector",
                    },
                    if linked { " (click to disconnect)" } else { "" }
                ));
                if response.drag_started_by(egui::PointerButton::Primary) {
                    started = Some(match link_from {
                        // Pick the wire up to move it; dropping it nowhere disconnects it.
                        Some(from) => {
                            graph.disconnect(&endpoint);
                            Held::Output(from)
                        }
                        None => Held::Input(endpoint),
                    });
                } else if response.clicked_by(egui::PointerButton::Primary) {
                    clicked_pin = Some((endpoint, false));
                }
            }
        }
        if let Some((endpoint, output)) = clicked_pin {
            if output {
                graph.links.retain(|link| link.from != endpoint);
            } else {
                graph.disconnect(&endpoint);
            }
        }
        if started.is_some() {
            self.held = started;
        }

        self.wiring(&ui, &painter, graph, &pins, pointer, zoom);

        // Menus and actions chosen in them.
        if let Some(id) = menu.delete {
            graph.remove_node(id);
            self.selected.retain(|selected| *selected != id);
        }
        if let Some(id) = menu.disconnect {
            graph
                .links
                .retain(|link| link.from.node != id && link.to.node != id);
        }
        self.add_menu(&background, graph);

        self.paint_strip(&painter, rect, diagnostics);
        if self
            .feedback
            .as_ref()
            .is_some_and(|(_, at)| at.elapsed() > FEEDBACK)
        {
            self.feedback = None;
        }
        if self.feedback.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
        painter.rect_stroke(
            rect,
            theme::RADIUS,
            Stroke::new(1.0_f32, theme::LINE_STRONG),
            StrokeKind::Inside,
        );
    }

    fn paint_grid(&self, painter: &egui::Painter, rect: Rect) {
        let step = GRID * self.zoom;
        if step < 8.0 {
            return;
        }
        let origin = rect.min + self.pan;
        let stroke = Stroke::new(1.0_f32, theme::PANEL);
        let mut x = origin.x - ((origin.x - rect.left()) / step).ceil() * step;
        while x < rect.right() {
            painter.vline(x, rect.y_range(), stroke);
            x += step;
        }
        let mut y = origin.y - ((origin.y - rect.top()) / step).ceil() * step;
        while y < rect.bottom() {
            painter.hline(rect.x_range(), y, stroke);
            y += step;
        }
    }

    /// Pan with a background drag or the middle button; zoom with the wheel.
    fn navigate(&mut self, ui: &Ui, rect: Rect, background: &egui::Response, pointer_inside: bool) {
        if background.dragged_by(egui::PointerButton::Primary) && self.held.is_none() {
            self.pan += background.drag_delta();
        }
        if !pointer_inside {
            return;
        }
        let (middle, delta, scroll, pinch) = ui.input(|input| {
            (
                input.pointer.middle_down(),
                input.pointer.delta(),
                input.smooth_scroll_delta.y,
                input.zoom_delta(),
            )
        });
        if middle {
            self.pan += delta;
        }
        let factor = (scroll * 0.0015).exp() * pinch;
        if (factor - 1.0).abs() > f32::EPSILON
            && let Some(p) = ui.input(|input| input.pointer.hover_pos())
        {
            let zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            let anchor = p - rect.min;
            self.pan = anchor - (anchor - self.pan) * (zoom / self.zoom);
            self.zoom = zoom;
        }
    }

    fn paint_node_frame(
        &self,
        painter: &egui::Painter,
        node: &Node,
        geo: &Geometry,
        selected: bool,
        error: bool,
    ) {
        let zoom = self.zoom;
        let radius = (theme::RADIUS as f32 * zoom).max(2.0);
        painter.rect_filled(
            geo.rect.translate(vec2(2.0, 3.0) * zoom),
            radius,
            Color32::from_black_alpha(80),
        );
        painter.rect_filled(geo.rect, radius, theme::PANEL);
        let header_fill = if node.kind == NodeKind::Output {
            theme::SELECTED
        } else {
            theme::HOVER
        };
        painter.rect_filled(geo.header(), radius, header_fill);
        painter.text(
            geo.header().left_center() + vec2(8.0 * zoom, 0.0),
            Align2::LEFT_CENTER,
            node.kind.title(),
            FontId::proportional(theme::SIZE_BODY * zoom.clamp(0.7, 1.5)),
            theme::TEXT,
        );
        if error {
            painter.text(
                geo.header().right_center() - vec2(8.0 * zoom, 0.0),
                Align2::RIGHT_CENTER,
                "!",
                FontId::proportional(theme::SIZE_BODY * zoom.clamp(0.7, 1.5)),
                theme::ERROR,
            );
        }
        let stroke = if error {
            Stroke::new(2.0_f32, theme::ERROR)
        } else if selected {
            Stroke::new(2.0_f32, theme::ACCENT)
        } else {
            Stroke::new(1.0_f32, theme::LINE_STRONG)
        };
        painter.rect_stroke(geo.rect, radius, stroke, StrokeKind::Inside);
    }

    /// The wire being dragged: draw it, show whether it may land, and connect on release.
    fn wiring(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        graph: &mut MaterialGraph,
        pins: &[PinInfo],
        pointer: Option<Pos2>,
        zoom: f32,
    ) {
        let Some(held) = self.held.clone() else {
            return;
        };
        let (fixed_pos, fixed_is_output) = match &held {
            Held::Output(endpoint) => (
                pins.iter()
                    .find(|pin| pin.output && &pin.endpoint == endpoint)
                    .map(|pin| pin.pos),
                true,
            ),
            Held::Input(endpoint) => (
                pins.iter()
                    .find(|pin| !pin.output && &pin.endpoint == endpoint)
                    .map(|pin| pin.pos),
                false,
            ),
        };
        let (Some(fixed_pos), Some(pointer)) = (fixed_pos, pointer) else {
            if !ui.input(|input| input.pointer.primary_down()) {
                self.held = None;
            }
            return;
        };
        // The nearest pin of the opposite kind within reach.
        let target = pins
            .iter()
            .filter(|pin| pin.output != fixed_is_output)
            .map(|pin| (pin, pin.pos.distance(pointer)))
            .filter(|(_, distance)| *distance < 16.0 * zoom.max(0.8))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pin, _)| pin);
        let verdict = target.map(|pin| {
            let (from, to) = match &held {
                Held::Output(from) => (from.clone(), pin.endpoint.clone()),
                Held::Input(to) => (pin.endpoint.clone(), to.clone()),
            };
            (graph.can_connect(&from, &to), from, to, pin.pos)
        });
        let color = match &verdict {
            Some((Ok(()), ..)) => theme::ACCENT,
            Some((Err(_), ..)) => theme::ERROR,
            None => theme::TEXT_MUTED,
        };
        let end = verdict.as_ref().map_or(pointer, |(_, _, _, pos)| *pos);
        let points = if fixed_is_output {
            wire(fixed_pos, end, zoom)
        } else {
            wire(end, fixed_pos, zoom)
        };
        painter.add(Shape::line(points, Stroke::new(2.5_f32, color)));
        if let Some((result, _, _, pos)) = &verdict {
            painter.circle_stroke(*pos, 9.0 * zoom.max(0.8), Stroke::new(2.0_f32, color));
            if let Err(message) = result {
                painter.text(
                    pointer + vec2(14.0, 14.0),
                    Align2::LEFT_TOP,
                    message,
                    font(1.0),
                    theme::ERROR,
                );
            }
        }
        if !ui.input(|input| input.pointer.primary_down()) {
            self.held = None;
            if let Some((result, from, to, _)) = verdict {
                match result {
                    Ok(()) => {
                        if let Err(message) = graph.connect(from, to) {
                            self.say(message);
                        }
                    }
                    Err(message) => self.say(message),
                }
            }
        } else {
            ui.ctx().request_repaint();
        }
    }

    /// Right-click menu on the background: search, or browse by category.
    fn add_menu(&mut self, background: &egui::Response, graph: &mut MaterialGraph) {
        let mut chosen = None;
        let search = &mut self.search;
        let focus = &mut self.focus_search;
        background.context_menu(|ui| {
            ui.set_min_width(190.0);
            let field = ui.add(
                egui::TextEdit::singleline(search)
                    .hint_text("Search nodes...")
                    .desired_width(180.0),
            );
            if std::mem::take(focus) {
                field.request_focus();
            }
            let query = search.trim().to_lowercase();
            if query.is_empty() {
                let mut categories: Vec<&str> = Vec::new();
                for template in TEMPLATES {
                    if !categories.contains(&template.category) {
                        categories.push(template.category);
                    }
                }
                for category in categories {
                    ui.menu_button(category, |ui| {
                        for (index, template) in TEMPLATES.iter().enumerate() {
                            if template.category == category && ui.button(template.name).clicked() {
                                chosen = Some(index);
                            }
                        }
                    });
                }
            } else {
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        let mut any = false;
                        for (index, template) in TEMPLATES.iter().enumerate() {
                            let haystack = format!(
                                "{} {} {}",
                                template.name, template.category, template.keywords
                            )
                            .to_lowercase();
                            if query.split_whitespace().all(|word| haystack.contains(word)) {
                                any = true;
                                let label = format!("{}   ({})", template.name, template.category);
                                if ui.button(label).clicked() {
                                    chosen = Some(index);
                                }
                            }
                        }
                        if !any {
                            ui.label(
                                egui::RichText::new("No matching nodes").color(theme::TEXT_FAINT),
                            );
                        }
                    });
            }
        });
        if let Some(index) = chosen {
            let kind = (TEMPLATES[index].make)();
            let id = graph.add_node(kind, [self.menu_at.x, self.menu_at.y]);
            self.selected = vec![id];
        }
    }

    fn paint_strip(&self, painter: &egui::Painter, rect: Rect, diagnostics: &Diagnostics) {
        let mut lines: Vec<(bool, String)> = Vec::new();
        if let Some((message, _)) = &self.feedback {
            lines.push((true, message.clone()));
        }
        lines.extend(diagnostics.lines.iter().take(MAX_STRIP_LINES).cloned());
        let more = diagnostics.lines.len().saturating_sub(MAX_STRIP_LINES);
        if more > 0 {
            lines.push((false, format!("...and {more} more")));
        }
        if lines.is_empty() {
            return;
        }
        let line_height = 16.0;
        let height = lines.len() as f32 * line_height + 8.0;
        let strip = Rect::from_min_max(pos2(rect.left(), rect.bottom() - height), rect.max);
        painter.rect_filled(strip, 0.0, Color32::from_rgba_unmultiplied(19, 20, 23, 226));
        painter.hline(
            strip.x_range(),
            strip.top(),
            Stroke::new(1.0_f32, theme::LINE_STRONG),
        );
        for (index, (error, text)) in lines.iter().enumerate() {
            let color = if *error { theme::ERROR } else { theme::WARNING };
            painter.text(
                pos2(
                    strip.left() + 8.0,
                    strip.top() + 4.0 + line_height * (index as f32 + 0.5),
                ),
                Align2::LEFT_CENTER,
                text,
                theme::small(),
                color,
            );
        }
    }
}

/// Draw one pin and return its interaction response.
fn pin_widget(
    ui: &mut Ui,
    painter: &egui::Painter,
    id: egui::Id,
    pos: Pos2,
    zoom: f32,
    color: Color32,
    linked: bool,
) -> egui::Response {
    let hit = Rect::from_center_size(pos, Vec2::splat(18.0 * zoom.max(0.8)));
    let response = ui.interact(hit, id, Sense::click_and_drag());
    let radius = 5.0 * zoom.clamp(0.7, 1.3) + if response.hovered() { 1.5 } else { 0.0 };
    if linked {
        painter.circle_filled(pos, radius, color);
    } else {
        painter.circle(pos, radius, theme::PANEL, Stroke::new(1.8_f32, color));
    }
    response
}

/// A compact child ui for an inline editor.
fn editor_ui<R>(
    ui: &mut Ui,
    zoom: f32,
    id: impl std::hash::Hash,
    rect: Rect,
    disabled: bool,
    add: impl FnOnce(&mut Ui) -> R,
) -> R {
    ui.scope_builder(
        UiBuilder::new()
            .id_salt(id)
            .max_rect(rect)
            .layout(Layout::left_to_right(Align::Center)),
        |ui| {
            // Widgets zoom with the canvas: scale fonts and spacing.
            let style = ui.style_mut();
            for font in style.text_styles.values_mut() {
                font.size *= zoom;
            }
            style.spacing.item_spacing = vec2(3.0, 0.0) * zoom;
            style.spacing.interact_size = vec2(28.0 * zoom, rect.height().max(10.0));
            style.spacing.button_padding = vec2(3.0, 1.0) * zoom;
            style.spacing.icon_width *= zoom;
            style.spacing.icon_width_inner *= zoom;
            style.spacing.slider_rail_height *= zoom;
            if disabled {
                ui.disable();
            }
            add(ui)
        },
    )
    .inner
}

fn drag(ui: &mut Ui, value: &mut f32) -> bool {
    ui.add(egui::DragValue::new(value).speed(0.01).max_decimals(3))
        .changed()
}

/// A color button that edits linear RGB. The value only changes when the user edits it.
fn linear_color(ui: &mut Ui, rgb: &mut [f32; 3]) -> bool {
    let mut shown = Color32::from(egui::Rgba::from_rgb(rgb[0], rgb[1], rgb[2]));
    if egui::color_picker::color_edit_button_srgba(
        ui,
        &mut shown,
        egui::color_picker::Alpha::Opaque,
    )
    .changed()
    {
        let linear = egui::Rgba::from(shown);
        *rgb = [linear.r(), linear.g(), linear.b()];
        true
    } else {
        false
    }
}

/// The editable parameters of a node (constants, texture path, sampling mode, UV).
fn param_editors(ui: &mut Ui, canvas: egui::Id, node: &mut Node, geo: &Geometry, covered: bool) {
    let id = node.id;
    let pad = 8.0 * geo.zoom;
    let area = |row: Rect| {
        Rect::from_min_max(
            pos2(row.left() + pad, row.top() + 2.0),
            pos2(row.right() - pad, row.bottom() - 2.0),
        )
    };
    let key = |part: &'static str| (canvas, "param", id, part);
    match &mut node.kind {
        NodeKind::Float { value } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    ui.add(egui::DragValue::new(value).speed(0.01).max_decimals(4));
                },
            );
        }
        NodeKind::Vector2 { value } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    value.iter_mut().for_each(|v| {
                        drag(ui, v);
                    });
                },
            );
        }
        NodeKind::Vector3 { value } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    value.iter_mut().for_each(|v| {
                        drag(ui, v);
                    });
                },
            );
        }
        NodeKind::Vector4 { value } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    value.iter_mut().for_each(|v| {
                        drag(ui, v);
                    });
                },
            );
        }
        NodeKind::Color { value } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    let mut rgb = [value[0], value[1], value[2]];
                    if linear_color(ui, &mut rgb) {
                        value[..3].copy_from_slice(&rgb);
                    }
                    ui.label(
                        egui::RichText::new("A")
                            .font(theme::small())
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::DragValue::new(&mut value[3])
                            .speed(0.01)
                            .range(0.0..=1.0)
                            .max_decimals(3),
                    );
                },
            );
        }
        NodeKind::Texture { path } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    ui.add(
                        egui::TextEdit::singleline(path)
                            .hint_text("textures/name.png")
                            .desired_width(f32::INFINITY),
                    );
                },
            );
        }
        NodeKind::TextureSample { mode } | NodeKind::Triplanar { mode } => {
            editor_ui(
                ui,
                geo.zoom,
                key("v"),
                area(geo.param_row(0)),
                covered,
                |ui| {
                    egui::ComboBox::from_id_salt((canvas, "mode", id))
                        .selected_text(mode.label())
                        .width(ui.available_width() - 6.0)
                        .show_ui(ui, |ui| {
                            for option in SampleMode::ALL {
                                ui.selectable_value(mode, option, option.label());
                            }
                        });
                },
            );
        }
        NodeKind::Uv { tiling, offset } => {
            for (row, (label, value)) in [("Tiling", tiling), ("Offset", offset)]
                .into_iter()
                .enumerate()
            {
                editor_ui(
                    ui,
                    geo.zoom,
                    key(label),
                    area(geo.param_row(row)),
                    covered,
                    |ui| {
                        ui.add_sized(
                            [LABEL_WIDTH * geo.zoom - 8.0, 16.0 * geo.zoom],
                            egui::Label::new(
                                egui::RichText::new(label)
                                    .size(theme::SIZE_SMALL * geo.zoom)
                                    .color(theme::TEXT_MUTED),
                            ),
                        );
                        value.iter_mut().for_each(|v| {
                            drag(ui, v);
                        });
                    },
                );
            }
        }
        _ => {}
    }
}

/// The inline editor of an unconnected input.
fn input_editor(
    ui: &mut Ui,
    node: &mut Node,
    slot: usize,
    rect: Rect,
    covered: bool,
    slider: bool,
    zoom: f32,
) {
    let Some(spec) = node.kind.inputs().get(slot).copied() else {
        return;
    };
    let Some(current) = node.input_value(slot) else {
        return;
    };
    let mut next = current;
    let id = ("input", node.id, spec.id);
    editor_ui(ui, zoom, id, rect, covered, |ui| match spec.editor {
        ValueEditor::Color => {
            let mut rgb = [current[0], current[1], current[2]];
            if linear_color(ui, &mut rgb) {
                next = [rgb[0], rgb[1], rgb[2], current[3]];
            }
        }
        ValueEditor::Number => {
            let mut value = current[0];
            let changed = if slider {
                ui.spacing_mut().slider_width = (ui.available_width() - 46.0).max(30.0);
                ui.add(egui::Slider::new(&mut value, 0.0..=1.0).max_decimals(3))
                    .changed()
            } else {
                drag(ui, &mut value)
            };
            if changed {
                // Floats splat, so every component follows.
                next = [value; 4];
            }
        }
        ValueEditor::None => {}
    });
    if next != current {
        node.values.insert(spec.id.to_string(), next);
    }
}

/// Arrange nodes in columns by their distance to the output, keeping each column's order.
pub fn auto_layout(graph: &mut MaterialGraph) {
    fn depth(graph: &MaterialGraph, id: NodeId, seen: &mut Vec<NodeId>) -> usize {
        if seen.contains(&id) {
            return 0;
        }
        seen.push(id);
        let deepest = graph
            .links
            .iter()
            .filter(|link| link.from.node == id)
            .map(|link| 1 + depth(graph, link.to.node, seen))
            .max();
        seen.pop();
        deepest.unwrap_or(0)
    }
    let output = graph.output_node();
    let mut columns: Vec<Vec<(f32, NodeId)>> = Vec::new();
    for node in &graph.nodes {
        let mut column = depth(graph, node.id, &mut Vec::new());
        if column == 0 && Some(node.id) != output {
            column = 1;
        }
        if columns.len() <= column {
            columns.resize_with(column + 1, Vec::new);
        }
        columns[column].push((node.position[1], node.id));
    }
    let gap = 28.0;
    let width = NODE_WIDTH + 64.0;
    for (column, nodes) in columns.iter_mut().enumerate() {
        nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let heights: Vec<f32> = nodes
            .iter()
            .map(|(_, id)| graph.node(*id).map_or(0.0, |node| node_size(node).y))
            .collect();
        let total = heights.iter().sum::<f32>() + gap * nodes.len().saturating_sub(1) as f32;
        let mut y = -total * 0.5;
        for ((_, id), height) in nodes.iter().zip(heights) {
            if let Some(node) = graph.node_mut(*id) {
                node.position = [-(column as f32) * width, y];
            }
            y += height + gap;
        }
    }
}
