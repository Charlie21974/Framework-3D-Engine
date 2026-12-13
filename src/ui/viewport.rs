//! The viewport panel: the rendered scene image plus editor overlays painted on top of it,
//! a ground grid, selection bounds and a stats readout.

use std::collections::HashMap;

use eframe::egui::{
    self, Align2, Color32, Painter, Pos2, Rect, Response, RichText, Sense, Stroke, TextureId, Ui,
    WidgetInfo, WidgetType, pos2, vec2,
};
use glam::{Mat4, Vec3, Vec4};

use super::{profiler::grouped, theme};
use crate::{
    camera::Camera,
    geometry::{Geometry, MeshKind},
    performance::Metrics,
    runtime::PlayState,
    scene::Scene,
};

const GRID_SEGMENTS: usize = 10;
const GRID_MAX_LINES: i32 = 80;
const AXIS_X: Color32 = Color32::from_rgb(196, 98, 92);
const AXIS_Z: Color32 = Color32::from_rgb(98, 132, 200);

pub struct Overlay {
    pub grid: bool,
    pub bounds: bool,
    pub stats: bool,
    /// Local-space bounds per mesh, filled on first use.
    bounds_cache: HashMap<MeshKind, Option<(Vec3, Vec3)>>,
}

impl Default for Overlay {
    fn default() -> Self {
        Self {
            grid: true,
            bounds: true,
            stats: false,
            bounds_cache: HashMap::new(),
        }
    }
}

pub struct Frame<'a> {
    pub texture: TextureId,
    pub camera: &'a Camera,
    pub scene: &'a Scene,
    pub geometry: &'a Geometry,
    pub selected: Option<u32>,
    pub metrics: &'a Metrics<'a>,
    pub play_state: PlayState,
}

impl Overlay {
    /// Imported meshes are replaced along with the scene.
    pub fn reset(&mut self) {
        self.bounds_cache.clear();
    }

    pub fn ui(&mut self, ui: &mut Ui, frame: Frame<'_>) -> Response {
        ui.horizontal(|ui| {
            ui.set_height(22.0);
            ui.spacing_mut().item_spacing.x = theme::SPACE_XS;
            ui.label(RichText::new("Perspective").color(theme::TEXT_MUTED));
            ui.separator();
            ui.toggle_value(&mut self.grid, "Grid")
                .on_hover_text("Ground grid on the Y = 0 plane");
            ui.toggle_value(&mut self.bounds, "Bounds")
                .on_hover_text("Outline the selection's bounds");
            ui.toggle_value(&mut self.stats, "Stats")
                .on_hover_text("Frame time and renderer counters");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (text, color) = match frame.play_state {
                    PlayState::Editing => ("Editing", theme::TEXT_FAINT),
                    PlayState::Playing => ("Playing", theme::ACCENT),
                    PlayState::Paused => ("Paused", theme::WARNING),
                };
                ui.label(RichText::new(text).font(theme::small()).color(color));
            });
        });
        ui.add_space(2.0);
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        response.widget_info(|| WidgetInfo::labeled(WidgetType::Other, true, "3D scene viewport"));
        let painter = ui.painter_at(rect);
        painter.image(
            frame.texture,
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        if rect.width() < 2.0 || rect.height() < 2.0 {
            return response;
        }
        let projector = Projector::new(frame.camera, rect);
        if self.grid {
            paint_grid(&painter, &projector, frame.camera);
        }
        if self.bounds
            && let Some(selected) = frame.selected
        {
            let shape = self.selection_shape(frame.scene, frame.geometry, selected);
            let locked = frame.scene.is_locked(selected);
            paint_selection(&painter, &projector, shape, locked);
        }
        if self.stats {
            paint_stats(&painter, rect, frame.metrics);
        }
        if rect.width() >= 360.0 && rect.height() >= 120.0 {
            caption(
                &painter,
                rect.left_bottom() + vec2(10.0, -10.0),
                "RMB orbit  ·  RMB+WASD/QE fly (wheel: speed)  ·  MMB pan  ·  Wheel zoom  ·  F frame",
            );
        }
        response
    }

    fn mesh_bounds(&mut self, geometry: &Geometry, kind: MeshKind) -> Option<(Vec3, Vec3)> {
        *self.bounds_cache.entry(kind).or_insert_with(|| {
            let mesh = geometry.mesh(kind)?;
            let mut lower = Vec3::splat(f32::INFINITY);
            let mut upper = Vec3::splat(f32::NEG_INFINITY);
            for vertex in &mesh.vertices {
                let point = Vec3::from_array(vertex.position);
                lower = lower.min(point);
                upper = upper.max(point);
            }
            lower.is_finite().then_some((lower, upper))
        })
    }

    fn selection_shape(&mut self, scene: &Scene, geometry: &Geometry, selected: u32) -> Shape3 {
        let members = scene.subtree(selected);
        let mut boxes = Vec::new();
        for &id in &members {
            let Some(entity) = scene.entity(id) else {
                continue;
            };
            if !scene.is_visible(id) {
                continue;
            }
            if let Some(bounds) = entity
                .mesh
                .and_then(|kind| self.mesh_bounds(geometry, kind))
            {
                boxes.push((scene.world_matrix(id), bounds));
            }
        }
        match boxes.as_slice() {
            [] => Shape3::Point(scene.world_matrix(selected).transform_point3(Vec3::ZERO)),
            [(matrix, bounds)] if members.len() == 1 => Shape3::Box(*matrix, *bounds),
            _ => {
                let mut lower = Vec3::splat(f32::INFINITY);
                let mut upper = Vec3::splat(f32::NEG_INFINITY);
                for (matrix, bounds) in &boxes {
                    for corner in corners(*bounds) {
                        let point = matrix.transform_point3(corner);
                        lower = lower.min(point);
                        upper = upper.max(point);
                    }
                }
                Shape3::Box(Mat4::IDENTITY, (lower, upper))
            }
        }
    }
}

#[derive(Debug, PartialEq)]
enum Shape3 {
    /// A box in the given space.
    Box(Mat4, (Vec3, Vec3)),
    /// An empty group: just its origin.
    Point(Vec3),
}

fn corners((lower, upper): (Vec3, Vec3)) -> [Vec3; 8] {
    std::array::from_fn(|index| {
        Vec3::new(
            if index & 1 == 0 { lower.x } else { upper.x },
            if index & 2 == 0 { lower.y } else { upper.y },
            if index & 4 == 0 { lower.z } else { upper.z },
        )
    })
}

/// Projects world-space points and segments into the viewport rect.
pub struct Projector {
    view_projection: Mat4,
    rect: Rect,
}

impl Projector {
    pub fn new(camera: &Camera, rect: Rect) -> Self {
        Self {
            view_projection: camera.view_projection(rect.aspect_ratio()),
            rect,
        }
    }

    fn screen(&self, clip: Vec4) -> Pos2 {
        let ndc = clip.truncate() / clip.w;
        self.rect.min + self.rect.size() * vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)
    }

    /// The visible part of a segment, clipped against the near plane.
    pub fn segment(&self, a: Vec3, b: Vec3) -> Option<[Pos2; 2]> {
        let (mut ca, mut cb) = (
            self.view_projection * a.extend(1.0),
            self.view_projection * b.extend(1.0),
        );
        // glam's perspective_rh maps the near plane to z = 0.
        const NEAR: f32 = 1e-5;
        match (ca.z >= NEAR, cb.z >= NEAR) {
            (false, false) => return None,
            (true, false) => cb = ca + (cb - ca) * ((ca.z - NEAR) / (ca.z - cb.z)),
            (false, true) => ca = cb + (ca - cb) * ((cb.z - NEAR) / (cb.z - ca.z)),
            (true, true) => {}
        }
        if ca.w <= 0.0 || cb.w <= 0.0 || !ca.is_finite() || !cb.is_finite() {
            return None;
        }
        Some([self.screen(ca), self.screen(cb)])
    }
}

/// Grid line spacing for a camera distance: a power of ten giving roughly 10–100 visible cells.
pub fn grid_spacing(distance: f32) -> f32 {
    10_f32
        .powf((distance.max(1e-3) / 12.0).log10().round())
        .clamp(0.01, 1_000.0)
}

fn paint_grid(painter: &Painter, projector: &Projector, camera: &Camera) {
    let distance = camera.focus_distance();
    let spacing = grid_spacing(distance);
    let lines = ((distance * 2.5 / spacing).ceil() as i32).clamp(10, GRID_MAX_LINES);
    let half = lines as f32 * spacing;
    let target = camera.target();
    let center = (Vec3::new(target.x, 0.0, target.z) / spacing).round() * spacing;
    let base = Color32::from_rgb(200, 204, 214);
    for axis in [0, 2] {
        for step in -lines..=lines {
            let offset = (center[axis] / spacing).round() as i64 + i64::from(step);
            let coordinate = offset as f32 * spacing;
            let world_axis = offset == 0;
            let major = offset % 10 == 0;
            let (color, width) = match (world_axis, axis) {
                (true, 0) => (AXIS_Z, 1.4_f32),
                (true, _) => (AXIS_X, 1.4_f32),
                (false, _) if major => (base.gamma_multiply(0.20), 1.0_f32),
                (false, _) => (base.gamma_multiply(0.085), 1.0_f32),
            };
            // Lines of constant x run along z, and the reverse.
            let along = 2 - axis;
            for segment in 0..GRID_SEGMENTS {
                let t0 = segment as f32 / GRID_SEGMENTS as f32 * 2.0 - 1.0;
                let t1 = (segment + 1) as f32 / GRID_SEGMENTS as f32 * 2.0 - 1.0;
                let mut a = Vec3::ZERO;
                a[axis] = coordinate;
                let mut b = a;
                a[along] = center[along] + t0 * half;
                b[along] = center[along] + t1 * half;
                let middle = (a + b) * 0.5 - center;
                let fade = (1.0 - (middle.length() / half).powi(2)).clamp(0.0, 1.0);
                if fade <= 0.01 {
                    continue;
                }
                if let Some(points) = projector.segment(a, b) {
                    painter.line_segment(points, Stroke::new(width, color.gamma_multiply(fade)));
                }
            }
        }
    }
}

fn paint_selection(painter: &Painter, projector: &Projector, shape: Shape3, locked: bool) {
    let color = if locked {
        theme::TEXT_MUTED
    } else {
        theme::ACCENT
    };
    let under = Stroke::new(3.5_f32, Color32::from_black_alpha(120));
    let over = Stroke::new(1.4_f32, color);
    match shape {
        Shape3::Box(matrix, bounds) => {
            let points = corners(bounds).map(|corner| matrix.transform_point3(corner));
            const EDGES: [(usize, usize); 12] = [
                (0, 1),
                (2, 3),
                (4, 5),
                (6, 7),
                (0, 2),
                (1, 3),
                (4, 6),
                (5, 7),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ];
            let segments: Vec<[Pos2; 2]> = EDGES
                .iter()
                .filter_map(|(a, b)| projector.segment(points[*a], points[*b]))
                .collect();
            for segment in &segments {
                painter.line_segment(*segment, under);
            }
            for segment in &segments {
                painter.line_segment(*segment, over);
            }
        }
        Shape3::Point(point) => {
            if let Some([center, _]) = projector.segment(point, point) {
                for offset in [vec2(7.0, 0.0), vec2(0.0, 7.0)] {
                    painter.line_segment([center - offset, center + offset], under);
                    painter.line_segment([center - offset, center + offset], over);
                }
            }
        }
    }
}

fn paint_stats(painter: &Painter, rect: Rect, metrics: &Metrics<'_>) {
    let stats = metrics.rendering;
    let fps = metrics
        .fps
        .map_or_else(|| "— fps".into(), |fps| format!("{fps:.0} fps"));
    let frame = metrics
        .frame_ms
        .map_or_else(|| "—".into(), |ms| format!("{ms:.2} ms"));
    let gpu = metrics
        .gpu_ms
        .map_or_else(|| "n/a".into(), |ms| format!("{ms:.2} ms"));
    let [width, height] = stats.size;
    let lines = [
        format!("{fps}  ·  {frame}"),
        format!("GPU {gpu}"),
        format!(
            "{} draws  ·  {} tris",
            stats.draws,
            grouped(stats.triangles)
        ),
        format!("{} drawn  ·  {} culled", stats.visible, stats.culled),
        format!("{width} × {height}  ·  {}× MSAA", stats.msaa),
    ];
    let galleys: Vec<_> = lines
        .into_iter()
        .map(|line| painter.layout_no_wrap(line, theme::mono(), theme::TEXT))
        .collect();
    let width = galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 16.0;
    let height = galleys.iter().map(|g| g.size().y + 2.0).sum::<f32>() + 10.0;
    let panel =
        Align2::RIGHT_TOP.anchor_size(rect.right_top() + vec2(-10.0, 10.0), vec2(width, height));
    painter.rect(
        panel,
        theme::RADIUS,
        theme::CHROME.gamma_multiply(0.88),
        Stroke::new(1.0_f32, theme::LINE),
        egui::StrokeKind::Inside,
    );
    let mut cursor = panel.min + vec2(8.0, 5.0);
    for galley in galleys {
        let step = galley.size().y + 2.0;
        painter.galley(cursor, galley, theme::TEXT);
        cursor.y += step;
    }
}

fn caption(painter: &Painter, anchor: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(text.into(), theme::small(), theme::TEXT_MUTED);
    let bounds = Align2::LEFT_BOTTOM.anchor_size(anchor, galley.size() + vec2(14.0, 8.0));
    painter.rect(
        bounds,
        theme::RADIUS,
        theme::CHROME.gamma_multiply(0.8),
        Stroke::NONE,
        egui::StrokeKind::Inside,
    );
    painter.galley(bounds.min + vec2(7.0, 4.0), galley, theme::TEXT_MUTED);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect() -> Rect {
        Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))
    }

    #[test]
    fn segments_behind_the_camera_are_clipped_at_the_near_plane() {
        let camera = Camera::look_at(Vec3::new(0.0, 2.0, 10.0), Vec3::ZERO);
        let projector = Projector::new(&camera, rect());
        let [a, b] = projector
            .segment(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        assert!(a.x < 400.0 && b.x > 400.0);
        assert!(
            projector
                .segment(Vec3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 0.0, 30.0))
                .is_none()
        );
        // A line from in front of the camera to behind it keeps its visible end.
        let [front, clipped] = projector
            .segment(Vec3::ZERO, Vec3::new(0.0, 0.0, 40.0))
            .unwrap();
        assert!(front.is_finite() && clipped.is_finite());
        assert!(clipped.y > front.y);
    }

    #[test]
    fn grid_spacing_follows_the_camera_distance_in_powers_of_ten() {
        assert_eq!(grid_spacing(18.5), 1.0);
        assert_eq!(grid_spacing(200.0), 10.0);
        assert!((grid_spacing(1.0) - 0.1).abs() < 1e-6);
        assert_eq!(grid_spacing(0.0), 0.01);
    }

    #[test]
    fn selection_shape_is_an_oriented_box_for_a_mesh_and_a_world_box_for_a_group() {
        let scene = Scene::demo();
        let geometry = Geometry::new();
        let mut overlay = Overlay::default();
        let core = scene
            .entities
            .iter()
            .find(|e| e.name == "Amber core")
            .unwrap();
        assert!(matches!(
            overlay.selection_shape(&scene, &geometry, core.id),
            Shape3::Box(matrix, _) if matrix == scene.world_matrix(core.id)
        ));
        let armillary = scene
            .entities
            .iter()
            .find(|e| e.name == "Armillary")
            .unwrap();
        let Shape3::Box(matrix, (lower, upper)) =
            overlay.selection_shape(&scene, &geometry, armillary.id)
        else {
            panic!("a group with meshes has a box");
        };
        assert_eq!(matrix, Mat4::IDENTITY);
        let center = scene
            .world_matrix(armillary.id)
            .transform_point3(Vec3::ZERO);
        assert!(lower.cmple(center).all() && upper.cmpge(center).all());

        let mut empty = Scene::empty();
        empty.entities.push(crate::scene::Entity {
            id: 1,
            name: "Folder".into(),
            ..Default::default()
        });
        assert_eq!(
            overlay.selection_shape(&empty, &geometry, 1),
            Shape3::Point(Vec3::ZERO)
        );
    }
}
