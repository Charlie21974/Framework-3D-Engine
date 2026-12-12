//! The Content Browser panel: imported models as thumbnail tiles.
//!
//! `AssetBrowser::draw` can only create a screen-level bottom panel, so it can't live in a
//! dock tab. This panel draws the same information inside a tab, with a simpler preview
//! (flat-shaded geometry in the material colour).

use std::collections::HashMap;

use eframe::egui::{
    self, Align2, Color32, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Ui, pos2, vec2,
};
use glam::{Vec2, Vec3};

use super::theme;
use crate::assets::Asset;

const THUMB: [usize; 2] = [128, 80];
const TRIANGLE_BUDGET: usize = 120_000;
const TILE: egui::Vec2 = vec2(132.0, 118.0);

#[derive(Default)]
pub struct ContentBrowser {
    selected: Option<u32>,
    thumbnails: HashMap<u32, TextureHandle>,
}

impl ContentBrowser {
    pub fn select(&mut self, id: u32) {
        self.selected = Some(id);
    }

    /// Draw the tiles. Returns the asset to place in the scene (double-click or button).
    pub fn ui(&mut self, ui: &mut Ui, assets: &[Asset]) -> Option<u32> {
        if self
            .selected
            .is_none_or(|id| !assets.iter().any(|asset| asset.id == id))
        {
            self.selected = assets.first().map(|asset| asset.id);
        }
        if assets.is_empty() {
            ui.add_space(theme::SPACE_S);
            ui.label(RichText::new("No models yet").strong());
            ui.label(
                RichText::new("Use File > Import Model to add OBJ, glTF or GLB assets.")
                    .color(theme::TEXT_MUTED),
            );
            return None;
        }
        let mut placement = None;
        ui.horizontal(|ui| {
            let count = assets.len();
            ui.label(
                RichText::new(format!(
                    "{count} model{}",
                    if count == 1 { "" } else { "s" }
                ))
                .color(theme::TEXT_MUTED),
            );
            if let Some(asset) = assets.iter().find(|a| Some(a.id) == self.selected) {
                ui.separator();
                ui.label(format!(
                    "{} · {} · {} tris",
                    asset.name,
                    asset.format,
                    triangles(asset)
                ));
                if ui.button("Place in Scene").clicked() {
                    placement = Some(asset.id);
                }
            }
        });
        ui.separator();
        let mut budget = 2;
        egui::ScrollArea::vertical()
            .id_salt("content_tiles")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(theme::SPACE_S, theme::SPACE_S);
                    for asset in assets {
                        if self.tile(ui, asset, &mut budget) {
                            placement = Some(asset.id);
                        }
                    }
                });
            });
        placement
    }

    fn tile(&mut self, ui: &mut Ui, asset: &Asset, budget: &mut usize) -> bool {
        let (rect, response) = ui.allocate_exact_size(TILE, Sense::click());
        if !ui.is_rect_visible(rect) {
            return false;
        }
        let selected = Some(asset.id) == self.selected;
        if response.clicked() {
            self.selected = Some(asset.id);
        }
        let painter = ui.painter_at(rect);
        let fill = if selected {
            theme::SELECTED
        } else if response.hovered() {
            theme::HOVER
        } else {
            theme::FIELD
        };
        painter.rect_filled(rect, f32::from(theme::RADIUS), fill);
        let border = if selected { theme::ACCENT } else { theme::LINE };
        painter.rect_stroke(
            rect,
            f32::from(theme::RADIUS),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );
        let image = Rect::from_min_size(rect.min + vec2(6.0, 6.0), vec2(120.0, 75.0));
        if *budget > 0 && !self.thumbnails.contains_key(&asset.id) {
            let texture = ui.ctx().load_texture(
                format!("framework3d/asset/{}", asset.id),
                thumbnail(asset),
                egui::TextureOptions::LINEAR,
            );
            self.thumbnails.insert(asset.id, texture);
            *budget -= 1;
        }
        match self.thumbnails.get(&asset.id) {
            Some(texture) => {
                painter.image(
                    texture.id(),
                    image,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            None => {
                painter.rect_filled(image, 2.0, theme::PANEL);
                ui.ctx().request_repaint();
            }
        }
        painter.with_clip_rect(rect.shrink2(vec2(6.0, 0.0))).text(
            rect.left_bottom() + vec2(7.0, -7.0),
            Align2::LEFT_BOTTOM,
            &asset.name,
            theme::small(),
            if selected {
                theme::TEXT
            } else {
                theme::TEXT_MUTED
            },
        );
        let placed = response.double_clicked();
        response.on_hover_text(format!(
            "{}\nDouble-click to place in the scene",
            asset.name
        ));
        placed
    }
}

fn triangles(asset: &Asset) -> usize {
    asset
        .parts
        .iter()
        .map(|part| part.mesh.indices.len() / 3)
        .sum()
}

/// A small flat-shaded depth-buffered preview of the model.
fn thumbnail(asset: &Asset) -> egui::ColorImage {
    let [width, height] = THUMB;
    let mut image = egui::ColorImage::filled(THUMB, theme::PANEL);
    let toward = Vec3::new(3.0, 2.0, 4.0).normalize();
    let right = Vec3::Y.cross(toward).normalize();
    let up = toward.cross(right);
    let view = |p: Vec3| Vec3::new(right.dot(p), up.dot(p), toward.dot(p));
    let (mut min, mut max) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for vertex in asset.parts.iter().flat_map(|part| &part.mesh.vertices) {
        let point = view(Vec3::from_array(vertex.position)).truncate();
        min = min.min(point);
        max = max.max(point);
    }
    let span = max - min;
    if !span.is_finite() || span.max_element() <= f32::EPSILON {
        return image;
    }
    let extent = Vec2::new(width as f32, height as f32);
    let scale = ((extent - 8.0) / span).min_element();
    let center = min + span * 0.5;
    let map = |p: Vec3| {
        let v = view(p);
        ((v.truncate() - center) * Vec2::new(scale, -scale) + extent * 0.5).extend(v.z)
    };
    let stride = triangles(asset).div_ceil(TRIANGLE_BUDGET).max(1);
    let light = Vec3::new(-1.0, 3.0, 4.0).normalize();
    let mut depths = vec![f32::NEG_INFINITY; width * height];
    for part in &asset.parts {
        for triangle in part.mesh.indices.as_chunks::<3>().0.iter().step_by(stride) {
            let [a, b, c] =
                triangle.map(|index| Vec3::from_array(part.mesh.vertices[index as usize].position));
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let shade = 0.43 + 0.57 * normal.dot(light).abs();
            let [r, g, bl] = part
                .material
                .color
                .map(|v| ((v + 0.06) * shade * 255.0).round().clamp(0.0, 255.0) as u8);
            fill_triangle(
                &mut image,
                &mut depths,
                [map(a), map(b), map(c)],
                Color32::from_rgb(r, g, bl),
            );
        }
    }
    image
}

fn fill_triangle(
    image: &mut egui::ColorImage,
    depths: &mut [f32],
    [a, b, c]: [Vec3; 3],
    color: Color32,
) {
    let [width, height] = image.size;
    let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
    if !lo.is_finite() || !hi.is_finite() || hi.x < 0.0 || hi.y < 0.0 {
        return;
    }
    let edge = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
    let (pa, pb, pc) = (a.truncate(), b.truncate(), c.truncate());
    let area = edge(pa, pb, pc);
    if area.abs() < f32::EPSILON {
        return;
    }
    let inverse = area.recip();
    for y in (lo.y.floor().max(0.0) as usize)..=(hi.y.ceil() as usize).min(height - 1) {
        for x in (lo.x.floor().max(0.0) as usize)..=(hi.x.ceil() as usize).min(width - 1) {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let wa = edge(pb, pc, p) * inverse;
            let wb = edge(pc, pa, p) * inverse;
            let wc = 1.0 - wa - wb;
            if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 {
                let depth = a.z * wa + b.z * wb + c.z * wc;
                let index = y * width + x;
                if depth > depths[index] {
                    depths[index] = depth;
                    image.pixels[index] = color;
                }
            }
        }
    }
}
