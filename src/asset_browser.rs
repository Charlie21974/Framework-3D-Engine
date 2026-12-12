use std::{collections::HashMap, sync::Arc};

use eframe::egui::{
    self, Align, Align2, Color32, Context, FontId, Frame, Layout, Margin, Rect, RichText, Sense,
    Stroke, StrokeKind, TextureHandle, Ui, pos2, vec2,
};
use glam::{Vec2, Vec3};

use crate::{
    assets::Asset,
    library::{self, Kind, Query},
};

const PANEL: Color32 = Color32::from_rgb(23, 30, 28);
const CARD: Color32 = Color32::from_rgb(29, 38, 35);
const LINE: Color32 = Color32::from_rgb(47, 61, 55);
const TEXT: Color32 = Color32::from_rgb(224, 233, 227);
const MUTED: Color32 = Color32::from_rgb(158, 177, 166);
const ACCENT: Color32 = Color32::from_rgb(151, 218, 172);
const BACKGROUND: Color32 = Color32::from_rgb(19, 28, 29);
const THUMBNAIL: [usize; 2] = [152, 86];
const TRIANGLE_BUDGET: usize = 250_000;

#[derive(Default)]
pub struct AssetBrowser {
    selected: Option<u32>,
    library_tab: bool,
    query: Query,
    previews: HashMap<String, Option<TextureHandle>>,
    pub request: Option<(String, String)>,
    thumbnails: HashMap<u32, TextureHandle>,
}

impl AssetBrowser {
    pub fn select(&mut self, id: u32) {
        self.library_tab = false;
        self.selected = Some(id);
    }

    pub fn draw(&mut self, ctx: &Context, assets: &[Asset]) -> Option<u32> {
        if self
            .selected
            .is_none_or(|id| !assets.iter().any(|asset| asset.id == id))
        {
            self.selected = assets.first().map(|asset| asset.id);
        }
        egui::TopBottomPanel::bottom("asset_browser")
            .exact_height(if self.library_tab {
                190.0
            } else if assets.is_empty() {
                76.0
            } else {
                154.0
            })
            .frame(
                Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .inner_margin(Margin::symmetric(12, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.library_tab, false, "Project");
                    ui.selectable_value(&mut self.library_tab, true, "Library");
                    if !self.library_tab && !assets.is_empty() {
                        ui.label(RichText::new(model_count(assets.len())).color(MUTED));
                    }
                });
                ui.separator();
                if self.library_tab {
                    self.draw_library(ui);
                    return None;
                }
                if assets.is_empty() {
                    ui.label(
                        RichText::new("Use Import Model to add OBJ, glTF, or GLB assets.")
                            .color(MUTED),
                    );
                    return None;
                }

                let mut placement = None;
                let mut thumbnail_budget = 2;
                ui.allocate_ui_with_layout(
                    ui.available_size(),
                    Layout::right_to_left(Align::TOP),
                    |ui| {
                        if let Some(asset) =
                            assets.iter().find(|asset| Some(asset.id) == self.selected)
                        {
                            let detail_width = 290.0_f32.min(ui.available_width() * 0.43);
                            let preview = self.thumbnail_id(ui.ctx(), asset);
                            ui.allocate_ui_with_layout(
                                vec2(detail_width, 100.0),
                                Layout::left_to_right(Align::TOP),
                                |ui| {
                                    ui.image((preview, vec2(152.0, 86.0)));
                                    ui.vertical(|ui| {
                                        ui.set_max_width(ui.available_width());
                                        ui.add(
                                            egui::Label::new(RichText::new(&asset.name).strong())
                                                .truncate(),
                                        );
                                        let triangles = triangle_count(asset);
                                        let geometry =
                                            format!("{} · {} tris", asset.format, triangles);
                                        ui.label(RichText::new(geometry).color(MUTED).size(12.0));
                                        ui.add_space(4.0);
                                        if ui.button("Place in Scene").clicked() {
                                            placement = Some(asset.id);
                                        }
                                    });
                                },
                            );
                            ui.separator();
                        }
                        ui.with_layout(Layout::left_to_right(Align::TOP), |ui| {
                            egui::ScrollArea::horizontal()
                                .id_salt("asset_cards")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        for asset in assets {
                                            if self.card(ui, asset, &mut thumbnail_budget) {
                                                placement = Some(asset.id);
                                            }
                                        }
                                    });
                                });
                        });
                    },
                );
                placement
            })
            .inner
    }

    fn draw_library(&mut self, ui: &mut Ui) {
        let lib = match library::installed_status() {
            Ok(lib) => lib,
            Err(error) => {
                ui.label(error);
                return;
            }
        };
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.query.text)
                    .desired_width(165.0)
                    .hint_text("Search name, tag, author"),
            );
            let previous = self.query.kind;
            ui.selectable_value(&mut self.query.kind, None, "All");
            for kind in Kind::ALL {
                ui.selectable_value(&mut self.query.kind, Some(kind), kind.label());
            }
            if previous != self.query.kind {
                self.query.category = None;
            }
            egui::ComboBox::from_id_salt("library_category")
                .selected_text(self.query.category.as_deref().unwrap_or("All categories"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.query.category, None, "All categories");
                    for (category, count) in lib.categories(self.query.kind) {
                        let label = format!("{category} ({count})");
                        ui.selectable_value(&mut self.query.category, Some(category), label);
                    }
                });
        });
        let entries = lib.search(&self.query);
        if entries.is_empty() {
            ui.label("No matching assets. Try another category or search.");
            return;
        }
        egui::ScrollArea::horizontal()
            .id_salt("library_cards")
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for entry in entries {
                        ui.allocate_ui_with_layout(
                            vec2(133.0, 110.0),
                            Layout::top_down(Align::Center),
                            |ui| {
                                if !ui.is_rect_visible(ui.max_rect()) {
                                    return;
                                }
                                let texture =
                                    self.previews.entry(entry.id.clone()).or_insert_with(|| {
                                        let pixels = image::open(lib.preview_path(entry)?)
                                            .ok()?
                                            .into_rgba8();
                                        let size =
                                            [pixels.width() as usize, pixels.height() as usize];
                                        Some(ui.ctx().load_texture(
                                            &entry.id,
                                            egui::ColorImage::from_rgba_unmultiplied(size, &pixels),
                                            egui::TextureOptions::LINEAR,
                                        ))
                                    });
                                if let Some(texture) = texture {
                                    ui.image((texture.id(), vec2(60.0, 60.0)));
                                } else {
                                    ui.allocate_space(vec2(60.0, 60.0));
                                }
                                ui.add(
                                    egui::Label::new(RichText::new(&entry.name).strong())
                                        .truncate(),
                                )
                                .on_hover_text(format!(
                                    "{}\n{} · {}\n{} · {}",
                                    entry.name,
                                    entry.category,
                                    entry.provider,
                                    entry.authors.join(", "),
                                    entry.license
                                ));
                                let action = match entry.kind {
                                    Kind::Model => "Place",
                                    Kind::Material => "Apply to selection",
                                    Kind::Hdri => "Use as sky",
                                };
                                let wanted = if entry.kind == Kind::Hdri {
                                    library::DEFAULT_HDRI_RESOLUTION
                                } else {
                                    library::DEFAULT_RESOLUTION
                                };
                                if let Some(tier) = lib.choose_resolution(entry, wanted)
                                    && ui
                                        .button(action)
                                        .on_hover_text(format!("{} · {tier}", entry.name))
                                        .clicked()
                                {
                                    self.request = Some((entry.id.clone(), tier.to_owned()));
                                }
                            },
                        );
                    }
                });
            });
    }

    fn card(&mut self, ui: &mut Ui, asset: &Asset, thumbnail_budget: &mut usize) -> bool {
        let (card, response) = ui.allocate_exact_size(vec2(124.0, 94.0), Sense::click());
        let selected = Some(asset.id) == self.selected;
        if !ui.is_rect_visible(card) {
            return false;
        }
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::SelectableLabel,
                true,
                selected,
                &asset.name,
            )
        });
        if response.clicked() {
            self.select(asset.id);
        }
        let highlighted = Some(asset.id) == self.selected;
        let stroke = if highlighted || response.hovered() {
            ACCENT
        } else {
            LINE
        };
        let painter = ui.painter_at(card);
        painter.rect_filled(card, 4.0, CARD);
        painter.rect_stroke(card, 4.0, Stroke::new(1.0_f32, stroke), StrokeKind::Inside);
        let image_rect = Rect::from_min_size(card.min + vec2(6.0, 6.0), vec2(112.0, 64.0));
        if *thumbnail_budget > 0 && !self.thumbnails.contains_key(&asset.id) {
            self.thumbnail_id(ui.ctx(), asset);
            *thumbnail_budget -= 1;
        }
        if let Some(texture) = self.thumbnails.get(&asset.id) {
            painter.image(
                texture.id(),
                image_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.rect_filled(image_rect, 2.0, BACKGROUND);
            ui.ctx().request_repaint();
        }
        let name_painter = painter.with_clip_rect(card.shrink2(vec2(7.0, 1.0)));
        name_painter.text(
            card.left_bottom() + vec2(7.0, -6.0),
            Align2::LEFT_BOTTOM,
            &asset.name,
            FontId::proportional(12.0),
            if highlighted { ACCENT } else { TEXT },
        );
        let placed = response.double_clicked();
        response.on_hover_text(&asset.name);
        placed
    }

    fn thumbnail_id(&mut self, ctx: &Context, asset: &Asset) -> egui::TextureId {
        self.thumbnails
            .entry(asset.id)
            .or_insert_with(|| {
                ctx.load_texture(
                    format!("framework3d/asset/{}", asset.id),
                    thumbnail(asset),
                    egui::TextureOptions::LINEAR,
                )
            })
            .id()
    }
}

fn model_count(count: usize) -> String {
    if count == 1 {
        "1 model".into()
    } else {
        format!("{count} models")
    }
}

fn triangle_count(asset: &Asset) -> usize {
    asset
        .parts
        .iter()
        .map(|part| part.mesh.indices.len() / 3)
        .sum()
}

fn thumbnail(asset: &Asset) -> egui::ColorImage {
    let [width, height] = THUMBNAIL;
    let mut image = egui::ColorImage::filled(THUMBNAIL, BACKGROUND);
    let toward_viewer = Vec3::new(3.0, 2.0, 4.0).normalize();
    let right = Vec3::Y.cross(toward_viewer).normalize();
    let up = toward_viewer.cross(right);
    let view = |point: Vec3| Vec3::new(right.dot(point), up.dot(point), toward_viewer.dot(point));
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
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
    let map = |point: Vec3| {
        let projected = view(point);
        let coordinates = (projected.truncate() - center) * Vec2::new(scale, -scale) + extent * 0.5;
        coordinates.extend(projected.z)
    };
    let stride = triangle_count(asset).div_ceil(TRIANGLE_BUDGET).max(1);
    let mut depths = vec![f32::NEG_INFINITY; width * height];
    let sunlight = Vec3::new(-1.0, 3.0, 4.0).normalize();
    let mut maps = HashMap::new();
    for part in &asset.parts {
        let texture = part.maps.base_color.as_ref().and_then(|source| {
            maps.entry(Arc::as_ptr(source))
                .or_insert_with(|| {
                    source.decode().ok().map(|pixels| {
                        let scale = (256.0 / pixels.width().max(pixels.height()) as f32).min(1.0);
                        image::imageops::resize(
                            &pixels,
                            (pixels.width() as f32 * scale).round().max(1.0) as u32,
                            (pixels.height() as f32 * scale).round().max(1.0) as u32,
                            image::imageops::FilterType::Triangle,
                        )
                    })
                })
                .as_ref()
        });
        for triangle in part.mesh.indices.as_chunks::<3>().0.iter().step_by(stride) {
            let vertices = triangle.map(|index| part.mesh.vertices[index as usize]);
            let [a, b, c] = vertices.map(|vertex| Vec3::from_array(vertex.position));
            let [uv_a, uv_b, uv_c] = vertices.map(|vertex| Vec2::from_array(vertex.uv));
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let shade = 0.43 + 0.57 * normal.dot(sunlight).abs();
            paint_triangle(
                &mut image,
                &mut depths,
                [map(a), map(b), map(c)],
                |[weight_a, weight_b, weight_c]| {
                    let mut color = part.material.color;
                    if let Some(texture) = texture {
                        let uv = uv_a * weight_a + uv_b * weight_b + uv_c * weight_c;
                        let x = (uv.x.rem_euclid(1.0) * texture.width() as f32) as u32;
                        let y = (uv.y.rem_euclid(1.0) * texture.height() as f32) as u32;
                        let texel = texture
                            .get_pixel(x.min(texture.width() - 1), y.min(texture.height() - 1))
                            .0;
                        if part
                            .maps
                            .alpha_cutoff
                            .is_some_and(|cutoff| f32::from(texel[3]) / 255.0 < cutoff)
                        {
                            return None;
                        }
                        for (channel, sample) in color.iter_mut().zip(texel) {
                            *channel *= f32::from(sample) / 255.0;
                        }
                    }
                    let [r, g, b] = color.map(|value| {
                        ((value + 0.06) * shade * 255.0).round().clamp(0.0, 255.0) as u8
                    });
                    Some(Color32::from_rgb(r, g, b))
                },
            );
        }
    }
    image
}

fn paint_triangle(
    image: &mut egui::ColorImage,
    depths: &mut [f32],
    [a, b, c]: [Vec3; 3],
    color: impl Fn([f32; 3]) -> Option<Color32>,
) {
    let [width, height] = image.size;
    let bounds_min = a.min(b).min(c);
    let bounds_max = a.max(b).max(c);
    let min_x = (bounds_min.x.floor() as usize).min(width - 1);
    let max_x = (bounds_max.x.ceil() as usize).min(width - 1);
    let min_y = (bounds_min.y.floor() as usize).min(height - 1);
    let max_y = (bounds_max.y.ceil() as usize).min(height - 1);
    let screen_a = a.truncate();
    let screen_b = b.truncate();
    let screen_c = c.truncate();
    let area = edge(screen_a, screen_b, screen_c);
    if area.abs() < f32::EPSILON {
        return;
    }
    let inverse_area = area.recip();
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let pixel = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let weight_a = edge(screen_b, screen_c, pixel) * inverse_area;
            let weight_b = edge(screen_c, screen_a, pixel) * inverse_area;
            let weight_c = 1.0 - weight_a - weight_b;
            if weight_a >= 0.0 && weight_b >= 0.0 && weight_c >= 0.0 {
                let depth = a.z * weight_a + b.z * weight_b + c.z * weight_c;
                let index = y * width + x;
                if depth > depths[index]
                    && let Some(color) = color([weight_a, weight_b, weight_c])
                {
                    depths[index] = depth;
                    image.pixels[index] = color;
                }
            }
        }
    }
}

fn edge(a: Vec2, b: Vec2, point: Vec2) -> f32 {
    (b - a).perp_dot(point - a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_asset() -> Asset {
        let folder = tempfile::tempdir().unwrap();
        let model = folder.path().join("preview.obj");
        std::fs::write(&model, "v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        crate::assets::import(&model, 1).unwrap()
    }

    #[test]
    fn thumbnail_rasterizes_imported_triangles() {
        let asset = triangle_asset();
        let thumbnail = thumbnail(&asset);
        let covered = thumbnail
            .pixels
            .iter()
            .filter(|&&pixel| pixel != BACKGROUND)
            .count();
        assert!(covered > 200 && covered < THUMBNAIL[0] * THUMBNAIL[1]);
    }

    #[test]
    fn library_actions_request_matching_entries() {
        let lib = library::installed_status().unwrap();
        for (kind, label, tier) in [
            (Kind::Material, "Apply to selection", "1k"),
            (Kind::Model, "Place", "1k"),
            (Kind::Hdri, "Use as sky", "2k"),
        ] {
            let ctx = Context::default();
            let mut browser = AssetBrowser {
                library_tab: true,
                ..Default::default()
            };
            browser.query.kind = Some(kind);
            let mut frame = |events| {
                ctx.run(
                    egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(
                            egui::Pos2::ZERO,
                            vec2(900.0, 620.0),
                        )),
                        events,
                        ..Default::default()
                    },
                    |ctx| {
                        browser.draw(ctx, &[]);
                    },
                )
            };
            frame(vec![]);
            let output = frame(vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|s| {
                    if let egui::Shape::Text(text) = &s.shape
                        && text.galley.text() == label
                    {
                        let center = s.shape.visual_bounding_rect().center();
                        return s.clip_rect.contains(center).then_some(center);
                    }
                    None
                })
                .unwrap_or_else(|| panic!("Missing button {label}"));
            let click = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            frame(vec![egui::Event::PointerMoved(pos), click(true)]);
            frame(vec![click(false)]);
            let (id, resolution) = browser
                .request
                .unwrap_or_else(|| panic!("No request for {label} at {pos:?}"));
            assert_eq!(lib.entry(&id).unwrap().kind, kind);
            assert_eq!(resolution, tier);
        }
    }

    #[test]
    fn place_button_returns_the_selected_asset() {
        let context = Context::default();
        let asset = triangle_asset();
        let mut browser = AssetBrowser::default();
        let mut update = |events| {
            let mut placed = None;
            let output = context.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(900.0, 620.0))),
                    events,
                    ..Default::default()
                },
                |ctx| placed = browser.draw(ctx, std::slice::from_ref(&asset)),
            );
            (placed, output)
        };
        let (_, output) = update(Vec::new());
        let button = output
            .shapes
            .iter()
            .find_map(|clipped| {
                if let egui::Shape::Text(text) = &clipped.shape
                    && text.galley.text() == "Place in Scene"
                {
                    let center = clipped.shape.visual_bounding_rect().center();
                    return clipped.clip_rect.contains(center).then_some(center);
                }
                None
            })
            .expect("Place button is visible");
        let press = |pressed| egui::Event::PointerButton {
            pos: button,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        update(vec![egui::Event::PointerMoved(button), press(true)]);
        let (placed, _) = update(vec![press(false)]);
        assert_eq!(placed, Some(asset.id));
    }
}
