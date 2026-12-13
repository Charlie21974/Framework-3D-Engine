//! The Content Browser panel, with two sources: the project's imported models, and the
//! bundled asset library (materials, models, HDR skies).
//!
//! The panel only reports what the user asked for (`place` for a project model, `request` for a
//! library entry); the application applies it through the undo history.

use std::{collections::HashMap, sync::Arc};

use eframe::egui::{
    self, Align2, Color32, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Ui, pos2, vec2,
};
use glam::{Vec2, Vec3};

use super::theme;
use crate::{
    assets::Asset,
    library::{self, CatalogKind, Entry, Query},
};

const THUMB: [usize; 2] = [128, 80];
const TRIANGLE_BUDGET: usize = 120_000;
const TILE: egui::Vec2 = vec2(132.0, 118.0);
const IMAGE: egui::Vec2 = vec2(120.0, 75.0);

#[derive(Default)]
pub struct ContentBrowser {
    selected: Option<u32>,
    thumbnails: HashMap<u32, TextureHandle>,
    library_tab: bool,
    query: Query,
    library_selected: Option<String>,
    previews: HashMap<String, Option<TextureHandle>>,
    /// A library entry to use: `(entry id, resolution tier)`. Taken by the application.
    pub request: Option<(String, String)>,
}

impl ContentBrowser {
    pub fn select(&mut self, id: u32) {
        self.library_tab = false;
        self.selected = Some(id);
    }

    /// Show the Library tab (used by `--library`).
    pub fn show_library(&mut self) {
        self.library_tab = true;
    }

    /// Forget the project's models (a new scene was loaded); the Library tab and search stay.
    pub fn reset_project(&mut self) {
        self.selected = None;
        self.thumbnails.clear();
        self.request = None;
    }

    /// Draw the panel. Returns a project asset to place in the scene (double-click or button).
    /// `editable` is false during play, when library actions are disabled.
    pub fn ui(&mut self, ui: &mut Ui, assets: &[Asset], editable: bool) -> Option<u32> {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.library_tab, false, "Project");
            ui.selectable_value(&mut self.library_tab, true, "Library");
        });
        ui.separator();
        if self.library_tab {
            self.library_ui(ui, editable);
            None
        } else {
            self.project_ui(ui, assets)
        }
    }

    fn project_ui(&mut self, ui: &mut Ui, assets: &[Asset]) -> Option<u32> {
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
        let painter = paint_tile_frame(ui, rect, selected, response.hovered());
        let image = Rect::from_min_size(rect.min + vec2(6.0, 6.0), IMAGE);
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
            Some(texture) => paint_image(&painter, texture, image),
            None => {
                painter.rect_filled(image, 2.0, theme::PANEL);
                ui.ctx().request_repaint();
            }
        }
        paint_label(&painter, rect, &asset.name, selected);
        let placed = response.double_clicked();
        response.on_hover_text(format!(
            "{}\nDouble-click to place in the scene",
            asset.name
        ));
        placed
    }

    fn library_ui(&mut self, ui: &mut Ui, editable: bool) {
        let lib = match library::installed_status() {
            Ok(lib) => lib,
            Err(error) => {
                ui.add_space(theme::SPACE_S);
                ui.label(RichText::new("Asset library unavailable").strong());
                ui.label(RichText::new(error).color(theme::TEXT_MUTED));
                return;
            }
        };
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.query.text)
                    .desired_width(170.0)
                    .hint_text("Search name, tag, clip, author"),
            );
            let previous = self.query.kind;
            ui.selectable_value(&mut self.query.kind, None, "All");
            for kind in CatalogKind::ALL {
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
            ui.add_space(theme::SPACE_S);
            ui.label(
                RichText::new("No matching assets. Try another category or search.")
                    .color(theme::TEXT_MUTED),
            );
            return;
        }
        if self
            .library_selected
            .as_ref()
            .is_none_or(|id| !entries.iter().any(|entry| &entry.id == id))
        {
            self.library_selected = entries.first().map(|entry| entry.id.clone());
        }
        let chosen = entries
            .iter()
            .find(|entry| Some(&entry.id) == self.library_selected.as_ref())
            .copied();
        let mut activate = false;
        if let Some(entry) = chosen {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&entry.name).strong());
                ui.label(
                    RichText::new(format!(
                        "{} · {} · {}",
                        entry.category,
                        entry.authors.join(", "),
                        entry.license
                    ))
                    .color(theme::TEXT_MUTED),
                );
                let (label, hint) = match entry.catalog_kind {
                    CatalogKind::Character => {
                        ("Place Character", "Place the character mesh in the scene")
                    }
                    CatalogKind::Animation => {
                        ui.label(format!("{} clips", entry.clips.len()))
                            .on_hover_text(entry.clips.join("\n"));
                        return;
                    }
                    CatalogKind::Model => ("Place Model", "Add this model to the scene"),
                    CatalogKind::Material => {
                        ("Apply Material", "Apply to the selected unlocked mesh part")
                    }
                    CatalogKind::Hdri => ("Set HDR Sky", "Use this panorama as the scene's sky"),
                };
                let button = ui.add_enabled(editable, egui::Button::new(label));
                activate = button
                    .on_hover_text(hint)
                    .on_disabled_hover_text("Stop Play to edit the scene")
                    .clicked();
            });
        }
        ui.separator();
        let mut budget = 4;
        egui::ScrollArea::vertical()
            .id_salt("library_tiles")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(theme::SPACE_S, theme::SPACE_S);
                    for entry in &entries {
                        if self.library_tile(ui, lib, entry, &mut budget) {
                            activate = true;
                        }
                    }
                });
            });
        if activate && editable {
            self.request_selected(lib);
        }
    }

    fn request_selected(&mut self, lib: &library::Library) {
        let Some(entry) = self
            .library_selected
            .as_deref()
            .and_then(|id| lib.entry(id))
        else {
            return;
        };
        if entry.catalog_kind == CatalogKind::Animation {
            return;
        }
        let wanted = if entry.catalog_kind == CatalogKind::Hdri {
            library::DEFAULT_HDRI_RESOLUTION
        } else {
            library::DEFAULT_RESOLUTION
        };
        if let Some(tier) = lib.choose_resolution(entry, wanted) {
            self.request = Some((entry.id.clone(), tier.to_owned()));
        }
    }

    /// One library tile. Returns true on double-click (selecting it first).
    fn library_tile(
        &mut self,
        ui: &mut Ui,
        lib: &library::Library,
        entry: &Entry,
        budget: &mut usize,
    ) -> bool {
        let (rect, response) = ui.allocate_exact_size(TILE, Sense::click());
        if !ui.is_rect_visible(rect) {
            return false;
        }
        if response.clicked() || response.double_clicked() {
            self.library_selected = Some(entry.id.clone());
        }
        let selected = self.library_selected.as_ref() == Some(&entry.id);
        let painter = paint_tile_frame(ui, rect, selected, response.hovered());
        let image = Rect::from_min_size(rect.min + vec2(6.0, 6.0), IMAGE);
        if *budget > 0 && !self.previews.contains_key(&entry.id) {
            let texture = lib
                .preview_path(entry)
                .and_then(|path| image::open(path).ok())
                .map(|pixels| {
                    let pixels = pixels.into_rgba8();
                    let size = [pixels.width() as usize, pixels.height() as usize];
                    ui.ctx().load_texture(
                        format!("framework3d/library/{}", entry.id),
                        egui::ColorImage::from_rgba_unmultiplied(size, &pixels),
                        egui::TextureOptions::LINEAR,
                    )
                });
            self.previews.insert(entry.id.clone(), texture);
            *budget -= 1;
        }
        painter.rect_filled(image, 2.0, theme::PANEL);
        match self.previews.get(&entry.id) {
            Some(Some(texture)) => {
                let size = texture.size_vec2();
                let fit = (image.size() / size).min_elem();
                paint_image(
                    &painter,
                    texture,
                    Rect::from_center_size(image.center(), size * fit),
                );
            }
            // No readable preview: show what kind of asset this is instead of a blank tile.
            Some(None) => {
                painter.text(
                    image.center(),
                    Align2::CENTER_CENTER,
                    entry.catalog_kind.label(),
                    theme::small(),
                    theme::TEXT_FAINT,
                );
            }
            None => ui.ctx().request_repaint(),
        }
        paint_label(&painter, rect, &entry.name, selected);
        let activated = response.double_clicked();
        response.on_hover_text(format!(
            "{}\n{} · {}\n{} · {}",
            entry.name,
            entry.category,
            entry.provider,
            entry.authors.join(", "),
            entry.license
        ));
        activated
    }
}

fn paint_tile_frame(ui: &Ui, rect: Rect, selected: bool, hovered: bool) -> egui::Painter {
    let painter = ui.painter_at(rect);
    let fill = if selected {
        theme::SELECTED
    } else if hovered {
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
    painter
}

fn paint_image(painter: &egui::Painter, texture: &TextureHandle, rect: Rect) {
    painter.image(
        texture.id(),
        rect,
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}

fn paint_label(painter: &egui::Painter, rect: Rect, name: &str, selected: bool) {
    painter.with_clip_rect(rect.shrink2(vec2(6.0, 0.0))).text(
        rect.left_bottom() + vec2(7.0, -7.0),
        Align2::LEFT_BOTTOM,
        name,
        theme::small(),
        if selected {
            theme::TEXT
        } else {
            theme::TEXT_MUTED
        },
    );
}

fn triangles(asset: &Asset) -> usize {
    asset
        .parts
        .iter()
        .map(|part| part.mesh.indices.len() / 3)
        .sum()
}

/// A small flat-shaded depth-buffered preview of the model, sampling the base-colour map.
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
    let mut decoded = HashMap::new();
    for part in &asset.parts {
        let texture = part.maps.base_color.as_ref().and_then(|source| {
            decoded
                .entry(Arc::as_ptr(source))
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
            let shade = 0.43 + 0.57 * normal.dot(light).abs();
            fill_triangle(
                &mut image,
                &mut depths,
                [map(a), map(b), map(c)],
                |[wa, wb, wc]| {
                    let mut color = part.material.color;
                    if let Some(texture) = texture {
                        let uv = uv_a * wa + uv_b * wb + uv_c * wc;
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
                    let [r, g, bl] =
                        color.map(|v| ((v + 0.06) * shade * 255.0).round().clamp(0.0, 255.0) as u8);
                    Some(Color32::from_rgb(r, g, bl))
                },
            );
        }
    }
    image
}

fn fill_triangle(
    image: &mut egui::ColorImage,
    depths: &mut [f32],
    [a, b, c]: [Vec3; 3],
    color: impl Fn([f32; 3]) -> Option<Color32>,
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
                if depth > depths[index]
                    && let Some(color) = color([wa, wb, wc])
                {
                    depths[index] = depth;
                    image.pixels[index] = color;
                }
            }
        }
    }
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

    /// Run one frame of the browser, returning the placement and the painted output.
    fn frame(
        ctx: &egui::Context,
        browser: &mut ContentBrowser,
        assets: &[Asset],
        editable: bool,
        events: Vec<egui::Event>,
    ) -> (Option<u32>, egui::FullOutput) {
        let mut placed = None;
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(900.0, 620.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    placed = browser.ui(ui, assets, editable);
                });
            },
        );
        (placed, output)
    }

    fn find_text(output: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
        output.shapes.iter().find_map(|clipped| {
            if let egui::Shape::Text(text) = &clipped.shape
                && text.galley.text() == label
            {
                let center = clipped.shape.visual_bounding_rect().center();
                return clipped.clip_rect.contains(center).then_some(center);
            }
            None
        })
    }

    fn click(
        ctx: &egui::Context,
        browser: &mut ContentBrowser,
        assets: &[Asset],
        editable: bool,
        pos: egui::Pos2,
    ) -> Option<u32> {
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        frame(
            ctx,
            browser,
            assets,
            editable,
            vec![egui::Event::PointerMoved(pos), press(true)],
        );
        frame(ctx, browser, assets, editable, vec![press(false)]).0
    }

    /// Generate offline previews from the same geometry and textures as the browser.
    #[test]
    #[ignore = "writes thumbnails for locally installed archive packs"]
    fn render_pack_thumbnails() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/library");
        let manifest =
            serde_json::from_slice(&std::fs::read(root.join("library.json")).unwrap()).unwrap();
        let lib = library::Library::from_manifest(&root, manifest).unwrap();
        for entry in lib.entries().iter().filter(|e| e.archive.is_some()) {
            let id = &entry.id;
            let path = lib.path(entry.files["1k"].model.as_deref().unwrap());
            let asset = crate::assets::import(&path, 1).unwrap_or_else(|e| panic!("{id}: {e}"));
            let image = thumbnail(&asset);
            assert!(image.pixels.iter().any(|&p| p != theme::PANEL), "{id}");
            let bytes: Vec<_> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
            image::save_buffer(
                root.join(format!("thumbs/{id}.png")),
                &bytes,
                THUMB[0] as u32,
                THUMB[1] as u32,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }

    #[test]
    fn thumbnail_rasterizes_imported_triangles() {
        let asset = triangle_asset();
        let image = thumbnail(&asset);
        let covered = image
            .pixels
            .iter()
            .filter(|&&pixel| pixel != theme::PANEL)
            .count();
        assert!(covered > 200 && covered < THUMB[0] * THUMB[1]);
    }

    #[test]
    fn place_button_returns_the_selected_asset() {
        let ctx = egui::Context::default();
        let asset = triangle_asset();
        let mut browser = ContentBrowser::default();
        let assets = std::slice::from_ref(&asset);
        frame(&ctx, &mut browser, assets, true, Vec::new());
        let (_, output) = frame(&ctx, &mut browser, assets, true, Vec::new());
        let button = find_text(&output, "Place in Scene").expect("Place button is visible");
        assert_eq!(
            click(&ctx, &mut browser, assets, true, button),
            Some(asset.id)
        );
    }

    #[test]
    fn library_actions_request_matching_entries() {
        let lib = library::installed_status().unwrap();
        for (kind, label, tier) in [
            (CatalogKind::Material, "Apply Material", "1k"),
            (CatalogKind::Model, "Place Model", "1k"),
            (CatalogKind::Hdri, "Set HDR Sky", "2k"),
        ] {
            let ctx = egui::Context::default();
            let mut browser = ContentBrowser::default();
            browser.show_library();
            browser.query.kind = Some(kind);
            frame(&ctx, &mut browser, &[], true, Vec::new());
            let (_, output) = frame(&ctx, &mut browser, &[], true, Vec::new());
            let pos = find_text(&output, label).unwrap_or_else(|| panic!("Missing {label}"));
            click(&ctx, &mut browser, &[], true, pos);
            let (id, resolution) = browser
                .request
                .take()
                .unwrap_or_else(|| panic!("No request for {label}"));
            assert_eq!(lib.entry(&id).unwrap().catalog_kind, kind);
            assert_eq!(resolution, tier);
        }
    }

    #[test]
    fn clip_libraries_never_request_model_placement() {
        let lib = library::installed_status().unwrap();
        let mut browser = ContentBrowser::default();
        for entry in lib
            .entries()
            .iter()
            .filter(|e| e.catalog_kind == CatalogKind::Animation)
        {
            browser.library_selected = Some(entry.id.clone());
            browser.request_selected(lib);
            assert!(browser.request.is_none());
        }
    }

    #[test]
    fn library_actions_are_blocked_while_playing() {
        let ctx = egui::Context::default();
        let mut browser = ContentBrowser::default();
        browser.show_library();
        browser.query.kind = Some(CatalogKind::Model);
        frame(&ctx, &mut browser, &[], false, Vec::new());
        let (_, output) = frame(&ctx, &mut browser, &[], false, Vec::new());
        let pos = find_text(&output, "Place Model").expect("button is drawn, disabled");
        click(&ctx, &mut browser, &[], false, pos);
        assert!(browser.request.is_none());
    }
}
