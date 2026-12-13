//! Editor user interface: theme, docking workspace and the built-in panels.
//!
//! Adding a subsystem panel (terrain, sky, mixer, script editor, AI, material graph,
//! animation) takes one line in `main.rs`: push an [`Extension`] into `Tools::extensions`.
//! It then appears in **Window → Panels**, can be docked anywhere and is saved with layouts.

pub mod anim_preview;
pub mod commands;
pub mod console;
pub mod content;
pub mod export_wizard;
pub mod history;
pub mod icons;
pub mod inspect;
pub mod outliner;
pub mod overlay;
pub mod palette;
pub mod preferences;
pub mod profiler;
pub mod settings;
pub mod theme;
pub mod viewport;
pub mod workspace;

use eframe::egui::Ui;

use crate::scene::Scene;

type PanelFn<'a> = Box<dyn FnMut(&mut Ui, &mut Scene, Option<u32>) -> bool + 'a>;

/// A subsystem panel. `ui` draws it and returns true when it changed the scene, which
/// records an undo step labelled "Edit <title>".
///
/// ```ignore
/// extensions.push(Extension::new("terrain", "Terrain", |ui, _scene, _selected| {
///     terrain_ui::terrain_ui(ui, &mut self.terrain)
/// }));
/// ```
pub struct Extension<'a> {
    pub key: &'static str,
    pub title: &'static str,
    pub ui: PanelFn<'a>,
}

impl<'a> Extension<'a> {
    pub fn new(
        key: &'static str,
        title: &'static str,
        ui: impl FnMut(&mut Ui, &mut Scene, Option<u32>) -> bool + 'a,
    ) -> Self {
        Self {
            key,
            title,
            ui: Box::new(ui),
        }
    }
}
