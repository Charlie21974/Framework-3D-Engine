use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use crate::{
    assets::{self, Asset},
    scene::{Scene, UNTITLED_NAME},
    storage,
};

pub const SCENE_EXTENSION: &str = "fw3d";
/// Scenes saved before the engine was renamed. The JSON format is unchanged, so they still open.
const LEGACY_SCENE_EXTENSION: &str = "mosswood";

type ImportResult = Result<Asset, String>;

#[derive(Clone, Copy)]
pub enum Action {
    New,
    Demo,
    Showcase,
    Open,
    Save,
    SaveAs,
    Import,
    Close,
}

impl Action {
    pub fn replaces_scene(self) -> bool {
        matches!(
            self,
            Self::New | Self::Demo | Self::Showcase | Self::Open | Self::Close
        )
    }
}

#[derive(Default)]
pub struct Project {
    pub assets: Vec<Asset>,
    pub path: Option<PathBuf>,
    pub dirty: bool,
    pub pending: Option<Action>,
    pub notice: Option<(String, bool)>,
    import: Option<Receiver<ImportResult>>,
}

impl Project {
    pub fn with_document(path: Option<PathBuf>, assets: Vec<Asset>) -> Self {
        Self {
            path,
            assets,
            ..Self::default()
        }
    }

    pub fn open_dialog(&self, parent: &eframe::Frame) -> rfd::FileDialog {
        self.scene_dialog(parent, &[SCENE_EXTENSION, LEGACY_SCENE_EXTENSION])
            .set_title("Open Framework 3D Engine Scene")
    }

    fn scene_dialog(&self, parent: &eframe::Frame, extensions: &[&str]) -> rfd::FileDialog {
        let dialog = rfd::FileDialog::new()
            .set_parent(parent)
            .add_filter("Framework 3D Engine Scene", extensions);
        match self.path.as_deref().and_then(Path::parent) {
            Some(directory) => dialog.set_directory(directory),
            None => dialog,
        }
    }

    pub fn save(&mut self, frame: &eframe::Frame, scene: &mut Scene, save_as: bool) -> bool {
        let path = if save_as || self.path.is_none() {
            self.scene_dialog(frame, &[SCENE_EXTENSION])
                .set_title("Save Framework 3D Engine Scene")
                .set_file_name(
                    self.path
                        .as_ref()
                        .and_then(|path| path.file_name())
                        .map_or_else(
                            || format!("Untitled.{SCENE_EXTENSION}"),
                            |name| name.to_string_lossy().into_owned(),
                        ),
                )
                .save_file()
                .map(|path| {
                    if path.extension().is_none() {
                        path.with_extension(SCENE_EXTENSION)
                    } else {
                        path
                    }
                })
        } else {
            self.path.clone()
        };
        let Some(path) = path else {
            return false;
        };
        let previous_name = if self.path.is_none() && scene.name == UNTITLED_NAME {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .map(|name| std::mem::replace(&mut scene.name, name.to_owned()))
        } else {
            None
        };
        match storage::save(&path, scene, &self.assets) {
            Ok(()) => {
                self.notice = Some((format!("Saved {}", display_name(&path)), false));
                self.dirty = false;
                self.path = Some(path);
                true
            }
            Err(error) => {
                if let Some(name) = previous_name {
                    scene.name = name;
                }
                self.error(format!("Could not save scene: {error}"));
                false
            }
        }
    }

    pub fn error(&mut self, message: impl Into<String>) {
        self.notice = Some((message.into(), true));
    }

    pub fn importing(&self) -> bool {
        self.import.is_some()
    }

    pub fn start_import(&mut self, path: PathBuf, ctx: &eframe::egui::Context) {
        let Some(id) = self
            .assets
            .iter()
            .map(|asset| asset.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
        else {
            self.error("No more asset IDs are available in this scene.");
            return;
        };
        let (sender, receiver) = mpsc::channel();
        let ctx = ctx.clone();
        self.notice = Some((format!("Importing {}…", display_name(&path)), false));
        match thread::Builder::new()
            .name("Framework model import".into())
            .spawn(move || {
                let result = assets::import(&path, id)
                    .map_err(|error| format!("Could not import {}: {error}", display_name(&path)));
                let _ = sender.send(result);
                ctx.request_repaint();
            }) {
            Ok(_) => self.import = Some(receiver),
            Err(error) => self.error(format!("Could not start import: {error}")),
        }
    }

    pub fn poll_import(&mut self) -> Option<ImportResult> {
        let result = match self.import.as_ref()?.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err("Model import ended unexpectedly.".into()),
        };
        self.import = None;
        Some(result)
    }
}

pub fn display_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}
