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

/// Owned by one document. Replacing the project drops any pending results.
pub struct Loading<T> {
    pub label: String,
    receiver: Receiver<Result<T, String>>,
}

impl<T: Send + 'static> Loading<T> {
    fn start(
        label: String,
        load: impl FnOnce() -> Result<T, String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("Framework loader".into())
            .spawn(move || {
                let _ = sender.send(load());
            })?;
        Ok(Self { label, receiver })
    }

    pub fn poll(&self) -> Option<Result<T, String>> {
        match self.receiver.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some(Err(format!("{} failed unexpectedly", self.label)))
            }
        }
    }
}

pub struct Startup {
    pub view: Option<(glam::Vec3, glam::Vec3)>,
    pub play: bool,
    pub library: bool,
    pub required: bool,
}

pub struct Opening {
    pub path: Option<PathBuf>,
    pub job: Loading<(Scene, Vec<Asset>)>,
    pub startup: Option<Startup>,
}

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
    /// Open the export wizard (never replaces the scene).
    Export,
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
    pub placement: Option<Loading<Asset>>,
    pub opening: Option<Opening>,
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
        self.import.is_some() || self.placement.is_some()
    }

    pub fn load_model(
        &mut self,
        library: &'static crate::library::Library,
        name: &str,
        id: String,
        options: crate::library::LoadOptions,
        next: u32,
    ) -> std::io::Result<()> {
        self.placement = Some(Loading::start(format!("Loading {name}…"), move || {
            library
                .load_model(&id, &options, next)
                .map_err(|error| error.to_string())
        })?);
        Ok(())
    }

    pub fn poll_placement(&mut self) -> Option<ImportResult> {
        let result = self.placement.as_ref()?.poll()?;
        self.placement = None;
        Some(result.and_then(|mut asset| {
            // Other editor tools may have added assets during decode.
            if self.assets.iter().any(|a| a.id == asset.id) {
                asset.id = self.next_asset_id().ok_or("No more asset IDs available.")?;
            }
            Ok(asset)
        }))
    }

    fn next_asset_id(&self) -> Option<u32> {
        self.assets
            .iter()
            .map(|a| a.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
    }

    pub fn open_scene(
        &mut self,
        path: Option<PathBuf>,
        root: Option<&Path>,
        startup: Option<Startup>,
    ) -> Result<(), String> {
        let job = if let Some(file) = path.clone() {
            Loading::start(format!("Loading {}…", display_name(&file)), move || {
                storage::load(&file)
                    .map_err(|error| format!("Could not open {}: {error}", file.display()))
            })
        } else {
            let root = root
                .ok_or("The woodland item pack directory is missing.")?
                .to_owned();
            Loading::start("Loading woodland showcase…".into(), move || {
                crate::showcase::build(&root)
                    .map_err(|error| format!("Could not open woodland showcase: {error}"))
            })
        }
        .map_err(|error| error.to_string())?;
        self.opening = Some(Opening { path, job, startup });
        Ok(())
    }

    pub fn start_import(&mut self, path: PathBuf, ctx: &eframe::egui::Context) {
        let Some(id) = self.next_asset_id() else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        history::History,
        library::{self, Kind, LoadOptions},
    };

    #[test]
    fn background_model_placement_undo_redo_and_reopen() {
        let Some(lib) = library::installed() else {
            return;
        };
        let Some(entry) = lib.entries().iter().find(|e| e.kind == Kind::Model) else {
            return;
        };
        let mut project = Project::default();
        project
            .load_model(lib, &entry.name, entry.id.clone(), LoadOptions::at("1k"), 1)
            .unwrap();
        assert!(project.importing());
        let asset = project
            .placement
            .take()
            .unwrap()
            .receiver
            .recv()
            .unwrap()
            .unwrap();
        let mut scene = Scene::empty();
        let before = scene.clone();
        let root = scene.place_model(&asset).unwrap();
        let mut history = History::default();
        history.record("Place", None, before, std::time::Instant::now());
        history.undo(&mut scene).unwrap();
        assert!(scene.entities.is_empty() && history.undo_label().is_none());
        history.redo(&mut scene).unwrap();
        assert!(scene.entity(root).is_some());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("library.fw3d");
        storage::save(&path, &scene, &[asset]).unwrap();
        project.open_scene(Some(path), None, None).unwrap();
        let (opened, assets) = project
            .opening
            .take()
            .unwrap()
            .job
            .receiver
            .recv()
            .unwrap()
            .unwrap();
        assert_eq!(opened.entities.len(), scene.entities.len());
        assert!(!assets[0].parts.is_empty());
    }
}
