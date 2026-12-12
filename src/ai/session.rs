//! A headless engine session for the CLI and the MCP server: the scene, its assets and
//! history without a window or GPU.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{EngineContext, Outcome, Source, dispatch, security};
use crate::{
    assets::Asset, camera::Camera, geometry::Geometry, history::History, runtime::Runtime,
    scene::Scene, storage,
};

pub struct Session {
    pub scene: Scene,
    pub assets: Vec<Asset>,
    pub history: History,
    baseline: Scene,
    runtime: Runtime,
    geometry: Geometry,
    camera: Camera,
    play_camera: Option<Camera>,
    pub scene_path: Option<PathBuf>,
    pub dirty: bool,
    pub root: PathBuf,
}

impl Session {
    /// Start with an empty scene, or load `scene` (confined to `root`). A path that does
    /// not exist yet starts an empty scene that saves there.
    pub fn open(root: &Path, scene: Option<&str>) -> Result<Self, String> {
        let root = root
            .canonicalize()
            .map_err(|error| format!("Project root {}: {error}", root.display()))?;
        let mut session = Self {
            scene: Scene::empty(),
            assets: Vec::new(),
            history: History::default(),
            baseline: Scene::empty(),
            runtime: crate::builtin_runtime(),
            geometry: Geometry::new(),
            camera: Camera::default(),
            play_camera: None,
            scene_path: None,
            dirty: false,
            root,
        };
        if let Some(text) = scene {
            let path = security::confine(&session.root, text)?;
            if path.exists() {
                let (scene, assets) = storage::load(&path)
                    .map_err(|error| format!("Could not open {text}: {error}"))?;
                session.scene = scene;
                session.assets = assets;
            } else if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
                session.scene.name = stem.to_owned();
            }
            session.baseline = session.scene.clone();
            session.scene_path = Some(path);
        }
        Ok(session)
    }

    pub fn call(&mut self, name: &str, input: Value, source: Source) -> Outcome {
        let mut ctx = EngineContext {
            scene: &mut self.scene,
            assets: &mut self.assets,
            history: &mut self.history,
            baseline: &mut self.baseline,
            graphics: None,
            runtime: &mut self.runtime,
            geometry: &self.geometry,
            camera: &mut self.camera,
            play_camera: &mut self.play_camera,
            scene_path: &mut self.scene_path,
            dirty: &mut self.dirty,
            root: self.root.clone(),
            live: false,
            capture: None,
            asset_check: None,
            effects: Vec::new(),
            authorized: false,
        };
        dispatch(&mut ctx, name, input, source)
    }

    /// Stop play mode, restoring the edited scene.
    pub fn stop_play(&mut self) {
        self.runtime.stop(&mut self.scene);
    }

    /// Save to the current scene file if there are unsaved changes. Returns the path saved.
    pub fn save_if_dirty(&mut self) -> Result<Option<PathBuf>, String> {
        self.stop_play();
        match (&self.scene_path, self.dirty) {
            (Some(path), true) => {
                storage::save(path, &self.scene, &self.assets)
                    .map_err(|error| format!("Could not save {}: {error}", path.display()))?;
                self.dirty = false;
                Ok(Some(path.clone()))
            }
            _ => Ok(None),
        }
    }
}
