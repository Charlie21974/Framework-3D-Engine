//! Standalone game packaging. All filesystem work belongs on a worker thread.
use crate::{ai, geometry::MeshKind, graphics::Quality, library, scene::Scene, storage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameGeneration {
    #[default]
    Off,
    #[serde(rename = "fsr3.1")]
    Fsr3,
    Fsr4,
}

fn read_generation<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<FrameGeneration, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Setting {
        Legacy(bool),
        Mode(FrameGeneration),
    }
    Ok(match Setting::deserialize(d)? {
        Setting::Legacy(true) => FrameGeneration::Fsr3,
        Setting::Legacy(false) => FrameGeneration::Off,
        Setting::Mode(mode) => mode,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GameManifest {
    pub name: String,
    pub start_scene: PathBuf,
    pub window_size: [u32; 2],
    pub fullscreen: bool,
    pub graphics: Quality,
    #[serde(default, deserialize_with = "read_generation")]
    pub frame_generation: FrameGeneration,
    #[serde(default)]
    pub latency: crate::latency::Settings,
    pub version: String,
}

pub struct ExportRequest {
    pub project_root: PathBuf,
    pub library_root: Option<PathBuf>,
    pub destination: PathBuf,
    pub manifest: GameManifest,
    pub additional_scenes: Vec<PathBuf>,
}

#[derive(Debug)]
pub struct ExportProgress {
    pub path: PathBuf,
    pub completed: usize,
    pub total: usize,
}
#[derive(Debug)]
pub struct ExportReport {
    pub destination: PathBuf,
    pub sizes: BTreeMap<PathBuf, u64>,
    pub total_bytes: u64,
    pub warnings: Vec<String>,
}

pub(crate) fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 100
        && name.trim() == name
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || " _-".contains(c))
        && !matches!(
            name.to_ascii_uppercase().as_str(),
            "CON" | "PRN" | "AUX" | "NUL"
        )
        && !["COM", "LPT"].iter().any(|prefix| {
            name.to_ascii_uppercase()
                .strip_prefix(prefix)
                .is_some_and(|s| {
                    matches!(
                        s,
                        "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                    )
                })
        })
}

fn relative(p: &Path) -> Result<&str> {
    let s = p.to_str().ok_or("Non-UTF8 path")?;
    if s.split(['/', '\\']).any(|part| {
        part.is_empty()
            || part.starts_with('.')
            || part.ends_with([' ', '.'])
            || part.contains(':')
            || matches!(
                part.split('.')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .as_str(),
                "key"
                    | "secret"
                    | "token"
                    | "credentials"
                    | "private_key"
                    | "id_rsa"
                    | "id_ed25519"
                    | "password"
                    | "secrets"
                    | "config"
            )
            || matches!(
                part.to_lowercase().as_str(),
                "config" | "configs" | "keys" | "secrets" | "credentials" | "private" | "appdata"
            )
    }) {
        return Err(format!("Unsafe asset path: {s}").into());
    }
    Ok(s)
}
fn ext(p: &Path) -> String {
    p.extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}
fn scene_path(p: &Path) -> Result<&str> {
    if !matches!(ext(p).as_str(), "fw3d" | "mosswood") {
        return Err("Expected a Framework scene".into());
    }
    relative(p)
}
impl GameManifest {
    pub fn validate(&self) -> Result<()> {
        if !safe_name(&self.name)
            || self.version.trim().is_empty()
            || self.window_size.iter().any(|v| !(1..=16384).contains(v))
        {
            return Err("Invalid game name, version or dimensions".into());
        }
        scene_path(&self.start_scene)?;
        Ok(())
    }
}

fn source(root: &Path, path: &Path) -> Result<PathBuf> {
    relative(path)?;
    let mut cursor = root.to_owned();
    for part in path.components() {
        cursor.push(part);
        if cursor.try_exists()? && ai::security::is_link(&cursor) {
            return Err("Linked assets are not exportable".into());
        }
    }
    Ok(ai::security::confine(root, relative(path)?)?)
}

/// Absolute Animator paths (the editor stored them before it wrote relative ones) become
/// relative to the asset library or the project, so the export can include them and the
/// exported scene works on any machine. Paths outside both are left for the walk to reject.
fn portable_animator_paths(scene: &mut Scene, root: &Path, library: Option<&Path>) {
    let portable = |value: &mut serde_json::Value| {
        let Some(path) = value.as_str().map(Path::new).filter(|p| p.is_absolute()) else {
            return;
        };
        let Ok(full) = path.canonicalize() else {
            return;
        };
        let inside = library
            .and_then(|library| full.strip_prefix(library).ok())
            .or_else(|| full.strip_prefix(root).ok());
        if let Some(relative) = inside {
            *value = relative.to_string_lossy().replace('\\', "/").into();
        }
    };
    for entity in &mut scene.entities {
        if let Some(data) = entity
            .components
            .get_mut(crate::animation::system::ANIMATOR)
        {
            if let Some(model) = data.get_mut("model") {
                portable(model);
            }
            if let Some(serde_json::Value::Array(list)) = data.get_mut("libraries") {
                list.iter_mut().for_each(portable);
            }
        }
    }
}

#[derive(Default)]
struct Walk {
    files: BTreeMap<PathBuf, PathBuf>,
    library: BTreeMap<String, BTreeSet<String>>,
    /// Animator models and animation libraries that are not project files: paths relative to
    /// the asset library, mapped to library entries once the library is known.
    library_paths: BTreeSet<String>,
    warnings: Vec<String>,
}
impl Walk {
    fn scene(&mut self, scene: &Scene, base: &Path, root: &Path) -> Result<()> {
        if let Some(sky) = &scene.hdri {
            self.reference(sky)
        } else if scene.atmosphere.environment {
            let names = ["forest_slope_2k.hdr", "forest_slope_1k.hdr"];
            let p = names.map(|file| Path::new("assets/woodland").join(file));
            // The default sky ships with the engine; a project copy wins when present.
            let engine = crate::find_asset_pack().and_then(|pack| {
                names
                    .iter()
                    .zip(&p)
                    .map(|(name, target)| (target.clone(), pack.join(name)))
                    .find(|(_, file)| file.is_file())
            });
            if !p.iter().any(|path| root.join(path).is_file())
                && let Some((target, file)) = engine
            {
                self.files.insert(target, file);
            } else {
                self.asset(
                    root,
                    Path::new(""),
                    if root.join(&p[0]).is_file() {
                        &p[0]
                    } else {
                        &p[1]
                    },
                )?;
            }
        }
        for e in &scene.entities {
            if let Some(data) = e.components.get(crate::animation::system::ANIMATOR) {
                // An empty Model means the entity's own model, exported with its mesh asset.
                let model = data["model"].as_str().unwrap_or("").trim();
                let libraries = data["libraries"].as_array().into_iter().flatten();
                for path in std::iter::once(model)
                    .chain(libraries.filter_map(|v| v.as_str()))
                    .filter(|p| !p.trim().is_empty())
                {
                    self.animation_file(root, path.trim())?;
                }
            }
            for (key, field, dir) in [
                ("audio_source", "clip", Path::new("")),
                ("graph_material", "path", base),
                ("script", "path", base),
            ] {
                if let Some(data) = e.components.get(key) {
                    let p = data[field].as_str().unwrap_or("");
                    if !p.is_empty() {
                        relative(Path::new(p))?;
                        match (key, ext(Path::new(p)).as_str()) {
                            ("script", "rhai")
                            | ("graph_material", "fwmat")
                            | ("audio_source", "wav" | "ogg" | "oga" | "flac" | "mp3") => {}
                            _ => return Err(format!("Invalid {key} path: {p}").into()),
                        }
                        self.asset(root, Path::new(""), &dir.join(p))?;
                    } else if key == "script" {
                        self.script(root, base, data["source"].as_str().unwrap_or(""))?
                    }
                }
            }
        }
        Ok(())
    }
    /// An Animator model or animation library: a project file is copied with its marker file;
    /// anything else is looked up in the asset library later.
    fn animation_file(&mut self, root: &Path, path: &str) -> Result<()> {
        let p = Path::new(path);
        relative(p)?;
        if !matches!(ext(p).as_str(), "gltf" | "glb") {
            return Err(format!("Expected an animated glTF model: {path}").into());
        }
        if !source(root, p)?.is_file() {
            self.library_paths.insert(path.replace('\\', "/"));
            return Ok(());
        }
        self.asset(root, Path::new(""), p)?;
        let markers = crate::animation::gltf::markers_path(p);
        let file = source(root, &markers)?;
        if file.is_file() {
            self.files.insert(markers, file);
        }
        Ok(())
    }
    /// Maps library-relative animation paths to the library entries and tiers that list them.
    fn resolve_library_paths(&mut self, lib: &Path) -> Result<()> {
        if self.library_paths.is_empty() {
            return Ok(());
        }
        let manifest: library::Manifest =
            serde_json::from_slice(&fs::read(source(lib, Path::new("library.json"))?)?)?;
        for path in std::mem::take(&mut self.library_paths) {
            let found = manifest.assets.iter().find_map(|entry| {
                entry
                    .files
                    .iter()
                    .find(|(_, files)| files.model.as_deref() == Some(path.as_str()))
                    .map(|(tier, _)| (entry.id.clone(), tier.clone()))
            });
            match found {
                Some((id, tier)) => {
                    self.library.entry(id).or_default().insert(tier);
                }
                None => self.warnings.push(format!("Missing {path}")),
            }
        }
        Ok(())
    }
    fn reference(&mut self, s: &library::LibrarySource) {
        self.library
            .entry(s.id.clone())
            .or_default()
            .insert(s.resolution.clone());
    }
    fn script(&mut self, root: &Path, base: &Path, code: &str) -> Result<()> {
        for (token, literal) in script_literals(code) {
            if token == "import" {
                relative(Path::new(&literal))?;
                let name = if literal.ends_with(".rhai") {
                    literal
                } else {
                    format!("{literal}.rhai")
                };
                self.asset(root, Path::new(""), &base.join("scripts").join(name))?;
            } else if token == "play_sound" && !literal.is_empty() {
                if matches!(
                    ext(Path::new(&literal)).as_str(),
                    "wav" | "ogg" | "oga" | "flac" | "mp3"
                ) {
                    self.asset(root, Path::new(""), Path::new(&literal))?;
                } else {
                    self.warnings.push(format!("Unresolved sound: {literal}"))
                }
            }
        }
        Ok(())
    }
    fn asset(&mut self, root: &Path, prefix: &Path, p: &Path) -> Result<()> {
        relative(p)?;
        let kind = ext(p);
        if !matches!(
            kind.as_str(),
            "rhai"
                | "fwmat"
                | "png"
                | "jpg"
                | "jpeg"
                | "hdr"
                | "exr"
                | "webp"
                | "tga"
                | "bmp"
                | "ktx2"
                | "dds"
                | "obj"
                | "mtl"
                | "glb"
                | "gltf"
                | "bin"
                | "wav"
                | "ogg"
                | "oga"
                | "mp3"
                | "flac"
        ) {
            return Err(format!("Disallowed asset: {}", p.display()).into());
        }
        let target = prefix.join(p);
        if self.files.contains_key(&target) {
            return Ok(());
        }
        let file = source(root, p)?;
        if !file.is_file() {
            self.warnings.push(format!("Missing {}", target.display()));
            return Ok(());
        }
        self.files.insert(target, file.clone());
        let parent = p.parent().unwrap_or(Path::new(""));
        if kind == "glb" {
            let model = gltf::Gltf::open(&file)?;
            for buffer in model.buffers() {
                if let gltf::buffer::Source::Uri(uri) = buffer.source()
                    && !uri.starts_with("data:")
                {
                    relative(Path::new(uri))?;
                    self.asset(root, prefix, &parent.join(uri))?;
                }
            }
            for image in model.images() {
                if let gltf::image::Source::Uri { uri, .. } = image.source()
                    && !uri.starts_with("data:")
                {
                    relative(Path::new(uri))?;
                    self.asset(root, prefix, &parent.join(uri))?;
                }
            }
        } else if kind == "obj" || kind == "mtl" {
            for line in fs::read_to_string(file)?.lines() {
                if let Some((tag, dep)) = line.trim().split_once(char::is_whitespace)
                    && (tag == "mtllib" || tag.starts_with("map_") || tag == "bump")
                {
                    relative(Path::new(dep.trim()))?;
                    self.asset(root, prefix, &parent.join(dep.trim()))?;
                }
            }
        } else if kind == "rhai" {
            let base = p
                .ancestors()
                .find(|a| a.ends_with("scripts"))
                .and_then(Path::parent)
                .unwrap_or(parent);
            self.script(root, base, &fs::read_to_string(file)?)?;
        } else if kind == "gltf" || kind == "fwmat" {
            let data: Value = serde_json::from_slice(&fs::read(file)?)?;
            let mut paths = Vec::new();
            if kind == "gltf" {
                for key in ["images", "buffers"] {
                    for item in data[key].as_array().into_iter().flatten() {
                        if let Some(uri) = item["uri"].as_str().filter(|v| !v.starts_with("data:"))
                        {
                            paths.push(uri)
                        }
                    }
                }
            } else {
                texture_paths(&data, &mut paths)
            }
            for dep in paths {
                relative(Path::new(dep))?;
                let base = if kind == "fwmat" {
                    parent.parent().unwrap_or(Path::new(""))
                } else {
                    parent
                };
                self.asset(root, prefix, &base.join(dep))?;
            }
        }
        Ok(())
    }
}

fn texture_paths<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::Array(a) => {
            for item in a {
                texture_paths(item, out)
            }
        }
        Value::Object(o) => {
            for (k, v) in o {
                if k == "path"
                    && let Some(s) = v.as_str().filter(|s| !s.is_empty())
                {
                    out.push(s)
                } else {
                    texture_paths(v, out)
                }
            }
        }
        _ => {}
    }
}

// Only static imports and sound calls are discoverable without executing user code.
fn script_literals(mut code: &str) -> Vec<(String, String)> {
    let mut token = String::new();
    let mut out = Vec::new();
    while !code.is_empty() {
        code = code.trim_start();
        if code.starts_with("//") {
            code = code.split_once('\n').map_or("", |(_, tail)| tail);
            continue;
        }
        if let Some(rest) = code.strip_prefix("/*") {
            code = rest.split_once("*/").map_or("", |(_, tail)| tail);
            continue;
        }
        let Some(c) = code.chars().next() else { break };
        if c == '"' {
            let mut parser = serde_json::Deserializer::from_str(code).into_iter::<String>();
            if let Some(Ok(s)) = parser.next() {
                out.push((std::mem::take(&mut token), s));
                code = &code[parser.byte_offset()..];
                continue;
            }
        }
        if c.is_alphanumeric() || c == '_' {
            let len = code
                .find(|x: char| !x.is_alphanumeric() && x != '_')
                .unwrap_or(code.len());
            token = code[..len].to_string();
            code = &code[len..];
        } else {
            if c != '(' {
                token.clear()
            }
            code = &code[c.len_utf8()..];
        }
    }
    out
}

impl Walk {
    fn catalogue(&mut self, root: &Path) -> Result<library::Manifest> {
        let path = source(root, Path::new("library.json"))?;
        let mut manifest: library::Manifest = serde_json::from_slice(&fs::read(path)?)?;
        manifest
            .assets
            .retain(|entry| self.library.contains_key(&entry.id));
        for entry in &mut manifest.assets {
            entry.preview = None;
            let mut tiers = self
                .library
                .remove(&entry.id)
                .ok_or("Duplicate library id")?;
            entry.files.retain(|tier, _| tiers.remove(tier));
            for tier in tiers {
                self.warnings.push(format!("Missing {} {tier}", entry.id))
            }
            for files in entry.files.values() {
                for path in files
                    .maps
                    .values()
                    .chain(&files.textures)
                    .chain(&files.model)
                    .chain(&files.hdri)
                {
                    self.asset(root, Path::new("assets/library"), Path::new(path))?;
                }
            }
        }
        for id in self.library.keys() {
            self.warnings.push(format!("Missing library entry {id}"))
        }
        Ok(manifest)
    }
}

/// Move the request and a channel-backed callback to an export worker.
pub fn spawn_export(
    request: ExportRequest,
    progress: impl Fn(ExportProgress) + Send + 'static,
) -> std::thread::JoinHandle<Result<ExportReport>> {
    std::thread::spawn(move || export_game(&request, &progress))
}

pub fn export_game(
    request: &ExportRequest,
    progress: &dyn Fn(ExportProgress),
) -> Result<ExportReport> {
    let started = Instant::now();
    let result = package(request, progress);
    let outcome = result
        .as_ref()
        .map(|r| json!({"bytes":r.total_bytes}))
        .map_err(|e| e.to_string());
    if let Err(e) = ai::security::log_call(
        &request.project_root,
        ai::Source::Cli,
        "export_game",
        &json!({"name":request.manifest.name}),
        &outcome,
        started.elapsed(),
    ) {
        eprintln!("Export log: {e}");
    }
    result
}

fn package(req: &ExportRequest, progress: &dyn Fn(ExportProgress)) -> Result<ExportReport> {
    let game = &req.manifest;
    game.validate()?;
    if req.destination.try_exists()? {
        return Err("Destination already exists".into());
    }
    let parent = req
        .destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stage = tempfile::tempdir_in(parent)?;
    let root = req.project_root.canonicalize()?;
    let library_root = match &req.library_root {
        Some(path) => path.canonicalize().ok(),
        None => source(&root, Path::new("assets/library/library.json"))
            .ok()
            .and_then(|manifest| manifest.parent()?.canonicalize().ok()),
    };
    let mut walk = Walk::default();
    let mut sizes = BTreeMap::new();
    for path in std::iter::once(&game.start_scene).chain(&req.additional_scenes) {
        scene_path(path)?;
        let (mut scene, mut assets) = storage::for_export(&source(&root, path)?)?;
        portable_animator_paths(&mut scene, &root, library_root.as_deref());
        let mut used: BTreeSet<_> = scene
            .entities
            .iter()
            .filter_map(|e| match e.mesh {
                Some(MeshKind::Imported { asset, .. }) => Some(asset),
                _ => None,
            })
            .collect();
        for asset in &assets {
            if used.contains(&asset.id)
                && let Some(library::MeshSource::Part { asset, .. }) =
                    asset.source.as_ref().and_then(|s| s.mesh)
            {
                used.insert(asset);
            }
        }
        assets.retain(|a| used.contains(&a.id));
        for s in assets.iter().filter_map(|a| a.source.as_ref()) {
            walk.reference(s)
        }
        walk.scene(&scene, path.parent().unwrap_or(Path::new("")), &root)?;
        let out = stage.path().join(path);
        fs::create_dir_all(out.parent().unwrap())?;
        storage::write_document(&out, &scene, &assets)?;
        sizes.insert(path.clone(), out.metadata()?.len());
    }
    if !walk.library.is_empty() || !walk.library_paths.is_empty() {
        let lib = match &req.library_root {
            Some(path) => path.canonicalize()?,
            None => source(&root, Path::new("assets/library"))?,
        };
        if lib.join("library.json").is_file() {
            walk.resolve_library_paths(&lib)?;
            let manifest = walk.catalogue(&lib)?;
            let path = PathBuf::from("assets/library/library.json");
            let out = stage.path().join(&path);
            fs::create_dir_all(out.parent().unwrap())?;
            fs::write(&out, serde_json::to_vec_pretty(&manifest)?)?;
            sizes.insert(path, out.metadata()?.len());
        } else {
            walk.warnings
                .push("Missing assets/library/library.json".into())
        }
    }
    let manifest = serde_json::to_vec_pretty(game)?;
    fs::write(stage.path().join("game.json"), &manifest)?;
    sizes.insert("game.json".into(), manifest.len() as u64);
    walk.files.insert(
        format!("{}.exe", game.name).into(),
        std::env::current_exe()?,
    );
    if let Some(library) = crate::render::fsr3::library_path() {
        for name in crate::render::fsr3::LIBRARIES {
            walk.files.insert(name.into(), library.with_file_name(name));
        }
        let licence = PathBuf::from("licenses/FidelityFX-SDK.txt");
        let out = stage.path().join(&licence);
        fs::create_dir_all(out.parent().unwrap())?;
        fs::write(&out, include_str!("../licenses/FidelityFX-SDK.txt"))?;
        sizes.insert(licence, out.metadata()?.len());
    }
    let total = walk.files.len();
    for (i, (path, src)) in walk.files.into_iter().enumerate() {
        let out = stage.path().join(&path);
        fs::create_dir_all(out.parent().unwrap())?;
        if out.try_exists()? {
            return Err(format!("Duplicate target {}", path.display()).into());
        }
        sizes.insert(path.clone(), fs::copy(src, out)?);
        progress(ExportProgress {
            path,
            completed: i + 1,
            total,
        });
    }
    fs::rename(stage.path(), &req.destination)?;
    Ok(ExportReport {
        destination: req.destination.clone(),
        total_bytes: sizes.values().sum(),
        sizes,
        warnings: walk.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn game() -> GameManifest {
        GameManifest {
            name: "Tiny Game".into(),
            start_scene: "demo.fw3d".into(),
            window_size: [640, 360],
            fullscreen: false,
            frame_generation: FrameGeneration::Off,
            latency: Default::default(),
            graphics: Quality::High,
            version: "1.0".into(),
        }
    }
    #[test]
    fn frame_generation_is_opt_in() {
        let mut json = serde_json::to_value(game()).unwrap();
        json.as_object_mut().unwrap().remove("frame_generation");
        let mode = |json: Value| {
            serde_json::from_value::<GameManifest>(json)
                .unwrap()
                .frame_generation
        };
        assert_eq!(mode(json.clone()), FrameGeneration::Off);
        for (value, expected) in [
            (json!(true), FrameGeneration::Fsr3),
            (json!(false), FrameGeneration::Off),
            (json!("fsr4"), FrameGeneration::Fsr4),
            (json!("fsr3.1"), FrameGeneration::Fsr3),
            (json!("off"), FrameGeneration::Off),
        ] {
            json["frame_generation"] = value;
            assert_eq!(mode(json.clone()), expected);
        }
    }

    #[test]
    fn demo_export_manifest_and_detection() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let exe = root.join("editor.exe");
        assert!(crate::launch::detect_game(&exe, &[])?.is_none());
        let scene = Scene::demo();
        storage::save(&root.join("demo.fw3d"), &scene, &[])?;
        let request = ExportRequest {
            manifest: game(),
            destination: root.join("out"),
            project_root: root.into(),
            library_root: None,
            additional_scenes: vec![],
        };
        let report = export_game(&request, &|p| assert!(p.completed <= p.total))?;
        let out = &report.destination;
        assert!(report.total_bytes > 0 && out.join("Tiny Game.exe").is_file());
        assert_eq!(storage::load(&out.join("demo.fw3d"))?.0.name, scene.name);
        assert_eq!(
            crate::launch::detect_game(&out.join("Tiny Game.exe"), &["--demo".into()])?
                .unwrap()
                .1,
            game()
        );
        assert_eq!(
            crate::launch::detect_game(&exe, &["--game".into(), out.display().to_string()])?
                .unwrap()
                .1,
            game()
        );
        assert!(export_game(&request, &|_| {}).is_err());
        fs::write(out.join("game.json"), "invalid")?;
        assert!(crate::launch::detect_game(&out.join("Tiny Game.exe"), &[]).is_err());
        Ok(())
    }
    #[test]
    fn dependency_walk_only_referenced_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for d in ["scripts", "materials", "assets/library"] {
            fs::create_dir_all(root.join(d))?
        }
        let expected = [
            "scripts/main.rhai",
            "scripts/util.rhai",
            "a.wav",
            "b.ogg",
            "materials/m.fwmat",
            "t.png",
            "assets/library/sky.hdr",
        ];
        for f in expected
            .into_iter()
            .chain(["unused.wav", "assets/library/other.hdr", ".env"])
        {
            fs::write(root.join(f), "")?;
        }
        fs::write(
            root.join("scripts/main.rhai"),
            r#"import "util" as x; // play_sound("unused.wav")"#,
        )?;
        fs::write(
            root.join("scripts/util.rhai"),
            r#"fn beep(){play_sound("b.ogg");}"#,
        )?;
        fs::write(
            root.join("materials/m.fwmat"),
            r#"{"nodes":[{"path":"t.png"}]}"#,
        )?;
        fs::write(root.join("assets/library/library.json"),json!({"format":library::MANIFEST_FORMAT,"version":library::MANIFEST_VERSION,"assets":[{"id":"sky","name":"Sky","category":"Test","license":"CC0-1.0","source_url":"https://example.invalid","kind":"hdri","files":{"1k":{"hdri":"sky.hdr"},"2k":{"hdri":"other.hdr"}}}]}).to_string())?;
        let mut scene = Scene::demo();
        scene.hdri = Some(library::LibrarySource {
            id: "sky".into(),
            resolution: "1k".into(),
            mesh: None,
        });
        let e = &mut scene.entities[0];
        e.components
            .insert("script".into(), json!({"path":"scripts/main.rhai"}));
        e.components
            .insert("audio_source".into(), json!({"clip":"a.wav"}));
        e.components
            .insert("graph_material".into(), json!({"path":"materials/m.fwmat"}));
        let mut walk = Walk::default();
        walk.scene(&scene, Path::new(""), root)?;
        let manifest = walk.catalogue(&root.join("assets/library"))?;
        assert_eq!(manifest.assets[0].files.len(), 1);
        assert_eq!(
            walk.files.into_keys().collect::<BTreeSet<_>>(),
            expected.map(PathBuf::from).into_iter().collect()
        );
        Ok(())
    }
    #[test]
    fn animators_export_library_animations_and_accept_an_empty_model() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let lib = root.join("library");
        fs::create_dir_all(lib.join("models/ual"))?;
        fs::copy(
            crate::animation::system::resolve_model(crate::animation::system::DEFAULT_MODEL),
            lib.join("models/ual/UAL.glb"),
        )?;
        fs::write(lib.join("library.json"),json!({"format":library::MANIFEST_FORMAT,"version":library::MANIFEST_VERSION,"assets":[{"id":"ual","name":"UAL","category":"Test","license":"CC0-1.0","source_url":"https://example.invalid","kind":"animation","files":{"1k":{"model":"models/ual/UAL.glb"}}}]}).to_string())?;
        let mut scene = Scene::demo();
        scene.entities[0].components.insert(
            crate::animation::system::ANIMATOR.into(),
            json!({"model":"","clip":"","libraries":[lib.join("models/ual/UAL.glb")]}),
        );
        // Absolute paths, as older editors stored them, become library-relative.
        portable_animator_paths(
            &mut scene,
            &root.canonicalize()?,
            Some(&lib.canonicalize()?),
        );
        assert_eq!(
            scene.entities[0].components[crate::animation::system::ANIMATOR]["libraries"][0],
            "models/ual/UAL.glb"
        );
        let mut walk = Walk::default();
        walk.scene(&scene, Path::new(""), root)?;
        assert!(walk.files.is_empty(), "nothing is read from the project");
        walk.resolve_library_paths(&lib)?;
        let manifest = walk.catalogue(&lib)?;
        assert_eq!(manifest.assets.len(), 1);
        assert!(
            walk.files
                .contains_key(Path::new("assets/library/models/ual/UAL.glb"))
        );
        assert!(walk.warnings.is_empty(), "{:?}", walk.warnings);
        // A non-glTF model is still refused.
        scene.entities[0].components.insert(
            crate::animation::system::ANIMATOR.into(),
            json!({"model":"hero.fbx"}),
        );
        assert!(Walk::default().scene(&scene, Path::new(""), root).is_err());
        Ok(())
    }
    #[test]
    fn blocked_paths_leave_no_partial_folder() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for path in [
            "../bad.wav",
            "config/token.wav",
            ".env",
            "key.pem",
            "C:/key.wav",
            "foo:secret.wav",
            "keys/key.png",
        ] {
            assert!(
                Walk::default()
                    .asset(root, Path::new(""), Path::new(path))
                    .is_err(),
                "{path}"
            );
        }
        let request = ExportRequest {
            manifest: game(),
            destination: root.join("out"),
            project_root: root.into(),
            library_root: None,
            additional_scenes: vec!["../bad.fw3d".into()],
        };
        storage::save(&root.join("demo.fw3d"), &Scene::demo(), &[])?;
        assert!(export_game(&request, &|_| {}).is_err());
        assert!(!request.destination.exists());
        assert_eq!(fs::read_dir(root)?.count(), 2);
        Ok(())
    }
}
