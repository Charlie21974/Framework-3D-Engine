//! The Framework Asset Library: a built-in collection of CC0 materials, models,
//! characters, animation libraries and HDR environments under `assets/library`, described by
//! `assets/library/library.json` (see `assets/library/README.md`).
//!
//! # API for the editor and the AI tool layer
//!
//! - [`installed`] returns the library shipped with the engine (found through
//!   `FRAMEWORK3D_LIBRARY` or an `assets/library` folder beside the executable
//!   or one of its ancestors), opened and validated once. [`Library::open`]
//!   opens any other library root.
//! - [`Library::search`] filters with a [`Query`]: free text (every word must
//!   match the id, name, category, tags, clips or authors; results are ranked), kind,
//!   category prefix (`"Nature"` matches `"Nature/Rock"`), required tags and a
//!   result limit. [`Library::categories`] lists category paths with counts.
//! - [`Library::entry`] looks up one asset by id (case-insensitive).
//! - [`Library::load_material`] builds renderer-ready [`SurfaceMaps`] and a
//!   scalar [`Material`]; [`Library::load_model`] imports a model as an
//!   [`Asset`] tagged with its [`LibrarySource`]; [`Library::hdri_path`] and
//!   [`hdri_list`] serve environments. [`LoadOptions`] chooses the resolution
//!   tier (falling back to the nearest available one) and an optional maximum
//!   texture size that downsizes on load.
//! - [`classify`], [`scan_material_folder`] and [`material_from_files`] are the
//!   automatic material recognition used by the library, by the model importer
//!   for untextured parts with sibling textures, and by "Import Material Folder".
//!
//! Decoded and repacked textures are cached per library (keyed by source files,
//! transform and size limit), so the same file is never decoded twice and
//! repeated loads share one `Arc` (and therefore one GPU texture).
#![allow(
    dead_code,
    reason = "library API for the editor and the AI tool layer; not every entry point has a caller yet"
)]

use std::{
    collections::{BTreeMap, HashMap},
    error::Error,
    fs, io,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::{
    assets::{self, Asset, AssetPart, SurfaceMaps, TextureImage},
    geometry::{Geometry, Mesh, MeshKind, Vertex},
    scene::Material,
};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const MANIFEST_FILE: &str = "library.json";
pub const MANIFEST_FORMAT: &str = "framework3d-library";
pub const MANIFEST_VERSION: u32 = 1;
/// Environment variable naming the library directory.
pub const LIBRARY_ENV: &str = "FRAMEWORK3D_LIBRARY";
/// Resolution used when a caller has no preference.
pub const DEFAULT_RESOLUTION: &str = "1k";
/// Resolution preferred for viewport environments.
pub const DEFAULT_HDRI_RESOLUTION: &str = "2k";

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Material,
    Model,
    Hdri,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
            Self::Model => "Model",
            Self::Hdri => "Environment",
        }
    }
}

/// A texture map role. Manifest keys and classifier results use these names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapSlot {
    Albedo,
    /// Tangent-space normal, OpenGL convention (green = +V). The renderer's convention.
    NormalGl,
    /// Tangent-space normal, DirectX convention (green = -V). Flipped on load.
    NormalDx,
    Roughness,
    /// Inverted roughness.
    Glossiness,
    Metallic,
    Ao,
    /// Packed R = ambient occlusion, G = roughness, B = metallic (Poly Haven "arm", "orm").
    Arm,
    /// glTF packing: G = roughness, B = metallic.
    MetallicRoughness,
    Height,
    Displacement,
    Emissive,
    Opacity,
    /// Specular level. Recognised so it is not mistaken for another map; unused.
    Specular,
}

impl MapSlot {
    pub fn label(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::NormalGl => "normal (OpenGL)",
            Self::NormalDx => "normal (DirectX)",
            Self::Roughness => "roughness",
            Self::Glossiness => "glossiness",
            Self::Metallic => "metallic",
            Self::Ao => "ambient occlusion",
            Self::Arm => "AO/roughness/metallic",
            Self::MetallicRoughness => "metallic-roughness",
            Self::Height => "height",
            Self::Displacement => "displacement",
            Self::Emissive => "emissive",
            Self::Opacity => "opacity",
            Self::Specular => "specular",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub generated: Option<String>,
    #[serde(default)]
    pub generator: Option<String>,
    pub assets: Vec<Entry>,
}

/// Browser filters distinguish the three kinds of glTF payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CatalogKind {
    Material,
    Model,
    Hdri,
    Character,
    Animation,
}

impl CatalogKind {
    pub const ALL: [Self; 5] = [
        Self::Material,
        Self::Model,
        Self::Hdri,
        Self::Character,
        Self::Animation,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Character => "Character",
            Self::Animation => "Animation",
            other => other.payload().label(),
        }
    }

    fn payload(self) -> Kind {
        match self {
            Self::Material => Kind::Material,
            Self::Hdri => Kind::Hdri,
            Self::Model | Self::Character | Self::Animation => Kind::Model,
        }
    }
}

/// Keep scene dispatch based on the payload while preserving the catalog kind.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(from = "CatalogEntry")]
pub struct Entry {
    #[serde(skip)]
    pub kind: Kind,
    #[serde(flatten)]
    data: CatalogEntry,
}

impl From<CatalogEntry> for Entry {
    fn from(data: CatalogEntry) -> Self {
        Self {
            kind: data.catalog_kind.payload(),
            data,
        }
    }
}

impl std::ops::Deref for Entry {
    type Target = CatalogEntry;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

// The exporter rewrites copied entries (previews, file lists) for the packaged manifest.
impl std::ops::DerefMut for Entry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CatalogEntry {
    pub id: String,
    pub name: String,
    #[serde(rename = "kind")]
    pub catalog_kind: CatalogKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive: Option<ArchiveSource>,
    /// Slash-separated browser path, e.g. `"Nature/Rock"`.
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// SPDX identifier, e.g. `"CC0-1.0"`.
    pub license: String,
    #[serde(default)]
    pub authors: Vec<String>,
    #[serde(default)]
    pub provider: String,
    pub source_url: String,
    /// Real-world size in metres: `[width, height]` for materials,
    /// `[width, height, depth]` (Y up) for models.
    #[serde(default)]
    pub size_m: Option<Vec<f32>>,
    /// Offline thumbnail, relative to the library root.
    #[serde(default)]
    pub preview: Option<String>,
    /// Files per resolution tier ("1k", "2k", "4k").
    pub files: BTreeMap<String, Files>,
    /// Estimated sun for HDR environments with a dominant sun.
    #[serde(default)]
    pub sun: Option<SunEstimate>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ArchiveSource {
    pub name: String,
    pub sha256: String,
    /// Library-relative destination to exact zip member.
    pub members: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Files {
    #[serde(default)]
    pub bytes: u64,
    /// Material maps by slot, relative to the library root.
    #[serde(default)]
    pub maps: BTreeMap<MapSlot, String>,
    /// glTF model, relative to the library root.
    #[serde(default)]
    pub model: Option<String>,
    /// Model textures (informational; the glTF references them).
    #[serde(default)]
    pub textures: Vec<String>,
    /// Radiance HDR panorama, relative to the library root.
    #[serde(default)]
    pub hdri: Option<String>,
}

/// The brightest region of an HDR panorama, when it holds at least 15 % of the
/// panorama's light. `direction` points towards the sun in engine space (Y up)
/// for `environment_rotation` 0; azimuth is measured from +X towards +Z.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct SunEstimate {
    pub direction: [f32; 3],
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
    #[serde(default)]
    pub energy_fraction: f32,
    #[serde(default)]
    pub estimated: bool,
}

/// Saved in scene files in place of embedded data for library-sourced assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LibrarySource {
    /// Library asset id (a model, a material, or an environment).
    pub id: String,
    /// Resolution tier that was loaded, e.g. `"1k"`.
    pub resolution: String,
    /// For material variants: the mesh the material was applied to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshSource>,
}

/// Where a material variant's mesh comes from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MeshSource {
    /// A built-in primitive, re-created with texture coordinates.
    Primitive(MeshKind),
    /// A part of another asset in the same scene (never another variant).
    Part { asset: u32, part: u32 },
}

// ---------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------

/// Load preferences shared by materials, models and environments.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LoadOptions {
    /// Preferred tier ("1k", "2k", "4k"); the nearest available one is used.
    pub resolution: String,
    /// Downsize textures whose longer side exceeds this many pixels.
    pub max_texture_size: Option<u32>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            resolution: DEFAULT_RESOLUTION.into(),
            max_texture_size: None,
        }
    }
}

impl LoadOptions {
    pub fn at(resolution: &str) -> Self {
        Self {
            resolution: resolution.into(),
            ..Self::default()
        }
    }
}

/// A search request. Empty fields do not filter.
#[derive(Clone, Debug, Default)]
pub struct Query {
    /// Words that must all match the id, name, category, tags, clips or authors.
    pub text: String,
    pub kind: Option<CatalogKind>,
    /// Category or category prefix, e.g. `"Nature"` or `"Nature/Rock"`.
    pub category: Option<String>,
    /// Tags that must all be present (case-insensitive).
    pub tags: Vec<String>,
    pub limit: Option<usize>,
}

/// A material ready for the renderer.
#[derive(Clone)]
pub struct LoadedMaterial {
    pub material: Material,
    pub maps: SurfaceMaps,
    /// The tier that was actually loaded.
    pub resolution: String,
}

/// An environment for the renderer and sky picker.
#[derive(Clone, Debug)]
pub struct HdriEntry {
    pub id: String,
    pub name: String,
    pub category: String,
    /// Preferred panorama (2K when available).
    pub path: PathBuf,
    /// Every available tier, lowest first.
    pub resolutions: Vec<(String, PathBuf)>,
    pub thumbnail: Option<PathBuf>,
    pub sun: Option<SunEstimate>,
    pub authors: Vec<String>,
    pub license: String,
    pub source_url: String,
}

/// Model parts shared by every placement of one library model.
type SharedParts = Arc<Vec<AssetPart>>;

pub struct Library {
    root: PathBuf,
    manifest: Manifest,
    index: HashMap<String, usize>,
    textures: TextureCache,
    models: Mutex<HashMap<(String, LoadOptions), SharedParts>>,
}

impl Library {
    /// Uninstalled local packs are optional. A missing preview uses the tile fallback.
    pub fn open(root: &Path) -> Result<Self> {
        let path = root.join(MANIFEST_FILE);
        let text = fs::read_to_string(&path)
            .map_err(|error| invalid(format!("Could not read {}: {error}", path.display())))?;
        let manifest: Manifest = serde_json::from_str(&text)
            .map_err(|error| invalid(format!("{} is malformed: {error}", path.display())))?;
        let mut library = Self::from_manifest(root, manifest)?;
        library.manifest.assets.retain(|entry| {
            entry.archive.is_none()
                || entry.files.values().any(|files| {
                    files
                        .model
                        .as_ref()
                        .is_some_and(|path| root.join(path).is_file())
                })
        });
        library.index.clear();
        for (index, entry) in library.manifest.assets.iter().enumerate() {
            library.index.insert(entry.id.to_ascii_lowercase(), index);
        }
        library.check_files()?;
        Ok(library)
    }

    /// Validate a manifest without touching the file system.
    pub fn from_manifest(root: &Path, manifest: Manifest) -> Result<Self> {
        if manifest.format != MANIFEST_FORMAT || manifest.version != MANIFEST_VERSION {
            return Err(invalid(format!(
                "Unsupported asset library manifest {} v{} (expected {MANIFEST_FORMAT} v{MANIFEST_VERSION})",
                manifest.format, manifest.version
            )));
        }
        let mut index = HashMap::with_capacity(manifest.assets.len());
        for (position, entry) in manifest.assets.iter().enumerate() {
            validate_entry(entry)?;
            if index
                .insert(entry.id.to_ascii_lowercase(), position)
                .is_some()
            {
                return Err(invalid(format!(
                    "Duplicate library asset id '{}'",
                    entry.id
                )));
            }
        }
        Ok(Self {
            root: root.to_path_buf(),
            manifest,
            index,
            textures: TextureCache::default(),
            models: Mutex::default(),
        })
    }

    fn check_files(&self) -> Result<()> {
        for entry in &self.manifest.assets {
            for relative in payload_paths(entry) {
                if !self.root.join(relative).is_file() {
                    return Err(invalid(format!(
                        "Library asset '{}' is missing {relative}",
                        entry.id
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn entries(&self) -> &[Entry] {
        &self.manifest.assets
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.index
            .get(&id.to_ascii_lowercase())
            .map(|&index| &self.manifest.assets[index])
    }

    fn require(&self, id: &str, kind: Kind) -> Result<&Entry> {
        let entry = self
            .entry(id)
            .ok_or_else(|| invalid(format!("The asset library has no asset '{id}'")))?;
        if entry.kind != kind {
            return Err(invalid(format!(
                "Library asset '{id}' is a {}, not a {}",
                entry.kind.label().to_lowercase(),
                kind.label().to_lowercase()
            )));
        }
        Ok(entry)
    }

    /// Absolute path of a file referenced by the manifest.
    pub fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }

    pub fn preview_path(&self, entry: &Entry) -> Option<PathBuf> {
        entry.preview.as_deref().map(|preview| self.path(preview))
    }

    /// Matching entries, best first (ties sorted by name).
    pub fn search(&self, query: &Query) -> Vec<&Entry> {
        let words = tokens(&query.text);
        let tags: Vec<String> = query.tags.iter().map(|tag| tag.to_lowercase()).collect();
        let category = query
            .category
            .as_deref()
            .map(str::trim)
            .filter(|category| !category.is_empty())
            .map(str::to_lowercase);
        let mut found: Vec<(u32, &Entry)> = self
            .manifest
            .assets
            .iter()
            .filter(|entry| query.kind.is_none_or(|kind| entry.catalog_kind == kind))
            .filter(|entry| {
                category.as_deref().is_none_or(|category| {
                    let own = entry.category.to_lowercase();
                    own == category || own.starts_with(&format!("{category}/"))
                })
            })
            .filter(|entry| {
                tags.iter()
                    .all(|tag| entry.tags.iter().any(|own| own.to_lowercase() == *tag))
            })
            .filter_map(|entry| score(entry, &words).map(|score| (score, entry)))
            .collect();
        found.sort_by(|(a_score, a), (b_score, b)| {
            b_score
                .cmp(a_score)
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        found
            .into_iter()
            .take(query.limit.unwrap_or(usize::MAX))
            .map(|(_, entry)| entry)
            .collect()
    }

    /// Category paths with their asset counts, sorted.
    pub fn categories(&self, kind: Option<CatalogKind>) -> BTreeMap<String, usize> {
        let mut categories = BTreeMap::new();
        for entry in &self.manifest.assets {
            if kind.is_none_or(|kind| entry.catalog_kind == kind) {
                *categories.entry(entry.category.clone()).or_insert(0) += 1;
            }
        }
        categories
    }

    /// The tier to load for `wanted`: exact, else the largest smaller one,
    /// else the smallest larger one.
    pub fn choose_resolution<'a>(&self, entry: &'a Entry, wanted: &str) -> Option<&'a str> {
        choose_resolution(entry.files.keys().map(String::as_str), wanted)
    }

    fn files<'a>(&self, entry: &'a Entry, wanted: &str) -> Result<(&'a str, &'a Files)> {
        let resolution = self
            .choose_resolution(entry, wanted)
            .ok_or_else(|| invalid(format!("Library asset '{}' has no files", entry.id)))?;
        Ok((resolution, &entry.files[resolution]))
    }

    pub fn load_material(&self, id: &str, options: &LoadOptions) -> Result<LoadedMaterial> {
        let entry = self.require(id, Kind::Material)?;
        let (resolution, files) = self.files(entry, &options.resolution)?;
        let maps: BTreeMap<MapSlot, PathBuf> = files
            .maps
            .iter()
            .map(|(&slot, relative)| (slot, self.path(relative)))
            .collect();
        let (material, maps) = material_from_files(&maps, options.max_texture_size, &self.textures)
            .map_err(|error| invalid(format!("Library material '{id}': {error}")))?;
        Ok(LoadedMaterial {
            material,
            maps,
            resolution: resolution.to_owned(),
        })
    }

    /// Import a library model as asset `asset_id`. Repeated loads with the same
    /// options share meshes and textures.
    pub fn load_model(&self, id: &str, options: &LoadOptions, asset_id: u32) -> Result<Asset> {
        let entry = self.require(id, Kind::Model)?;
        let (resolution, files) = self.files(entry, &options.resolution)?;
        let key = (
            entry.id.clone(),
            LoadOptions {
                resolution: resolution.to_owned(),
                max_texture_size: options.max_texture_size,
            },
        );
        let cached = self
            .models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        let parts = match cached {
            Some(parts) => parts,
            None => {
                let model = files
                    .model
                    .as_deref()
                    .ok_or_else(|| invalid(format!("Library model '{id}' lists no glTF file")))?;
                let mut asset = assets::import(&self.path(model), asset_id)
                    .map_err(|error| invalid(format!("Library model '{id}': {error}")))?;
                if let Some(max) = options.max_texture_size {
                    for part in &mut asset.parts {
                        part.maps.limit_size(max)?;
                    }
                }
                let parts = Arc::new(asset.parts);
                self.models
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key, Arc::clone(&parts));
                parts
            }
        };
        Ok(Asset {
            id: asset_id,
            name: entry.name.clone(),
            format: "Library glTF".into(),
            parts: parts.as_ref().clone(),
            source: Some(LibrarySource {
                id: entry.id.clone(),
                resolution: resolution.to_owned(),
                mesh: None,
            }),
        })
    }

    /// Apply library material `material_id` to `mesh`, producing a one-part
    /// "material variant" asset. The mesh `Arc` is shared, not copied.
    pub fn material_variant(
        &self,
        material_id: &str,
        options: &LoadOptions,
        mesh: (MeshSource, Arc<Mesh>),
        asset_id: u32,
        mesh_name: &str,
    ) -> Result<Asset> {
        let entry = self.require(material_id, Kind::Material)?;
        let loaded = self.load_material(material_id, options)?;
        let (source, mesh) = mesh;
        Ok(Asset {
            id: asset_id,
            name: format!("{} on {mesh_name}", entry.name),
            format: "Material variant".into(),
            parts: vec![AssetPart {
                name: mesh_name.to_owned(),
                mesh,
                material: loaded.material,
                maps: loaded.maps,
            }],
            source: Some(LibrarySource {
                id: entry.id.clone(),
                resolution: loaded.resolution,
                mesh: Some(source),
            }),
        })
    }

    /// Path of an environment panorama at the nearest available tier.
    pub fn hdri_path(&self, id: &str, resolution: &str) -> Result<PathBuf> {
        let entry = self.require(id, Kind::Hdri)?;
        let (_, files) = self.files(entry, resolution)?;
        let hdri = files
            .hdri
            .as_deref()
            .ok_or_else(|| invalid(format!("Library environment '{id}' lists no HDR file")))?;
        Ok(self.path(hdri))
    }

    pub fn hdri_list(&self) -> Vec<HdriEntry> {
        self.manifest
            .assets
            .iter()
            .filter(|entry| entry.kind == Kind::Hdri)
            .filter_map(|entry| {
                let mut resolutions: Vec<(String, PathBuf)> = entry
                    .files
                    .iter()
                    .filter_map(|(tier, files)| {
                        files
                            .hdri
                            .as_deref()
                            .map(|hdri| (tier.clone(), self.path(hdri)))
                    })
                    .collect();
                resolutions.sort_by_key(|(tier, _)| tier_pixels(tier));
                let preferred = self.choose_resolution(entry, DEFAULT_HDRI_RESOLUTION)?;
                let path = resolutions
                    .iter()
                    .find(|(tier, _)| tier == preferred)?
                    .1
                    .clone();
                Some(HdriEntry {
                    id: entry.id.clone(),
                    name: entry.name.clone(),
                    category: entry.category.clone(),
                    path,
                    resolutions,
                    thumbnail: self.preview_path(entry),
                    sun: entry.sun,
                    authors: entry.authors.clone(),
                    license: entry.license.clone(),
                    source_url: entry.source_url.clone(),
                })
            })
            .collect()
    }
}

/// The library shipped with the engine, opened once. `None` when it is not
/// installed or fails validation (see [`installed_status`] for the reason).
pub fn installed() -> Option<&'static Library> {
    installed_status().ok()
}

pub fn installed_status() -> std::result::Result<&'static Library, &'static str> {
    static LIBRARY: OnceLock<std::result::Result<Library, String>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let root = find_root().ok_or_else(|| {
                format!(
                    "The Framework Asset Library was not found (set {LIBRARY_ENV} or keep assets/library beside the engine)."
                )
            })?;
            Library::open(&root).map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(String::as_str)
}

/// Every environment of the installed library, for the renderer and sky picker.
pub fn hdri_list() -> Vec<HdriEntry> {
    installed().map_or_else(Vec::new, Library::hdri_list)
}

fn find_root() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(LIBRARY_ENV).map(PathBuf::from) {
        return path.join(MANIFEST_FILE).is_file().then_some(path);
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .skip(1)
        .chain(std::iter::once(Path::new(".")))
        .map(|directory| directory.join("assets").join("library"))
        .find(|root| root.join(MANIFEST_FILE).is_file())
}

fn validate_entry(entry: &Entry) -> Result<()> {
    let id_ok = !entry.id.is_empty()
        && entry
            .id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !id_ok {
        return Err(invalid(format!("Invalid library asset id '{}'", entry.id)));
    }
    if entry.name.trim().is_empty() || entry.category.trim().is_empty() {
        return Err(invalid(format!(
            "Library asset '{}' needs a name and a category",
            entry.id
        )));
    }
    if entry.license.trim().is_empty() || entry.source_url.trim().is_empty() {
        return Err(invalid(format!(
            "Library asset '{}' must record its license and source",
            entry.id
        )));
    }
    if entry.files.is_empty() {
        return Err(invalid(format!(
            "Library asset '{}' has no files",
            entry.id
        )));
    }
    for (tier, files) in &entry.files {
        if tier_pixels(tier).is_none() {
            return Err(invalid(format!(
                "Library asset '{}' has an unknown resolution '{tier}'",
                entry.id
            )));
        }
        let complete = match entry.kind {
            Kind::Material => {
                files.maps.contains_key(&MapSlot::Albedo)
                    || files.maps.contains_key(&MapSlot::NormalGl)
            }
            Kind::Model => files.model.is_some(),
            Kind::Hdri => files.hdri.is_some(),
        };
        if !complete {
            return Err(invalid(format!(
                "Library {} '{}' lacks its main file at {tier}",
                entry.kind.label().to_lowercase(),
                entry.id
            )));
        }
    }
    for path in payload_paths(entry).chain(entry.preview.as_deref()) {
        if !safe_relative(path) {
            return Err(invalid(format!(
                "Library asset '{}' references an unsafe path '{path}'",
                entry.id
            )));
        }
    }
    Ok(())
}

fn payload_paths(entry: &Entry) -> impl Iterator<Item = &str> {
    entry
        .files
        .values()
        .flat_map(|files| {
            files
                .maps
                .values()
                .map(String::as_str)
                .chain(files.model.as_deref())
                .chain(files.hdri.as_deref())
                .chain(files.textures.iter().map(String::as_str))
        })
        .chain(
            entry
                .archive
                .iter()
                .flat_map(|archive| archive.members.keys().map(String::as_str)),
        )
}

fn safe_relative(path: &str) -> bool {
    let path = Path::new(path);
    !path.as_os_str().is_empty()
        && !path.to_string_lossy().contains(':')
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
}

/// Pixels on the longer side for a tier name such as "2k" or "512".
pub fn tier_pixels(tier: &str) -> Option<u32> {
    let tier = tier.trim().to_ascii_lowercase();
    if let Some(thousands) = tier.strip_suffix('k') {
        return thousands.parse::<u32>().ok()?.checked_mul(1024);
    }
    tier.strip_suffix("px").unwrap_or(&tier).parse().ok()
}

fn choose_resolution<'a>(
    available: impl Iterator<Item = &'a str>,
    wanted: &str,
) -> Option<&'a str> {
    let wanted_pixels = tier_pixels(wanted).unwrap_or(1024);
    let mut tiers: Vec<(u32, &str)> = available
        .filter_map(|tier| tier_pixels(tier).map(|pixels| (pixels, tier)))
        .collect();
    tiers.sort_unstable();
    tiers
        .iter()
        .rev()
        .find(|(pixels, _)| *pixels <= wanted_pixels)
        .or_else(|| tiers.first())
        .map(|(_, tier)| *tier)
}

fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Rank an entry for the query words; `None` if a word matches nothing.
fn score(entry: &Entry, words: &[String]) -> Option<u32> {
    let id = entry.id.to_lowercase();
    let name_words = tokens(&entry.name);
    let category_words = tokens(&entry.category);
    let tag_words: Vec<String> = entry
        .tags
        .iter()
        .chain(&entry.clips)
        .flat_map(|tag| tokens(tag))
        .collect();
    let author_words: Vec<String> = entry
        .authors
        .iter()
        .flat_map(|author| tokens(author))
        .collect();
    let id_words = tokens(&id);
    let mut total = 0;
    for word in words {
        let exact = |list: &[String]| list.iter().any(|item| item == word);
        let prefix = |list: &[String]| list.iter().any(|item| item.starts_with(word.as_str()));
        let points = if id == *word {
            10
        } else if exact(&name_words) || exact(&id_words) {
            6
        } else if exact(&tag_words) || exact(&category_words) {
            4
        } else if prefix(&name_words) || prefix(&id_words) {
            3
        } else if prefix(&tag_words) || prefix(&category_words) || exact(&author_words) {
            2
        } else if id.contains(word.as_str()) || prefix(&author_words) {
            1
        } else {
            return None;
        };
        total += points;
    }
    Some(total)
}

fn invalid(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

// ---------------------------------------------------------------------------
// Material recognition
// ---------------------------------------------------------------------------

/// A texture file recognised by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classified {
    pub slot: MapSlot,
    /// Normalised material name shared by the maps of one material, e.g.
    /// `"brick_wall_001"` for `brick_wall_001_nor_gl_1k.jpg`.
    pub key: String,
    /// Resolution hint in pixels from tokens like "1k" or "2048".
    pub resolution: Option<u32>,
}

/// Image formats the engine can load as material textures.
pub const TEXTURE_EXTENSIONS: [&str; 3] = ["png", "jpg", "jpeg"];

/// Recognise a texture's map slot from its file name.
///
/// Understands Poly Haven (`_diff`, `_nor_gl`, `_nor_dx`, `_rough`, `_arm`,
/// `_disp`, `_ao`, `_spec`, `_alpha`), ambientCG (`_Color`, `_NormalGL`,
/// `_NormalDX`, `_Roughness`, `_Metalness`, `_AmbientOcclusion`,
/// `_Displacement`, `_Opacity`, `_Emission`) and generic names (`albedo`,
/// `basecolor`, `diffuse`, `normal`, `rough`, `gloss`, `metal`, `ao`, `orm`,
/// `height`, `bump`, `emissive`, `opacity`, `alpha`, ...). Words are split at
/// separators and camelCase; the last meaningful word (ignoring resolution
/// and format words such as `1k`, `2048`, `jpg`) decides. A normal map without
/// a `gl`/`dx` hint is assumed to be OpenGL.
pub fn classify(file_name: &str) -> Option<Classified> {
    let path = Path::new(file_name);
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    if !TEXTURE_EXTENSIONS.contains(&extension.as_str()) {
        return None;
    }
    let words = split_words(path.file_stem()?.to_str()?);
    let mut resolution = None;
    let mut end = words.len();
    while end > 0 && ignorable(&words[end - 1]) {
        resolution = resolution.or_else(|| resolution_hint(&words[end - 1]));
        end -= 1;
    }
    let meaningful = &words[..end];
    let (slot, used) = slot_from_words(meaningful)?;
    let key_words: Vec<&str> = meaningful[..meaningful.len() - used]
        .iter()
        .filter(|word| !ignorable(word))
        .map(String::as_str)
        .collect();
    for word in &meaningful[..meaningful.len() - used] {
        resolution = resolution.or_else(|| resolution_hint(word));
    }
    Some(Classified {
        slot,
        key: key_words.join("_"),
        resolution,
    })
}

fn split_words(stem: &str) -> Vec<String> {
    let mut words = Vec::new();
    for chunk in stem.split(|c: char| !c.is_ascii_alphanumeric()) {
        let chars: Vec<char> = chunk.chars().collect();
        let mut start = 0;
        for index in 1..chars.len() {
            let (previous, current) = (chars[index - 1], chars[index]);
            let next_lower = chars.get(index + 1).is_some_and(char::is_ascii_lowercase);
            // "normalGL" -> normal|GL, "AOMap" -> AO|Map; digits stay attached.
            if (previous.is_ascii_lowercase() && current.is_ascii_uppercase())
                || (previous.is_ascii_uppercase() && current.is_ascii_uppercase() && next_lower)
            {
                words.push(chars[start..index].iter().collect::<String>());
                start = index;
            }
        }
        if start < chars.len() {
            words.push(chars[start..].iter().collect::<String>());
        }
    }
    let mut merged: Vec<String> = Vec::with_capacity(words.len());
    for word in words.into_iter().map(|word| word.to_ascii_lowercase()) {
        // camelCase splits "DirectX" and "OpenGL"; join them back.
        match (merged.last().map(String::as_str), word.as_str()) {
            (Some("direct"), "x") | (Some("open"), "gl") => {
                if let Some(last) = merged.last_mut() {
                    last.push_str(&word);
                }
            }
            _ if !word.is_empty() => merged.push(word),
            _ => {}
        }
    }
    merged
}

fn resolution_hint(word: &str) -> Option<u32> {
    let pixels = tier_pixels(word)?;
    (word.ends_with('k') || (64..=16384).contains(&pixels)).then_some(pixels)
}

fn ignorable(word: &str) -> bool {
    matches!(
        word,
        "jpg" | "jpeg" | "png" | "tga" | "exr" | "map" | "tex" | "texture" | "srgb" | "linear"
    ) || (word.ends_with('k') && word[..word.len() - 1].parse::<u32>().is_ok())
        || word.parse::<u32>().is_ok_and(|value| value >= 256)
}

fn slot_from_words(words: &[String]) -> Option<(MapSlot, usize)> {
    let last = words.last()?.as_str();
    let previous = words
        .len()
        .checked_sub(2)
        .map(|index| words[index].as_str());
    let is_normal = |word: &str| matches!(word, "nor" | "nrm" | "norm" | "normal" | "normals");
    // Two-word names first.
    if let Some(previous) = previous {
        let pair = match (previous, last) {
            (normal, "gl" | "opengl" | "ogl") if is_normal(normal) => Some(MapSlot::NormalGl),
            (normal, "dx" | "directx" | "d3d") if is_normal(normal) => Some(MapSlot::NormalDx),
            ("base" | "basecolor", "color" | "colour") => Some(MapSlot::Albedo),
            ("ambient", "occlusion") => Some(MapSlot::Ao),
            ("metallic" | "metal", "roughness" | "rough") => Some(MapSlot::MetallicRoughness),
            ("occlusion", "roughness") => None,
            _ => None,
        };
        if let Some(slot) = pair {
            return Some((slot, 2));
        }
        // "occlusion_roughness_metallic" (glTF ORM).
        if words.len() >= 3
            && words[words.len() - 3] == "occlusion"
            && previous == "roughness"
            && matches!(last, "metallic" | "metalness")
        {
            return Some((MapSlot::Arm, 3));
        }
    }
    let slot = match last {
        "albedo" | "basecolor" | "basecolour" | "diffuse" | "diff" | "color" | "colour" | "col"
        | "base" => MapSlot::Albedo,
        "normalgl" | "norgl" | "nrmgl" => MapSlot::NormalGl,
        "normaldx" | "nordx" | "nrmdx" => MapSlot::NormalDx,
        word if is_normal(word) => MapSlot::NormalGl,
        "rough" | "roughness" | "rgh" => MapSlot::Roughness,
        "gloss" | "glossiness" | "smoothness" => MapSlot::Glossiness,
        "metal" | "metallic" | "metalness" | "mtl" => MapSlot::Metallic,
        "ao" | "occlusion" | "ambientocclusion" | "occ" => MapSlot::Ao,
        "arm" | "orm" => MapSlot::Arm,
        "metallicroughness" => MapSlot::MetallicRoughness,
        "height" | "bump" | "heightmap" => MapSlot::Height,
        "disp" | "displacement" | "displace" => MapSlot::Displacement,
        "emissive" | "emission" | "emit" | "glow" | "emissivecolor" => MapSlot::Emissive,
        "opacity" | "alpha" | "transparency" | "cutout" | "mask" => MapSlot::Opacity,
        "spec" | "specular" | "specularlevel" => MapSlot::Specular,
        // Single letters only with a material name before them ("rock_n.png").
        "d" | "a" if words.len() > 1 => MapSlot::Albedo,
        "n" if words.len() > 1 => MapSlot::NormalGl,
        "r" if words.len() > 1 => MapSlot::Roughness,
        "m" if words.len() > 1 => MapSlot::Metallic,
        "e" if words.len() > 1 => MapSlot::Emissive,
        "h" if words.len() > 1 => MapSlot::Height,
        _ => return None,
    };
    Some((slot, 1))
}

/// Texture files of one material found in a folder.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialSet {
    pub key: String,
    pub files: BTreeMap<MapSlot, PathBuf>,
}

/// Group the recognised textures of `directory` (not recursive) by material
/// key. When a slot appears at several resolutions, the largest up to 2K wins
/// (else the smallest). Sets are sorted by key.
pub fn scan_material_folder(directory: &Path) -> Result<Vec<MaterialSet>> {
    let mut found: BTreeMap<String, BTreeMap<MapSlot, (Option<u32>, PathBuf)>> = BTreeMap::new();
    let entries = fs::read_dir(directory)
        .map_err(|error| invalid(format!("Could not read {}: {error}", directory.display())))?;
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(classified) = name.to_str().and_then(classify) else {
            continue;
        };
        let slots = found.entry(classified.key).or_default();
        let candidate = (classified.resolution, entry.path());
        match slots.get(&classified.slot) {
            Some(existing) if !prefer_resolution(candidate.0, existing.0) => {}
            _ => {
                slots.insert(classified.slot, candidate);
            }
        }
    }
    Ok(found
        .into_iter()
        .map(|(key, slots)| MaterialSet {
            key,
            files: slots
                .into_iter()
                .map(|(slot, (_, path))| (slot, path))
                .collect(),
        })
        .collect())
}

fn prefer_resolution(candidate: Option<u32>, existing: Option<u32>) -> bool {
    const LIMIT: u32 = 2048;
    match (candidate, existing) {
        (Some(candidate), Some(existing)) => match (candidate <= LIMIT, existing <= LIMIT) {
            (true, true) => candidate > existing,
            (true, false) => true,
            (false, true) => false,
            (false, false) => candidate < existing,
        },
        (Some(_), None) => false,
        (None, _) => false,
    }
}

/// Pick the material set best matching `name` (a part or material name):
/// equal keys first, then keys contained in the name or vice versa, else the
/// only set present. Only sets with a color or normal map qualify.
pub fn match_material_set<'a>(sets: &'a [MaterialSet], name: &str) -> Option<&'a MaterialSet> {
    let usable: Vec<&MaterialSet> = sets
        .iter()
        .filter(|set| {
            set.files.contains_key(&MapSlot::Albedo)
                || set.files.contains_key(&MapSlot::NormalGl)
                || set.files.contains_key(&MapSlot::NormalDx)
        })
        .collect();
    let wanted = split_words(name).join("_");
    if wanted.is_empty() {
        return (usable.len() == 1).then(|| usable[0]);
    }
    usable
        .iter()
        .find(|set| set.key == wanted)
        .or_else(|| {
            usable
                .iter()
                .filter(|set| {
                    !set.key.is_empty() && (wanted.contains(&set.key) || set.key.contains(&wanted))
                })
                .max_by_key(|set| set.key.len())
        })
        .copied()
        .or_else(|| (usable.len() == 1).then(|| usable[0]))
}

/// Shared cache of decoded and repacked textures.
#[derive(Default)]
pub struct TextureCache {
    entries: Mutex<HashMap<TextureKey, Arc<TextureImage>>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum TextureKey {
    File {
        path: PathBuf,
        flip_green: bool,
        max: Option<u32>,
    },
    Packed {
        ao: Option<PathBuf>,
        rough: Option<PathBuf>,
        gloss: Option<PathBuf>,
        metal: Option<PathBuf>,
        max: Option<u32>,
    },
    WithAlpha {
        color: PathBuf,
        opacity: PathBuf,
        max: Option<u32>,
    },
}

impl TextureCache {
    fn get_or_load(
        &self,
        key: TextureKey,
        load: impl FnOnce() -> Result<TextureImage>,
    ) -> Result<Arc<TextureImage>> {
        if let Some(texture) = self
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(texture));
        }
        let texture = Arc::new(load()?);
        Ok(Arc::clone(
            self.entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key)
                .or_insert(texture),
        ))
    }

    /// Number of cached textures.
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn file(&self, path: &Path, max: Option<u32>) -> Result<Arc<TextureImage>> {
        self.get_or_load(
            TextureKey::File {
                path: path.to_path_buf(),
                flip_green: false,
                max,
            },
            || limited(read_texture(path)?, max),
        )
    }

    fn flipped_normal(&self, path: &Path, max: Option<u32>) -> Result<Arc<TextureImage>> {
        self.get_or_load(
            TextureKey::File {
                path: path.to_path_buf(),
                flip_green: true,
                max,
            },
            || {
                let mut pixels = read_texture(path)?.decode()?;
                flip_green(&mut pixels);
                limited(TextureImage::from_rgba(&pixels)?, max)
            },
        )
    }
}

fn read_texture(path: &Path) -> Result<TextureImage> {
    TextureImage::from_file(path).map_err(|error| {
        invalid(format!(
            "Could not read texture {}: {error}",
            path.display()
        ))
    })
}

fn limited(texture: TextureImage, max: Option<u32>) -> Result<TextureImage> {
    match max {
        Some(max) => Ok(texture.downsized(max)?.unwrap_or(texture)),
        None => Ok(texture),
    }
}

/// Convert a DirectX normal map to OpenGL (or back) by inverting green.
pub fn flip_green(pixels: &mut image::RgbaImage) {
    for pixel in pixels.pixels_mut() {
        pixel.0[1] = 255 - pixel.0[1];
    }
}

/// Pack separate grayscale maps into the renderer layout: R = ambient
/// occlusion, G = roughness, B = metallic. Missing maps become 255 (so the
/// scalar material factor applies unchanged). Glossiness is inverted into
/// roughness. Inputs of different sizes are resampled to the largest one.
pub fn pack_arm(
    ao: Option<&image::RgbaImage>,
    roughness: Option<&image::RgbaImage>,
    glossiness: Option<&image::RgbaImage>,
    metallic: Option<&image::RgbaImage>,
) -> Option<image::RgbaImage> {
    let inputs = [ao, roughness, glossiness, metallic];
    let (width, height) = inputs
        .iter()
        .flatten()
        .map(|image| image.dimensions())
        .max_by_key(|&(width, height)| u64::from(width) * u64::from(height))?;
    fn fitted(
        image: Option<&image::RgbaImage>,
        width: u32,
        height: u32,
    ) -> Option<std::borrow::Cow<'_, image::RgbaImage>> {
        image.map(|image| {
            if image.dimensions() == (width, height) {
                std::borrow::Cow::Borrowed(image)
            } else {
                std::borrow::Cow::Owned(image::imageops::resize(
                    image,
                    width,
                    height,
                    image::imageops::FilterType::Triangle,
                ))
            }
        })
    }
    let [ao, roughness, glossiness, metallic] = inputs.map(|image| fitted(image, width, height));
    let sample = |image: &Option<std::borrow::Cow<'_, image::RgbaImage>>, x, y| {
        image.as_ref().map(|image| image.get_pixel(x, y).0[0])
    };
    Some(image::RgbaImage::from_fn(width, height, |x, y| {
        let rough = sample(&roughness, x, y)
            .or_else(|| sample(&glossiness, x, y).map(|gloss| 255 - gloss))
            .unwrap_or(255);
        image::Rgba([
            sample(&ao, x, y).unwrap_or(255),
            rough,
            sample(&metallic, x, y).unwrap_or(255),
            255,
        ])
    }))
}

/// Copy the opacity map's first channel into the color map's alpha.
pub fn merge_alpha(color: &mut image::RgbaImage, opacity: &image::RgbaImage) {
    let resized;
    let opacity = if opacity.dimensions() == color.dimensions() {
        opacity
    } else {
        resized = image::imageops::resize(
            opacity,
            color.width(),
            color.height(),
            image::imageops::FilterType::Triangle,
        );
        &resized
    };
    for (pixel, mask) in color.pixels_mut().zip(opacity.pixels()) {
        pixel.0[3] = mask.0[0];
    }
}

/// Build renderer maps and scalar factors from classified texture files.
///
/// - Albedo is used as is (sRGB); an opacity map is merged into its alpha and
///   enables a 0.5 alpha cutoff.
/// - OpenGL normals are used as is; DirectX normals get green inverted.
/// - ARM/ORM maps serve as both `metal_rough` and `occlusion`. A glTF
///   metallic-roughness map is used as `metal_rough`. Separate roughness,
///   glossiness, metallic and AO maps are packed into one lossless PNG.
/// - Scalar roughness/metallic become 1.0 when a map supplies them (the shader
///   multiplies factor and texel); without a metallic map metallic is 0.
/// - Height/displacement, emissive and opacity are kept in the extra slots.
pub fn material_from_files(
    files: &BTreeMap<MapSlot, PathBuf>,
    max: Option<u32>,
    cache: &TextureCache,
) -> Result<(Material, SurfaceMaps)> {
    if !files.contains_key(&MapSlot::Albedo)
        && !files.contains_key(&MapSlot::NormalGl)
        && !files.contains_key(&MapSlot::NormalDx)
    {
        return Err(invalid(
            "The material has neither a color nor a normal map.",
        ));
    }
    let mut maps = SurfaceMaps::default();
    let mut material = Material {
        color: if files.contains_key(&MapSlot::Albedo) {
            [1.0; 3]
        } else {
            Material::default().color
        },
        metallic: 0.0,
        roughness: Material::default().roughness,
    };
    let opacity = files.get(&MapSlot::Opacity);
    if let Some(opacity) = opacity {
        maps.opacity = Some(cache.file(opacity, max)?);
    }
    if let Some(color) = files.get(&MapSlot::Albedo) {
        maps.base_color = Some(match opacity {
            Some(opacity) => cache.get_or_load(
                TextureKey::WithAlpha {
                    color: color.clone(),
                    opacity: opacity.clone(),
                    max,
                },
                || {
                    let mut pixels = read_texture(color)?.decode()?;
                    merge_alpha(&mut pixels, &read_texture(opacity)?.decode()?);
                    limited(TextureImage::from_rgba(&pixels)?, max)
                },
            )?,
            None => cache.file(color, max)?,
        });
        if opacity.is_some() {
            maps.alpha_cutoff = Some(0.5);
        }
    }
    maps.normal = match (files.get(&MapSlot::NormalGl), files.get(&MapSlot::NormalDx)) {
        (Some(gl), _) => Some(cache.file(gl, max)?),
        (None, Some(dx)) => Some(cache.flipped_normal(dx, max)?),
        (None, None) => None,
    };
    if let Some(arm) = files.get(&MapSlot::Arm) {
        let packed = cache.file(arm, max)?;
        maps.occlusion = Some(Arc::clone(&packed));
        maps.metal_rough = Some(packed);
        material.metallic = 1.0;
        material.roughness = 1.0;
    } else {
        let packed_gltf = files.get(&MapSlot::MetallicRoughness);
        let ao = files.get(&MapSlot::Ao);
        let rough = files.get(&MapSlot::Roughness);
        let gloss = files.get(&MapSlot::Glossiness);
        let metal = files.get(&MapSlot::Metallic);
        if let Some(packed) = packed_gltf {
            maps.metal_rough = Some(cache.file(packed, max)?);
            material.metallic = 1.0;
            material.roughness = 1.0;
        }
        let separate_channels =
            packed_gltf.is_none() && (rough.is_some() || gloss.is_some() || metal.is_some());
        if separate_channels || ao.is_some() {
            let channel = |path: Option<&PathBuf>| path.filter(|_| separate_channels).cloned();
            let (ao, rough_path, gloss_path, metal_path) =
                (ao.cloned(), channel(rough), channel(gloss), channel(metal));
            let key = TextureKey::Packed {
                ao: ao.clone(),
                rough: rough_path.clone(),
                gloss: gloss_path.clone(),
                metal: metal_path.clone(),
                max,
            };
            let packed = cache.get_or_load(key, || {
                let decode = |path: &Option<PathBuf>| -> Result<Option<image::RgbaImage>> {
                    path.as_deref()
                        .map(|path| -> Result<image::RgbaImage> {
                            Ok(read_texture(path)?.decode()?)
                        })
                        .transpose()
                };
                let pixels = pack_arm(
                    decode(&ao)?.as_ref(),
                    decode(&rough_path)?.as_ref(),
                    decode(&gloss_path)?.as_ref(),
                    decode(&metal_path)?.as_ref(),
                )
                .ok_or_else(|| invalid("No maps to pack"))?;
                limited(TextureImage::from_rgba(&pixels)?, max)
            })?;
            let ao = ao.as_ref();
            if ao.is_some() {
                maps.occlusion = Some(Arc::clone(&packed));
            }
            if separate_channels {
                maps.metal_rough = Some(packed);
                if rough.is_some() || gloss.is_some() {
                    material.roughness = 1.0;
                }
                if metal.is_some() {
                    material.metallic = 1.0;
                }
            }
        }
    }
    if let Some(height) = files
        .get(&MapSlot::Height)
        .or_else(|| files.get(&MapSlot::Displacement))
    {
        maps.height = Some(cache.file(height, max)?);
    }
    if let Some(emissive) = files.get(&MapSlot::Emissive) {
        maps.emissive = Some(cache.file(emissive, max)?);
    }
    Ok((material, maps))
}

/// "Import Material Folder": recognise the textures in `directory` and build
/// the best-populated material (ties: first by name). The result is embedded
/// in scenes like any user import.
pub fn import_material_folder(
    directory: &Path,
    max: Option<u32>,
) -> Result<(String, Material, SurfaceMaps)> {
    let sets = scan_material_folder(directory)?;
    let best = sets
        .iter()
        .filter(|set| {
            set.files.contains_key(&MapSlot::Albedo)
                || set.files.contains_key(&MapSlot::NormalGl)
                || set.files.contains_key(&MapSlot::NormalDx)
        })
        .max_by(|a, b| {
            a.files
                .len()
                .cmp(&b.files.len())
                .then_with(|| b.key.cmp(&a.key))
        })
        .ok_or_else(|| {
            invalid(format!(
                "No material textures were recognised in {} (expected names like rock_albedo.png, rock_normal.png, rock_roughness.png).",
                directory.display()
            ))
        })?;
    let (material, maps) = material_from_files(&best.files, max, &TextureCache::default())?;
    let name = if best.key.is_empty() {
        directory.file_name().map_or_else(
            || "Material".into(),
            |name| name.to_string_lossy().into_owned(),
        )
    } else {
        best.key.replace('_', " ")
    };
    Ok((name, material, maps))
}

// ---------------------------------------------------------------------------
// Material variants
// ---------------------------------------------------------------------------

/// The mesh a material variant for `kind` should use, flattening variants of
/// variants, plus a display name.
pub fn variant_mesh(kind: MeshKind, assets: &[Asset]) -> Result<(MeshSource, Arc<Mesh>, String)> {
    let source = match kind {
        MeshKind::Imported { asset, part } => {
            let owner = assets
                .iter()
                .find(|candidate| candidate.id == asset)
                .ok_or_else(|| invalid(format!("Asset {asset} is not loaded")))?;
            match owner.source.as_ref().and_then(|source| source.mesh) {
                Some(original) => original,
                None => MeshSource::Part { asset, part },
            }
        }
        primitive => MeshSource::Primitive(primitive),
    };
    let (mesh, name) = resolve_mesh(source, assets)?;
    Ok((source, mesh, name))
}

/// Resolve a variant's mesh source against the scene's assets.
pub fn resolve_mesh(source: MeshSource, assets: &[Asset]) -> Result<(Arc<Mesh>, String)> {
    match source {
        MeshSource::Primitive(kind) => textured_primitive(kind)
            .map(|mesh| (mesh, kind.label().to_owned()))
            .ok_or_else(|| invalid(format!("{} cannot carry a material", kind.label()))),
        MeshSource::Part { asset, part } => {
            let owner = assets
                .iter()
                .find(|candidate| candidate.id == asset)
                .ok_or_else(|| {
                    invalid(format!("Material variant references missing asset {asset}"))
                })?;
            let entry = owner.parts.get(part as usize).ok_or_else(|| {
                invalid(format!(
                    "Material variant references missing part {part} of asset {asset}"
                ))
            })?;
            Ok((Arc::clone(&entry.mesh), entry.name.clone()))
        }
    }
}

/// Built-in primitives with texture coordinates (the renderer's primitives
/// have none). Sphere and box get proper unwraps; other shapes a box
/// projection of their geometry at 1 UV unit per metre.
pub fn textured_primitive(kind: MeshKind) -> Option<Arc<Mesh>> {
    static MESHES: OnceLock<Mutex<HashMap<MeshKind, Arc<Mesh>>>> = OnceLock::new();
    if matches!(kind, MeshKind::Imported { .. }) {
        return None;
    }
    let mut meshes = MESHES
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(mesh) = meshes.get(&kind) {
        return Some(Arc::clone(mesh));
    }
    let mesh = match kind {
        MeshKind::Sphere => uv_sphere(64, 32),
        MeshKind::Cube => uv_box(),
        other => box_projected(Geometry::new().mesh(other)?),
    };
    let mesh = Arc::new(mesh);
    meshes.insert(kind, Arc::clone(&mesh));
    Some(mesh)
}

/// Radius 0.5, like the renderer's sphere. U wraps twice around (about 1.6 m
/// per repeat), V runs from the north pole (image top) to the south pole.
fn uv_sphere(sides: u32, rings: u32) -> Mesh {
    let mut mesh = Mesh::default();
    for ring in 0..=rings {
        let polar = std::f32::consts::PI * ring as f32 / rings as f32;
        let (radius, y) = polar.sin_cos();
        for side in 0..=sides {
            let azimuth = std::f32::consts::TAU * side as f32 / sides as f32;
            // Increasing azimuth runs east (towards -Z from +X when seen from above),
            // so the texture is not mirrored on the outside.
            let normal = Vec3::new(radius * azimuth.cos(), y, -radius * azimuth.sin());
            mesh.vertices.push(Vertex {
                position: (normal * 0.5).into(),
                normal: normal.normalize_or(Vec3::Y).into(),
                uv: [2.0 * side as f32 / sides as f32, ring as f32 / rings as f32],
            });
        }
    }
    let row = sides + 1;
    for ring in 0..rings {
        for side in 0..sides {
            let a = ring * row + side;
            let (b, c, d) = (a + 1, a + row + 1, a + row);
            push_outward(&mut mesh, [a, d, c]);
            push_outward(&mut mesh, [a, c, b]);
        }
    }
    mesh
}

/// Unit cube; each face shows the full texture upright (V down = -Y on the
/// sides; on top and bottom V runs towards +Z).
fn uv_box() -> Mesh {
    let mut mesh = Mesh::default();
    let faces = [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
    ];
    for (normal, right, up) in faces {
        let first = mesh.vertices.len() as u32;
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let position = normal * 0.5 + right * (u - 0.5) + up * (0.5 - v);
            mesh.vertices.push(Vertex {
                position: position.into(),
                normal: normal.into(),
                uv: [u, v],
            });
        }
        push_outward(&mut mesh, [first, first + 1, first + 2]);
        push_outward(&mut mesh, [first, first + 2, first + 3]);
    }
    mesh
}

/// Copy a mesh, splitting vertices so each triangle projects along its
/// dominant normal axis (1 UV unit per metre).
fn box_projected(source: &Mesh) -> Mesh {
    let mut mesh = Mesh::default();
    for triangle in source.indices.as_chunks::<3>().0 {
        let corners = triangle.map(|index| source.vertices[index as usize]);
        let [a, b, c] = corners.map(|vertex| Vec3::from(vertex.position));
        let face = (b - a).cross(c - a);
        let axis = face.abs().max_position();
        let first = mesh.vertices.len() as u32;
        for vertex in corners {
            let p = Vec3::from(vertex.position);
            let uv = match axis {
                0 => [-p.z * face.x.signum(), -p.y],
                1 => [p.x, p.z * face.y.signum()],
                _ => [p.x * face.z.signum(), -p.y],
            };
            mesh.vertices.push(Vertex { uv, ..vertex });
        }
        mesh.indices.extend([first, first + 1, first + 2]);
    }
    mesh
}

/// Append a triangle, flipping it if needed so its winding faces away from
/// the mesh centre along its vertex normals.
fn push_outward(mesh: &mut Mesh, [a, b, c]: [u32; 3]) {
    let position = |index: u32| Vec3::from(mesh.vertices[index as usize].position);
    let normal = |index: u32| Vec3::from(mesh.vertices[index as usize].normal);
    let face = (position(b) - position(a)).cross(position(c) - position(a));
    if face.dot(normal(a) + normal(b) + normal(c)) < 0.0 {
        mesh.indices.extend([a, c, b]);
    } else {
        mesh.indices.extend([a, b, c]);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(name: &str) -> Option<MapSlot> {
        classify(name).map(|classified| classified.slot)
    }

    #[test]
    fn classifies_poly_haven_names() {
        let cases = [
            ("brick_wall_001_diffuse_1k.jpg", MapSlot::Albedo),
            ("forest_ground_04_diff_2k.jpg", MapSlot::Albedo),
            ("brick_wall_001_nor_gl_1k.jpg", MapSlot::NormalGl),
            ("brick_wall_001_nor_dx_1k.png", MapSlot::NormalDx),
            ("brick_wall_001_rough_1k.jpg", MapSlot::Roughness),
            ("brick_wall_001_arm_1k.jpg", MapSlot::Arm),
            ("brick_wall_001_disp_1k.png", MapSlot::Displacement),
            ("brick_wall_001_displacement_1k.jpg", MapSlot::Displacement),
            ("brick_wall_001_ao_1k.jpg", MapSlot::Ao),
            ("brick_wall_001_spec_1k.jpg", MapSlot::Specular),
            ("fern_02_alpha_1k.png", MapSlot::Opacity),
            ("Barrel_01_metal_1k.jpg", MapSlot::Metallic),
        ];
        for (name, expected) in cases {
            assert_eq!(slot(name), Some(expected), "{name}");
        }
        let classified = classify("brick_wall_001_nor_gl_1k.jpg").unwrap();
        assert_eq!(classified.key, "brick_wall_001");
        assert_eq!(classified.resolution, Some(1024));
        assert_eq!(
            classify("potted_plant_02_leaves_alpha_1k.png").unwrap().key,
            classify("potted_plant_02_leaves_diff_1k.jpg").unwrap().key
        );
    }

    #[test]
    fn classifies_ambient_cg_names() {
        let cases = [
            ("PavingStones138_1K-JPG_Color.jpg", MapSlot::Albedo),
            ("PavingStones138_1K-JPG_NormalGL.jpg", MapSlot::NormalGl),
            ("PavingStones138_1K-JPG_NormalDX.jpg", MapSlot::NormalDx),
            ("PavingStones138_1K-JPG_Roughness.jpg", MapSlot::Roughness),
            ("Metal049A_2K-JPG_Metalness.jpg", MapSlot::Metallic),
            ("PavingStones138_1K-JPG_AmbientOcclusion.jpg", MapSlot::Ao),
            (
                "PavingStones138_1K-JPG_Displacement.jpg",
                MapSlot::Displacement,
            ),
            ("Leaf001_1K-PNG_Opacity.png", MapSlot::Opacity),
            ("Lava004_1K-JPG_Emission.jpg", MapSlot::Emissive),
        ];
        for (name, expected) in cases {
            assert_eq!(slot(name), Some(expected), "{name}");
        }
        let classified = classify("Metal049A_2K-JPG_Metalness.jpg").unwrap();
        assert_eq!(classified.key, "metal049a");
        assert_eq!(classified.resolution, Some(2048));
    }

    #[test]
    fn classifies_generic_names() {
        let cases = [
            ("rock_albedo.png", MapSlot::Albedo),
            ("Rock_BaseColor.png", MapSlot::Albedo),
            ("rock_base_color.png", MapSlot::Albedo),
            ("rockDiffuse.jpeg", MapSlot::Albedo),
            ("rock_normal.png", MapSlot::NormalGl),
            ("rock_normal_dx.png", MapSlot::NormalDx),
            ("rock_Normal_DirectX.png", MapSlot::NormalDx),
            ("rock_normal_opengl_2048.png", MapSlot::NormalGl),
            ("rock_nrm.png", MapSlot::NormalGl),
            ("rock_roughness.png", MapSlot::Roughness),
            ("rock_gloss.png", MapSlot::Glossiness),
            ("rock_metallic.png", MapSlot::Metallic),
            ("rock_metalness.png", MapSlot::Metallic),
            ("rock_ambient_occlusion.png", MapSlot::Ao),
            ("rock_occlusion.png", MapSlot::Ao),
            ("rock_ORM.png", MapSlot::Arm),
            ("rock_occlusionRoughnessMetallic.png", MapSlot::Arm),
            ("rock_metallicRoughness.png", MapSlot::MetallicRoughness),
            ("rock_height.png", MapSlot::Height),
            ("rock_bump.jpg", MapSlot::Height),
            ("lamp_emissive.png", MapSlot::Emissive),
            ("leaf_opacity.png", MapSlot::Opacity),
            ("leaf_alpha.png", MapSlot::Opacity),
            ("rock_n.png", MapSlot::NormalGl),
        ];
        for (name, expected) in cases {
            assert_eq!(slot(name), Some(expected), "{name}");
        }
        for ignored in [
            "rock.png",
            "readme.txt",
            "rock_albedo.webp",
            "n.png",
            "1k.png",
        ] {
            assert_eq!(slot(ignored), None, "{ignored}");
        }
        assert_eq!(classify("Rock_BaseColor.png").unwrap().key, "rock");
        assert_eq!(classify("rockDiffuse.jpeg").unwrap().key, "rock");
    }

    fn write_png(path: &Path, pixels: &image::RgbaImage) {
        pixels.save(path).unwrap();
    }

    fn gray(value: u8) -> image::RgbaImage {
        image::RgbaImage::from_pixel(4, 4, image::Rgba([value, value, value, 255]))
    }

    #[test]
    fn packs_separate_maps_into_the_renderer_layout() {
        let packed = pack_arm(Some(&gray(40)), Some(&gray(200)), None, Some(&gray(90))).unwrap();
        assert_eq!(packed.get_pixel(1, 1).0, [40, 200, 90, 255]);
        let glossy = pack_arm(None, None, Some(&gray(55)), None).unwrap();
        assert_eq!(glossy.get_pixel(0, 0).0, [255, 200, 255, 255]);
        let mixed = pack_arm(
            Some(&image::RgbaImage::from_pixel(
                2,
                2,
                image::Rgba([10, 10, 10, 255]),
            )),
            Some(&gray(120)),
            None,
            None,
        )
        .unwrap();
        assert_eq!(mixed.dimensions(), (4, 4));
        assert_eq!(mixed.get_pixel(3, 3).0, [10, 120, 255, 255]);
        assert!(pack_arm(None, None, None, None).is_none());
    }

    #[test]
    fn flips_directx_normals_and_merges_opacity() {
        let mut normal = image::RgbaImage::from_pixel(2, 2, image::Rgba([128, 30, 255, 255]));
        flip_green(&mut normal);
        assert_eq!(normal.get_pixel(0, 0).0, [128, 225, 255, 255]);
        let mut color = image::RgbaImage::from_pixel(2, 2, image::Rgba([9, 8, 7, 255]));
        merge_alpha(&mut color, &gray(17));
        assert_eq!(color.get_pixel(1, 1).0, [9, 8, 7, 17]);
    }

    #[test]
    fn builds_materials_from_a_folder_with_caching() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let dir = folder.path();
        write_png(
            &dir.join("Crate_BaseColor.png"),
            &image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 100, 50, 255])),
        );
        write_png(
            &dir.join("Crate_Normal_DX.png"),
            &image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 40, 250, 255])),
        );
        write_png(&dir.join("Crate_Roughness.png"), &gray(180));
        write_png(&dir.join("Crate_Metallic.png"), &gray(30));
        write_png(&dir.join("Crate_AO.png"), &gray(70));
        write_png(&dir.join("Crate_Opacity.png"), &gray(0));
        write_png(&dir.join("Crate_Height.png"), &gray(99));
        fs::write(dir.join("notes.txt"), "not a texture")?;

        let sets = scan_material_folder(dir)?;
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].key, "crate");
        assert_eq!(sets[0].files.len(), 7);

        let cache = TextureCache::default();
        let (material, maps) = material_from_files(&sets[0].files, None, &cache)?;
        assert_eq!(material.color, [1.0; 3]);
        assert_eq!((material.metallic, material.roughness), (1.0, 1.0));
        let base = maps.base_color.as_ref().unwrap().decode()?;
        assert_eq!(base.get_pixel(0, 0).0, [200, 100, 50, 0]);
        assert_eq!(maps.alpha_cutoff, Some(0.5));
        assert_eq!(
            maps.normal.as_ref().unwrap().decode()?.get_pixel(0, 0).0,
            [128, 215, 250, 255]
        );
        let packed = maps.metal_rough.as_ref().unwrap();
        assert!(Arc::ptr_eq(packed, maps.occlusion.as_ref().unwrap()));
        assert_eq!(packed.decode()?.get_pixel(2, 2).0, [70, 180, 30, 255]);
        assert!(maps.height.is_some() && maps.opacity.is_some());

        let cached = cache.len();
        let (_, again) = material_from_files(&sets[0].files, None, &cache)?;
        assert_eq!(cache.len(), cached, "a second load decodes nothing new");
        assert!(Arc::ptr_eq(
            again.base_color.as_ref().unwrap(),
            maps.base_color.as_ref().unwrap()
        ));

        let (_, small) = material_from_files(&sets[0].files, Some(2), &cache)?;
        assert_eq!(small.normal.as_ref().unwrap().width, 2);

        let (name, _, imported) = import_material_folder(dir, None)?;
        assert_eq!(name, "crate");
        assert!(imported.normal.is_some());
        Ok(())
    }

    #[test]
    fn material_without_metal_map_stays_dielectric() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let dir = folder.path();
        write_png(&dir.join("wall_diff_1k.png"), &gray(128));
        write_png(&dir.join("wall_rough_1k.png"), &gray(128));
        let sets = scan_material_folder(dir)?;
        let (material, maps) = material_from_files(&sets[0].files, None, &TextureCache::default())?;
        assert_eq!((material.metallic, material.roughness), (0.0, 1.0));
        let packed = maps.metal_rough.unwrap().decode()?;
        assert_eq!(packed.get_pixel(0, 0).0, [255, 128, 255, 255]);
        assert!(maps.occlusion.is_none());
        Ok(())
    }

    #[test]
    fn prefers_resolutions_up_to_2k_and_matches_sets_by_name() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let dir = folder.path();
        for name in [
            "bark_diff_1k.png",
            "bark_diff_2k.png",
            "bark_diff_4k.png",
            "leaf_diff_1k.png",
        ] {
            write_png(&dir.join(name), &gray(10));
        }
        let sets = scan_material_folder(dir)?;
        assert_eq!(sets.len(), 2);
        assert!(sets[0].files[&MapSlot::Albedo].ends_with("bark_diff_2k.png"));
        assert_eq!(match_material_set(&sets, "Bark").unwrap().key, "bark");
        assert_eq!(match_material_set(&sets, "tree_leaf").unwrap().key, "leaf");
        assert!(match_material_set(&sets, "stone").is_none());
        Ok(())
    }

    fn manifest(assets: serde_json::Value) -> Manifest {
        serde_json::from_value(serde_json::json!({
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "assets": assets,
        }))
        .unwrap()
    }

    fn entry(id: &str, kind: &str, category: &str, tags: &[&str]) -> serde_json::Value {
        let files = match kind {
            "material" => serde_json::json!({
                "1k": { "maps": { "albedo": format!("materials/{id}/{id}_diff_1k.png") } },
                "2k": { "maps": { "albedo": format!("materials/{id}/{id}_diff_2k.png") } },
            }),
            "model" | "character" | "animation" => {
                serde_json::json!({ "1k": { "model": format!("models/{id}/{id}_1k.gltf") } })
            }
            _ => serde_json::json!({
                "1k": { "hdri": format!("hdris/{id}_1k.hdr") },
                "2k": { "hdri": format!("hdris/{id}_2k.hdr") },
                "4k": { "hdri": format!("hdris/{id}_4k.hdr") },
            }),
        };
        serde_json::json!({
            "id": id, "name": id.replace('_', " "), "kind": kind, "category": category,
            "tags": tags, "license": "CC0-1.0", "authors": ["Test Author"],
            "source_url": format!("https://example.invalid/{id}"), "files": files,
            "preview": format!("thumbs/{id}.png"),
        })
    }

    fn sample_library() -> Library {
        Library::from_manifest(
            Path::new("lib"),
            manifest(serde_json::json!([
                entry("mossy_rock", "material", "Nature/Rock", &["moss", "stone"]),
                entry("rock_face", "material", "Nature/Rock", &["cliff"]),
                entry(
                    "red_brick",
                    "material",
                    "Architecture/Brick & Stone",
                    &["wall"]
                ),
                entry("moss_01", "model", "Nature/Plants", &["moss"]),
                entry("misty_pines", "hdri", "Environment/Forest", &["fog"]),
            ])),
        )
        .unwrap()
    }

    #[test]
    fn searches_by_text_kind_category_and_tags() {
        let library = sample_library();
        let ids = |query: Query| -> Vec<String> {
            library
                .search(&query)
                .into_iter()
                .map(|entry| entry.id.clone())
                .collect()
        };
        assert_eq!(
            ids(Query {
                text: "moss".into(),
                ..Query::default()
            }),
            ["moss_01", "mossy_rock"]
        );
        assert_eq!(
            ids(Query {
                text: "moss".into(),
                kind: Some(CatalogKind::Material),
                ..Query::default()
            }),
            ["mossy_rock"]
        );
        assert_eq!(
            ids(Query {
                category: Some("nature/rock".into()),
                ..Query::default()
            }),
            ["mossy_rock", "rock_face"]
        );
        assert_eq!(
            ids(Query {
                category: Some("Nature".into()),
                limit: Some(1),
                ..Query::default()
            })
            .len(),
            1
        );
        assert_eq!(
            ids(Query {
                tags: vec!["CLIFF".into()],
                ..Query::default()
            }),
            ["rock_face"]
        );
        assert_eq!(
            ids(Query {
                text: "rock stone".into(),
                ..Query::default()
            }),
            ["mossy_rock"]
        );
        assert!(
            ids(Query {
                text: "glass".into(),
                ..Query::default()
            })
            .is_empty()
        );
        assert_eq!(
            ids(Query {
                text: "test author".into(),
                ..Query::default()
            })
            .len(),
            5
        );
        assert_eq!(
            library.categories(Some(CatalogKind::Material))["Nature/Rock"],
            2
        );
        assert_eq!(library.entry("MOSSY_ROCK").unwrap().id, "mossy_rock");
    }

    #[test]
    fn chooses_resolution_tiers_with_fallback() {
        let library = sample_library();
        let hdri = library.entry("misty_pines").unwrap();
        assert_eq!(library.choose_resolution(hdri, "2k"), Some("2k"));
        assert_eq!(library.choose_resolution(hdri, "8k"), Some("4k"));
        assert_eq!(library.choose_resolution(hdri, "3k"), Some("2k"));
        let model = library.entry("moss_01").unwrap();
        assert_eq!(library.choose_resolution(model, "4k"), Some("1k"));
        assert_eq!(
            choose_resolution(["2k", "4k"].into_iter(), "1k"),
            Some("2k")
        );
        assert_eq!(tier_pixels("2k"), Some(2048));
        assert_eq!(tier_pixels("512"), Some(512));
        assert_eq!(tier_pixels("big"), None);
        let list = library.hdri_list();
        assert_eq!(list.len(), 1);
        assert!(list[0].path.ends_with("hdris/misty_pines_2k.hdr"));
        assert_eq!(list[0].resolutions.len(), 3);
        assert!(
            list[0]
                .thumbnail
                .as_ref()
                .unwrap()
                .ends_with("thumbs/misty_pines.png")
        );
    }

    #[test]
    fn loads_legacy_models_and_filters_rigs_and_clips() {
        let mut clips = entry("ual", "animation", "Animations", &[]);
        clips["clips"] = serde_json::json!(["Walk_Forward"]);
        let lib = Library::from_manifest(
            Path::new("lib"),
            manifest(serde_json::json!([
                entry("oak", "model", "Trees", &[]),
                entry("rig", "character", "Characters", &[]),
                clips,
            ])),
        )
        .unwrap();
        for (kind, id) in [
            (CatalogKind::Model, "oak"),
            (CatalogKind::Character, "rig"),
            (CatalogKind::Animation, "ual"),
        ] {
            let hits = lib.search(&Query {
                kind: Some(kind),
                ..Default::default()
            });
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, id);
            assert_eq!(hits[0].kind, Kind::Model);
        }
        assert_eq!(
            lib.search(&Query {
                text: "walk".into(),
                ..Default::default()
            })[0]
                .clips,
            ["Walk_Forward"]
        );
    }

    #[test]
    fn uninstalled_local_pack_does_not_hide_existing_models() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut rig = entry("rig", "character", "Characters", &[]);
        rig["archive"] = serde_json::json!({"name":"pack.zip", "sha256":"abc", "members":{}});
        let data = manifest(serde_json::json!([
            rig,
            entry("oak", "model", "Trees", &[])
        ]));
        fs::write(
            root.path().join(MANIFEST_FILE),
            serde_json::to_string(&data)?,
        )?;
        fs::create_dir_all(root.path().join("models/oak"))?;
        fs::write(root.path().join("models/oak/oak_1k.gltf"), "")?;
        let lib = Library::open(root.path())?;
        assert!(lib.entry("rig").is_none());
        assert_eq!(lib.entry("oak").unwrap().id, "oak");
        Ok(())
    }

    #[test]
    fn missing_preview_is_optional_but_model_is_required() {
        let root = tempfile::tempdir().unwrap();
        let mut model = entry("oak", "model", "Trees", &[]);
        model["preview"] = serde_json::json!("thumbs/oak.png");
        let lib =
            Library::from_manifest(root.path(), manifest(serde_json::json!([model]))).unwrap();
        assert!(lib.check_files().is_err());
        let path = root.path().join("models/oak/oak_1k.gltf");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "").unwrap();
        lib.check_files().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn archive_member_guard_rejects_traversal_and_executables() {
        let status = std::process::Command::new("pwsh")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args([
                "-NoProfile",
                "-Command",
                r#"
                . ./tools/fetch_library.ps1
                Assert-ArchiveMember 'Pack[Standard]/A B/mesh.gltf'
                foreach ($path in '../bad.bin','a/../bad.png','a\..\bad.jpg','/bad.glb',
                    'C:\bad.bin','\\host\file.png','run.ps1','run.exe','foo.bin:evil.txt') {
                    try { Assert-ArchiveMember $path } catch { continue }
                    throw "Accepted unsafe path $path"
                }
                # The final expected rejection leaves $? false in pwsh -Command.
                exit 0
            "#,
            ])
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn rejects_invalid_manifests() {
        let reject = |assets: serde_json::Value| {
            Library::from_manifest(Path::new("lib"), manifest(assets))
                .err()
                .expect("manifest must be rejected")
                .to_string()
        };
        let duplicate = entry("rock", "material", "Nature", &[]);
        assert!(reject(serde_json::json!([duplicate.clone(), duplicate])).contains("Duplicate"));
        let mut escape = entry("rock", "material", "Nature", &[]);
        escape["files"]["1k"]["maps"]["albedo"] = "../secret.png".into();
        assert!(reject(serde_json::json!([escape])).contains("unsafe path"));
        let mut absolute = entry("rock", "material", "Nature", &[]);
        absolute["preview"] = "C:/thumbs/rock.png".into();
        assert!(reject(serde_json::json!([absolute])).contains("unsafe path"));
        let mut empty = entry("rock", "model", "Nature", &[]);
        empty["files"]["1k"] = serde_json::json!({});
        assert!(reject(serde_json::json!([empty])).contains("lacks its main file"));
        let mut unlicensed = entry("rock", "hdri", "Sky", &[]);
        unlicensed["license"] = "".into();
        assert!(reject(serde_json::json!([unlicensed])).contains("license"));
        let mut tier = entry("rock", "hdri", "Sky", &[]);
        tier["files"]["huge"] = serde_json::json!({ "hdri": "a.hdr" });
        assert!(reject(serde_json::json!([tier])).contains("unknown resolution"));
        let wrong = Manifest {
            format: "other".into(),
            ..manifest(serde_json::json!([]))
        };
        assert!(Library::from_manifest(Path::new("lib"), wrong).is_err());
    }

    #[test]
    fn open_reports_missing_files() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let document = serde_json::json!({
            "format": MANIFEST_FORMAT, "version": MANIFEST_VERSION,
            "assets": [entry("rock", "material", "Nature", &[])],
        });
        fs::write(folder.path().join(MANIFEST_FILE), document.to_string())?;
        let error = Library::open(folder.path()).err().unwrap().to_string();
        assert!(error.contains("missing"), "{error}");
        Ok(())
    }

    #[test]
    fn textured_primitives_have_outward_winding_and_uvs() {
        for kind in [
            MeshKind::Sphere,
            MeshKind::Cube,
            MeshKind::Cylinder,
            MeshKind::Torus,
        ] {
            let mesh = textured_primitive(kind).unwrap();
            assert!(Arc::ptr_eq(&mesh, &textured_primitive(kind).unwrap()));
            assert!(mesh.vertices.iter().any(|vertex| vertex.uv != [0.0; 2]));
            for triangle in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = triangle.map(|index| mesh.vertices[index as usize]);
                let face = (Vec3::from(b.position) - Vec3::from(a.position))
                    .cross(Vec3::from(c.position) - Vec3::from(a.position));
                let normals = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                assert!(
                    face.dot(normals) >= -1e-6,
                    "{kind:?} has an inward triangle"
                );
            }
        }
        // Sphere texture is not mirrored: moving east (+u) on the equator, seen
        // from outside, goes to the right.
        let sphere = textured_primitive(MeshKind::Sphere).unwrap();
        let front = sphere
            .vertices
            .iter()
            .find(|vertex| vertex.uv == [0.0, 0.5])
            .unwrap();
        let next = sphere
            .vertices
            .iter()
            .find(|vertex| (vertex.uv[0] - 2.0 / 64.0).abs() < 1e-6 && vertex.uv[1] == 0.5)
            .unwrap();
        let outward = Vec3::from(front.normal);
        let step = Vec3::from(next.position) - Vec3::from(front.position);
        let right = (-outward).cross(Vec3::Y);
        assert!(step.dot(right) > 0.0, "sphere texture is mirrored");
        assert!(textured_primitive(MeshKind::Imported { asset: 1, part: 0 }).is_none());
    }

    #[test]
    fn variant_meshes_flatten_and_report_missing_parts() {
        let triangle = Arc::new(Mesh {
            vertices: vec![
                Vertex {
                    position: [0.0; 3],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2]
                };
                3
            ],
            indices: vec![0, 1, 2],
        });
        let part = AssetPart {
            name: "Seat".into(),
            mesh: Arc::clone(&triangle),
            material: Material::default(),
            maps: SurfaceMaps::default(),
        };
        let chair = Asset {
            id: 3,
            name: "Chair".into(),
            format: "glTF".into(),
            parts: vec![part.clone()],
            source: None,
        };
        let variant = Asset {
            id: 4,
            name: "Oak on Seat".into(),
            format: "Material variant".into(),
            parts: vec![part],
            source: Some(LibrarySource {
                id: "oak".into(),
                resolution: "1k".into(),
                mesh: Some(MeshSource::Part { asset: 3, part: 0 }),
            }),
        };
        let assets = [chair, variant];
        let (source, mesh, name) =
            variant_mesh(MeshKind::Imported { asset: 4, part: 0 }, &assets).unwrap();
        assert_eq!(source, MeshSource::Part { asset: 3, part: 0 });
        assert!(Arc::ptr_eq(&mesh, &triangle));
        assert_eq!(name, "Seat");
        let (source, _, name) = variant_mesh(MeshKind::Sphere, &assets).unwrap();
        assert_eq!(source, MeshSource::Primitive(MeshKind::Sphere));
        assert_eq!(name, "Sphere");
        let error = resolve_mesh(MeshSource::Part { asset: 3, part: 9 }, &assets)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("missing part 9"));
    }

    /// Runs against the real library when it is installed (`assets/library`).
    #[test]
    fn installed_library_is_valid_and_classifier_agrees_with_manifest() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/library");
        if !root.join(MANIFEST_FILE).is_file() {
            return;
        }
        let library = Library::open(&root).unwrap();
        let mut checked = 0;
        for entry in library.entries() {
            for files in entry.files.values() {
                for (&slot, path) in &files.maps {
                    let name = Path::new(path).file_name().unwrap().to_str().unwrap();
                    let classified = classify(name).unwrap_or_else(|| panic!("{path}"));
                    let same_role = |slot| match slot {
                        MapSlot::Height => MapSlot::Displacement,
                        other => other,
                    };
                    assert_eq!(same_role(classified.slot), same_role(slot), "{path}");
                    checked += 1;
                }
                // Local packs use glTF material bindings and arbitrary atlas names.
                if entry.archive.is_some() {
                    continue;
                }
                for texture in &files.textures {
                    let name = Path::new(texture).file_name().unwrap().to_str().unwrap();
                    assert!(
                        classify(name).is_some(),
                        "unrecognised model texture {texture}"
                    );
                }
            }
        }
        assert!(checked > 100);
        assert!(!library.hdri_list().is_empty());
    }
}
