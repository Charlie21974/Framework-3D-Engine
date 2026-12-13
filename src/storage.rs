use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    error::Error,
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::{
    assets::Asset,
    geometry::{Mesh, MeshKind},
    library::{self, Library, LoadOptions},
    scene::{Material, Scene},
};

const FORMAT_VERSION: u32 = 1;
const MAX_HIERARCHY_DEPTH: usize = 128;
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize, Serialize)]
struct SceneFile<S, A> {
    version: u32,
    scene: S,
    assets: A,
}

pub fn load(path: &Path) -> Result<(Scene, Vec<Asset>)> {
    load_with(path, || {
        crate::library::installed_status().map_err(|error| invalid(error.to_owned()))
    })
}

/// Load a scene, reloading library-sourced assets through `library` (only
/// called when the scene references the Framework Asset Library).
pub fn load_with<'a>(
    path: &Path,
    library: impl FnOnce() -> Result<&'a Library>,
) -> Result<(Scene, Vec<Asset>)> {
    let mut document = read_document(path)?;
    resolve_document(&mut document, library)?;
    validate(&document.scene, &document.assets)?;
    Ok((document.scene, document.assets))
}

fn read_document(path: &Path) -> Result<SceneFile<Scene, Vec<Asset>>> {
    let document: SceneFile<Scene, Vec<Asset>> =
        serde_json::from_reader(BufReader::new(File::open(path)?))?;
    if document.version != FORMAT_VERSION {
        return Err(invalid(format!(
            "Unsupported Framework 3D Engine scene version {} (expected {FORMAT_VERSION})",
            document.version
        )));
    }
    Ok(document)
}

pub(crate) fn for_export(path: &Path) -> Result<(Scene, Vec<Asset>)> {
    let doc = read_document(path)?;
    Ok((doc.scene, doc.assets))
}

fn resolve_document<'a>(
    document: &mut SceneFile<Scene, Vec<Asset>>,
    library: impl FnOnce() -> Result<&'a Library>,
) -> Result<()> {
    if document.scene.hdri.is_some() || document.assets.iter().any(|asset| asset.source.is_some()) {
        let library = library()?;
        resolve_library_assets(library, &mut document.assets)?;
        if let Some(sky) = &document.scene.hdri {
            let path = library.hdri_path(&sky.id, &sky.resolution)?;
            if sky.mesh.is_some() || !path.is_file() {
                return Err(invalid(format!(
                    "Missing or invalid library environment {}",
                    sky.id
                )));
            }
        }
    }

    Ok(())
}

/// Fill in the parts of library-sourced assets: models first, then material
/// variants (whose meshes may come from those models).
fn resolve_library_assets(library: &Library, assets: &mut [Asset]) -> Result<()> {
    for pass in [false, true] {
        for index in 0..assets.len() {
            let Some(source) = assets[index].source.clone() else {
                continue;
            };
            if source.mesh.is_some() != pass {
                continue;
            }
            let id = assets[index].id;
            let options = LoadOptions::at(&source.resolution);
            let missing = |error: Box<dyn Error + Send + Sync>| {
                invalid(format!(
                    "Asset {id} uses Framework Asset Library asset '{}', which could not be loaded: {error}",
                    source.id
                ))
            };
            let loaded = match source.mesh {
                None => library.load_model(&source.id, &options, id),
                Some(mesh_source) => {
                    let (mesh, name) = library::resolve_mesh(mesh_source, assets)?;
                    library.material_variant(&source.id, &options, (mesh_source, mesh), id, &name)
                }
            }
            .map_err(missing)?;
            let asset = &mut assets[index];
            asset.parts = loaded.parts;
            if asset.name.trim().is_empty() {
                asset.name = loaded.name;
            }
        }
    }
    Ok(())
}

/// Library-sourced assets are saved as references without their parts.
fn saved_form(asset: &Asset) -> Cow<'_, Asset> {
    if asset.source.is_some() {
        Cow::Owned(Asset {
            id: asset.id,
            name: asset.name.clone(),
            format: asset.format.clone(),
            parts: Vec::new(),
            source: asset.source.clone(),
        })
    } else {
        Cow::Borrowed(asset)
    }
}

pub fn save(path: &Path, scene: &Scene, assets: &[Asset]) -> Result<()> {
    validate(scene, assets)?;
    write_document(path, scene, assets)
}

pub(crate) fn write_document(path: &Path, scene: &Scene, assets: &[Asset]) -> Result<()> {
    let assets: Vec<Cow<'_, Asset>> = assets.iter().map(saved_form).collect();
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        serde_json::to_writer(
            &mut writer,
            &SceneFile {
                version: FORMAT_VERSION,
                scene,
                assets,
            },
        )?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    temporary.as_file().sync_all()?;
    temporary.persist(path)?;
    Ok(())
}

fn invalid(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

fn validate(scene: &Scene, assets: &[Asset]) -> Result<()> {
    let sun = scene.sun;
    if ![sun.azimuth, sun.elevation, sun.intensity]
        .into_iter()
        .all(f32::is_finite)
        || sun.intensity < 0.0
        || !sun.color.is_finite()
        || sun.color.min_element() < 0.0
    {
        return Err(invalid("Invalid directional light settings"));
    }
    if !(0.0..=0.10).contains(&scene.atmosphere.fog_density)
        || !(1.0..=8.0).contains(&scene.atmosphere.haze)
        || !scene.atmosphere.environment_rotation.is_finite()
    {
        return Err(invalid("Invalid atmosphere settings"));
    }

    let mut asset_parts = HashMap::with_capacity(assets.len());
    for asset in assets {
        if asset.id == 0 || asset_parts.insert(asset.id, asset.parts.len()).is_some() {
            return Err(invalid(format!(
                "Invalid or duplicate asset ID {}",
                asset.id
            )));
        }
        if asset.parts.is_empty() {
            return Err(invalid(format!(
                "Asset {} contains no mesh parts",
                asset.id
            )));
        }
        for (index, part) in asset.parts.iter().enumerate() {
            if !valid_mesh(&part.mesh)
                || !valid_material(part.material)
                || !part.maps.normal_scale.is_finite()
                || !(0.0..=1.0).contains(&part.maps.occlusion_strength)
                || part
                    .maps
                    .alpha_cutoff
                    .is_some_and(|cutoff| !(0.0..=1.001).contains(&cutoff))
            {
                return Err(invalid(format!(
                    "Invalid mesh or material in asset {}, part {index}",
                    asset.id
                )));
            }
        }
    }

    scene.wind.validate().map_err(invalid)?;
    if let Some(terrain) = &scene.terrain {
        terrain
            .validate(asset_parts.get(&terrain.asset).copied())
            .map_err(invalid)?;
    }
    let mut parents = HashMap::with_capacity(scene.entities.len());
    for entity in &scene.entities {
        if entity.id == 0 || parents.insert(entity.id, entity.parent).is_some() {
            return Err(invalid(format!(
                "Invalid or duplicate entity ID {}",
                entity.id
            )));
        }

        let transform = entity.transform;
        if !transform.position.is_finite()
            || !transform.rotation.is_finite()
            || !transform.scale.is_finite()
            || transform.scale.min_element() <= 0.0
        {
            return Err(invalid(format!(
                "Invalid transform on entity {}",
                entity.id
            )));
        }
        if !valid_material(entity.material) {
            return Err(invalid(format!("Invalid material on entity {}", entity.id)));
        }
        crate::components::validate(entity).map_err(invalid)?;
        if let Some(MeshKind::Imported { asset, part }) = entity.mesh
            && !asset_parts
                .get(&asset)
                .is_some_and(|&count| (part as usize) < count)
        {
            return Err(invalid(format!(
                "Entity {} references missing asset {asset}, part {part}",
                entity.id
            )));
        }
    }
    validate_hierarchy(&parents)
}

fn validate_hierarchy(parents: &HashMap<u32, Option<u32>>) -> Result<()> {
    let mut depths = HashMap::with_capacity(parents.len());
    let mut chain = Vec::new();
    let mut visiting = HashSet::new();
    for &id in parents.keys() {
        let mut current = Some(id);
        let mut depth = loop {
            let Some(ancestor) = current else {
                break 0;
            };
            if let Some(&known_depth) = depths.get(&ancestor) {
                break known_depth;
            }
            if !visiting.insert(ancestor) {
                return Err(invalid(format!("Hierarchy cycle at entity {ancestor}")));
            }
            chain.push(ancestor);
            if chain.len() > MAX_HIERARCHY_DEPTH {
                return Err(hierarchy_too_deep(id));
            }
            current = *parents.get(&ancestor).ok_or_else(|| {
                invalid(format!("Entity {id} references missing parent {ancestor}"))
            })?;
        };
        if depth + chain.len() > MAX_HIERARCHY_DEPTH {
            return Err(hierarchy_too_deep(id));
        }
        while let Some(ancestor) = chain.pop() {
            depth += 1;
            depths.insert(ancestor, depth);
            visiting.remove(&ancestor);
        }
    }
    Ok(())
}

fn hierarchy_too_deep(id: u32) -> Box<dyn Error + Send + Sync> {
    invalid(format!(
        "Entity {id} exceeds the scene hierarchy limit of {MAX_HIERARCHY_DEPTH} levels"
    ))
}

fn valid_mesh(mesh: &Mesh) -> bool {
    !mesh.vertices.is_empty()
        && !mesh.indices.is_empty()
        && mesh.indices.len().is_multiple_of(3)
        && mesh
            .indices
            .iter()
            .all(|&index| (index as usize) < mesh.vertices.len())
        && mesh.vertices.iter().all(|vertex| {
            vertex.position.into_iter().all(f32::is_finite)
                && vertex.uv.into_iter().all(f32::is_finite)
                && vertex.normal.into_iter().all(f32::is_finite)
                && vertex.normal != [0.0; 3]
        })
}

fn valid_material(material: Material) -> bool {
    material
        .color
        .into_iter()
        .chain([material.metallic, material.roughness])
        .all(|value| (0.0..=1.0).contains(&value))
}

#[cfg(test)]
mod tests {
    use std::{fs, io::Cursor, sync::Arc};

    use crate::{
        assets::{AssetPart, SurfaceMaps, TextureImage},
        geometry::Vertex,
        scene::Atmosphere,
    };

    use super::*;

    #[test]
    fn saves_and_replaces_a_scene() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("pinewatch.fw3d");
        let mut scene = Scene::demo();
        save(&path, &scene, &[])?;

        scene.name = "Pinewatch at dusk".into();
        scene.sun.intensity = 0.7;
        scene.sun.color = glam::Vec3::new(1.0, 0.7, 0.4);
        scene.post.compensation = -1.0;
        scene.post.tonemapper = crate::post::Tonemapper::Agx;
        scene.atmosphere.fog_density = 0.049;
        scene.atmosphere.environment_rotation = 45.0;
        scene.entities[0].name = "Edited island".into();
        save(&path, &scene, &[])?;

        let (loaded, assets) = load(&path)?;
        assert!(assets.is_empty());
        assert_eq!(loaded.entities.len(), scene.entities.len());
        assert_eq!(loaded.name, scene.name);
        assert_eq!(loaded.sun.intensity, 0.7);
        assert_eq!(loaded.sun.color, scene.sun.color);
        assert_eq!(loaded.post, scene.post);
        assert!(loaded.atmosphere == scene.atmosphere);
        assert_eq!(loaded.entities[0].name, "Edited island");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn restores_embedded_assets_without_source_files() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("import.fw3d");
        let mut scene = Scene::demo();
        let mut png = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([90, 150, 70, 255]),
        ))
        .write_to(&mut png, image::ImageFormat::Png)?;
        let map = Arc::new(TextureImage::from_bytes(png.into_inner())?);
        let mesh = Arc::new(Mesh {
            vertices: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
                .map(|position| Vertex {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                })
                .to_vec(),
            indices: vec![0, 1, 2],
        });
        scene.entities[1].mesh = Some(MeshKind::Imported { asset: 4, part: 0 });
        let asset = Asset {
            id: 4,
            name: "Arched gate".into(),
            format: "OBJ".into(),
            parts: vec![AssetPart {
                name: "Arch".into(),
                mesh,
                material: Material::default(),
                maps: SurfaceMaps {
                    base_color: Some(map),
                    ..SurfaceMaps::default()
                },
            }],
            source: None,
        };
        save(&path, &scene, &[asset])?;

        let (loaded, assets) = load(&path)?;
        assert_eq!(loaded.entities[1].mesh, scene.entities[1].mesh);
        assert_eq!(assets[0].parts[0].mesh.indices, [0, 1, 2]);
        assert_eq!(
            assets[0].parts[0].mesh.vertices[1].position,
            [1.0, 0.0, 0.0]
        );
        assert_eq!(
            assets[0].parts[0]
                .maps
                .base_color
                .as_ref()
                .unwrap()
                .decode()?
                .get_pixel(0, 0)
                .0,
            [90, 150, 70, 255]
        );
        Ok(())
    }

    /// A tiny on-disk library with one material and one (OBJ) model.
    fn test_library(root: &Path) -> Result<Library> {
        fs::create_dir_all(root.join("materials/tile"))?;
        fs::create_dir_all(root.join("models/crate"))?;
        fs::create_dir_all(root.join("hdris"))?;
        fs::write(root.join("hdris/sky_2k.hdr"), b"#?RADIANCE")?;
        image::RgbaImage::from_pixel(2, 2, image::Rgba([30, 90, 160, 255]))
            .save(root.join("materials/tile/tile_diff_1k.png"))?;
        fs::write(
            root.join("models/crate/crate.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )?;
        let manifest = serde_json::json!({
            "format": library::MANIFEST_FORMAT,
            "version": library::MANIFEST_VERSION,
            "assets": [
                { "id": "tile", "name": "Tile", "kind": "material", "category": "Test",
                  "license": "CC0-1.0", "source_url": "https://example.invalid/tile",
                  "files": { "1k": { "maps": { "albedo": "materials/tile/tile_diff_1k.png" } } } },
                { "id": "crate", "name": "Crate", "kind": "model", "category": "Test",
                  "license": "CC0-1.0", "source_url": "https://example.invalid/crate",
                  "files": { "1k": { "model": "models/crate/crate.obj" } } },
                { "id": "sky", "name": "Sky", "kind": "hdri", "category": "Test",
                  "license": "CC0-1.0", "source_url": "https://example.invalid/sky",
                  "files": { "2k": { "hdri": "hdris/sky_2k.hdr" } } },
            ],
        });
        fs::write(root.join(library::MANIFEST_FILE), manifest.to_string())?;
        Library::open(root)
    }

    #[test]
    fn saves_library_assets_as_references_and_reloads_them() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let library = test_library(&directory.path().join("library"))?;
        let options = LoadOptions::default();
        let model = library.load_model("crate", &options, 1)?;
        let (source, mesh, name) = library::variant_mesh(MeshKind::Sphere, &[])?;
        let sphere = library.material_variant("tile", &options, (source, mesh), 2, &name)?;
        let (source, mesh, name) = library::variant_mesh(
            MeshKind::Imported { asset: 1, part: 0 },
            std::slice::from_ref(&model),
        )?;
        let crate_tile = library.material_variant("tile", &options, (source, mesh), 3, &name)?;
        let mut scene = Scene::empty();
        for asset in [&model, &sphere, &crate_tile] {
            scene.place_model(asset).ok_or("no ids")?;
        }
        let mut history = crate::history::History::default();
        history.record(
            "Place library assets",
            None,
            Scene::empty(),
            std::time::Instant::now(),
        );
        let placed = scene.entities.clone();
        history.undo(&mut scene).unwrap();
        assert!(scene.entities.is_empty());
        history.redo(&mut scene).unwrap();
        assert_eq!(scene.entities, placed);
        // Setting a library sky is its own undoable step.
        let before_sky = scene.clone();
        scene.hdri = Some(library::LibrarySource {
            id: "sky".into(),
            resolution: "2k".into(),
            mesh: None,
        });
        scene.atmosphere.environment = true;
        history.record("Use sky Sky", None, before_sky, std::time::Instant::now());
        assert_eq!(history.undo(&mut scene).as_deref(), Some("Use sky Sky"));
        assert!(scene.hdri.is_none() && !scene.atmosphere.environment);
        history.redo(&mut scene).unwrap();
        assert_eq!(scene.hdri.as_ref().map(|sky| sky.id.as_str()), Some("sky"));
        let path = directory.path().join("library.fw3d");
        save(&path, &scene, &[model, sphere, crate_tile])?;

        let text = fs::read_to_string(&path)?;
        assert!(text.contains("\"source\":{\"id\":\"crate\",\"resolution\":\"1k\"}"));
        assert!(
            !text.contains("\"vertices\""),
            "library meshes are not embedded"
        );
        assert!(!text.contains("iVBOR"), "library textures are not embedded");

        let (loaded, assets) = load_with(&path, || Ok(&library))?;
        assert_eq!(loaded.entities.len(), scene.entities.len());
        assert_eq!(loaded.hdri, scene.hdri);
        assert!(loaded.atmosphere.environment);
        assert_eq!(assets.len(), 3);
        assert!(assets.iter().all(|asset| !asset.parts.is_empty()));
        assert!(Arc::ptr_eq(
            &assets[2].parts[0].mesh,
            &assets[0].parts[0].mesh
        ));
        let color = assets[1].parts[0].maps.base_color.as_ref().unwrap();
        assert_eq!(color.decode()?.get_pixel(0, 0).0, [30, 90, 160, 255]);
        assert_eq!(assets[1].name, "Tile on Sphere");

        // A second save of the reloaded scene is identical.
        let again = directory.path().join("again.fw3d");
        save(&again, &loaded, &assets)?;
        assert_eq!(fs::read_to_string(&again)?, text);

        // Without the library, or with the asset gone, loading explains why.
        let error = load_with(&path, || Err(invalid("library not installed")))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("library not installed"));
        fs::remove_file(directory.path().join("library/models/crate/crate.obj"))?;
        let other = tempfile::tempdir()?;
        fs::create_dir_all(other.path().join("materials/tile"))?;
        let reduced = serde_json::json!({
            "format": library::MANIFEST_FORMAT, "version": library::MANIFEST_VERSION,
            "assets": [],
        });
        fs::write(
            other.path().join(library::MANIFEST_FILE),
            reduced.to_string(),
        )?;
        let empty = Library::open(other.path())?;
        let error = load_with(&path, || Ok(&empty)).err().unwrap().to_string();
        assert!(error.contains("'crate'"), "{error}");
        Ok(())
    }

    /// Dev-only: writes `shots/library_demo.fw3d` from the installed library
    /// (a material sphere row and a row of models) for `--scene ... --capture`.
    /// Run with `cargo test --locked write_library_demo_scene -- --ignored`.
    #[test]
    #[ignore = "writes a capture scene; needs assets/library"]
    fn write_library_demo_scene() -> Result<()> {
        use crate::scene::{Entity, Transform};
        use glam::Vec3;

        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let library = Library::open(&root.join("assets/library"))?;
        let options = LoadOptions::default();
        let mut scene = Scene::empty();
        scene.name = "Framework Asset Library demo".into();
        scene.hdri = Some(library::LibrarySource {
            id: "noon_grass".into(),
            resolution: "2k".into(),
            mesh: None,
        });
        scene.atmosphere.environment = true;
        let mut assets: Vec<Asset> = Vec::new();
        let mut next_entity = 1;
        let mut add = |scene: &mut Scene, entity: Entity| {
            scene.entities.push(Entity {
                id: next_entity,
                ..entity
            });
            next_entity += 1;
        };
        add(
            &mut scene,
            Entity {
                name: "Ground".into(),
                transform: Transform {
                    position: Vec3::new(0.0, -0.05, -1.0),
                    scale: Vec3::new(14.0, 0.1, 8.0),
                    ..Transform::default()
                },
                mesh: Some(MeshKind::Cube),
                ..Entity::default()
            },
        );
        let materials = [
            "red_brick_03",
            "rock_face_03",
            "wood_floor",
            "Metal049A",
            "PavingStones138",
            "forest_ground_04",
            "snow_02",
            "bark_brown_02",
        ];
        for (index, id) in materials.iter().enumerate() {
            let asset_id = assets.len() as u32 + 1;
            let (source, mesh, name) = library::variant_mesh(MeshKind::Sphere, &assets)?;
            let variant =
                library.material_variant(id, &options, (source, mesh), asset_id, &name)?;
            add(
                &mut scene,
                Entity {
                    name: variant.name.clone(),
                    transform: Transform {
                        position: Vec3::new(index as f32 * 1.2 - 4.2, 0.5, 0.6),
                        ..Transform::default()
                    },
                    mesh: Some(MeshKind::Imported {
                        asset: asset_id,
                        part: 0,
                    }),
                    material: variant.parts[0].material,
                    ..Entity::default()
                },
            );
            assets.push(variant);
        }
        let models = [
            ("Barrel_01", -4.0),
            ("fire_hydrant", -2.4),
            ("painted_wooden_bench", 0.0),
            ("fern_02", 2.4),
            ("boulder_01", 4.2),
        ];
        let entities_before = scene.entities.len();

        for (id, x) in models {
            let asset_id = assets.len() as u32 + 1;
            let model = library.load_model(id, &options, asset_id)?;
            let root = scene.place_model(&model).ok_or("out of entity ids")?;
            let entity = scene
                .entities
                .iter_mut()
                .find(|entity| entity.id == root)
                .ok_or("placed root missing")?;
            entity.transform.position = Vec3::new(x, 0.0, -2.0);
            assets.push(model);
        }
        assert!(scene.entities.len() > entities_before);
        let directory = root.join("shots");
        fs::create_dir_all(&directory)?;
        save(&directory.join("library_demo.fw3d"), &scene, &assets)
    }

    #[test]
    fn physical_sky_undo_redo_and_reopen() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("sky.fw3d");
        let mut scene = Scene::empty();
        let mut history = crate::history::History::default();
        let before = scene.clone();
        scene.sky.enabled = true;
        scene.sky.time_of_day.hour = 17.25;
        scene.sky.clouds.coverage = 0.73;
        scene.sky.haze = 3.0;
        let edited = scene.sky;
        history.record("Sky", None, before, std::time::Instant::now());
        history.undo(&mut scene).unwrap();
        assert_eq!(scene.sky, Default::default());
        history.redo(&mut scene).unwrap();
        assert_eq!(scene.sky, edited);
        save(&path, &scene, &[])?;
        assert_eq!(load(&path)?.0.sky, edited);
        Ok(())
    }

    #[test]
    fn opens_phase_two_scenes_without_atmosphere_fields() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("legacy.fw3d");
        let mut document = serde_json::json!({
            "version": FORMAT_VERSION,
            "scene": Scene::empty(),
            "assets": [],
        });
        let legacy = document["scene"].as_object_mut().unwrap();
        legacy.remove("atmosphere");
        legacy.remove("post");
        legacy.remove("sky");
        legacy.remove("wind");
        legacy.remove("terrain");
        legacy["sun"].as_object_mut().unwrap().remove("color");
        fs::write(&path, serde_json::to_vec(&document)?)?;
        let (scene, _) = load(&path)?;
        assert!(scene.terrain.is_none());
        assert_eq!(scene.wind, crate::wind::Wind::default());
        assert!(scene.atmosphere == Atmosphere::default());
        assert_eq!(scene.sky, crate::atmosphere::SkySettings::default());
        let old_path = directory.path().join("legacy.mosswood");
        fs::copy(&path, &old_path)?;
        assert_eq!(load(&old_path)?.0.sky, scene.sky);
        assert_eq!(scene.sun.color, glam::Vec3::ONE);
        assert_eq!(scene.post, crate::post::PostSettings::default());
        Ok(())
    }

    #[test]
    fn rejects_invalid_mesh_references_and_preserves_existing_file() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("valid.fw3d");
        let mut scene = Scene::demo();
        save(&path, &scene, &[])?;
        let original = fs::read(&path)?;

        scene.entities[0].mesh = Some(MeshKind::Imported { asset: 17, part: 0 });
        let error = save(&path, &scene, &[])
            .expect_err("missing mesh must be rejected")
            .to_string();
        assert!(error.contains("missing asset 17"));
        assert_eq!(fs::read(&path)?, original);
        Ok(())
    }

    #[test]
    fn rejects_malformed_unsupported_and_cyclic_documents() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("bad.fw3d");
        fs::write(&path, b"{")?;
        assert!(load(&path).err().is_some());

        let mut scene = Scene::demo();
        let mut example = SceneFile {
            version: 99,
            scene: &scene,
            assets: &[] as &[Asset],
        };
        fs::write(&path, serde_json::to_vec(&example)?)?;
        assert!(
            load(&path)
                .err()
                .unwrap()
                .to_string()
                .contains("version 99")
        );

        scene.entities[0].parent = Some(scene.entities[0].id);
        example = SceneFile {
            version: FORMAT_VERSION,
            scene: &scene,
            assets: &[],
        };
        fs::write(&path, serde_json::to_vec(&example)?)?;
        assert!(
            load(&path)
                .err()
                .unwrap()
                .to_string()
                .contains("Hierarchy cycle")
        );
        Ok(())
    }

    #[test]
    fn limits_loaded_hierarchy_depth_for_the_editor() -> Result<()> {
        let limit = MAX_HIERARCHY_DEPTH as u32;
        let mut parents: HashMap<_, _> = (1..=limit)
            .map(|id| (id, (id > 1).then_some(id - 1)))
            .collect();
        validate_hierarchy(&parents)?;
        parents.insert(limit + 1, Some(limit));
        assert!(
            validate_hierarchy(&parents)
                .expect_err("deep hierarchy must be rejected")
                .to_string()
                .contains("hierarchy limit")
        );
        Ok(())
    }
}
