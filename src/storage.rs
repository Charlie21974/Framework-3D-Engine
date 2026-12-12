use std::{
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
    let file = BufReader::new(File::open(path)?);
    let document: SceneFile<Scene, Vec<Asset>> = serde_json::from_reader(file)?;
    if document.version != FORMAT_VERSION {
        return Err(invalid(format!(
            "Unsupported Framework 3D Engine scene version {} (expected {FORMAT_VERSION})",
            document.version
        )));
    }

    validate(&document.scene, &document.assets)?;
    Ok((document.scene, document.assets))
}

pub fn save(path: &Path, scene: &Scene, assets: &[Asset]) -> Result<()> {
    validate(scene, assets)?;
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
        legacy["sun"].as_object_mut().unwrap().remove("color");
        fs::write(&path, serde_json::to_vec(&document)?)?;
        let (scene, _) = load(&path)?;
        assert!(scene.atmosphere == Atmosphere::default());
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
