use std::{
    collections::HashMap,
    error::Error,
    fs::File,
    io::{self, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
};

use glam::{Mat3, Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::{
    geometry::{Mesh, Vertex},
    library::{self, LibrarySource, MapSlot},
    scene::Material,
};

#[path = "texture.rs"]
mod texture;
pub use texture::{SurfaceMaps, TextureImage};

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Asset {
    pub id: u32,
    pub name: String,
    pub format: String,
    /// Empty in scene files for library-sourced assets; see `source`.
    #[serde(default)]
    pub parts: Vec<AssetPart>,
    /// Set for assets from the Framework Asset Library. Scene files then store
    /// only this reference and reload the parts from the library on open.
    /// User imports leave it `None` and stay embedded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<LibrarySource>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AssetPart {
    pub name: String,
    pub mesh: Arc<Mesh>,
    pub material: Material,
    #[serde(default)]
    pub maps: SurfaceMaps,
}

type ImportResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

pub fn import(path: &Path, id: u32) -> ImportResult<Asset> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let (format, mut parts) = match extension.as_str() {
        "obj" => ("OBJ", import_obj(path)?),
        "gltf" => ("glTF", import_gltf(path)?),
        "glb" => ("GLB", import_gltf(path)?),
        _ => return Err(invalid("Choose an OBJ, glTF, or GLB model.").into()),
    };
    if parts.is_empty() {
        return Err(invalid("The model contains no triangle meshes.").into());
    }
    apply_sibling_textures(path, &mut parts)?;
    let name = path
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| "Imported Model".into());
    Ok(Asset {
        id,
        name,
        format: format.into(),
        parts,
        source: None,
    })
}

/// Texture folders searched beside a model: its own folder and `textures/`.
fn sibling_material_sets(model: &Path) -> ImportResult<Vec<library::MaterialSet>> {
    let directory = model.parent().unwrap_or_else(|| Path::new("."));
    let mut sets = Vec::new();
    for folder in [directory.to_path_buf(), directory.join("textures")] {
        if folder.is_dir() {
            sets.extend(library::scan_material_folder(&folder)?);
        }
    }
    Ok(sets)
}

/// Parts without any texture binding but with texture coordinates pick up
/// sibling textures recognised by name (see `library::classify`), matched to
/// the part name, or the only material present.
fn apply_sibling_textures(model: &Path, parts: &mut [AssetPart]) -> ImportResult<()> {
    let needs_maps = |part: &AssetPart| {
        part.maps.is_untextured()
            && part
                .mesh
                .vertices
                .iter()
                .any(|vertex| vertex.uv != [0.0; 2])
    };
    if !parts.iter().any(needs_maps) {
        return Ok(());
    }
    let sets = sibling_material_sets(model)?;
    if sets.is_empty() {
        return Ok(());
    }
    let cache = library::TextureCache::default();
    for part in parts.iter_mut().filter(|part| needs_maps(part)) {
        let Some(set) = library::match_material_set(&sets, &part.name) else {
            continue;
        };
        let (material, maps) = library::material_from_files(&set.files, None, &cache)?;
        part.material = material;
        part.maps = maps;
    }
    Ok(())
}

/// For alpha-masked glTF materials whose color texture is a file without an
/// alpha channel (Poly Haven's JPEG variants), find the sibling opacity map
/// with the same material name (`fern_02_diff_1k.jpg` ->
/// `fern_02_alpha_1k.png`) and merge it into the color alpha.
fn sibling_opacity(color_file: &Path) -> Option<PathBuf> {
    let directory = color_file.parent()?;
    let name = color_file.file_name()?.to_str()?;
    let color = library::classify(name).filter(|found| found.slot == MapSlot::Albedo)?;
    std::fs::read_dir(directory)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(library::classify)
                .is_some_and(|found| found.slot == MapSlot::Opacity && found.key == color.key)
        })
}

fn import_obj(path: &Path) -> ImportResult<Vec<AssetPart>> {
    let options = tobj::LoadOptions {
        single_index: true,
        triangulate: true,
        ignore_points: true,
        ignore_lines: true,
    };
    let directory = path.parent().unwrap_or_else(|| Path::new(""));
    let (models, materials) = tobj::load_obj_buf(
        &mut BufReader::new(File::open(path)?),
        &options,
        |library| {
            let library = directory.join(library);
            let base = library.parent().unwrap_or(directory);
            let (mut materials, lookup) = tobj::load_mtl(&library)?;
            for material in &mut materials {
                for texture in material
                    .diffuse_texture
                    .iter_mut()
                    .chain(material.unknown_param.get_mut("norm"))
                {
                    *texture = base.join(texture.as_str()).to_string_lossy().into_owned();
                }
            }
            Ok((materials, lookup))
        },
    )?;
    let materials = materials.unwrap_or_default();
    let mut images = HashMap::new();
    let mut parts = Vec::new();
    for model in models {
        let mesh = model.mesh;
        if mesh.indices.is_empty() {
            continue;
        }
        let positions = mesh.positions.as_chunks::<3>().0.to_vec();
        let normals = Vec::from(mesh.normals.as_chunks::<3>().0);
        let uvs: Vec<_> = mesh
            .texcoords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[u, v]| [u, 1.0 - v])
            .collect();
        let source = mesh.material_id.and_then(|id| materials.get(id));
        let material = source.map_or_else(Material::default, |source| Material {
            color: source
                .diffuse
                .unwrap_or(if source.diffuse_texture.is_some() {
                    [1.0; 3]
                } else {
                    Material::default().color
                })
                .map(|value| bounded(value, 0.6, 0.0, 1.0)),
            metallic: 0.0,
            roughness: source.shininess.map_or(0.65, |shine| {
                (2.0 / (bounded(shine, 0.0, 0.0, 1_000.0) + 2.0))
                    .sqrt()
                    .clamp(0.08, 1.0)
            }),
        });
        let name = if model.name.trim().is_empty() {
            format!("Mesh {}", parts.len() + 1)
        } else {
            model.name
        };
        let maps = if let Some(source) = source
            && !uvs.is_empty()
        {
            SurfaceMaps {
                base_color: obj_texture(&mut images, source.diffuse_texture.as_deref())?,
                normal: obj_texture(
                    &mut images,
                    source.unknown_param.get("norm").map(String::as_str),
                )?,
                ..SurfaceMaps::default()
            }
        } else {
            SurfaceMaps::default()
        };
        let mesh = bake_mesh(positions, normals, uvs, mesh.indices, Mat4::IDENTITY)
            .map_err(|error| invalid(format!("{name}: {error}")))?;
        parts.push(AssetPart {
            name,
            mesh: Arc::new(crate::lod::optimize(mesh)),
            material,
            maps,
        });
    }
    Ok(parts)
}

fn obj_texture(
    cache: &mut HashMap<PathBuf, Arc<TextureImage>>,
    filename: Option<&str>,
) -> ImportResult<Option<Arc<TextureImage>>> {
    let Some(filename) = filename else {
        return Ok(None);
    };
    let path = Path::new(filename);
    if let Some(texture) = cache.get(path) {
        return Ok(Some(Arc::clone(texture)));
    }
    let image = TextureImage::from_file(path).map_err(|error| {
        invalid(format!(
            "Could not read OBJ material texture {filename}: {error}"
        ))
    })?;
    let image = Arc::new(image);
    cache.insert(path.to_owned(), Arc::clone(&image));
    Ok(Some(image))
}

fn import_gltf(path: &Path) -> ImportResult<Vec<AssetPart>> {
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path)?;
    // Animator bindings compare against the original index stream, including rigid parts.
    let preserve_order = document.animations().len() != 0 || document.skins().len() != 0;
    let buffers = gltf::import_buffers(&document, path.parent(), blob)?;
    let mut images = GltfImages {
        directory: path.parent().unwrap_or_else(|| Path::new("")),
        buffers: &buffers,
        loaded: HashMap::new(),
    };
    let roots: Vec<_> = if let Some(scene) = document
        .default_scene()
        .or_else(|| document.scenes().next())
    {
        scene.nodes().collect()
    } else {
        let mut children = vec![false; document.nodes().count()];
        for node in document.nodes().flat_map(|node| node.children()) {
            children[node.index()] = true;
        }
        document
            .nodes()
            .filter(|node| !children[node.index()])
            .collect()
    };

    let mut parts = Vec::new();
    if document.nodes().next().is_none() && document.scenes().next().is_none() {
        for mesh in document.meshes() {
            import_gltf_mesh(
                mesh,
                None,
                Mat4::IDENTITY,
                preserve_order,
                &mut images,
                &mut parts,
            )?;
        }
        return Ok(parts);
    }
    let mut stack: Vec<_> = roots
        .into_iter()
        .rev()
        .map(|node| (node, Mat4::IDENTITY))
        .collect();
    let mut visited = vec![false; document.nodes().count()];
    while let Some((node, parent)) = stack.pop() {
        if std::mem::replace(&mut visited[node.index()], true) {
            return Err(invalid("The glTF scene repeats a node in its hierarchy.").into());
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if !world.is_finite() {
            return Err(invalid("The glTF scene contains a nonfinite transform.").into());
        }
        if let Some(mesh) = node.mesh() {
            import_gltf_mesh(
                mesh,
                node.name(),
                world,
                preserve_order,
                &mut images,
                &mut parts,
            )?;
        }
        let children: Vec<_> = node.children().collect();
        stack.extend(children.into_iter().rev().map(|child| (child, world)));
    }
    Ok(parts)
}

fn import_gltf_mesh(
    mesh: gltf::Mesh<'_>,
    node_name: Option<&str>,
    world: Mat4,
    preserve_order: bool,
    images: &mut GltfImages<'_>,
    parts: &mut Vec<AssetPart>,
) -> ImportResult<()> {
    use gltf::mesh::Mode;

    let name = node_name
        .filter(|name| !name.trim().is_empty())
        .or_else(|| mesh.name().filter(|name| !name.trim().is_empty()))
        .map_or_else(|| format!("Mesh {}", mesh.index() + 1), str::to_owned);
    let multiple = mesh.primitives().len() > 1;
    for primitive in mesh.primitives() {
        let mode = primitive.mode();
        if !matches!(
            mode,
            Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
        ) {
            continue;
        }
        let buffers = images.buffers;
        let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| &data.0[..]));
        let positions: Vec<_> = reader
            .read_positions()
            .ok_or_else(|| invalid(format!("{name} has no readable vertex positions.")))?
            .collect();
        let normals = reader
            .read_normals()
            .map_or_else(Vec::new, Iterator::collect);
        let vertex_count = u32::try_from(positions.len())?;
        let indices = reader.read_indices().map_or_else(
            || (0..vertex_count).collect(),
            |indices| indices.into_u32().collect(),
        );
        let indices = triangulate(indices, mode);
        if indices.is_empty() {
            continue;
        }
        let gltf_material = primitive.material();
        let source = gltf_material.pbr_metallic_roughness();
        let [red, green, blue, alpha] = source.base_color_factor();
        let material = Material {
            color: [red, green, blue].map(linear_to_srgb),
            metallic: bounded(source.metallic_factor(), 1.0, 0.0, 1.0),
            roughness: bounded(source.roughness_factor(), 1.0, 0.0, 1.0),
        };
        let base = source.base_color_texture();
        let metal_rough = source.metallic_roughness_texture();
        let normal = gltf_material.normal_texture();
        let occlusion = gltf_material.occlusion_texture();
        // Prefer the first texture's coordinate set. Maps requiring another
        // set fall back to their scalar factors in the single-UV renderer.
        let preferred_sets = [
            base.as_ref().map(gltf::texture::Info::tex_coord),
            normal
                .as_ref()
                .map(gltf::material::NormalTexture::tex_coord),
            metal_rough.as_ref().map(gltf::texture::Info::tex_coord),
            occlusion
                .as_ref()
                .map(gltf::material::OcclusionTexture::tex_coord),
            Some(0),
        ];
        let coord_and_uvs = preferred_sets.into_iter().flatten().find_map(|set| {
            reader
                .read_tex_coords(set)
                .map(|uvs| (Some(set), uvs.into_f32().collect()))
        });
        let (coord_set, uvs) = coord_and_uvs.unwrap_or_default();
        let same_set = |index| coord_set == Some(index);
        let base_source = base
            .filter(|map| same_set(map.tex_coord()))
            .map(|map| map.texture().source());
        let masked = gltf_material.alpha_mode() == gltf::material::AlphaMode::Mask;
        let base_color = match base_source.as_ref().filter(|_| masked) {
            Some(source) => match images.with_sibling_opacity(source.clone())? {
                Some(merged) => Some(merged),
                None => images.load(base_source)?,
            },
            None => images.load(base_source)?,
        };
        let normal_map = images.load(
            normal
                .as_ref()
                .filter(|map| same_set(map.tex_coord()))
                .map(|map| map.texture().source()),
        )?;
        let packed_map = images.load(
            metal_rough
                .filter(|map| same_set(map.tex_coord()))
                .map(|map| map.texture().source()),
        )?;
        let ao_map = images.load(
            occlusion
                .as_ref()
                .filter(|map| same_set(map.tex_coord()))
                .map(|map| map.texture().source()),
        )?;
        let maps = SurfaceMaps {
            base_color,
            normal: normal_map,
            metal_rough: packed_map,
            occlusion: ao_map,
            normal_scale: normal.map_or(1.0, |map| bounded(map.scale(), 1.0, -8.0, 8.0)),
            occlusion_strength: occlusion.map_or(1.0, |map| bounded(map.strength(), 1.0, 0.0, 1.0)),
            alpha_cutoff: (gltf_material.alpha_mode() == gltf::material::AlphaMode::Mask).then(
                || {
                    let cutoff =
                        bounded(gltf_material.alpha_cutoff().unwrap_or(0.5), 0.5, 0.0, 1.0);
                    (cutoff / bounded(alpha, 1.0, 0.0, 1.0).max(f32::EPSILON)).min(1.001)
                },
            ),
            ..SurfaceMaps::default()
        };
        let mesh = bake_mesh(positions, normals, uvs, indices, world)
            .map_err(|error| invalid(format!("{name}: {error}")))?;
        parts.push(AssetPart {
            name: if multiple {
                format!("{name} / {}", primitive.index() + 1)
            } else {
                name.clone()
            },
            mesh: Arc::new(
                if preserve_order || mesh.indices.len() == 3 || primitive.morph_targets().len() > 0
                {
                    mesh
                } else {
                    crate::lod::optimize(mesh)
                },
            ),
            material,
            maps,
        });
    }
    Ok(())
}

struct GltfImages<'a> {
    directory: &'a Path,
    buffers: &'a [gltf::buffer::Data],
    loaded: HashMap<usize, Arc<TextureImage>>,
}

impl GltfImages<'_> {
    /// The color image with a sibling opacity map merged into alpha, when the
    /// image is an external JPEG (no alpha) and such a map exists.
    fn with_sibling_opacity(
        &mut self,
        source: gltf::Image<'_>,
    ) -> ImportResult<Option<Arc<TextureImage>>> {
        // Merged images are cached under indices past the real image range.
        let key = usize::MAX - source.index();
        if let Some(texture) = self.loaded.get(&key) {
            return Ok(Some(Arc::clone(texture)));
        }
        let gltf::image::Source::Uri { uri, .. } = source.source() else {
            return Ok(None);
        };
        if uri.contains(':') || uri.starts_with("//") {
            return Ok(None);
        }
        let color_file = self.directory.join(decode_relative_uri(uri)?);
        let is_jpeg = color_file
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                matches!(extension.to_ascii_lowercase().as_str(), "jpg" | "jpeg")
            });
        let Some(opacity) = is_jpeg.then(|| sibling_opacity(&color_file)).flatten() else {
            return Ok(None);
        };
        let mut pixels = TextureImage::from_file(&color_file)?.decode()?;
        library::merge_alpha(&mut pixels, &TextureImage::from_file(&opacity)?.decode()?);
        let merged = Arc::new(TextureImage::from_rgba(&pixels)?);
        self.loaded.insert(key, Arc::clone(&merged));
        Ok(Some(merged))
    }

    fn load(&mut self, source: Option<gltf::Image<'_>>) -> ImportResult<Option<Arc<TextureImage>>> {
        let Some(source) = source else {
            return Ok(None);
        };
        let index = source.index();
        if let Some(texture) = self.loaded.get(&index) {
            return Ok(Some(Arc::clone(texture)));
        }
        let texture = self.read(source).map_err(|error| {
            invalid(format!(
                "Could not read glTF material texture {index}: {error}"
            ))
        })?;
        let texture = Arc::new(texture);
        self.loaded.insert(index, Arc::clone(&texture));
        Ok(Some(texture))
    }

    fn read(&self, image: gltf::Image<'_>) -> ImportResult<TextureImage> {
        match image.source() {
            gltf::image::Source::View { view, .. } => {
                let end = view
                    .offset()
                    .checked_add(view.length())
                    .ok_or_else(|| invalid("Image buffer range is invalid."))?;
                let bytes = self
                    .buffers
                    .get(view.buffer().index())
                    .and_then(|data| data.0.get(view.offset()..end))
                    .ok_or_else(|| invalid("Image buffer range is invalid."))?;
                TextureImage::from_bytes(bytes.to_vec())
            }
            gltf::image::Source::Uri { uri, .. } => {
                if let Some(payload) = uri.strip_prefix("data:") {
                    let (_, encoded) = payload
                        .split_once(";base64,")
                        .ok_or_else(|| invalid("The texture data URI must be Base64 encoded."))?;
                    return TextureImage::from_base64(encoded);
                }
                if uri.contains(':') || uri.starts_with("//") {
                    return Err(invalid(
                        "The glTF texture URI must reference a local relative file.",
                    )
                    .into());
                }
                let path = decode_relative_uri(uri)?;
                TextureImage::from_file(&self.directory.join(path))
            }
        }
    }
}

fn decode_relative_uri(uri: &str) -> ImportResult<PathBuf> {
    let mut decoded = Vec::with_capacity(uri.len());
    let mut bytes = uri.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let mut hex = || bytes.next().and_then(|digit| (digit as char).to_digit(16));
            let high = hex().ok_or_else(|| invalid("The texture URI has an invalid escape."))?;
            let low = hex().ok_or_else(|| invalid("The texture URI has an invalid escape."))?;
            decoded.push(((high << 4) | low) as u8);
        } else {
            decoded.push(byte);
        }
    }
    let path = PathBuf::from(String::from_utf8(decoded)?);
    if path.has_root()
        || path
            .components()
            .any(|component| matches!(component, std::path::Component::Prefix(_)))
    {
        return Err(invalid("The glTF texture URI must reference a local relative file.").into());
    }
    Ok(path)
}

fn triangulate(indices: Vec<u32>, mode: gltf::mesh::Mode) -> Vec<u32> {
    use gltf::mesh::Mode;
    match mode {
        Mode::Triangles => indices,
        Mode::TriangleStrip => indices
            .windows(3)
            .enumerate()
            .flat_map(|(index, triangle)| {
                let [a, b, c] = <[u32; 3]>::try_from(triangle).unwrap();
                if index % 2 == 0 { [a, b, c] } else { [b, a, c] }
            })
            .collect(),
        Mode::TriangleFan => indices
            .get(1..)
            .unwrap_or_default()
            .windows(2)
            .flat_map(|edge| [indices[0], edge[0], edge[1]])
            .collect(),
        _ => Vec::new(),
    }
}

fn bake_mesh(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    mut uvs: Vec<[f32; 2]>,
    mut indices: Vec<u32>,
    transform: Mat4,
) -> io::Result<Mesh> {
    if positions.is_empty()
        || indices.is_empty()
        || !indices.len().is_multiple_of(3)
        || indices
            .iter()
            .any(|&index| index as usize >= positions.len())
    {
        return Err(invalid("Triangle indices or positions are invalid."));
    }
    let positions: Vec<_> = positions
        .into_iter()
        .map(|value| transform.transform_point3(Vec3::from_array(value)))
        .collect();
    if positions.iter().any(|position| !position.is_finite()) {
        return Err(invalid("Vertex positions must be finite."));
    }
    let basis = Mat3::from_mat4(transform);
    let determinant = basis.determinant();
    if determinant < 0.0 {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    let source_normals =
        if normals.len() == positions.len() && determinant.is_finite() && determinant != 0.0 {
            let normal_matrix = basis.inverse().transpose();
            normals
                .into_iter()
                .map(|value| (normal_matrix * Vec3::from_array(value)).try_normalize())
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };
    let normals = source_normals.unwrap_or_else(|| generate_normals(&positions, &indices));
    if !uvs.is_empty()
        && (uvs.len() != positions.len() || uvs.iter().flatten().any(|uv| !uv.is_finite()))
    {
        return Err(invalid("Vertex texture coordinates are invalid."));
    }
    uvs.resize(positions.len(), [0.0; 2]);
    let vertices = positions
        .into_iter()
        .zip(normals)
        .zip(uvs)
        .map(|((position, normal), uv)| Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            uv,
        })
        .collect();
    Ok(Mesh { vertices, indices })
}

fn generate_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|index| positions[index as usize]);
        let area_normal = (b - a).cross(c - a);
        for &index in triangle {
            normals[index as usize] += area_normal;
        }
    }
    for normal in &mut normals {
        *normal = normal.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

fn bounded(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = bounded(value, 1.0, 0.0, 1.0);
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    fn png_fixture() -> Vec<u8> {
        let mut bytes = io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(2, 2, image::Rgba([41, 118, 47, 235]))
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        bytes.into_inner()
    }

    #[test]
    fn imports_an_obj_with_generated_normals() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("Sample.OBJ");
        std::fs::write(
            &path,
            "o Panel\nv -2 -1 0\nv 2 -1 0\nv 2 1 0\nv -2 1 0\nf 1 2 3 4\n",
        )
        .unwrap();
        let asset = import(&path, 4).unwrap();
        assert_eq!(
            (asset.id, asset.name.as_str(), asset.format.as_str()),
            (4, "Sample", "OBJ")
        );
        let mesh = &asset.parts[0].mesh;
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
        assert!(
            mesh.vertices
                .iter()
                .all(|vertex| vertex.normal == [0.0, 0.0, 1.0])
        );
    }

    #[test]
    fn imports_obj_texture_relative_to_the_mtl_library_and_flips_v() {
        let folder = tempfile::tempdir().unwrap();
        let library = folder.path().join("materials");
        std::fs::create_dir(&library).unwrap();
        let path = folder.path().join("Panel.obj");
        std::fs::write(
            &path,
            "mtllib materials/panel.mtl\no Panel\nv -2 -1 0\nv 2 -1 0\nv 2 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl Painted\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        std::fs::write(
            library.join("panel.mtl"),
            "newmtl Painted\nmap_Kd Forest Green.png\n",
        )
        .unwrap();
        std::fs::write(library.join("Forest Green.png"), png_fixture()).unwrap();
        let asset = import(&path, 4).unwrap();
        let part = &asset.parts[0];
        assert_eq!(part.material.color, [1.0; 3]);
        assert_eq!(part.mesh.vertices[0].uv, [0.0, 1.0]);
        assert_eq!(part.mesh.vertices[2].uv, [1.0, 0.0]);
        let color = part.maps.base_color.as_ref().unwrap();
        assert_eq!(
            color.decode().unwrap().get_pixel(0, 0).0,
            [41, 118, 47, 235]
        );
    }

    const GLTF_JSON: &str = r#"{
        "asset":{"version":"2.0"},
        "scene":0, "scenes":[{"nodes":[0]}],
        "nodes":[{"translation":[4,0,0],"children":[1]},
                 {"name":"Mirrored","translation":[1,2,3],"scale":[-2,3,1],"mesh":0}],
        "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.25,0.5,1.0,1.0],"metallicFactor":0.2,"roughnessFactor":0.3}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "buffers":[{"byteLength":36}]
    }"#;

    fn triangle_data() -> Vec<u8> {
        [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    fn check_imported_triangle(asset: &Asset) {
        let part = &asset.parts[0];
        assert_eq!(part.name, "Mirrored");
        assert_eq!(part.mesh.vertices[0].position, [5.0, 2.0, 3.0]);
        assert_eq!(part.mesh.vertices[1].position, [3.0, 2.0, 3.0]);
        assert_eq!(part.mesh.vertices[2].position, [5.0, 5.0, 3.0]);
        assert_eq!(part.mesh.indices, [0, 2, 1]);
        assert_eq!(part.mesh.vertices[0].normal, [0.0, 0.0, 1.0]);
        assert!((part.material.color[0] - 0.5371).abs() < 0.0001);
        assert_eq!(part.material.metallic, 0.2);
        assert_eq!(part.material.roughness, 0.3);
    }

    fn textured_gltf_fixture() -> (serde_json::Value, Vec<u8>) {
        use serde_json::json;
        let mut fixture: serde_json::Value = serde_json::from_str(GLTF_JSON).unwrap();
        let buffer = fixture["bufferViews"].as_array_mut().unwrap();
        buffer.push(json!({"buffer":0, "byteOffset":36, "byteLength":24}));
        fixture["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView":1, "componentType":5126, "count":3, "type":"VEC2"}));
        fixture["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(1);
        fixture["buffers"][0]["byteLength"] = json!(60);
        fixture["textures"] = json!([{"source":0}]);
        let material = &mut fixture["materials"][0];
        material["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index":0, "texCoord":1});
        material["pbrMetallicRoughness"]["metallicRoughnessTexture"] =
            json!({"index":0, "texCoord":1});
        material["normalTexture"] = json!({"index":0, "texCoord":1, "scale":0.65});
        material["occlusionTexture"] = json!({"index":0, "texCoord":0, "strength":0.3});
        material["alphaCutoff"] = json!(0.7);
        material["alphaMode"] = json!("MASK");
        let mut binary = triangle_data();
        binary.extend(
            [0.0f32, 0.2, 0.75, 0.0, 0.34, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        (fixture, binary)
    }

    #[test]
    fn imports_gltf_data_uri_with_shared_textures_and_matching_uv_set() {
        use serde_json::json;
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("textured.gltf");
        let (mut fixture, binary) = textured_gltf_fixture();
        fixture["buffers"][0]["uri"] = json!(format!(
            "data:application/octet-stream;base64,{}",
            STANDARD.encode(binary),
        ));
        fixture["images"] = json!([{"uri":format!(
            "data:image/png;base64,{}", STANDARD.encode(png_fixture()),
        )}]);
        std::fs::write(&path, fixture.to_string()).unwrap();
        let asset = import(&path, 5).unwrap();
        let part = &asset.parts[0];
        assert_eq!(part.mesh.vertices[2].uv, [0.34, 1.0]);
        let color = part.maps.base_color.as_ref().unwrap();
        assert!(Arc::ptr_eq(color, part.maps.normal.as_ref().unwrap()));
        assert!(Arc::ptr_eq(color, part.maps.metal_rough.as_ref().unwrap()));
        assert!(part.maps.occlusion.is_none());
        assert_eq!(part.maps.normal_scale, 0.65);
        assert_eq!(part.maps.alpha_cutoff, Some(0.7));
    }

    #[test]
    fn imports_gltf_with_external_buffer_and_parent_transforms() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shape.gltf");
        let json = GLTF_JSON.replace(
            r#""buffers":[{"byteLength":36}]"#,
            r#""buffers":[{"byteLength":36,"uri":"model.bin"}]"#,
        );
        std::fs::write(&path, json).unwrap();
        std::fs::write(folder.path().join("model.bin"), triangle_data()).unwrap();
        let asset = import(&path, 1).unwrap();
        assert_eq!(asset.format, "glTF");
        check_imported_triangle(&asset);
    }

    #[test]
    fn imports_embedded_glb() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shape.glb");
        write_glb(&path, GLTF_JSON.as_bytes().to_vec(), triangle_data());
        let asset = import(&path, 2).unwrap();
        assert_eq!(asset.format, "GLB");
        check_imported_triangle(&asset);
    }

    #[test]
    fn imports_glb_texture_from_buffer_view() {
        use serde_json::json;
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("textured.glb");
        let (mut fixture, mut binary) = textured_gltf_fixture();
        let png = png_fixture();
        fixture["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":0, "byteOffset":binary.len(), "byteLength":png.len()}));
        fixture["images"] = json!([{"bufferView":2, "mimeType":"image/png"}]);
        binary.extend(png);
        fixture["buffers"][0]["byteLength"] = json!(binary.len());
        binary.resize(binary.len().next_multiple_of(4), 0);
        write_glb(&path, fixture.to_string().into_bytes(), binary);
        let asset = import(&path, 6).unwrap();
        let color = asset.parts[0].maps.base_color.as_ref().unwrap();
        assert_eq!([color.width, color.height], [2, 2]);
    }

    fn write_glb(path: &Path, mut json: Vec<u8>, binary: Vec<u8>) {
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut glb = b"glTF".to_vec();
        glb.extend(2u32.to_le_bytes());
        glb.extend(((28 + json.len() + binary.len()) as u32).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(json);
        glb.extend((binary.len() as u32).to_le_bytes());
        glb.extend(b"BIN\0");
        glb.extend(binary);
        std::fs::write(path, glb).unwrap();
    }

    #[test]
    fn rejects_indices_outside_vertex_array() {
        assert!(
            bake_mesh(
                vec![[0.0, 0.0, 0.0]],
                Vec::new(),
                Vec::new(),
                vec![0, 1, 9],
                Mat4::IDENTITY
            )
            .is_err()
        );
    }
}
