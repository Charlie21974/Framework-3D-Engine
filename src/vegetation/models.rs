//! Poly Haven plants use one atlas per file, sometimes referenced by several
//! glTF materials. The importer already bakes the node hierarchy into vertices.
use crate::{
    geometry::Vertex,
    library::{self, Entry, LoadOptions},
};
use glam::Vec3;
use image::RgbaImage;
use std::collections::BTreeMap;

pub(super) fn supported(entry: &Entry) -> bool {
    entry.category == "Nature/Plants"
        && entry.kind == library::Kind::Model
        && entry.files.get("1k").is_some_and(|files| {
            files.model.is_some()
                && files
                    .textures
                    .iter()
                    .filter(|name| name.contains("_diff_"))
                    .count()
                    == 1
        })
}

pub(super) struct Variant {
    pub vertices: Vec<Vertex>,
    pub levels: [Vec<u32>; 3],
    pub height: f32,
    pub reach: f32,
}

fn levels(vertices: &[Vertex], indices: Vec<u32>) -> [Vec<u32>; 3] {
    let positions: Vec<_> = vertices.iter().map(|v| v.position).collect();
    let reduce = |divisor: usize, previous: &[u32]| {
        // Avoid pruning disconnected leaf cards. Accept a higher count if the
        // target would exceed the error limit or destroy the last triangle.
        let reduced = meshopt::simplify_decoder(
            &indices,
            &positions,
            (indices.len() / 3 / divisor).max(1) * 3,
            0.08,
            meshopt::SimplifyOptions::None,
            None,
        );
        if reduced.is_empty() || reduced.len() > previous.len() {
            previous.to_vec()
        } else {
            reduced
        }
    };
    let mid = reduce(4, &indices);
    let far = reduce(16, &mid);
    [indices, mid, far]
}

fn split(parts: &[crate::assets::AssetPart]) -> Vec<Variant> {
    let mut groups = BTreeMap::<_, (Vec<Vertex>, Vec<u32>)>::new();
    for part in parts {
        // import_gltf_mesh appends " / N" for multi-primitive nodes.
        let node = part.name.split(" / ").next().unwrap();
        let (vertices, indices) = groups.entry(node).or_default();
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&part.mesh.vertices);
        indices.extend(part.mesh.indices.iter().map(|i| base + i));
    }
    groups
        .into_values()
        .filter(|(_, indices)| indices.len() >= 3)
        .map(|(mut vertices, indices)| {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = -min;
            for v in &vertices {
                let p = Vec3::from(v.position);
                min = min.min(p);
                max = max.max(p);
            }
            let mut root = (min + max) * 0.5;
            root.y = min.y;
            for v in &mut vertices {
                v.position = (Vec3::from(v.position) - root).into();
            }
            let height = (max.y - min.y).max(0.001);
            Variant {
                levels: levels(&vertices, indices),
                vertices,
                height,
                reach: (max - root).length() + height,
            }
        })
        .collect()
}

pub(super) struct Model {
    pub variants: Vec<Variant>,
    pub maps: [Vec<RgbaImage>; 3],
    pub cutoff: f32,
}

fn mips(mut pixels: RgbaImage, alpha: bool) -> Vec<RgbaImage> {
    let mut result = Vec::new();
    while pixels.width() > 1 || pixels.height() > 1 {
        let mut next = image::imageops::thumbnail(
            &pixels,
            (pixels.width() / 2).max(1),
            (pixels.height() / 2).max(1),
        );
        if alpha {
            // Keep fine foliage visible as coverage is averaged into lower mips.
            for pixel in next.pixels_mut() {
                pixel[3] = (f32::from(pixel[3]) * 1.12).min(255.) as u8;
            }
        }
        result.push(pixels);
        pixels = next;
    }
    result.push(pixels);
    result
}

pub(super) fn load(id: &str) -> Result<Model, Box<dyn std::error::Error + Send + Sync>> {
    let lib = library::installed().ok_or("library unavailable")?;
    let entry = lib
        .entry(id)
        .filter(|e| supported(e))
        .ok_or("unknown or unsupported plant atlas")?;
    let asset = lib.load_model(id, &LoadOptions::at("1k"), 0)?;
    let maps = &asset.parts.first().ok_or("no mesh")?.maps;
    let mut color = maps.base_color.as_ref().ok_or("missing albedo")?.decode()?;
    // The general glTF importer merges sibling opacity only for MASK. Many
    // library JPEG plants use BLEND or OPAQUE despite a separate alpha PNG.
    if maps.alpha_cutoff.is_none()
        && let Some(path) = entry.files["1k"]
            .textures
            .iter()
            .find(|p| p.contains("_alpha_"))
    {
        library::merge_alpha(&mut color, &image::open(lib.path(path))?.into_rgba8());
    }
    let normal = maps.normal.as_ref().ok_or("missing normal")?.decode()?;
    let arm = maps.metal_rough.as_ref().ok_or("missing ARM")?.decode()?;
    let variants = split(&asset.parts);
    if variants.is_empty() {
        return Err("no plant triangles".into());
    }
    Ok(Model {
        variants,
        maps: [mips(color, true), mips(normal, false), mips(arm, false)],
        cutoff: maps.alpha_cutoff.unwrap_or(0.5),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn library_variants() {
        if library::installed().is_none() {
            return;
        }
        let model = load("fern_02").unwrap();
        assert_eq!(model.variants.len(), 4);
        for v in model.variants {
            let positions = v.vertices.iter().map(|v| Vec3::from(v.position));
            let min = positions.clone().reduce(Vec3::min).unwrap();
            let max = positions.reduce(Vec3::max).unwrap();
            assert!(
                min.y.abs() < 1e-5 && (max.x + min.x).abs() < 1e-5 && (max.z + min.z).abs() < 1e-5
            );
            assert!(
                v.levels
                    .windows(2)
                    .all(|p| p[0].len() > p[1].len() && p[1].len() >= 3)
            );
        }
    }
    #[test]
    fn lod_floor() {
        let v = Vertex {
            position: [0.; 3],
            normal: [0.; 3],
            uv: [0.; 2],
        };
        assert!(levels(&[v; 3], vec![0, 1, 2]).iter().all(|l| l.len() == 3));
    }
}
