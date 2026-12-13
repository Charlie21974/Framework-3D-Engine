//! Skinned glTF/GLB loader: skeleton, skinned meshes and animation clips.
//!
//! Every scene node becomes a joint, so clips can animate any node and meshes attached
//! rigidly to a node (no skin) follow it like a single-joint skin. Morph targets and
//! textures are not loaded; materials keep their base color factor.
//!
//! Clip markers come from an optional sidecar file next to the model, `<stem>.markers.json`:
//! `{"walk": [{"time": 0.2, "name": "footstep_left"}]}`.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use glam::{Mat4, Quat, Vec3, Vec4};

use super::{
    clip::{Clip, Interpolation, Marker, Property, Track},
    pose::{Joint, Skeleton, Trs},
    skinning::{SkinVertex, SkinnedMesh},
};

/// A loaded character: skeleton, skinned meshes and clips.
#[derive(Clone, Debug)]
pub struct CharacterModel {
    pub name: String,
    pub path: PathBuf,
    pub skeleton: Skeleton,
    pub meshes: Vec<SkinnedMesh>,
    pub clips: Vec<Clip>,
}

impl CharacterModel {
    pub fn clip(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|clip| clip.name == name)
    }
}

pub fn markers_path(model: &Path) -> PathBuf {
    let stem = model
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    model.with_file_name(format!("{stem}.markers.json"))
}

pub fn load(path: &Path) -> Result<CharacterModel, String> {
    load_model(path, true)
}

pub(super) fn load_library(path: &Path) -> Result<CharacterModel, String> {
    load_model(path, false)
}

fn load_model(path: &Path, include_meshes: bool) -> Result<CharacterModel, String> {
    let fail = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path).map_err(|e| fail(&e))?;
    let buffers = gltf::import_buffers(&document, path.parent(), blob).map_err(|e| fail(&e))?;
    let data = |buffer: gltf::Buffer<'_>| buffers.get(buffer.index()).map(|data| &data.0[..]);

    // Joints in parent-first order, from the scene roots.
    let roots: Vec<gltf::Node<'_>> = match document
        .default_scene()
        .or_else(|| document.scenes().next())
    {
        Some(scene) => scene.nodes().collect(),
        None => {
            let mut child = vec![false; document.nodes().count()];
            for node in document.nodes().flat_map(|node| node.children()) {
                child[node.index()] = true;
            }
            document
                .nodes()
                .filter(|node| !child[node.index()])
                .collect()
        }
    };
    let mut joint_of = vec![None; document.nodes().count()];
    let mut joints = Vec::new();
    let mut order = Vec::new();
    let mut stack: Vec<(gltf::Node<'_>, Option<usize>)> =
        roots.into_iter().rev().map(|node| (node, None)).collect();
    while let Some((node, parent)) = stack.pop() {
        if joint_of[node.index()].is_some() {
            return Err(fail(&"a node appears twice in the scene hierarchy"));
        }
        let index = joints.len();
        joint_of[node.index()] = Some(index);
        let (translation, rotation, scale) = node.transform().decomposed();
        let rest = Trs {
            translation: Vec3::from(translation),
            rotation: Quat::from_array(rotation).normalize(),
            scale: Vec3::from(scale),
        };
        if !rest.translation.is_finite() || !rest.rotation.is_finite() || !rest.scale.is_finite() {
            return Err(fail(&"a node has a nonfinite transform"));
        }
        joints.push(Joint {
            name: node
                .name()
                .map_or_else(|| format!("node {}", node.index()), str::to_owned),
            parent,
            rest,
        });
        if include_meshes {
            order.push(node.clone());
        }
        let children: Vec<_> = node.children().collect();
        stack.extend(children.into_iter().rev().map(|child| (child, Some(index))));
    }
    let skeleton = Skeleton::new(joints).map_err(|e| fail(&e))?;

    let mut meshes = Vec::new();
    for node in &order {
        let Some(mesh) = node.mesh() else { continue };
        let node_joint = joint_of[node.index()].unwrap_or_default();
        let palette = match node.skin() {
            Some(skin) => {
                let inverse_binds: Vec<Mat4> = skin
                    .reader(data)
                    .read_inverse_bind_matrices()
                    .map(|matrices| matrices.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                    .unwrap_or_default();
                skin.joints()
                    .enumerate()
                    .map(|(index, joint)| {
                        let joint = joint_of[joint.index()]
                            .ok_or_else(|| fail(&"a skin joint is not in the scene"))?;
                        Ok((
                            joint,
                            inverse_binds.get(index).copied().unwrap_or(Mat4::IDENTITY),
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?
            }
            None => vec![(node_joint, Mat4::IDENTITY)],
        };
        if palette.is_empty() {
            return Err(fail(&"a skin has no joints"));
        }
        let name = node
            .name()
            .or_else(|| mesh.name())
            .map_or_else(|| format!("mesh {}", mesh.index()), str::to_owned);
        for primitive in mesh.primitives() {
            if let Some(part) =
                load_primitive(&primitive, &name, &palette, node.skin().is_some(), &buffers)
                    .map_err(|e| fail(&e))?
            {
                meshes.push(part);
            }
        }
    }

    let mut clips = Vec::new();
    for animation in document.animations() {
        let mut tracks = Vec::new();
        for channel in animation.channels() {
            let property = match channel.target().property() {
                gltf::animation::Property::Translation => Property::Translation,
                gltf::animation::Property::Rotation => Property::Rotation,
                gltf::animation::Property::Scale => Property::Scale,
                gltf::animation::Property::MorphTargetWeights => continue,
            };
            let Some(joint) = joint_of[channel.target().node().index()] else {
                continue;
            };
            let interpolation = match channel.sampler().interpolation() {
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };
            let reader = channel.reader(data);
            let times: Vec<f32> = reader
                .read_inputs()
                .ok_or_else(|| fail(&"an animation channel has no key times"))?
                .collect();
            let values: Vec<Vec4> = match reader
                .read_outputs()
                .ok_or_else(|| fail(&"an animation channel has no values"))?
            {
                gltf::animation::util::ReadOutputs::Translations(values)
                | gltf::animation::util::ReadOutputs::Scales(values) => {
                    values.map(|v| Vec3::from(v).extend(0.0)).collect()
                }
                gltf::animation::util::ReadOutputs::Rotations(values) => {
                    values.into_f32().map(Vec4::from).collect()
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            tracks.push(
                Track::new(joint, property, interpolation, times, values)
                    .map_err(|e| fail(&format!("{}: {e}", animation.name().unwrap_or("clip"))))?,
            );
        }
        let name = animation.name().map_or_else(
            || format!("Animation {}", animation.index() + 1),
            str::to_owned,
        );
        clips.push(Clip::new(name, tracks));
    }

    let markers = markers_path(path);
    if markers.is_file() {
        let text = std::fs::read_to_string(&markers).map_err(|e| fail(&e))?;
        let table: BTreeMap<String, Vec<Marker>> =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", markers.display()))?;
        for (clip_name, list) in table {
            let clip = clips
                .iter_mut()
                .find(|clip| clip.name == clip_name)
                .ok_or_else(|| format!("{}: no clip named {clip_name}", markers.display()))?;
            for marker in list {
                clip.add_marker(marker)
                    .map_err(|e| format!("{}: {e}", markers.display()))?;
            }
        }
    }

    Ok(CharacterModel {
        name: path
            .file_stem()
            .map_or_else(|| "Character".into(), |s| s.to_string_lossy().into_owned()),
        path: path.to_owned(),
        skeleton,
        meshes,
        clips,
    })
}

fn load_primitive(
    primitive: &gltf::Primitive<'_>,
    name: &str,
    palette: &[(usize, Mat4)],
    skinned: bool,
    buffers: &[gltf::buffer::Data],
) -> Result<Option<SkinnedMesh>, String> {
    use gltf::mesh::Mode;
    let mode = primitive.mode();
    if !matches!(
        mode,
        Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
    ) {
        return Ok(None);
    }
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| &data.0[..]));
    let positions: Vec<Vec3> = reader
        .read_positions()
        .ok_or_else(|| format!("{name} has no vertex positions"))?
        .map(Vec3::from)
        .collect();
    let count = positions.len();
    let indices: Vec<u32> = match reader.read_indices() {
        Some(indices) => indices.into_u32().collect(),
        None => (0..u32::try_from(count).map_err(|e| e.to_string())?).collect(),
    };
    let indices = triangulate(indices, mode);
    if indices.is_empty() {
        return Ok(None);
    }
    if indices.iter().any(|&index| index as usize >= count) {
        return Err(format!("{name} has indices outside its vertices"));
    }
    let normals: Vec<Vec3> = match reader.read_normals() {
        Some(normals) => normals.map(Vec3::from).collect(),
        None => generate_normals(&positions, &indices),
    };
    let uvs: Vec<[f32; 2]> = reader
        .read_tex_coords(0)
        .map(|uvs| uvs.into_f32().collect())
        .unwrap_or_else(|| vec![[0.0; 2]; count]);
    let joints: Vec<[u32; 4]> = match (skinned, reader.read_joints(0)) {
        (true, Some(joints)) => joints.into_u16().map(|j| j.map(u32::from)).collect(),
        _ => vec![[0; 4]; count],
    };
    let weights: Vec<[f32; 4]> = match (skinned, reader.read_weights(0)) {
        (true, Some(weights)) => weights.into_f32().collect(),
        _ => vec![[1.0, 0.0, 0.0, 0.0]; count],
    };
    if normals.len() != count
        || uvs.len() != count
        || joints.len() != count
        || weights.len() != count
    {
        return Err(format!("{name} has vertex attributes of different lengths"));
    }
    let mut vertices = Vec::with_capacity(count);
    for index in 0..count {
        let mut weight = weights[index];
        let mut joint = joints[index];
        for (w, j) in weight.iter_mut().zip(&mut joint) {
            if !w.is_finite() || *w < 0.0 || *j as usize >= palette.len() {
                *w = 0.0;
                *j = 0;
            }
        }
        let total: f32 = weight.iter().sum();
        if total > 1e-6 {
            weight = weight.map(|w| w / total);
        } else {
            weight = [1.0, 0.0, 0.0, 0.0];
        }
        let normal = normals[index].normalize_or(Vec3::Y);
        let position = positions[index];
        if !position.is_finite() {
            return Err(format!("{name} has nonfinite vertex positions"));
        }
        vertices.push(SkinVertex {
            position: position.to_array(),
            u: uvs[index][0],
            normal: normal.to_array(),
            v: uvs[index][1],
            joints: joint,
            weights: weight,
        });
    }
    let color = primitive
        .material()
        .pbr_metallic_roughness()
        .base_color_factor();
    let multiple = primitive.index() > 0;
    Ok(Some(SkinnedMesh {
        name: if multiple {
            format!("{name} / {}", primitive.index() + 1)
        } else {
            name.to_owned()
        },
        color,
        vertices,
        indices,
        palette: palette.to_vec(),
    }))
}

fn triangulate(indices: Vec<u32>, mode: gltf::mesh::Mode) -> Vec<u32> {
    use gltf::mesh::Mode;
    match mode {
        Mode::Triangles => {
            let whole = indices.len() / 3 * 3;
            indices[..whole].to_vec()
        }
        Mode::TriangleStrip => indices
            .windows(3)
            .enumerate()
            .flat_map(|(index, t)| {
                if index % 2 == 0 {
                    [t[0], t[1], t[2]]
                } else {
                    [t[1], t[0], t[2]]
                }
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

fn generate_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = [0, 1, 2].map(|i| positions[triangle[i] as usize]);
        let normal = (b - a).cross(c - a);
        for &index in triangle {
            normals[index as usize] += normal;
        }
    }
    normals
        .into_iter()
        .map(|normal| normal.normalize_or(Vec3::Y))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn characters() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/characters")
    }

    #[test]
    fn loads_the_kenney_character_with_skins_clips_and_markers() {
        let model =
            load(&characters().join("kenney-mini-characters/character-male-a.glb")).unwrap();
        for name in ["root", "torso", "head", "leg-left", "leg-right", "arm-left"] {
            assert!(model.skeleton.find(name).is_some(), "missing joint {name}");
        }
        assert_eq!(model.meshes.len(), 2);
        for mesh in &model.meshes {
            assert_eq!(mesh.palette.len(), 7);
            assert!(!mesh.vertices.is_empty() && mesh.indices.len() % 3 == 0);
            for vertex in &mesh.vertices {
                let total: f32 = vertex.weights.iter().sum();
                assert!((total - 1.0).abs() < 1e-4);
                assert!(
                    vertex
                        .joints
                        .iter()
                        .all(|&j| (j as usize) < mesh.palette.len())
                );
            }
        }
        for name in ["idle", "walk", "sprint", "jump"] {
            let clip = &model.clips[model.clip(name).unwrap()];
            assert!(clip.duration > 0.0 && !clip.tracks.is_empty(), "{name}");
        }
        let walk = &model.clips[model.clip("walk").unwrap()];
        assert!(walk.markers.iter().any(|m| m.name == "footstep_left"));
        // The bind pose puts the skin where the mesh was modelled: skinning with rest
        // matrices must be close to the original vertex positions.
        let models = model.skeleton.model_matrices(&model.skeleton.rest_pose());
        let mesh = &model.meshes[0];
        let matrices = mesh.skin_matrices(&models);
        let skinned = super::super::skinning::skin_cpu(&mesh.vertices, &matrices);
        let worst = skinned
            .iter()
            .zip(&mesh.vertices)
            .map(|(out, source)| (Vec3::from(out.position) - Vec3::from(source.position)).length())
            .fold(0.0, f32::max);
        assert!(worst < 1e-3, "bind pose moved a vertex by {worst}");
    }

    #[test]
    fn loads_the_quaternius_robot_with_rigid_and_skinned_parts() {
        let model = load(&characters().join("quaternius-robot/RobotExpressive.glb")).unwrap();
        assert!(model.meshes.len() >= 2);
        assert!(model.meshes.iter().all(|mesh| !mesh.vertices.is_empty()));
        for name in ["Idle", "Walking", "Running", "Wave"] {
            assert!(model.clip(name).is_some(), "missing clip {name}");
        }
        // Sampling every clip gives finite skin matrices.
        for clip in &model.clips {
            let pose = clip.pose_at(&model.skeleton, clip.duration * 0.5);
            let models = model.skeleton.model_matrices(&pose);
            for mesh in &model.meshes {
                assert!(mesh.skin_matrices(&models).iter().all(|m| m.is_finite()));
            }
        }
    }

    #[test]
    fn rejects_missing_files_and_bad_markers() {
        assert!(load(Path::new("no/such/model.glb")).is_err());
        let folder = tempfile::tempdir().unwrap();
        let source = characters().join("kenney-mini-characters/character-male-a.glb");
        let copy = folder.path().join("guy.glb");
        std::fs::copy(source, &copy).unwrap();
        std::fs::write(
            markers_path(&copy),
            r#"{"moonwalk":[{"time":0.1,"name":"x"}]}"#,
        )
        .unwrap();
        assert!(load(&copy).unwrap_err().contains("moonwalk"));
        std::fs::write(markers_path(&copy), r#"{"walk":[{"time":99,"name":"x"}]}"#).unwrap();
        assert!(load(&copy).is_err());
    }
}
