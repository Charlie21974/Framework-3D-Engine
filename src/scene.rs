use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::{
    assets::Asset,
    components::Components,
    geometry::{Geometry, MeshKind},
};

pub const DEMO_NAME: &str = "Pinewatch Observatory";
pub const UNTITLED_NAME: &str = "Untitled Scene";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
}

impl Transform {
    /// Local-to-parent matrix: scale, then XYZ Euler rotation in degrees, then translation.
    pub fn matrix(self) -> Mat4 {
        let angles = self.rotation * (std::f32::consts::PI / 180.0);
        let rotation = Quat::from_euler(EulerRot::XYZ, angles.x, angles.y, angles.z);
        Mat4::from_scale_rotation_translation(self.scale, rotation, self.position)
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// Base color in sRGB, matching the editor color picker.
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Material {
    fn rgb(color: [u8; 3], metallic: f32, roughness: f32) -> Self {
        Self {
            color: color.map(|channel| f32::from(channel) / 255.0),
            metallic,
            roughness,
        }
    }
}

impl Default for Material {
    fn default() -> Self {
        Self::rgb([192, 202, 189], 0.0, 0.65)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub transform: Transform,
    pub mesh: Option<MeshKind>,
    pub material: Material,
    /// Physics, scripts, audio and other components, keyed by type (see components.rs).
    #[serde(default, skip_serializing_if = "Components::is_empty")]
    pub components: Components,
    /// Not drawn, together with its descendants. See [`Scene::is_visible`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// Can't be picked or moved in the viewport, together with its descendants.
    /// See [`Scene::is_locked`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
}

/// Build entities with `Entity { id, name, ..Default::default() }` so new fields don't
/// break existing code.
impl Default for Entity {
    fn default() -> Self {
        Self {
            id: 0,
            parent: None,
            name: String::new(),
            transform: Transform::default(),
            mesh: None,
            material: Material::default(),
            components: Components::new(),
            hidden: false,
            locked: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sun {
    /// Linear RGB multiplier applied before atmospheric attenuation.
    #[serde(default = "white_sun")]
    pub color: Vec3,
    pub azimuth: f32,
    pub elevation: f32,
    pub intensity: f32,
}

fn white_sun() -> Vec3 {
    Vec3::ONE
}

impl Default for Sun {
    fn default() -> Self {
        Self {
            color: Vec3::ONE,
            azimuth: 140.0,
            elevation: 50.0,
            intensity: 3.2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Atmosphere {
    pub fog_density: f32,
    pub haze: f32,
    #[serde(default)]
    pub environment: bool,
    #[serde(default)]
    pub environment_rotation: f32,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self {
            fog_density: 0.020,
            haze: 2.4,
            environment: false,
            environment_rotation: 0.0,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Scene {
    pub name: String,
    pub entities: Vec<Entity>,
    pub sun: Sun,
    #[serde(default)]
    pub atmosphere: Atmosphere,
    #[serde(default)]
    pub sky: crate::atmosphere::SkySettings,
    #[serde(default)]
    pub wind: crate::wind::Wind,
    #[serde(default)]
    pub terrain: Option<std::sync::Arc<crate::terrain::Terrain>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdri: Option<crate::library::LibrarySource>,
    #[serde(default)]
    pub post: crate::post::PostSettings,
}

impl Scene {
    pub fn entity(&self, id: u32) -> Option<&Entity> {
        self.entities
            .get(id.checked_sub(1)? as usize)
            .filter(|entity| entity.id == id)
            .or_else(|| self.entities.iter().find(|entity| entity.id == id))
    }

    /// Build a root-to-leaf affine transform from the entity's local transform chain.
    pub fn world_matrix(&self, id: u32) -> Mat4 {
        let mut matrix = Mat4::IDENTITY;
        let mut current = Some(id);
        // A valid tree visits each entity at most once.
        for _ in 0..self.entities.len() {
            let Some(entity) = current.and_then(|id| self.entity(id)) else {
                return matrix;
            };
            matrix = entity.transform.matrix() * matrix;
            current = entity.parent;
        }
        matrix
    }

    /// True unless the entity or one of its ancestors is hidden.
    pub fn is_visible(&self, id: u32) -> bool {
        !self.any_ancestor(id, |entity| entity.hidden)
    }

    /// True if the entity or one of its ancestors is locked.
    pub fn is_locked(&self, id: u32) -> bool {
        self.any_ancestor(id, |entity| entity.locked)
    }

    /// Whether the entity or one of its ancestors matches.
    fn any_ancestor(&self, id: u32, matches: impl Fn(&Entity) -> bool) -> bool {
        let mut current = Some(id);
        // A valid tree visits each entity at most once.
        for _ in 0..self.entities.len() {
            let Some(entity) = current.and_then(|id| self.entity(id)) else {
                return false;
            };
            if matches(entity) {
                return true;
            }
            current = entity.parent;
        }
        false
    }

    /// The nearest visible, unlocked mesh along a ray.
    pub fn pick(&self, geometry: &Geometry, origin: Vec3, direction: Vec3) -> Option<u32> {
        let mut closest = f32::INFINITY;
        let mut hit = None;
        for entity in &self.entities {
            let Some(mesh) = entity.mesh.and_then(|kind| geometry.mesh(kind)) else {
                continue;
            };
            if !self.is_visible(entity.id) || self.is_locked(entity.id) {
                continue;
            }
            let world = self.world_matrix(entity.id);
            if world.determinant().abs() < 1e-8 {
                continue;
            }
            let local = world.inverse();
            let local_origin = local.transform_point3(origin);
            // Preserving the ray's magnitude keeps its parameter comparable across scaled meshes.
            let local_direction = local.transform_vector3(direction);
            for triangle in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] =
                    triangle.map(|index| Vec3::from(mesh.vertices[index as usize].position));
                if let Some(distance) = intersect_triangle(local_origin, local_direction, a, b, c)
                    && distance < closest
                {
                    closest = distance;
                    hit = Some(entity.id);
                }
            }
        }
        hit
    }

    pub fn empty() -> Self {
        Self {
            name: UNTITLED_NAME.into(),
            entities: Vec::new(),
            sun: Sun::default(),
            atmosphere: Atmosphere::default(),
            sky: Default::default(),
            wind: Default::default(),
            terrain: None,
            hdri: None,
            post: Default::default(),
        }
    }

    pub fn demo() -> Self {
        let mut scene = Self {
            name: DEMO_NAME.into(),
            ..Self::empty()
        };
        scene.add_island();
        scene.add_observatory();
        scene.add_grove();
        scene.add_garden();
        scene
    }

    pub fn visibility_benchmark() -> Self {
        let mut scene = Self::demo();
        let group = scene.group(None, "Visibility benchmark", [0.0; 3], 1.0);
        for z in -14i32..=14 {
            for x in -14i32..=14 {
                if x.abs().max(z.abs()) < 2 {
                    continue;
                }
                let position = [x as f32 * 4.5, 0.4, z as f32 * 4.5];
                let material = Material::rgb([80, 148, 112], 0.15, 0.38);
                scene.part(
                    group,
                    "Benchmark sphere",
                    MeshKind::Sphere,
                    trs(position, [0.0; 3], [1.4; 3]),
                    material,
                );
            }
        }
        scene
    }

    pub fn place_model(&mut self, asset: &Asset) -> Option<u32> {
        let last = self
            .entities
            .iter()
            .map(|entity| entity.id)
            .max()
            .unwrap_or(0);
        let count = u32::try_from(asset.parts.len()).ok()?;
        last.checked_add(count.checked_add(1)?)?;
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in asset.parts.iter().flat_map(|part| &part.mesh.vertices) {
            let point = Vec3::from_array(vertex.position);
            min = min.min(point);
            max = max.max(point);
        }
        let middle = min * 0.5 + max * 0.5;
        let origin = Vec3::new(middle.x, min.y, middle.z);
        if !origin.is_finite() {
            return None;
        }
        let root = last + 1;
        self.entities.push(Entity {
            id: root,
            parent: None,
            name: asset.name.clone(),
            ..Entity::default()
        });
        for (index, part) in asset.parts.iter().enumerate() {
            let part_index = index as u32;
            self.entities.push(Entity {
                id: root + part_index + 1,
                parent: Some(root),
                name: part.name.clone(),
                transform: Transform {
                    position: -origin,
                    ..Transform::default()
                },
                mesh: Some(MeshKind::Imported {
                    asset: asset.id,
                    part: part_index,
                }),
                material: part.material,
                ..Entity::default()
            });
        }
        Some(root)
    }

    fn insert(
        &mut self,
        parent: Option<u32>,
        name: impl Into<String>,
        transform: Transform,
        mesh: Option<MeshKind>,
        material: Material,
    ) -> u32 {
        let id = self.entities.len() as u32 + 1;
        self.entities.push(Entity {
            id,
            parent,
            name: name.into(),
            transform,
            mesh,
            material,
            ..Entity::default()
        });
        id
    }

    fn group(&mut self, parent: Option<u32>, name: &str, position: [f32; 3], scale: f32) -> u32 {
        self.insert(
            parent,
            name,
            Transform {
                position: position.into(),
                scale: Vec3::splat(scale),
                ..Transform::default()
            },
            None,
            Material::default(),
        )
    }

    fn part(
        &mut self,
        parent: u32,
        name: impl Into<String>,
        mesh: MeshKind,
        transform: Transform,
        material: Material,
    ) {
        self.insert(Some(parent), name, transform, Some(mesh), material);
    }

    fn add_island(&mut self) {
        let island = self.group(None, "Floating Island", [0.0; 3], 1.0);
        for (mesh, tint) in [
            (MeshKind::IslandSurface, [91, 128, 83]),
            (MeshKind::IslandCore, [67, 82, 88]),
        ] {
            self.part(
                island,
                mesh.label(),
                mesh,
                Transform::default(),
                Material::rgb(tint, 0.0, 0.91),
            );
        }
        let shards = self.group(Some(island), "Cliff shards", [0.0; 3], 1.0);
        for (i, (position, scale, angles, tint)) in [
            (
                [3.73, -0.67, 2.10],
                [0.91, 1.45, 0.95],
                [3.0, -27.0, -12.0],
                [83, 91, 92],
            ),
            (
                [3.85, -0.91, 1.24],
                [0.90, 1.57, 0.88],
                [12.0, 10.0, -24.0],
                [66, 77, 82],
            ),
            (
                [0.35, -0.70, 4.13],
                [0.84, 1.72, 0.74],
                [17.0, 5.0, -18.0],
                [79, 87, 87],
            ),
            (
                [-0.74, -1.02, 4.02],
                [1.10, 1.86, 0.82],
                [20.0, 37.0, 18.0],
                [61, 76, 80],
            ),
            (
                [-2.07, -0.92, 3.28],
                [0.92, 1.34, 0.91],
                [30.0, 40.0, 0.0],
                [70, 89, 92],
            ),
            (
                [3.57, -1.05, -2.54],
                [1.08, 1.40, 0.84],
                [10.0, 30.0, -20.0],
                [74, 91, 91],
            ),
            (
                [-3.70, -0.75, -1.92],
                [1.02, 1.60, 0.83],
                [0.0, 19.0, 15.0],
                [76, 94, 92],
            ),
            (
                [1.76, -1.87, 2.46],
                [0.94, 1.33, 0.87],
                [22.0, 53.0, -30.0],
                [87, 94, 92],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            self.part(
                shards,
                format!("Basalt shard {}", i + 1),
                MeshKind::Rock,
                trs(position, angles, scale),
                Material::rgb(tint, 0.0, 0.81),
            );
        }
    }

    fn add_observatory(&mut self) {
        use MeshKind::{Cube, Cylinder, Sphere, Torus};
        let base = self.group(None, "Observatory", [-0.12, 0.13, -0.37], 1.0);
        let slate = Material::rgb([76, 98, 99], 0.04, 0.70);
        let limestone = Material::rgb([183, 178, 141], 0.0, 0.74);
        let brass = Material::rgb([230, 168, 72], 0.77, 0.30);
        let polished = Material::rgb([255, 197, 104], 0.84, 0.22);
        for (name, y, diameter, thickness, material) in [
            ("Foundation", 0.04, 3.02, 0.31, slate),
            ("Lower terrace", 0.23, 2.73, 0.18, limestone),
            ("Upper terrace", 0.37, 2.43, 0.12, slate),
            ("Raised plinth", 0.52, 1.05, 0.22, limestone),
            ("Armillary pedestal", 0.80, 0.48, 0.54, slate),
            ("Bearing collar", 1.08, 0.58, 0.12, brass),
        ] {
            self.part(
                base,
                name,
                Cylinder,
                trs([0.0, y, 0.0], [0.0; 3], [diameter, thickness, diameter]),
                material,
            );
        }

        let armillary = self.group(Some(base), "Armillary", [0.0, 2.12, 0.0], 1.0);
        for (name, angles, diameter, material) in [
            ("Meridian ring", [90.0, 32.0, 0.0], 2.05, polished),
            ("Equatorial ring", [-13.0, 0.0, 18.0], 2.14, brass),
            ("Ecliptic ring", [62.0, -18.0, 36.0], 1.86, polished),
            ("Inclination ring", [-28.0, 41.0, 78.0], 1.61, brass),
        ] {
            self.part(
                armillary,
                name,
                Torus,
                trs([0.0; 3], angles, [diameter; 3]),
                material,
            );
        }
        self.part(
            armillary,
            "Amber core",
            Sphere,
            trs([0.0; 3], [0.0; 3], [0.49; 3]),
            Material::rgb([251, 174, 76], 0.45, 0.24),
        );
        self.part(
            armillary,
            "Polar axle",
            Cylinder,
            trs([0.0; 3], [17.0, 0.0, 32.0], [0.075, 2.20, 0.075]),
            brass,
        );

        for (name, x, z, height) in [
            ("West marker", -1.52, 0.27, 1.58),
            ("Northwest marker", -1.24, -1.43, 1.84),
            ("Northeast marker", 0.91, -1.59, 1.49),
        ] {
            let marker = self.group(Some(base), name, [x, 0.0, z], 1.0);
            for (name, y, size, surface) in [
                ("Foot", 0.11, [0.54, 0.30, 0.54], slate),
                (
                    "Stone pillar",
                    height * 0.50 + 0.18,
                    [0.36, height, 0.36],
                    limestone,
                ),
                ("Cap", height + 0.19, [0.49, 0.12, 0.49], slate),
                ("Finial", height + 0.33, [0.15; 3], brass),
            ] {
                self.part(
                    marker,
                    name,
                    Cube,
                    trs([0.0, y, 0.0], [0.0; 3], size),
                    surface,
                );
            }
        }
    }

    fn add_grove(&mut self) {
        let grove = self.group(None, "Pine Grove", [0.0; 3], 1.0);
        for (i, (x, y, z, scale)) in [
            (-3.54, 0.02, -1.15, 1.14),
            (-2.80, 0.06, -2.48, 0.94),
            (-1.88, 0.07, -3.60, 1.13),
            (-0.63, 0.10, -3.81, 1.00),
            (0.39, 0.09, -3.45, 1.18),
            (1.45, 0.10, -3.42, 0.77),
            (2.50, 0.13, -2.72, 1.06),
            (3.33, 0.10, -1.46, 0.87),
            (-3.29, 0.05, 0.55, 0.93),
            (-2.73, 0.12, 1.45, 0.77),
            (-1.93, 0.03, 2.66, 0.57),
            (3.65, 0.00, 0.05, 0.65),
        ]
        .into_iter()
        .enumerate()
        {
            let tree = self.group(Some(grove), &format!("Pine {:02}", i + 1), [x, y, z], scale);
            self.part(
                tree,
                "Trunk",
                MeshKind::Cylinder,
                trs([0.0, 0.60, 0.0], [0.0; 3], [0.18, 1.39, 0.19]),
                Material::rgb([106, 79, 58], 0.0, 0.92),
            );
            let shade = (i * 3 % 9) as u8;
            for (j, (center, width, height)) in [
                (1.13, 1.54, 1.05),
                (1.66, 1.28, 1.14),
                (2.20, 0.98, 1.18),
                (2.70, 0.70, 1.15),
            ]
            .into_iter()
            .enumerate()
            {
                let leaf = j as u8;
                let surface = Material::rgb(
                    [39 + leaf * 9 + shade, 89 + leaf * 12 + shade, 63 + leaf * 8],
                    0.0,
                    0.85,
                );
                self.part(
                    tree,
                    format!("Crown {}", j + 1),
                    MeshKind::Cone,
                    trs(
                        [0.0, center, 0.0],
                        [2.0 - j as f32, i as f32 * 33.0 + j as f32 * 13.0, 2.0],
                        [width, height, width],
                    ),
                    surface,
                );
            }
        }
    }

    fn add_garden(&mut self) {
        let garden = self.group(None, "Trail Garden", [0.0; 3], 1.0);
        let stone = Material::rgb([164, 159, 129], 0.0, 0.87);
        for (i, (x, y, z, width, angle)) in [
            (0.58, 0.23, 0.91, 0.80, 18.0),
            (0.88, 0.22, 1.41, 0.76, 31.0),
            (1.21, 0.19, 1.85, 0.73, 38.0),
            (1.52, 0.17, 2.26, 0.69, 42.0),
            (1.67, 0.14, 2.70, 0.72, 19.0),
            (1.72, 0.11, 3.15, 0.61, 7.0),
            (1.66, 0.09, 3.56, 0.55, -13.0),
            (1.54, 0.03, 3.91, 0.51, -12.0),
        ]
        .into_iter()
        .enumerate()
        {
            self.part(
                garden,
                format!("Stepping stone {}", i + 1),
                MeshKind::Rock,
                trs([x, y, z], [0.0, angle, 0.0], [width, 0.15, 0.52]),
                stone,
            );
        }
        for (i, (x, y, z, scale)) in [
            (-1.20, 0.09, 2.38, 0.56),
            (-0.43, 0.04, 3.44, 0.72),
            (2.59, 0.12, 2.34, 0.63),
            (2.81, 0.04, 1.62, 0.87),
            (3.32, 0.00, 1.67, 0.55),
            (2.01, 0.11, -1.33, 0.51),
            (-1.67, 0.10, 1.87, 0.35),
            (-2.68, 0.05, 2.20, 0.55),
            (2.26, 0.02, 3.37, 0.41),
        ]
        .into_iter()
        .enumerate()
        {
            self.part(
                garden,
                format!("Lichen boulder {}", i + 1),
                MeshKind::Rock,
                trs(
                    [x, y, z],
                    [0.0, i as f32 * 44.0, 0.0],
                    [scale * 1.28, scale * 0.85, scale],
                ),
                Material::rgb([100, 116, 97], 0.0, 0.91),
            );
        }

        for (i, (x, z)) in [
            (0.01, 2.54),
            (0.83, 3.30),
            (2.22, 2.73),
            (2.83, 0.88),
            (-1.92, 1.09),
        ]
        .into_iter()
        .enumerate()
        {
            let tuft = self.group(
                Some(garden),
                &format!("Fern cluster {}", i + 1),
                [x, 0.14, z],
                1.0,
            );
            for leaf in 0..5 {
                let angle = (leaf as f32 * 72.0 + i as f32 * 26.0).to_radians();
                self.part(
                    tuft,
                    format!("Frond {}", leaf + 1),
                    MeshKind::Cone,
                    trs(
                        [angle.cos() * 0.095, 0.13, angle.sin() * 0.095],
                        [angle.sin() * 48.0, 0.0, -angle.cos() * 48.0],
                        [0.13, 0.40, 0.095],
                    ),
                    Material::rgb([105, 149, 75], 0.0, 0.91),
                );
            }
        }
    }
}

fn trs(position: [f32; 3], rotation: [f32; 3], scale: [f32; 3]) -> Transform {
    Transform {
        position: position.into(),
        rotation: rotation.into(),
        scale: scale.into(),
    }
}

fn intersect_triangle(origin: Vec3, direction: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let edge1 = b - a;
    let edge2 = c - a;
    let p = direction.cross(edge2);
    let determinant = edge1.dot(p);
    if determinant.abs() < 1e-8 {
        return None;
    }
    let inverse = determinant.recip();
    let offset = origin - a;
    let u = offset.dot(p) * inverse;
    let q = offset.cross(edge1);
    let v = direction.dot(q) * inverse;
    let distance = edge2.dot(q) * inverse;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && distance > 0.0).then_some(distance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_is_a_parent_first_forest() {
        let scene = Scene::demo();
        for (index, entity) in scene.entities.iter().enumerate() {
            assert_eq!(entity.id as usize, index + 1);
            if let Some(parent) = entity.parent {
                assert!(parent > 0 && parent < entity.id);
            }
            assert!(scene.world_matrix(entity.id).is_finite());
        }
    }

    #[test]
    fn world_transform_composes_local_translation_with_parent_rotation_and_scale() {
        let mut scene = Scene::empty();
        let group = scene.group(None, "Group", [1.0, 0.0, 3.0], 2.0);
        scene.entities[0].transform.rotation.y = 90.0;
        let child = scene.group(Some(group), "Child", [1.0, 0.0, 0.0], 1.0);
        let position = scene.world_matrix(child).transform_point3(Vec3::ZERO);
        assert!(position.abs_diff_eq(Vec3::new(1.0, 0.0, 1.0), 1e-5));
    }

    #[test]
    fn picking_respects_geometry_depth_and_nonuniform_scale() {
        let geometry = Geometry::new();
        let mut scene = Scene::empty();
        let group = scene.group(None, "Group", [0.0; 3], 1.0);
        scene.part(
            group,
            "Far box",
            MeshKind::Cube,
            trs([0.0, 0.0, -3.0], [0.0; 3], [2.0, 2.0, 2.0]),
            Material::default(),
        );
        scene.part(
            group,
            "Near orb",
            MeshKind::Sphere,
            trs([0.0; 3], [0.0; 3], [2.0, 2.0, 0.5]),
            Material::default(),
        );
        let picks = |x, y| scene.pick(&geometry, Vec3::new(x, y, 4.0), Vec3::NEG_Z);
        assert_eq!(picks(0.0, 0.0), Some(3));
        assert_eq!(picks(0.9, 0.9), Some(2));
        assert_eq!(picks(3.0, 3.0), None);
    }

    #[test]
    fn hiding_or_locking_a_group_covers_its_children_and_picking() {
        let geometry = Geometry::new();
        let mut scene = Scene::empty();
        let group = scene.group(None, "Group", [0.0; 3], 1.0);
        let near = scene.insert(
            Some(group),
            "Near box",
            trs([0.0; 3], [0.0; 3], [1.0; 3]),
            Some(MeshKind::Cube),
            Material::default(),
        );
        let far = scene.insert(
            None,
            "Far box",
            trs([0.0, 0.0, -4.0], [0.0; 3], [1.0; 3]),
            Some(MeshKind::Cube),
            Material::default(),
        );
        let pick = |scene: &Scene| scene.pick(&geometry, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        assert_eq!(pick(&scene), Some(near));

        scene.entities[0].hidden = true;
        assert!(!scene.is_visible(near) && scene.is_visible(far));
        assert_eq!(pick(&scene), Some(far));

        scene.entities[0].hidden = false;
        scene.entities[0].locked = true;
        assert!(scene.is_visible(near) && scene.is_locked(near) && !scene.is_locked(far));
        assert_eq!(pick(&scene), Some(far));

        // Flags round-trip, and unflagged entities don't write them.
        let json = serde_json::to_string(&scene).unwrap();
        let loaded: Scene = serde_json::from_str(&json).unwrap();
        assert!(loaded.entities[0].locked);
        assert!(
            !serde_json::to_string(&loaded.entities[1])
                .unwrap()
                .contains("locked")
        );
    }
}
