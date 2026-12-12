use std::{error::Error, f32::consts::TAU, io, path::Path, sync::Arc};

use glam::{Vec2, Vec3};
use image::{ExtendedColorType, ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};

use crate::{
    assets::{self, Asset, AssetPart, SurfaceMaps, TextureImage},
    camera::Camera,
    geometry::{Mesh, MeshKind, Vertex},
    scene::{Atmosphere, Entity, Material, Scene, Sun, Transform},
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const NAME: &str = "Fernbrook Woodland";

const TERRAIN: u32 = 1;
const ROCKS: u32 = 2;
const STUMP: u32 = 3;
const BRANCHES: u32 = 4;
const PINES: u32 = 5;
const GROWTH: u32 = 6;

const PATCH: [f32; 4] = [-8.0, -18.0, 8.0, 10.0];
const OUTER: [f32; 4] = [-47.0, -50.0, 47.0, 23.0];
const GROUND_MATERIAL: Material = Material {
    color: [0.72, 0.79, 0.67],
    metallic: 0.0,
    roughness: 1.0,
};
const BARK_MATERIAL: Material = Material {
    color: [0.83, 0.77, 0.68],
    metallic: 0.0,
    roughness: 1.0,
};

pub fn camera() -> Camera {
    Camera::look_at(Vec3::new(0.35, 2.26, 8.5), Vec3::new(-0.15, 0.95, -4.5))
}

pub fn build(asset_root: &Path) -> Result<(Scene, Vec<Asset>)> {
    let terrain = terrain(asset_root)?;
    let rocks = model(asset_root, "rock_moss_set_01", ROCKS, "Moss-covered rocks")?;
    let stump = model(asset_root, "tree_stump_01", STUMP, "Weathered stump")?;
    let branches = model(
        asset_root,
        "dry_branches_medium_01",
        BRANCHES,
        "Fallen branches",
    )?;
    let pines = pines(asset_root)?;
    let growth = undergrowth();
    let mut scene = Scene {
        name: NAME.into(),
        sun: Sun {
            azimuth: 156.0,
            elevation: 41.0,
            intensity: 2.68,
            ..Default::default()
        },
        atmosphere: Atmosphere {
            fog_density: 0.014,
            haze: 2.4,
            environment: true,
            environment_rotation: 90.0,
        },
        ..Scene::empty()
    };

    let ground = group(&mut scene, "Forest floor");
    for (index, part) in terrain.parts.iter().enumerate() {
        add(
            &mut scene,
            Some(ground),
            &part.name,
            Some((TERRAIN, index, part.material)),
            Transform::default(),
        );
    }

    let stones = group(&mut scene, "Moss and stone");
    stamp(
        &mut scene,
        stones,
        (&rocks, 1),
        "Trailhead boulder",
        [-2.4, 1.05],
        0.88,
        106.0,
    );
    stamp(
        &mut scene,
        stones,
        (&rocks, 3),
        "Fernbank rock",
        [2.78, -2.0],
        0.92,
        83.0,
    );
    stamp(
        &mut scene,
        stones,
        (&rocks, 0),
        "Cleft in the ridge",
        [-3.6, -7.15],
        1.1,
        142.0,
    );
    stamp(
        &mut scene,
        stones,
        (&rocks, 4),
        "Near path stone",
        [1.1, 3.4],
        0.25,
        30.0,
    );
    stamp(
        &mut scene,
        stones,
        (&rocks, 2),
        "Leaf-litter stone",
        [-0.95, 4.38],
        0.16,
        104.0,
    );
    for index in 0..26 {
        let depth = -20.0 + 24.0 * random(index * 17 + 5);
        let side = if index % 2 == 0 { -1.0 } else { 1.0 };
        let x = trail_center(depth) + side * (0.95 + 6.2 * random(index * 71 + 17));
        stamp(
            &mut scene,
            stones,
            (&rocks, index as usize % 6),
            "Loose stone",
            [x, depth],
            0.13 + 0.31 * random(index * 11 + 42),
            360.0 * random(index * 9 + 12),
        );
    }

    let deadwood = group(&mut scene, "Deadwood");
    stamp(
        &mut scene,
        deadwood,
        (&stump, 0),
        "Old root crown",
        [2.35, 0.3],
        1.20,
        -32.0,
    );
    stamp(
        &mut scene,
        deadwood,
        (&stump, 0),
        "Distant stump",
        [-3.1, -12.4],
        0.72,
        177.0,
    );
    for index in 0..12 {
        let depth = 4.5 - index as f32 * 2.25;
        let side = if index % 2 == 0 { -1.0 } else { 1.0 };
        let x = trail_center(depth) + side * (1.1 + 3.1 * random(index * 19 + 14));
        stamp(
            &mut scene,
            deadwood,
            (&branches, index as usize % branches.parts.len()),
            "Windfall",
            [x, depth],
            0.55 + 0.85 * random(index * 21 + 11),
            random(index * 35 + 18) * 360.0,
        );
    }

    let trees = group(&mut scene, "Pine stand");
    for (index, (x, z, width, height)) in [
        (-3.65, 1.8, 1.15, 0.99),
        (4.3, 0.1, 1.05, 0.96),
        (-3.9, -4.9, 0.92, 1.13),
        (4.8, -5.7, 0.91, 1.03),
        (-7.15, -7.5, 1.0, 1.11),
        (7.4, -7.8, 0.9, 1.04),
        (-2.9, -11.9, 0.66, 0.84),
        (3.4, -13.1, 0.74, 0.91),
        (9.5, -12.5, 0.91, 0.87),
        (-5.5, -16.9, 0.64, 0.95),
        (-8.8, -14.2, 0.75, 0.88),
        (6.2, -15.9, 0.84, 0.98),
        (1.3, -18.8, 0.5, 0.76),
        (-4.2, -22.4, 0.56, 0.84),
        (4.3, -24.4, 0.57, 0.92),
        (-9.8, -23.8, 0.72, 0.93),
        (10.3, -23.4, 0.78, 0.96),
        (-1.6, -25.6, 0.55, 0.83),
        (-6.2, -28.1, 0.72, 0.96),
        (7.5, -27.6, 0.76, 0.98),
    ]
    .into_iter()
    .enumerate()
    {
        add(
            &mut scene,
            Some(trees),
            &format!("Pine {:02}", index + 1),
            Some((PINES, index % pines.parts.len(), BARK_MATERIAL)),
            Transform {
                position: Vec3::new(x, height_at(x, z) - 0.12, z),
                rotation: Vec3::new(
                    random(index as u32 * 29 + 82) * 3.0 - 1.5,
                    index as f32 * 137.507,
                    0.0,
                ),
                scale: Vec3::new(width, height, width),
            },
        );
    }

    let ferns = group(&mut scene, "Undergrowth");
    for (index, (x, z, scale)) in [
        (-1.63, 3.95, 0.90),
        (1.72, 3.20, 0.76),
        (2.90, 1.08, 0.96),
        (-2.71, 0.49, 0.96),
        (-2.83, -2.35, 0.68),
        (2.46, -3.51, 0.83),
        (2.64, -7.40, 0.89),
        (-2.15, -7.49, 0.79),
    ]
    .into_iter()
    .enumerate()
    {
        stamp(
            &mut scene,
            ferns,
            (&growth, 0),
            "Woodland fern",
            [x, z],
            scale,
            index as f32 * 127.0,
        );
    }
    for index in 0..28 {
        let depth = 4.3 - 0.63 * index as f32;
        let side = if index % 2 == 0 { -1.0 } else { 1.0 };
        let x = trail_center(depth) + side * (0.96 + 1.8 * random(index * 31 + 1));
        stamp(
            &mut scene,
            ferns,
            (&growth, 1),
            "Pathside grass",
            [x, depth],
            0.65 + 0.63 * random(7 * index + 10),
            360.0 * random(29 * index + 7),
        );
    }

    Ok((scene, vec![terrain, rocks, stump, branches, pines, growth]))
}

fn model(root: &Path, stem: &str, id: u32, name: &str) -> Result<Asset> {
    let path = root.join(stem).join(format!("{stem}_1k.gltf"));
    let mut asset = assets::import(&path, id)?;
    asset.name = name.to_owned();
    for part in &mut asset.parts {
        let (min, max) = part.mesh.vertices.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), vertex| {
                let point = Vec3::from_array(vertex.position);
                (min.min(point), max.max(point))
            },
        );
        let center = 0.5 * (min + max);
        let shift = Vec3::new(center.x, 0.0, center.z);
        let vertices = part
            .mesh
            .vertices
            .iter()
            .map(|vertex| Vertex {
                position: (Vec3::from_array(vertex.position) - shift).to_array(),
                ..*vertex
            })
            .collect();
        part.mesh = Arc::new(Mesh {
            vertices,
            indices: part.mesh.indices.clone(),
        });
    }
    Ok(asset)
}

fn group(scene: &mut Scene, name: &str) -> u32 {
    add(scene, None, name, None, Transform::default())
}

fn add(
    scene: &mut Scene,
    parent: Option<u32>,
    name: &str,
    part: Option<(u32, usize, Material)>,
    transform: Transform,
) -> u32 {
    let id = scene.entities.len() as u32 + 1;
    let (mesh, material) = part.map_or_else(
        || (None, Material::default()),
        |(asset, part, material)| {
            (
                Some(MeshKind::Imported {
                    asset,
                    part: part as u32,
                }),
                material,
            )
        },
    );
    scene.entities.push(Entity {
        id,
        parent,
        name: name.into(),
        transform,
        mesh,
        material,
        ..Default::default()
    });
    id
}

fn stamp(
    scene: &mut Scene,
    parent: u32,
    (asset, index): (&Asset, usize),
    name: &str,
    location: [f32; 2],
    scale: f32,
    yaw: f32,
) {
    let index = index % asset.parts.len();
    let [x, z] = location;
    let y = height_at(x, z);
    add(
        scene,
        Some(parent),
        name,
        Some((asset.id, index, asset.parts[index].material)),
        Transform {
            position: Vec3::new(x, y - 0.045, z),
            rotation: Vec3::new(0.0, yaw, 0.0),
            scale: Vec3::splat(scale),
        },
    );
}

fn random(seed: u32) -> f32 {
    let seed = seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x526B_A757);
    let mixed = (seed ^ (seed >> 16)).wrapping_mul(0x85EB_CA6B);
    (mixed >> 8) as f32 / 16_777_216.0
}

fn trail_center(z: f32) -> f32 {
    -0.22 + 0.54 * (z * 0.27 - 0.5).sin() + 0.019 * z - 0.86 * (0.075 * z).sin().powi(3)
}

fn height_at(x: f32, z: f32) -> f32 {
    let from_trail = (x - trail_center(z)).abs();
    let bank = smooth(0.72, 4.3, from_trail);
    let broad = 0.6 * (0.26 * x + 0.07 * z).sin() * (0.3 * z).cos()
        + 0.23 * (0.52 * z - 0.14 * x).sin()
        + 0.22 * (0.18 * x + 0.11 * z).cos();
    let pebbles = 0.056 * (x * 3.23 + z * 1.74).sin() * (x * 1.18 - z * 3.58).sin()
        + 0.032 * (6.08 * x - 4.1 * z).sin() * (2.96 * x + 4.73 * z).cos();
    0.31 * (z * 0.21).cos()
        + (-z - 10.0).max(0.0) * 0.049
        + bank * (0.30 + broad)
        + (0.25 + 0.75 * bank) * pebbles
}

fn smooth(min: f32, max: f32, value: f32) -> f32 {
    let t = ((value - min) / (max - min)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn terrain_vertex(x: f32, z: f32, patch: bool) -> Vertex {
    let d = 0.015;
    let dx = (height_at(x + d, z) - height_at(x - d, z)) / (2.0 * d);
    let dz = (height_at(x, z + d) - height_at(x, z - d)) / (2.0 * d);
    let uv = if patch {
        [
            (x - PATCH[0]) / (PATCH[2] - PATCH[0]),
            (z - PATCH[1]) / (PATCH[3] - PATCH[1]),
        ]
    } else {
        [x / 2.1, z / 2.1]
    };
    Vertex {
        position: [x, height_at(x, z), z],
        normal: Vec3::new(-dx, 1.0, -dz).normalize().to_array(),
        uv,
    }
}

fn grid(mesh: &mut Mesh, [left, near, right, far]: [f32; 4], patch: bool) {
    let columns = ((right - left) * 2.0) as u32;
    let rows = ((far - near) * 2.0) as u32;
    let base = mesh.vertices.len() as u32;
    for row in 0..=rows {
        for column in 0..=columns {
            mesh.vertices.push(terrain_vertex(
                left + column as f32 * 0.5,
                near + row as f32 * 0.5,
                patch,
            ));
        }
    }
    for row in 0..rows {
        for column in 0..columns {
            let a = base + row * (columns + 1) + column;
            let b = a + 1;
            let c = a + columns + 1;
            let d = c + 1;
            if (column + row) % 2 == 0 {
                mesh.indices.extend([a, c, b, b, c, d]);
            } else {
                mesh.indices.extend([a, c, d, a, d, b]);
            }
        }
    }
}

fn terrain(root: &Path) -> Result<Asset> {
    let moss = Ground::load(root, "Ground037", 2.1)?;
    let soil = Ground::load(root, "Ground085", 2.4)?;
    let mut close = Mesh::default();
    grid(&mut close, PATCH, true);
    let near_maps = moss.bake_patch(&soil)?;
    let far_maps = moss.maps();
    let mut far_parts = Vec::new();
    let [x0, z0, x1, z1] = OUTER;
    let [left, behind, right, ahead] = PATCH;
    for (name, area) in [
        ("Left hillside", [x0, z0, left, z1]),
        ("Right hillside", [right, z0, x1, z1]),
        ("Back hillside", [left, z0, right, behind]),
        ("Near hillside", [left, ahead, right, z1]),
    ] {
        let mut mesh = Mesh::default();
        grid(&mut mesh, area, false);
        far_parts.push(AssetPart {
            name: name.into(),
            mesh: Arc::new(mesh),
            material: GROUND_MATERIAL,
            maps: far_maps.clone(),
        });
    }
    let mut parts = vec![AssetPart {
        name: "Moss and woodland path".into(),
        mesh: Arc::new(close),
        material: GROUND_MATERIAL,
        maps: near_maps,
    }];
    parts.append(&mut far_parts);
    Ok(Asset {
        id: TERRAIN,
        name: "Woodland terrain".into(),
        format: "Terrain".into(),
        parts,
        source: None,
    })
}

struct Ground {
    color: Arc<TextureImage>,
    normal: Arc<TextureImage>,
    rough_ao: Arc<TextureImage>,
    tile: f32,
}

impl Ground {
    fn load(root: &Path, key: &str, tile: f32) -> Result<Self> {
        let root = root.join(key);
        let path = |channel: &str| root.join(format!("{key}_1K-JPG_{channel}.jpg"));
        let color = Arc::new(TextureImage::from_file(&path("Color"))?);
        let normal = Arc::new(TextureImage::from_file(&path("NormalGL"))?);
        let rough = image::open(path("Roughness"))?.into_luma8();
        let ao = image::open(path("AmbientOcclusion"))?.into_luma8();
        if rough.dimensions() != ao.dimensions() {
            return Err(io::Error::other("Mismatched ground material image dimensions").into());
        }
        let rough_ao = RgbImage::from_fn(rough.width(), rough.height(), |x, y| {
            image::Rgb([ao.get_pixel(x, y)[0], rough.get_pixel(x, y)[0], 0])
        });
        Ok(Self {
            color,
            normal,
            rough_ao: encode_image(&rough_ao)?,
            tile,
        })
    }

    fn maps(&self) -> SurfaceMaps {
        SurfaceMaps {
            base_color: Some(Arc::clone(&self.color)),
            normal: Some(Arc::clone(&self.normal)),
            metal_rough: Some(Arc::clone(&self.rough_ao)),
            occlusion: Some(Arc::clone(&self.rough_ao)),
            normal_scale: 0.66,
            ..SurfaceMaps::default()
        }
    }

    fn bake_patch(&self, trail: &Self) -> Result<SurfaceMaps> {
        let color = self.bake_channel(trail, &self.color, &trail.color, [0.89, 0.78, 0.72])?;
        let normal = self.bake_channel(trail, &self.normal, &trail.normal, [1.0; 3])?;
        let armor = self.bake_channel(trail, &self.rough_ao, &trail.rough_ao, [1.0; 3])?;
        Ok(SurfaceMaps {
            base_color: Some(color),
            normal: Some(normal),
            metal_rough: Some(Arc::clone(&armor)),
            occlusion: Some(armor),
            normal_scale: 0.66,
            ..SurfaceMaps::default()
        })
    }

    fn bake_channel(
        &self,
        trail: &Self,
        moss_image: &TextureImage,
        trail_image: &TextureImage,
        soil_tint: [f32; 3],
    ) -> Result<Arc<TextureImage>> {
        let moss = moss_image.decode()?;
        let soil = trail_image.decode()?;
        let [left, behind, right, ahead] = PATCH;
        let (width, height) = (2048, 2560);
        let mut image = RgbImage::new(width, height);
        for (x, y, target) in image.enumerate_pixels_mut() {
            let world = Vec2::new(
                left + (right - left) * (x as f32 + 0.5) / width as f32,
                behind + (ahead - behind) * (y as f32 + 0.5) / height as f32,
            );
            let distance = (world.x - trail_center(world.y)).abs();
            let disturbed = 0.13 * (world.y * 8.0 + world.x * 5.3).sin()
                + 0.08 * (world.y * 19.0 - world.x * 6.8).cos();
            let edge = 0.72 + 0.12 * (world.y * 0.85).cos() + disturbed;
            let end_fade =
                smooth(behind, behind + 2.6, world.y) * (1.0 - smooth(ahead - 1.6, ahead, world.y));
            let mix = (1.0 - smooth(edge * 0.60, edge + 0.47, distance)) * end_fade * 0.94;
            let moss_color = repeat_pixel(&moss, world / self.tile);
            *target = if mix <= 0.0 {
                image::Rgb(moss_color)
            } else {
                let soil_color = repeat_pixel(&soil, (world + Vec2::new(0.36, 0.17)) / trail.tile);
                image::Rgb(std::array::from_fn(|index| {
                    (f32::from(moss_color[index]) * (1.0 - mix)
                        + f32::from(soil_color[index]) * mix * soil_tint[index])
                        .round() as u8
                }))
            };
        }
        encode_image(&image)
    }
}

fn repeat_pixel(image: &image::RgbaImage, uv: Vec2) -> [u8; 3] {
    let x = (uv.x.rem_euclid(1.0) * image.width() as f32) as u32 % image.width();
    let y = (uv.y.rem_euclid(1.0) * image.height() as f32) as u32 % image.height();
    let [red, green, blue, _] = image.get_pixel(x, y).0;
    [red, green, blue]
}

fn encode_image(image: &RgbImage) -> Result<Arc<TextureImage>> {
    let mut buffer = Vec::new();
    JpegEncoder::new_with_quality(&mut buffer, 94).write_image(
        image.as_raw(),
        image.width(),
        image.height(),
        ExtendedColorType::Rgb8,
    )?;
    Ok(Arc::new(TextureImage::from_bytes(buffer)?))
}

fn pines(root: &Path) -> Result<Asset> {
    let root = root.join("pine_bark");
    let load = |channel: &str| {
        TextureImage::from_file(&root.join(format!("pine_bark_{channel}_1k.jpg"))).map(Arc::new)
    };
    let arm = load("arm")?;
    let maps = SurfaceMaps {
        base_color: Some(load("diff")?),
        normal: Some(load("nor_gl")?),
        metal_rough: Some(Arc::clone(&arm)),
        occlusion: Some(arm),
        normal_scale: 0.93,
        ..SurfaceMaps::default()
    };
    let parts = (0..3)
        .map(|variant| AssetPart {
            name: format!("Pine trunk {}", variant + 1),
            mesh: Arc::new(pine_mesh(variant)),
            material: BARK_MATERIAL,
            maps: maps.clone(),
        })
        .collect();
    Ok(Asset {
        id: PINES,
        name: "Pine trunks".into(),
        format: "Procedural".into(),
        parts,
        source: None,
    })
}

fn pine_mesh(variant: u32) -> Mesh {
    const SIDES: u32 = 24;
    let mut mesh = Mesh::default();
    let steps = [
        (-0.10, 0.71),
        (0.03, 0.69),
        (0.23, 0.57),
        (0.63, 0.49),
        (1.3, 0.46),
        (2.7, 0.44),
        (4.3, 0.40),
        (6.2, 0.35),
        (8.5, 0.28),
        (10.4, 0.23),
        (12.45, 0.18),
        (14.2, 0.12),
        (15.8, 0.065),
        (17.2, 0.025),
    ];
    let phase = variant as f32 * 0.73;
    for (height, radius) in steps {
        let tilt = Vec2::new(
            (height * 0.36 + phase).sin() - phase.sin(),
            (height * 0.24 + phase).cos() - phase.cos(),
        ) * 0.26;
        for side in 0..=SIDES {
            let fraction = side as f32 / SIDES as f32;
            let (sine, cosine) = (fraction * TAU).sin_cos();
            let theta = fraction * TAU;
            let buttress = (1.0_f32 - height.max(0.0) * 1.56).max(0.0)
                * (theta * 5.0 + phase).cos().max(0.0).powi(3)
                * 0.28;
            let rib = 1.0
                + (theta * 7.0 + phase + height * 0.89).sin() * 0.042
                + (theta * 11.0 + height * 1.97).cos() * 0.019;
            let radius = radius * rib + buttress;
            mesh.vertices.push(Vertex {
                position: [tilt.x + radius * cosine, height, tilt.y + radius * sine],
                normal: Vec3::new(cosine, 0.025, sine).normalize().to_array(),
                uv: [fraction * 2.0 + phase, -height * 0.56],
            });
        }
    }
    for ring in 0..steps.len() as u32 - 1 {
        for side in 0..SIDES {
            let a = ring * (SIDES + 1) + side;
            let b = a + 1;
            let c = a + SIDES + 1;
            let d = c + 1;
            mesh.indices.extend([a, c, b, b, c, d]);
        }
    }
    // Knots and snapped branches break the silhouette below the canopy.
    for index in 0..9_u32 {
        let height = 2.8 + index as f32 * 1.43 + random(index + 59 * variant) * 0.7;
        let theta = index as f32 * 2.399_963 + phase;
        let direction = Vec3::new(
            theta.cos(),
            0.36 + 0.19 * random(index + variant * 23),
            theta.sin(),
        )
        .normalize();
        let tilt = Vec3::new(
            (height * 0.36 + phase).sin() - phase.sin(),
            0.0,
            (height * 0.24 + phase).cos() - phase.cos(),
        ) * 0.26;
        let origin = tilt + Vec3::Y * height + direction * (0.235 - 0.009 * height);
        let length = 0.25 + 0.50 * random(index * 16 + variant * 27);
        branch(
            &mut mesh,
            origin,
            direction,
            length,
            0.071 - height * 0.0026,
            phase,
        );
    }
    mesh
}

fn branch(mesh: &mut Mesh, origin: Vec3, direction: Vec3, length: f32, radius: f32, phase: f32) {
    const SIDES: u32 = 10;
    let axis = direction.cross(Vec3::Y).normalize();
    let other = direction.cross(axis);
    let first = mesh.vertices.len() as u32;
    for (tip, taper) in [(0.0, 1.0), (0.6, 0.65), (1.0, 0.12)] {
        for side in 0..=SIDES {
            let fraction = side as f32 / SIDES as f32;
            let (sine, cosine) = (fraction * TAU).sin_cos();
            let normal = axis * cosine + other * sine;
            let point = origin + direction * length * tip + normal * radius * taper;
            mesh.vertices.push(Vertex {
                position: point.to_array(),
                normal: normal.to_array(),
                uv: [phase + fraction * 0.6, -tip * length * 0.55],
            });
        }
    }
    for ring in 0..2 {
        for side in 0..SIDES {
            let a = first + ring * (SIDES + 1) + side;
            let b = a + 1;
            let c = a + SIDES + 1;
            let d = c + 1;
            mesh.indices.extend([a, b, c, b, d, c]);
        }
    }
}

fn undergrowth() -> Asset {
    let parts = [
        ("Woodland fern", fern_mesh(), [0.29, 0.43, 0.17]),
        ("Pathside grass", grass_mesh(), [0.34, 0.46, 0.24]),
    ]
    .into_iter()
    .map(|(name, mesh, color)| AssetPart {
        name: name.into(),
        mesh: Arc::new(mesh),
        material: Material {
            color,
            metallic: 0.0,
            roughness: 0.88,
        },
        maps: SurfaceMaps::default(),
    })
    .collect();
    Asset {
        id: GROWTH,
        name: "Woodland undergrowth".into(),
        format: "Procedural".into(),
        parts,
        source: None,
    }
}

fn fern_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    for index in 0..7_u32 {
        let theta = index as f32 * TAU / 7.0 + 0.3 * random(index + 22);
        let forward = Vec3::new(theta.cos(), 0.0, theta.sin());
        let cross = Vec3::Y.cross(forward);
        let length = 0.41 + 0.24 * random(index + 11);
        let reach = 0.25 + 0.21 * random(index + 90);
        let point = |t: f32| {
            forward * (length * t * t.sqrt()) + Vec3::Y * (reach * (2.1 * t - 1.22 * t * t))
        };
        for segment in 0..12 {
            let t = segment as f32 / 12.0;
            let next_t = (segment + 1) as f32 / 12.0;
            let start = point(t);
            let end = point(next_t);
            let width = 0.0038 * (1.0 - 0.86 * t);
            foliage_quad(
                &mut mesh,
                [
                    start - cross * width,
                    start + cross * width,
                    end + cross * width,
                    end - cross * width,
                ],
            );
        }
        for leaf in 0..10_u32 {
            let t = 0.21 + 0.071 * leaf as f32;
            let base = point(t);
            let leaf_length = length * 0.34 * (1.0 - t).sqrt() * smooth(0.10, 0.36, t);
            for side in [-1.0, 1.0] {
                let along = cross * side;
                let tip = base
                    + along * leaf_length
                    + forward * leaf_length * (0.32 + t * 0.62)
                    + Vec3::Y * leaf_length * 0.095;
                let center = base * 0.53 + tip * 0.47;
                let ridge = center + Vec3::Y * 0.008;
                let width = leaf_length * (0.17 + 0.08 * (1.0 - t));
                foliage_quad(&mut mesh, [base, center + forward * width, tip, ridge]);
                foliage_quad(&mut mesh, [base, ridge, tip, center - forward * width]);
            }
        }
    }
    mesh
}

fn grass_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    for index in 0..13_u32 {
        let theta = TAU * random(index * 17 + 29);
        let forward = Vec3::new(theta.cos(), 0.0, theta.sin());
        let cross = Vec3::Y.cross(forward);
        let origin = forward * random(index + 17) * 0.095;
        let height = 0.16 + 0.26 * random(23 * index + 10);
        let width = 0.012 + 0.009 * random(43 * index + 11);
        let point = |t: f32| {
            origin + Vec3::Y * (height * (t - 0.32 * t * t)) + forward * (height * 0.76 * t * t)
        };
        for leaf in 0..4 {
            let t = leaf as f32 * 0.25;
            let next_t = t + 0.25;
            let start = point(t);
            let end = point(next_t);
            let here = width * (1.0 - t * t);
            let there = width * (1.0 - next_t * next_t * 0.99);
            foliage_quad(
                &mut mesh,
                [
                    start - cross * here,
                    start + cross * here,
                    end + cross * there,
                    end - cross * there,
                ],
            );
        }
    }
    mesh
}

fn foliage_quad(mesh: &mut Mesh, positions: [Vec3; 4]) {
    let normal = (positions[1] - positions[0])
        .cross(positions[2] - positions[0])
        .normalize_or(Vec3::Y);
    let normal = if normal.y < 0.0 { -normal } else { normal };
    let first = mesh.vertices.len() as u32;
    mesh.vertices.extend(positions.map(|position| Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        uv: [0.0; 2],
    }));
    mesh.indices
        .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_showcase_builds_with_lit_textured_assets() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/woodland");
        let (scene, assets) = build(&root)?;
        assert!(scene.atmosphere.environment);
        assert_eq!(assets.len(), 6);
        assert!(scene.entities.len() > 60);
        let mut textured = 0;
        for asset in &assets {
            assert!(!asset.parts.is_empty());
            for part in &asset.parts {
                textured += usize::from(part.maps.base_color.is_some());
                assert!(part.mesh.vertices.iter().all(|v| {
                    Vec3::from_array(v.position).is_finite()
                        && Vec3::from_array(v.normal).is_normalized()
                        && Vec2::from_array(v.uv).is_finite()
                }));
                assert!(part.mesh.indices.iter().all(|&index| {
                    usize::try_from(index).expect("vertex index fits usize")
                        < part.mesh.vertices.len()
                }));
            }
        }
        assert!(textured >= 10);
        Ok(())
    }

    #[test]
    fn path_and_surrounding_terrain_share_exact_geometry_at_join() {
        let [left, behind, right, ahead] = PATCH;
        for index in 0..=56 {
            let z = behind + index as f32 * 0.5;
            for x in [left, right] {
                let path_vertex = terrain_vertex(x, z, true);
                let ground_vertex = terrain_vertex(x, z, false);
                assert_eq!(path_vertex.position, ground_vertex.position);
                assert_eq!(path_vertex.normal, ground_vertex.normal);
            }
        }
        assert_eq!(behind + 28.0, ahead);
    }
}
