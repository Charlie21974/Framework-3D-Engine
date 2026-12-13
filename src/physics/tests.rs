use glam::Vec3;
use serde_json::{Value, json};

use super::{
    components::{CHARACTER, COLLIDER, JOINT, RIGIDBODY},
    *,
};
use crate::{
    behaviours::Behaviours,
    camera::Camera,
    geometry::{Geometry, MeshKind},
    runtime::{Input, Request, Runtime, World},
    scene::{Entity, Scene, Transform},
};

/// Drives the physics system directly, keeping every event it published.
struct Harness {
    scene: Scene,
    geometry: Geometry,
    camera: Camera,
    input: Input,
    requests: Vec<Request>,
    events: Vec<Event>,
    log: Vec<String>,
    physics: Physics,
}

impl Harness {
    fn new(scene: Scene) -> Self {
        Self::with_geometry(scene, Geometry::new())
    }

    fn with_geometry(scene: Scene, geometry: Geometry) -> Self {
        let mut harness = Self {
            scene,
            geometry,
            camera: Camera::default(),
            input: Input::default(),
            requests: Vec::new(),
            events: Vec::new(),
            log: Vec::new(),
            physics: Physics::default(),
        };
        harness.call(None);
        harness
    }

    fn call(&mut self, dt: Option<f32>) {
        let mut events = Vec::new();
        let mut frame = Frame {
            scene: &mut self.scene,
            assets: &[],
            geometry: &self.geometry,
            camera: &mut self.camera,
            input: &self.input,
            dt: dt.unwrap_or(0.0),
            time: 0.0,
            events: &mut events,
            requests: &mut self.requests,
            log: &mut self.log,
        };
        match dt {
            Some(_) => self.physics.update(&mut frame),
            None => self.physics.start(&mut frame).unwrap(),
        }
        self.requests.clear();
        self.events.extend(events);
    }

    fn run(&mut self, seconds: f32) {
        let frames = (seconds * 60.0).round() as usize;
        for _ in 0..frames {
            self.call(Some(1.0 / 60.0));
            self.input.pressed.clear();
        }
    }

    fn position(&self, id: u32) -> Vec3 {
        self.scene.world_matrix(id).transform_point3(Vec3::ZERO)
    }

    fn sim(&self) -> &world::Sim {
        self.physics.sim.as_ref().unwrap()
    }
}

fn add(
    scene: &mut Scene,
    parent: Option<u32>,
    position: Vec3,
    scale: Vec3,
    mesh: Option<MeshKind>,
    components: &[(&str, Value)],
) -> u32 {
    let id = scene.entities.iter().map(|e| e.id).max().unwrap_or(0) + 1;
    scene.entities.push(Entity {
        id,
        parent,
        name: format!("Entity {id}"),
        transform: Transform {
            position,
            scale,
            ..Transform::default()
        },
        mesh,
        components: components
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect(),
        ..Default::default()
    });
    id
}

/// A 40×1×40 fixed box whose top is at y = 0.
fn ground(scene: &mut Scene) -> u32 {
    add(
        scene,
        None,
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(40.0, 1.0, 40.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape": "box"}))],
    )
}

fn crate_at(scene: &mut Scene, position: Vec3, extra: Value) -> u32 {
    let mut body = json!({"mass": 1.0});
    if let (Value::Object(body), Value::Object(extra)) = (&mut body, extra) {
        body.extend(extra);
    }
    add(
        scene,
        None,
        position,
        Vec3::ONE,
        Some(MeshKind::Cube),
        &[(RIGIDBODY, body), (COLLIDER, json!({"shape": "box"}))],
    )
}

#[test]
fn a_falling_body_comes_to_rest_on_the_ground_and_sleeps() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let cube = crate_at(&mut scene, Vec3::new(0.0, 5.0, 0.0), json!({}));
    let mut harness = Harness::new(scene);
    harness.run(0.5);
    assert!(harness.position(cube).y < 4.0, "the cube falls");
    harness.run(4.0);
    let rest = harness.position(cube);
    assert!((rest.y - 0.5).abs() < 0.03, "rests on the ground: {rest}");
    assert!(harness.sim().body_of(cube).unwrap().is_sleeping());
    assert!(harness.log.is_empty(), "{:?}", harness.log);
}

#[test]
fn ccd_stops_a_fast_body_tunnelling_through_a_thin_wall() {
    let run = |ccd: bool| {
        let mut scene = Scene::empty();
        add(
            &mut scene,
            None,
            Vec3::ZERO,
            Vec3::new(0.05, 4.0, 4.0),
            Some(MeshKind::Cube),
            // Rapier automatically protects fixed geometry even with per-body CCD off.
            &[
                (RIGIDBODY, json!({"body":"kinematic"})),
                (COLLIDER, json!({"shape": "box"})),
            ],
        );
        let bullet = add(
            &mut scene,
            None,
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::splat(0.1),
            Some(MeshKind::Sphere),
            &[
                (
                    RIGIDBODY,
                    json!({"gravity_scale": 0.0, "ccd": ccd, "mass": 0.05}),
                ),
                (COLLIDER, json!({"shape": "sphere"})),
            ],
        );
        let mut harness = Harness::new(scene);
        harness.requests.push(Request::SetVelocity {
            entity: bullet,
            velocity: Vec3::new(300.0, 0.0, 0.0),
        });
        harness.run(0.5);
        harness.position(bullet).x
    };
    assert!(run(false) > 1.0, "without CCD the bullet passes through");
    assert!(run(true) < 0.0, "with CCD the wall stops it");
}

#[test]
fn revolute_joint_limits_hold_a_swinging_bar() {
    let swing = |limits: bool| {
        let mut scene = Scene::empty();
        let bar = add(
            &mut scene,
            None,
            Vec3::new(0.5, 2.0, 0.0),
            Vec3::new(1.0, 0.1, 0.1),
            Some(MeshKind::Cube),
            &[
                (RIGIDBODY, json!({"mass": 2.0, "can_sleep": false})),
                (COLLIDER, json!({"shape": "box"})),
                (
                    JOINT,
                    json!({
                        "kind": "revolute",
                        "anchor": [-0.5, 0.0, 0.0],
                        "axis": [0.0, 0.0, 1.0],
                        "limits_enabled": limits,
                        "limits": [-30.0, 30.0],
                    }),
                ),
            ],
        );
        let mut harness = Harness::new(scene);
        let mut lowest = 0.0f32;
        let mut anchor_drift = 0.0f32;
        for _ in 0..180 {
            harness.run(1.0 / 60.0);
            let matrix = harness.scene.world_matrix(bar);
            let (_, rotation, _) = matrix.to_scale_rotation_translation();
            let tip = rotation * Vec3::X;
            lowest = lowest.min(tip.y.atan2(tip.x).to_degrees());
            let anchor = matrix.transform_point3(Vec3::new(-0.5, 0.0, 0.0));
            anchor_drift = anchor_drift.max(anchor.distance(Vec3::new(0.0, 2.0, 0.0)));
        }
        (lowest, anchor_drift)
    };
    let (free, _) = swing(false);
    assert!(free < -80.0, "without limits the bar hangs down: {free}");
    let (limited, drift) = swing(true);
    assert!(
        (-32.0..-25.0).contains(&limited),
        "the bar stops at the -30° limit: {limited}"
    );
    assert!(drift < 0.02, "the hinge stays attached: {drift}");
}

#[test]
fn prismatic_motor_and_fixed_joint_hold() {
    let mut scene = Scene::empty();
    let slider = add(
        &mut scene,
        None,
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::splat(0.5),
        Some(MeshKind::Cube),
        &[
            (RIGIDBODY, json!({"gravity_scale": 0.0, "can_sleep": false})),
            (COLLIDER, json!({"shape": "box"})),
            (
                JOINT,
                json!({
                    "kind": "prismatic", "axis": [1.0, 0.0, 0.0],
                    "limits_enabled": true, "limits": [-1.0, 2.0],
                    "motor": "velocity", "motor_target": 1.0, "motor_damping": 50.0
                }),
            ),
        ],
    );
    let welded = add(
        &mut scene,
        None,
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::splat(0.5),
        Some(MeshKind::Cube),
        &[
            (RIGIDBODY, json!({})),
            (COLLIDER, json!({"shape": "box"})),
            (JOINT, json!({"kind": "fixed"})),
        ],
    );
    let mut harness = Harness::new(scene);
    harness.run(1.0);
    let moving = harness.position(slider);
    assert!(
        (moving.x - 1.0).abs() < 0.15,
        "motor drives at 1 m/s: {moving}"
    );
    assert!((moving.y - 3.0).abs() < 0.01 && moving.z.abs() < 0.01);
    harness.run(3.0);
    let stopped = harness.position(slider);
    assert!(
        (stopped.x - 2.0).abs() < 0.05,
        "stops at the 2 m limit: {stopped}"
    );
    assert!(harness.position(welded).distance(Vec3::new(0.0, 6.0, 0.0)) < 0.02);
}

fn standing_player(mut scene: Scene, surface: f32) -> (Harness, u32) {
    let id = add(
        &mut scene,
        None,
        Vec3::Y * (surface + 1.0),
        Vec3::ONE,
        None,
        &[(CHARACTER, json!({"camera":"first_person"}))],
    );
    let mut h = Harness::new(scene);
    h.run(0.5);
    (h, id)
}

fn check_character_edits(scene: Scene, surface: f32) {
    let (mut h, id) = standing_player(scene, surface);
    for (height, step_height) in [(2.6, 0.35), (1.2, 0.35), (1.2, 1.0), (1.2, 0.1)] {
        let player = h.scene.entities.iter_mut().find(|e| e.id == id).unwrap();
        player.components.get_mut(CHARACTER).unwrap()["height"] = json!(height);
        player.components.get_mut(CHARACTER).unwrap()["step_height"] = json!(step_height);
        for tick in 0..180 {
            h.call(Some(STEP));
            let state = &h.sim().characters[0];
            assert_eq!(state.data.height, height);
            assert_eq!(state.data.step_height, step_height);
            let feet = state.feet().y;
            assert!(
                (feet - surface).abs() <= 0.03,
                "height {height}, step {step_height}, tick {tick}, feet {feet}"
            );
            assert!(
                state.grounded,
                "lost ground at tick {tick}, height {height}"
            );
            assert!((h.position(id).y - height * 0.5 - surface).abs() <= 0.03);
            assert!((h.camera.eye().y - surface - 1.6).abs() <= 0.03);
        }
    }
    let start = h.sim().characters[0].feet().y;
    h.input.pressed.insert("space".into());
    h.run(0.4);
    assert!(h.sim().characters[0].feet().y > start + 0.9);
    h.run(1.0);
    assert!(h.sim().characters[0].grounded);
    assert!((h.sim().characters[0].feet().y - start).abs() < 0.03);
}

#[test]
fn character_edits_keep_feet_on_box() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    check_character_edits(scene, 0.0);
}

fn flat_heightfield() -> Scene {
    use crate::terrain::{Heightfield, Terrain};
    use glam::Vec2;
    let field = Heightfield::from_fn(
        [33, 17],
        Vec2::new(32.0, 16.0),
        Vec2::new(-8.0, -6.0),
        |_| 2.5,
    );
    let mut scene = Scene::empty();
    scene.terrain = Some(std::sync::Arc::new(Terrain::new(field, 16, 1, 1)));
    scene
}

#[test]
fn character_edits_keep_feet_on_heightfield() {
    check_character_edits(flat_heightfield(), 2.5);
}

fn spawn_character(mut scene: Scene, centre: f32) -> (Harness, u32) {
    // The edit-time centre was set for a 1.8 m capsule before increasing Height.
    let id = add(
        &mut scene,
        None,
        Vec3::Y * centre,
        Vec3::ONE,
        None,
        &[(CHARACTER, json!({"height": 2.6}))],
    );
    (Harness::new(scene), id)
}

fn assert_spawn_resting(mut h: Harness, id: u32, surface: f32) {
    for tick in 0..180 {
        h.call(Some(STEP));
        let state = &h.sim().characters[0];
        let feet = state.feet().y;
        assert!((feet - surface).abs() <= 0.03, "tick {tick}, feet {feet}");
        assert!(
            (h.position(id).y - 1.3 - surface).abs() <= 0.03,
            "tick {tick}, visible centre {}",
            h.position(id).y
        );
        assert!(state.grounded, "tick {tick}");
    }
}

#[test]
fn character_spawn_corrects_overlap_on_box_and_heightfield() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    for (scene, surface) in [(scene, 0.0), (flat_heightfield(), 2.5)] {
        let (h, id) = spawn_character(scene, surface + 0.9);
        assert_spawn_resting(h, id, surface);
    }
}

#[test]
fn character_spawn_stays_below_low_ceiling() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    add(
        &mut scene,
        None,
        Vec3::Y * 2.8,
        Vec3::new(6.0, 0.2, 6.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape":"box"}))],
    );
    let (h, id) = spawn_character(scene, 0.9);
    assert_spawn_resting(h, id, 0.0);
}

#[test]
fn character_spawn_falls_through_sensor_and_recovers_on_teleport() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    add(
        &mut scene,
        None,
        Vec3::Y * 2.1,
        Vec3::new(6.0, 0.4, 6.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape":"box", "sensor":true}))],
    );
    let (mut h, id) = spawn_character(scene, 3.3);
    h.call(Some(STEP));
    assert!((1.99..2.0).contains(&h.sim().characters[0].feet().y));
    h.run(0.3);
    assert!((1.0..1.9).contains(&h.sim().characters[0].feet().y));
    h.run(0.7);
    assert!(h.sim().characters[0].feet().y.abs() <= 0.03);
    h.requests.push(Request::Teleport {
        entity: id,
        position: Vec3::new(1.0, 0.9, 0.0),
    });
    h.call(Some(0.0));
    assert!((h.position(id).x - 1.0).abs() < 0.001);
    assert_spawn_resting(h, id, 0.0);
}

#[test]
fn character_step_height_controls_quarter_metre_climb() {
    for step in [0.35, 0.1] {
        let mut scene = Scene::empty();
        ground(&mut scene);
        add(
            &mut scene,
            None,
            Vec3::new(3.0, 0.125, 0.0),
            Vec3::new(3.0, 0.25, 4.0),
            Some(MeshKind::Cube),
            &[(COLLIDER, json!({"shape":"box"}))],
        );
        let (mut h, id) = standing_player(scene, 0.0);
        let player = h.scene.entities.iter_mut().find(|e| e.id == id).unwrap();
        player.components.get_mut(CHARACTER).unwrap()["step_height"] = json!(step);
        h.input.held.insert("d".into());
        h.run(0.8);
        let feet = h.sim().characters[0].feet();
        if step > 0.25 {
            assert!(feet.x > 2.0 && (feet.y - 0.25).abs() <= 0.03, "{feet}");
        } else {
            assert!(
                (1.0..1.5).contains(&feet.x) && feet.y.abs() <= 0.03,
                "{feet}"
            );
        }
    }
}

#[test]
fn character_large_step_setting_does_not_snap_down_a_ledge() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    add(
        &mut scene,
        None,
        Vec3::new(-1.0, 0.4, 0.0),
        Vec3::new(4.0, 0.8, 4.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape":"box"}))],
    );
    let (mut h, id) = standing_player(scene, 0.8);
    let player = h.scene.entities.iter_mut().find(|e| e.id == id).unwrap();
    player.components.get_mut(CHARACTER).unwrap()["step_height"] = json!(1.0);
    h.input.held.insert("d".into());
    for _ in 0..60 {
        let before = h.sim().characters[0].feet();
        h.call(Some(STEP));
        let after = h.sim().characters[0].feet();
        assert!(before.y - after.y < 0.2, "{before} to {after}");
    }
    let feet = h.sim().characters[0].feet();
    assert!(feet.x > 2.0 && feet.y.abs() <= 0.03, "{feet}");
}

#[test]
fn character_tracks_walkable_slope_in_both_directions() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let angle = 25_f32.to_radians();
    scene.entities[0].transform.rotation = Vec3::Z * angle.to_degrees();
    let (mut h, _) = standing_player(scene, 0.1);
    let start = h.sim().characters[0].feet();
    for key in ["d", "a"] {
        h.input.held.clear();
        h.input.held.insert(key.into());
        let before = h.sim().characters[0].feet();
        for tick in 0..60 {
            h.call(Some(STEP));
            let state = &h.sim().characters[0];
            let feet = state.feet();
            assert!(state.grounded, "{key} tick {tick}, {feet}");
            assert!(
                (feet.y - start.y - (feet.x - start.x) * angle.tan()).abs() < 0.01,
                "{key} tick {tick}, {feet}"
            );
        }
        let rise = h.sim().characters[0].feet().y - before.y;
        assert!(if key == "d" { rise > 1.0 } else { rise < -1.0 }, "{rise}");
    }
}

fn feet_mesh() -> (Geometry, MeshKind) {
    let mut geometry = Geometry::new();
    let kind = MeshKind::Imported { asset: 7, part: 0 };
    let cube = geometry.mesh(MeshKind::Cube).unwrap();
    let mut mesh = crate::geometry::Mesh {
        vertices: cube.vertices.clone(),
        indices: cube.indices.clone(),
    };
    for v in &mut mesh.vertices {
        v.position[1] = (v.position[1] + 0.5) * 1.8;
    }
    geometry.meshes.push((kind, std::sync::Arc::new(mesh)));
    (geometry, kind)
}

#[test]
fn character_feet_mesh_stands_on_box_and_terrain_through_resize_and_teleport() {
    let mut flat = Scene::empty();
    ground(&mut flat);
    for (mut scene, surface) in [(flat, 0.0), (flat_heightfield(), 2.5)] {
        let (geometry, kind) = feet_mesh();
        let id = add(
            &mut scene,
            None,
            Vec3::Y * (surface + 1.0),
            Vec3::ONE,
            Some(kind),
            &[(CHARACTER, json!({"camera":"first_person"}))],
        );
        let mut h = Harness::with_geometry(scene, geometry);
        h.run(1.0);
        let check = |h: &Harness| {
            let origin = h.position(id);
            assert!((origin.y - surface).abs() <= 0.03, "{origin}");
            assert!(origin.distance(h.sim().characters[0].feet()) < 0.001);
            assert!(origin.distance(h.sim().interactors[0].0) < 0.001);
            assert!((h.camera.eye().y - origin.y - 1.6).abs() < 0.001);
        };
        check(&h);
        let player = h.scene.entities.iter_mut().find(|e| e.id == id).unwrap();
        player.components.get_mut(CHARACTER).unwrap()["height"] = json!(2.6);
        h.call(Some(STEP));
        check(&h);
        let target = Vec3::new(2.0, surface + 2.0, 0.0);
        h.requests.push(Request::Teleport {
            entity: id,
            position: target,
        });
        h.call(Some(0.0));
        assert!(h.position(id).distance(target) < 0.001);
        assert!(h.sim().characters[0].feet().distance(target) < 0.001);
        h.run(1.0);
        check(&h);
    }
}

#[test]
fn character_model_root_follows_lowest_nested_part() {
    let (geometry, part) = feet_mesh();
    for own_mesh in [None, Some(part)] {
        let mut scene = flat_heightfield();
        let root = add(
            &mut scene,
            None,
            Vec3::Y * 3.5,
            Vec3::splat(2.0),
            own_mesh,
            &[(CHARACTER, json!({}))],
        );
        add(
            &mut scene,
            Some(root),
            Vec3::Y * 0.1,
            Vec3::ONE,
            Some(part),
            &[],
        );
        let group = add(&mut scene, Some(root), Vec3::Y * 0.25, Vec3::ONE, None, &[]);
        let foot = add(
            &mut scene,
            Some(group),
            Vec3::NEG_Y * 0.45,
            Vec3::ONE,
            Some(part),
            &[],
        );
        let mut h = Harness::with_geometry(
            scene,
            Geometry {
                meshes: geometry.meshes.clone(),
            },
        );
        h.run(1.0);
        assert!((h.position(foot).y - 2.5).abs() <= 0.03);
        assert!((h.position(root).y - 2.9).abs() <= 0.03);
        assert!(h.position(foot).distance(h.sim().characters[0].feet()) < 0.001);
    }
}

#[test]
fn character_centred_mesh_uses_world_scale_and_meshless_keeps_centre() {
    for mesh in [Some(MeshKind::Cube), None] {
        let mut scene = Scene::empty();
        ground(&mut scene);
        let parent = add(
            &mut scene,
            None,
            Vec3::ZERO,
            Vec3::new(1.0, 2.0, 1.0),
            None,
            &[],
        );
        let id = add(
            &mut scene,
            Some(parent),
            Vec3::Y * 0.6,
            Vec3::new(1.0, 0.9, 1.0),
            mesh,
            &[(CHARACTER, json!({}))],
        );
        let mut h = Harness::new(scene);
        h.run(1.0);
        assert!((h.position(id).y - 0.9).abs() <= 0.03);
        assert!(h.position(id).distance(h.sim().characters[0].position) < 0.001);
    }
}

fn walk_scene() -> (Scene, u32) {
    let mut scene = Scene::empty();
    ground(&mut scene);
    // A wall across the path, 5 m ahead (the character faces -Z).
    add(
        &mut scene,
        None,
        Vec3::new(0.0, 1.0, -5.0),
        Vec3::new(10.0, 2.0, 1.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape": "box"}))],
    );
    // The unit cylinder's bottom starts 0.1 m above the floor.
    let player = add(
        &mut scene,
        None,
        Vec3::new(0.0, 0.6, 0.0),
        Vec3::ONE,
        Some(MeshKind::Cylinder),
        &[(CHARACTER, json!({"speed": 4.0}))],
    );
    (scene, player)
}

#[test]
fn the_character_walks_and_is_blocked_by_walls() {
    let (scene, player) = walk_scene();
    let mut harness = Harness::new(scene);
    let start = harness.camera.eye();
    harness.run(0.5);
    let standing = harness.position(player);
    assert!(
        (standing.y - 0.5).abs() < 0.05,
        "settles on its feet: {standing}"
    );
    assert!(harness.sim().characters[0].grounded);

    harness.input.held.insert("w".into());
    harness.run(0.5);
    let walked = harness.position(player);
    assert!(
        (walked.z + 2.0).abs() < 0.2 && walked.x.abs() < 0.01,
        "walks forward at 4 m/s: {walked}"
    );
    harness.run(3.0);
    let blocked = harness.position(player);
    // Wall face at z = -4.5, capsule radius 0.35.
    assert!(
        blocked.z > -4.2 && blocked.z < -4.0,
        "stops at the wall: {blocked}"
    );
    assert_ne!(harness.camera.eye(), start, "the camera follows");
    let eye = harness.camera.eye();
    assert!(eye.z > blocked.z, "third-person camera sits behind: {eye}");
    harness.input.held.clear();

    // Strafe right with D: +X when facing -Z.
    harness.input.held.insert("d".into());
    harness.run(0.25);
    assert!(harness.position(player).x > 0.8);
    harness.input.held.clear();

    // Jump.
    harness.input.pressed.insert("space".into());
    let mut peak = 0.0f32;
    for _ in 0..90 {
        harness.call(Some(1.0 / 60.0));
        harness.input.pressed.clear();
        peak = peak.max(harness.position(player).y);
    }
    assert!(
        (peak - standing.y - 1.1).abs() < 0.15,
        "jumps about 1.1 m: {peak}"
    );
    assert!(
        (harness.position(player).y - standing.y).abs() < 0.05,
        "lands again"
    );
}

#[test]
fn the_character_climbs_steps_but_not_walls_and_pushes_crates() {
    let (mut scene, player) = walk_scene();
    add(
        &mut scene,
        None,
        Vec3::new(3.0, 0.1, 0.0),
        Vec3::new(1.0, 0.2, 4.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape": "box"}))],
    );
    let crate_id = crate_at(&mut scene, Vec3::new(-3.0, 0.5, 0.0), json!({"mass": 5.0}));
    let mut harness = Harness::new(scene);
    harness.run(0.3);
    // Turn to face +X (yaw -90°) and walk over the 0.2 m step.
    harness.input.mouse_buttons[1] = true;
    harness.input.mouse_delta.x = 360.0;
    harness.call(Some(0.0));
    harness.input.mouse_delta.x = 0.0;
    assert!(harness.camera.eye().x < harness.position(player).x);
    harness.input.held.insert("w".into());
    harness.run(0.8);
    let on_step = harness.position(player);
    assert!(
        on_step.x > 2.7 && (on_step.y - 0.7).abs() < 0.05,
        "climbed the step: {on_step}"
    );
    // Turn around and walk into the crate.
    harness.input.mouse_delta.x = -720.0;
    harness.call(Some(0.0));
    harness.input.mouse_delta.x = 0.0;
    harness.run(2.5);
    assert!(harness.position(crate_id).x < -3.3, "pushed the crate");
}

#[test]
fn play_without_a_character_leaves_the_camera_alone() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    crate_at(&mut scene, Vec3::new(0.0, 3.0, 0.0), json!({}));
    let mut harness = Harness::new(scene);
    let eye = harness.camera.eye();
    harness.input.held.insert("w".into());
    harness.run(0.5);
    assert_eq!(harness.camera.eye(), eye);
}

#[test]
fn stop_restores_the_scene() {
    let (mut scene, player) = walk_scene();
    let cube = crate_at(&mut scene, Vec3::new(2.0, 5.0, 0.0), json!({}));
    let before = scene.clone();
    let mut runtime = Runtime::default();
    runtime.register(Box::new(Behaviours));
    runtime.register(Box::new(Physics::default()));
    let geometry = Geometry::new();
    let mut camera = Camera::default();
    let mut input = Input::default();
    input.held.insert("w".into());
    fn world<'a>(
        scene: &'a mut Scene,
        camera: &'a mut Camera,
        input: &'a Input,
        geometry: &'a Geometry,
    ) -> World<'a> {
        World {
            scene,
            assets: &[],
            geometry,
            camera,
            input,
        }
    }
    runtime
        .play(world(&mut scene, &mut camera, &input, &geometry))
        .unwrap();
    for _ in 0..60 {
        runtime.update(
            world(&mut scene, &mut camera, &input, &geometry),
            1.0 / 60.0,
        );
    }
    let moved = |scene: &Scene, id| scene.entity(id).unwrap().transform.position;
    assert!(moved(&scene, cube).y < 4.0);
    assert!(moved(&scene, player).z < -1.0);
    runtime.stop(&mut scene);
    assert_eq!(scene.entities, before.entities);
    // Play again from the restored scene.
    runtime
        .play(world(&mut scene, &mut camera, &input, &geometry))
        .unwrap();
    // At an exact step boundary interpolation displays the previous pose.
    runtime.update(world(&mut scene, &mut camera, &input, &geometry), STEP);
    assert_eq!(moved(&scene, cube).y, 5.0);
    runtime.update(world(&mut scene, &mut camera, &input, &geometry), STEP);
    assert!(moved(&scene, cube).y < 5.0);
}

#[test]
fn collision_and_trigger_events_fire() {
    let mut scene = Scene::empty();
    let floor = ground(&mut scene);
    let trigger = add(
        &mut scene,
        None,
        Vec3::new(0.0, 2.5, 0.0),
        Vec3::new(2.0, 1.0, 2.0),
        None,
        &[(COLLIDER, json!({"shape": "box", "sensor": true}))],
    );
    let cube = crate_at(&mut scene, Vec3::new(0.0, 5.0, 0.0), json!({}));
    let mut harness = Harness::new(scene);
    harness.run(2.0);
    let events = &harness.events;
    let entered = events.iter().position(|e| {
        *e == Event::TriggerEntered {
            trigger,
            other: cube,
        }
    });
    let exited = events.iter().position(|e| {
        *e == Event::TriggerExited {
            trigger,
            other: cube,
        }
    });
    let landed = events.iter().position(|e| {
        matches!(*e, Event::CollisionStarted { a, b }
            if (a, b) == (floor, cube) || (a, b) == (cube, floor))
    });
    assert!(
        entered.is_some() && exited.is_some() && landed.is_some(),
        "{events:?}"
    );
    assert!(entered < exited && exited < landed);
    // The falling cube was published as a grass interactor.
    let interactors = events
        .iter()
        .filter_map(|e| match e {
            Event::Custom { name, data, .. } if name == INTERACTORS_EVENT => data.as_array(),
            _ => None,
        })
        .find(|list| !list.is_empty())
        .expect("interactors are published while the cube falls");
    let [x, _, z, radius] = [0, 1, 2, 3].map(|i| interactors[0][i].as_f64().unwrap());
    assert!(x.abs() < 0.01 && z.abs() < 0.01 && (radius - 0.5).abs() < 0.01);
    // Once at rest, nothing moves and the list empties.
    harness.run(3.0);
    assert!(harness.physics.interactors().is_empty());
}

#[test]
fn impulse_velocity_and_teleport_requests_are_handled() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let cube = crate_at(&mut scene, Vec3::new(0.0, 0.5, 0.0), json!({}));
    let prop = add(&mut scene, None, Vec3::ZERO, Vec3::ONE, None, &[]);
    let mut harness = Harness::new(scene);
    harness.run(0.5);
    harness.requests.push(Request::ApplyImpulse {
        entity: cube,
        impulse: Vec3::new(0.0, 5.0, 0.0),
    });
    harness.requests.push(Request::PlaySound {
        entity: None,
        clip: "x".into(),
        volume: 1.0,
    });
    harness.call(Some(1.0 / 60.0));
    harness.run(0.2);
    assert!(harness.position(cube).y > 1.0, "the impulse launched it");
    harness.requests.push(Request::Teleport {
        entity: cube,
        position: Vec3::new(5.0, 3.0, 0.0),
    });
    harness.requests.push(Request::Teleport {
        entity: prop,
        position: Vec3::new(1.0, 2.0, 3.0),
    });
    harness.call(Some(0.0));
    assert!(harness.position(cube).distance(Vec3::new(5.0, 3.0, 0.0)) < 1e-4);
    assert!(harness.position(prop).distance(Vec3::new(1.0, 2.0, 3.0)) < 1e-4);
    harness.requests.push(Request::SetVelocity {
        entity: cube,
        velocity: Vec3::new(2.0, 0.0, 0.0),
    });
    harness.call(Some(1.0 / 60.0));
    harness.run(0.25);
    assert!(harness.position(cube).x > 5.3);
}

#[test]
fn first_frame_impulse_uses_configured_mass() {
    let mut scene = Scene::empty();
    let id = crate_at(&mut scene, Vec3::ZERO, json!({"mass": 4.0}));
    let mut harness = Harness::new(scene);
    harness.requests.push(Request::ApplyImpulse {
        entity: id,
        impulse: Vec3::X * 8.0,
    });
    harness.call(Some(0.0));
    assert!((harness.sim().body_of(id).unwrap().linvel().x - 2.0).abs() < 1e-5);
}

#[test]
fn teleporting_standalone_floor_ends_contact() {
    let mut scene = Scene::empty();
    let floor = ground(&mut scene);
    let id = crate_at(&mut scene, Vec3::Y * 0.5, json!({}));
    let mut harness = Harness::new(scene);
    harness.run(0.3);
    harness.events.clear();
    harness.requests.push(Request::Teleport {
        entity: floor,
        position: Vec3::Y * -5.0,
    });
    harness.run(0.5);
    assert!(harness.position(id).y < 0.0);
    assert!(
        harness
            .events
            .iter()
            .any(|e| matches!(*e, Event::CollisionEnded {a, b}
        if (a,b) == (floor,id) || (a,b) == (id,floor)))
    );
}

#[test]
fn unrelated_requests_are_left_for_other_systems() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let mut sim = world::Sim::build(&scene, &Geometry::new(), &mut Vec::new());
    let mut requests = vec![
        Request::PlaySound {
            entity: None,
            clip: "x".into(),
            volume: 1.0,
        },
        Request::ApplyImpulse {
            entity: 99,
            impulse: Vec3::ONE,
        },
    ];
    sim.handle_requests(&mut scene, &mut requests);
    assert_eq!(requests.len(), 2, "no body: the impulse stays for others");
}

#[test]
fn parented_bodies_use_world_transforms() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let group = add(
        &mut scene,
        None,
        Vec3::new(10.0, 2.0, 0.0),
        Vec3::splat(2.0),
        None,
        &[],
    );
    scene.entities[1].transform.rotation = Vec3::new(0.0, 45.0, 0.0);
    // A 1 m cube in world space: 0.5 local units under a parent scaled by 2.
    let child = add(
        &mut scene,
        Some(group),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::splat(0.5),
        Some(MeshKind::Cube),
        &[(RIGIDBODY, json!({})), (COLLIDER, json!({"shape": "box"}))],
    );
    // A collider-only child of the body joins it as a compound part.
    let fin = add(
        &mut scene,
        Some(child),
        Vec3::new(0.0, 0.0, 1.5),
        Vec3::new(0.2, 0.2, 2.0),
        Some(MeshKind::Cube),
        &[(COLLIDER, json!({"shape": "box"}))],
    );
    let mut harness = Harness::new(scene);
    assert_eq!(
        harness.sim().world.bodies.len(),
        2,
        "world anchor and cube (the ground is a standalone collider)"
    );
    let body = harness.sim().body_of(child).unwrap();
    assert_eq!(body.colliders().len(), 2);
    assert!((harness.position(child).y - 8.0).abs() < 1e-4);
    harness.run(4.0);
    let rest = harness.position(child);
    assert!((rest.x - 10.0).abs() < 0.05, "{rest}");
    assert!(rest.y > 0.3 && rest.y < 0.7, "rests on the ground: {rest}");
    // The parent is untouched; the child's local transform carries the motion.
    assert_eq!(
        harness.scene.entities[1].transform.position,
        Vec3::new(10.0, 2.0, 0.0)
    );
    let local = harness.scene.entity(child).unwrap().transform;
    assert_eq!(local.scale, Vec3::splat(0.5));
    assert!(local.position.y < 0.0);
    // The fin rides along with its body.
    let offset = harness.position(fin) - rest;
    assert!((offset.length() - 1.5).abs() < 0.01, "{offset}");
}

#[test]
fn rendering_is_interpolated_between_fixed_steps() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let cube = crate_at(&mut scene, Vec3::new(0.0, 20.0, 0.0), json!({}));
    let mut harness = Harness::new(scene);
    harness.run(0.25);
    let mut heights = Vec::new();
    for _ in 0..8 {
        // 240 Hz frames: four frames per physics step.
        harness.call(Some(1.0 / 240.0));
        heights.push(harness.position(cube).y);
    }
    assert!(
        heights.windows(2).all(|pair| pair[1] < pair[0]),
        "moves every frame: {heights:?}"
    );
    assert_eq!(harness.sim().last_steps, 1);
}

#[test]
fn components_edited_during_play_rebuild_the_world() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let cube = crate_at(
        &mut scene,
        Vec3::new(0.0, 2.0, 0.0),
        json!({"gravity_scale": 0.0}),
    );
    let mut harness = Harness::new(scene);
    harness.run(0.5);
    assert!((harness.position(cube).y - 2.0).abs() < 1e-3);
    let entity = harness
        .scene
        .entities
        .iter_mut()
        .find(|e| e.id == cube)
        .unwrap();
    entity
        .components
        .insert(RIGIDBODY.into(), json!({"gravity_scale": 1.0}));
    harness.run(0.4);
    assert!(harness.position(cube).y < 1.5);
}

#[test]
fn mesh_colliders_and_invalid_components() {
    let mut scene = Scene::demo();
    super::demo::add_falling_objects(&mut scene);
    let bad = add(
        &mut scene,
        None,
        Vec3::ZERO,
        Vec3::ONE,
        None,
        &[(COLLIDER, json!({"shape": "mesh"}))],
    );
    let mut harness = Harness::new(scene);
    assert!(
        harness
            .log
            .iter()
            .any(|line| line.contains(&format!("Entity {bad}")) && line.contains("no mesh")),
        "{:?}",
        harness.log
    );
    assert_eq!(harness.log.len(), 1, "{:?}", harness.log);
    harness.run(3.0);
    // Everything that fell landed on the island or the observatory rather than dropping out.
    let fallen = harness
        .scene
        .entities
        .iter()
        .filter(|e| e.name.starts_with("Falling"))
        .map(|e| harness.position(e.id).y)
        .collect::<Vec<_>>();
    assert!(
        fallen.len() == 18 && fallen.iter().all(|y| *y > -0.5 && *y < 3.0),
        "{fallen:?}"
    );
}

#[test]
fn debug_lines_outline_colliders_characters_and_joints() {
    let geometry = Geometry::new();
    let mut scene = Scene::empty();
    ground(&mut scene);
    let lines = debug_lines(&scene, &geometry);
    assert_eq!(lines.len(), 12);
    let max = lines
        .iter()
        .flat_map(|(a, b, _)| [*a, *b])
        .fold(Vec3::splat(f32::MIN), Vec3::max);
    assert!(max.abs_diff_eq(Vec3::new(20.0, 0.0, 20.0), 1e-4), "{max}");

    let (walk, _) = walk_scene();
    let lines = debug_lines(&walk, &geometry);
    assert!(lines.iter().any(|line| line.2 == [240, 100, 240, 255]));

    let mut demo = Scene::demo();
    super::demo::add_falling_objects(&mut demo);
    let lines = debug_lines(&demo, &geometry);
    assert!(lines.len() > 1000);
    assert!(lines.iter().all(|(a, b, _)| a.is_finite() && b.is_finite()));
    // Joints draw white.
    assert!(lines.iter().any(|line| line.2 == [255; 4]));
}

#[test]
fn spherical_joint_keeps_its_anchor() {
    let mut scene = Scene::empty();
    let ball = add(
        &mut scene,
        None,
        Vec3::new(1.0, 3.0, 0.0),
        Vec3::splat(0.3),
        Some(MeshKind::Sphere),
        &[
            (RIGIDBODY, json!({"can_sleep": false})),
            (COLLIDER, json!({"shape": "sphere"})),
            (
                JOINT,
                json!({"kind": "spherical", "anchor": [-3.333, 0.0, 0.0]}),
            ),
        ],
    );
    let mut harness = Harness::new(scene);
    harness.run(2.0);
    let distance = harness.position(ball).distance(Vec3::new(0.0, 3.0, 0.0));
    assert!((distance - 1.0).abs() < 0.02, "a 1 m pendulum: {distance}");
}

/// Run with `cargo test --release step_time -- --ignored --nocapture`.
#[test]
#[ignore = "performance report"]
fn step_time_for_1000_dynamic_bodies() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    for i in 0..1000 {
        let (x, y, z) = (i % 10, i / 100, (i / 10) % 10);
        crate_at(
            &mut scene,
            Vec3::new(
                x as f32 * 1.2 - 6.0,
                1.0 + y as f32 * 1.2,
                z as f32 * 1.2 - 6.0,
            ),
            json!({}),
        );
    }
    let mut harness = Harness::new(scene);
    let mut times = Vec::new();
    for _ in 0..600 {
        harness.call(Some(STEP));
        times.push(harness.sim().last_step_seconds * 1000.0);
    }
    let mean = |slice: &[f64]| slice.iter().sum::<f64>() / slice.len() as f64;
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let sleeping = harness
        .sim()
        .world
        .bodies
        .iter()
        .filter(|(_, b)| b.is_dynamic() && b.is_sleeping())
        .count();
    println!(
        "1000 dynamic boxes, 600 steps: mean {:.3} ms, falling/settling (first 120) {:.3} ms, \
         last 120 {:.3} ms, p95 {:.3} ms, max {:.3} ms; {sleeping} asleep at the end",
        mean(&times),
        mean(&times[..120]),
        mean(&times[480..]),
        sorted[sorted.len() * 95 / 100],
        sorted[sorted.len() - 1],
    );
}

#[test]
fn terrain_collider_matches_the_rendered_heights() {
    use crate::terrain::{Heightfield, Terrain};
    use glam::Vec2;
    use rapier3d::prelude as rp;
    // Asymmetric in X and Z so a transposed or offset field cannot pass.
    let field = Heightfield::from_fn(
        [41, 23],
        Vec2::new(40.0, 22.0),
        Vec2::new(-12.0, -5.0),
        |p| 0.15 * p.x + 0.02 * p.y * p.y + (p.x * 0.4).sin() * 0.5,
    );
    let mut scene = Scene::empty();
    scene.terrain = Some(std::sync::Arc::new(Terrain::new(field, 8, 1, 1)));
    let sim = world::Sim::build(&scene, &Geometry::new(), &mut Vec::new());
    let terrain = scene.terrain.as_ref().unwrap();
    let ground = sim
        .world
        .colliders
        .iter()
        .map(|(_, collider)| collider)
        .find(|collider| collider.shape().as_heightfield().is_some())
        .expect("terrain collider");
    for &(x, z) in &[
        (-11.0, -4.0),
        (0.3, 7.7),
        (13.6, 2.2),
        (25.4, 15.5),
        (-3.3, 12.1),
    ] {
        let ray = rp::Ray::new(rp::Vector::new(x, 100.0, z), -rp::Vector::Y);
        let toi = ground
            .shape()
            .cast_ray(ground.position(), &ray, 200.0, true)
            .expect("terrain hit");
        let hit = 100.0 - toi;
        let expected = terrain.height(x, z);
        assert!(
            (hit - expected).abs() < 0.08,
            "({x}, {z}): collider {hit}, terrain {expected}"
        );
    }
}

#[test]
fn snapshot_round_trip_restores_bodies_and_grounded_character() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    let id = crate_at(&mut scene, Vec3::new(8., 12., 0.), json!({}));
    let sleeping = crate_at(&mut scene, Vec3::new(-8., 0.5, 0.), json!({}));
    let (mut h, player) = standing_player(scene, 0.);
    h.input.held.insert("w".into());
    h.input.mouse_buttons[1] = true;
    h.input.mouse_delta = glam::Vec2::new(2., -1.);
    h.run(0.1);
    let sim = h.physics.sim.as_mut().unwrap();
    let body = &mut sim.world.bodies[sim.bodies[&id]];
    body.set_angvel(convert::to_rapier(Vec3::new(0.2, 0.3, 1.)), true);
    sim.world.bodies[sim.bodies[&sleeping]].sleep();
    let before = serde_json::to_vec(&sim.snapshot()).unwrap();
    let saved: PhysicsSnapshot = serde_json::from_slice(&before).unwrap();
    saved.validate().unwrap();
    let mut changed = h.scene.clone();
    for e in &mut changed.entities {
        if e.id == id || e.id == player {
            e.transform.position += Vec3::splat(20.);
        }
    }
    let mut restored = world::Sim::build(&changed, &h.geometry, &mut vec![]);
    restored.restore(&saved);
    let body = &restored.world.bodies[restored.bodies[&id]];
    let old = &sim.world.bodies[sim.bodies[&id]];
    assert_eq!(body.position(), old.position());
    assert_eq!(body.linvel(), old.linvel());
    assert_eq!(body.angvel(), old.angvel());
    assert!(body.linvel().y < 0.);
    assert!(restored.world.bodies[restored.bodies[&sleeping]].is_sleeping());
    let c = &restored.characters[0];
    assert!(c.grounded && c.velocity.length() > 0.);
    assert_eq!(c.position, sim.characters[0].position);
    assert_eq!(c.velocity, sim.characters[0].velocity);
    assert_eq!(
        serde_json::to_value(restored.snapshot()).unwrap(),
        serde_json::to_value(saved).unwrap()
    );
}

#[test]
fn snapshot_ignores_removed_entities_and_preserves_new_ones() {
    let mut scene = Scene::empty();
    let removed = crate_at(&mut scene, Vec3::Y * 10., json!({}));
    let kept = crate_at(&mut scene, Vec3::Y * 20., json!({}));
    let mut h = Harness::new(scene);
    h.run(0.25);
    let snapshot = h.sim().snapshot();
    h.scene.entities.retain(|e| e.id != removed);
    let added = crate_at(&mut h.scene, Vec3::X * 5., json!({}));
    let mut rebuilt = world::Sim::build(&h.scene, &h.geometry, &mut vec![]);
    rebuilt.restore(&snapshot);
    assert!(!rebuilt.bodies.contains_key(&removed));
    let new = &rebuilt.world.bodies[rebuilt.bodies[&added]];
    assert_eq!(convert::from_pose(new.position()).0, Vec3::X * 5.);
    assert_eq!(convert::from_rapier(new.linvel()), Vec3::ZERO);
    assert!(rebuilt.world.bodies[rebuilt.bodies[&kept]].linvel().y < 0.);
}

#[test]
fn snapshot_load_performs_zero_steps_after_short_and_long_sessions() {
    let mut scene = Scene::empty();
    ground(&mut scene);
    crate_at(&mut scene, Vec3::Y * 2., json!({}));
    let mut h = Harness::new(scene);
    h.run(4.);
    let short = serde_json::to_vec(&h.sim().snapshot()).unwrap();
    h.run(120.);
    let long = serde_json::to_vec(&h.sim().snapshot()).unwrap();
    assert_eq!(short.len(), long.len());
    // An operation count is independent of CI load. Measure both for diagnostics.
    for bytes in [&short, &long] {
        let mut times = Vec::new();
        for _ in 0..11 {
            let start = std::time::Instant::now();
            let saved: PhysicsSnapshot = serde_json::from_slice(bytes).unwrap();
            saved.validate().unwrap();
            let mut sim = world::Sim::build(&h.scene, &h.geometry, &mut vec![]);
            sim.restore(&saved);
            times.push(start.elapsed());
            assert_eq!(sim.last_steps, 0);
            assert_eq!(sim.last_step_seconds, 0.);
        }
        times.sort();
        eprintln!("{} bytes, median snapshot load {:?}", bytes.len(), times[5]);
    }
}
