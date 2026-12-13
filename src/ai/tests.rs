use super::{session::Session, *};
use serde_json::json;
use std::{collections::BTreeSet, fs};

#[test]
fn registry_workflow() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut session = Session::open(root, None).unwrap();
    let mut settings = Settings::default();
    let mut capture = || {
        Ok(image::RgbaImage::from_pixel(
            32,
            16,
            image::Rgba([1, 2, 3, 255]),
        ))
    };
    let mut ctx = session.context();
    ctx.runtime.set_test_save_dir(root.join("saves"));
    let mut visited = BTreeSet::new();
    macro_rules! call {
        ($name:literal,$args:tt) => {{
            let value = dispatch(&mut ctx, $name, json!($args), Source::Test)
                .unwrap_or_else(|error| panic!("{}: {error}", $name));
            visited.insert($name);
            value
        }};
    }
    macro_rules! reject {
        ($name:literal,$args:tt) => {
            assert!(
                dispatch(&mut ctx, $name, json!($args), Source::Test).is_err(),
                "{}",
                $name
            )
        };
    }
    assert_eq!(call!("file_new",{"name":"Rig"})["name"], "Rig");
    assert_eq!(call!("scene_info", {})["entities"], 0);
    let lamp = call!("entity_create",{"name":"Lamp","mesh":"Cube","hidden":true,"locked":true,"transform":{"position":[1,2,3]}});
    assert_eq!(lamp["id"], 1);
    assert_eq!(lamp["entity"]["visible"], false);
    reject!("entity_update",{"id":1,"patch":{"transform":{"position":[0,0,0]}}});
    reject!("entity_update",{"id":1,"patch":{"name":"bad","locked":false,"transform":{"scale":[0,0,0]}}});
    assert_eq!(call!("scene_get_entity",{"id":1})["name"], "Lamp");
    let changed = call!("entity_update",{"id":1,"patch":{"locked":false,"hidden":false,"transform":{"position":[4,0,0]}}});
    assert_eq!(changed["entity"]["world_position"][0], 4.0);
    assert_eq!(changed["entity"]["locked"], false);
    let duplicate = call!("entity_duplicate",{"id":1});
    assert_eq!(duplicate["id"], 2);
    assert_eq!(
        call!("entity_reparent",{"id":2,"parent":1})["entity"]["world_position"][0],
        4.0
    );
    reject!("entity_reparent",{"id":1,"parent":2});
    assert_eq!(call!("scene_list_entities",{"parent":null})["total"], 1);
    assert_eq!(call!("scene_get_entity",{"id":1})["children"], json!([2]));
    assert!(
        call!("component_types", {})["types"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["key"] == "rotator")
    );
    reject!("component_set",{"id":1,"key":"missing"});
    call!("component_set",{"id":1,"key":"rotator"});
    let spin = call!("component_set",{"id":1,"key":"rotator","data":{"degrees_per_second":90},"merge":true});
    assert_eq!(spin["data"]["axis"][1], 1.0);
    assert_eq!(
        call!("scene_find",{"name":"LaMP","mesh":"cube","component":"rotator"})["count"],
        1
    );
    let before = ctx.scene.clone();
    assert_eq!(call!("play_start",{"seconds":0.5})["state"], "playing");
    assert!(!same_scene(&before, ctx.scene));
    assert_eq!(call!("save_game",{"slot":"rig"})["saved"], "rig");
    let checkpoint = ctx.scene.clone();
    call!("play_start",{"seconds":0.2});
    assert!(!same_scene(&checkpoint, ctx.scene));
    assert_eq!(call!("load_game",{"slot":"rig"})["loaded"], "rig");
    assert!(same_scene(&checkpoint, ctx.scene));
    reject!("history_undo", {});
    reject!("entity_create",{"name":"blocked"});
    assert_eq!(call!("play_stop", {})["stopped"], true);
    assert!(same_scene(&before, ctx.scene));
    reject!("entity_update",{"id":1,"patch":{"components":{"rotator":null}}});
    reject!("component_remove",{"id":1,"key":"rotator"});
    assert_eq!(
        call!("component_remove",{"id":1,"key":"rotator","confirm":true})["removed"]["degrees_per_second"],
        90
    );
    call!("lighting_set",{"sun":{"intensity":3},"atmosphere":{"haze":4}});
    assert_eq!(call!("lighting_get", {})["sun"]["intensity"], 3.0);
    reject!("lighting_set",{"sun":{"intensity":9}});
    reject!("file_new", {});
    reject!("file_save_as",{"path":"../outside.fw3d"});
    assert_eq!(
        call!("file_save_as",{"path":"scenes/rig"})["path"],
        "scenes/rig.fw3d"
    );
    assert_eq!(
        call!("entity_delete",{"id":1,"confirm":true})["deleted"],
        json!([1, 2])
    );
    assert_eq!(call!("history_list", {})["undo"][0], "AI: entity_delete");
    assert_eq!(call!("history_undo", {})["label"], "AI: entity_delete");
    assert_eq!(call!("history_redo", {})["label"], "AI: entity_delete");
    reject!("file_open",{"path":"scenes/rig.fw3d"});
    assert_eq!(
        call!("file_open",{"path":"scenes/rig.fw3d","confirm":true})["entities"],
        2
    );
    assert_eq!(call!("history_list", {})["undo"], json!([]));
    assert_eq!(call!("file_save", {})["entities"], 2);
    call!("file_new", {});
    reject!("file_save_as",{"path":"scenes/rig.fw3d"});
    assert_eq!(call!("graphics_get", {})["settings"]["aa"], "Taa");
    reject!("graphics_set",{"shadows":false});
    ctx.graphics = Some(&mut settings);
    ctx.live = true;
    ctx.capture = Some(&mut capture);
    call!("graphics_set",{"shadows":false,"aa":"Off"});
    call!("graphics_set",{"upscaler":"FsrBalanced","fsr_sharpness":0.25});
    assert_eq!(
        call!("graphics_get", {})["settings"]["upscaler"],
        "FsrBalanced"
    );
    assert_eq!(call!("graphics_get", {})["settings"]["shadows"], false);
    reject!("play_start",{"seconds":1});
    assert_eq!(
        call!("viewport_capture",{"path":"assets/frame.png"})["width"],
        32
    );
    reject!("viewport_capture",{"path":"assets/frame.png"});
    assert_eq!(
        image::open(root.join("assets/frame.png"))
            .unwrap()
            .to_rgba8()
            .get_pixel(0, 0)
            .0,
        [1, 2, 3, 255]
    );
    assert_eq!(
        call!("assets_list",{"files":true})["files"][0]["path"],
        "assets/frame.png"
    );
    docs::write(root).unwrap();
    assert!(
        !call!("docs_search",{"query":"entity_create"})["results"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        call!("log_read",{"limit":1})["entries"][0]["tool"],
        "docs_search"
    );

    // Exercise both Cargo handlers on a real dependency-free crate without recursing into this suite.
    fs::create_dir(root.join("src")).unwrap();
    fs::write(
        root.join("src/lib.rs"),
        "//! Example\n#[test] fn works() {}\n#[test] fn skipped() {}",
    )
    .unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"ai_fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        root.join("Cargo.lock"),
        "version = 4\n[[package]]\nname = \"ai_fixture\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let project = call!("project_inspect", {});
    assert_eq!(project["package"]["name"], "ai_fixture");
    assert_eq!(project["modules"][0]["doc"], "Example");
    reject!("build_run", {});
    reject!("test_run", {});
    reject!("test_run",{"confirm":true,"filter":"--help"});
    let build = call!("build_run",{"confirm":true});
    assert_eq!(build["success"], true, "{build}");
    let test = call!("test_run",{"confirm":true,"filter":"works"});
    assert_eq!(test["passed"], 1, "{test}");
    assert_eq!(test["success"], true, "{test}");
    assert_eq!(visited, registry().iter().map(|tool| tool.name).collect());
    assert_eq!(visited.len(), registry().len());
}

#[test]
fn game_slots_require_play_and_a_valid_string() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::open(dir.path(), None).unwrap();
    let mut ctx = session.context();
    ctx.runtime.set_test_save_dir(dir.path().join("saves"));
    for name in ["save_game", "load_game"] {
        assert!(dispatch(&mut ctx, name, json!({"slot":"outside"}), Source::Test).is_err());
    }
    dispatch(&mut ctx, "play_start", json!({}), Source::Test).unwrap();
    for name in ["save_game", "load_game"] {
        for bad in [json!({}), json!({"slot":7}), json!({"slot":"../outside"})] {
            assert!(dispatch(&mut ctx, name, bad, Source::Test).is_err());
        }
    }
    assert!(
        dispatch(
            &mut ctx,
            "load_game",
            json!({"slot":"missing"}),
            Source::Test
        )
        .is_err()
    );
    assert!(!dir.path().join("outside.json").exists());
    dispatch(&mut ctx, "save_game", json!({"slot":"valid"}), Source::Test).unwrap();
    assert!(dir.path().join("saves/valid.json").is_file());
}

#[test]
fn game_load_matches_entity_ids_and_rejects_bad_snapshot_versions() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::open(dir.path(), None).unwrap();
    let mut ctx = session.context();
    ctx.runtime.set_test_save_dir(dir.path().into());
    let mut scene = crate::scene::Scene::empty();
    for id in [1, 2] {
        let mut e = crate::scene::Entity {
            id,
            ..Default::default()
        };
        e.components.insert("rigidbody".into(), json!({"mass":1.0}));
        e.components.insert(
            "script".into(),
            json!({"source":"fn start(){this.score=5;}"}),
        );
        scene.entities.push(e);
    }
    *ctx.scene = scene;
    dispatch(&mut ctx, "play_start", json!({}), Source::Test).unwrap();
    dispatch(
        &mut ctx,
        "save_game",
        json!({"slot":"original"}),
        Source::Test,
    )
    .unwrap();
    dispatch(&mut ctx, "play_stop", json!({}), Source::Test).unwrap();
    ctx.scene.entities[0].id = 3;
    for e in &mut ctx.scene.entities {
        e.transform.position.x = 10.;
    }
    dispatch(&mut ctx, "play_start", json!({}), Source::Test).unwrap();
    let mut saved: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.path().join("original.json")).unwrap()).unwrap();
    saved["physics"]["version"] = json!(99);
    fs::write(dir.path().join("bad.json"), saved.to_string()).unwrap();
    assert!(dispatch(&mut ctx, "load_game", json!({"slot":"bad"}), Source::Test).is_err());
    assert_eq!(ctx.scene.entity(2).unwrap().transform.position.x, 10.);
    dispatch(
        &mut ctx,
        "load_game",
        json!({"slot":"original"}),
        Source::Test,
    )
    .unwrap();
    assert_eq!(ctx.scene.entity(2).unwrap().transform.position.x, 0.);
    assert_eq!(ctx.scene.entity(3).unwrap().transform.position.x, 10.);
    assert!(ctx.scene.entity(1).is_none());
}

#[test]
fn permissions_and_audit() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::open(dir.path(), None).unwrap();
    let mut call = |name, input| session.call(name, input, Source::Test);
    let created = call("entity_create", json!({"name":"password=abc"})).unwrap();
    assert_eq!(created["entity"]["name"], "password=[REDACTED]");
    assert!(call("entity_delete", json!({"id":1})).is_err());
    assert!(call("entity_delete", json!({"id":1,"confirm":"true"})).is_err());
    let file = dir.path().join(".framework3d/permissions.json");
    fs::write(&file, "{").unwrap();
    assert!(call("scene_info", json!({})).is_err());
    fs::write(&file, r#"{"allow":["*"],"deny":["entity"]}"#).unwrap();
    assert!(call("entity_delete", json!({"id":1,"confirm":true})).is_err());
    fs::write(&file, r#"{"allow":["entity_delete"]}"#).unwrap();
    assert!(call("entity_delete", json!({"id":1})).is_ok());
    assert!(call("scene_info", json!({"token":"private value"})).is_err());
    let log = fs::read_to_string(dir.path().join(".framework3d/ai-log.jsonl")).unwrap();
    assert!(!log.contains("abc") && !log.contains("private value"));
    let entries: Vec<Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(entries.len(), 7);
    assert_eq!(entries[1]["ok"], false);
    assert_eq!(entries[5]["ok"], true);
}
