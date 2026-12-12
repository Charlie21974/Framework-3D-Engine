use std::{
    cell::{Cell, RefCell},
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

use glam::Vec3;
use serde_json::json;

use super::{engine::Diagnostic, engine::Limits, *};
use crate::{
    camera::Camera,
    geometry::Geometry,
    runtime::{Event, Frame, Input, Request, Runtime, System, World},
    scene::{Entity, Scene},
};

/// Pushes scripted events before the scripts run and records the requests after.
struct Probe {
    script: Rc<RefCell<Vec<(usize, Event)>>>,
    frame: usize,
}

impl System for Probe {
    fn name(&self) -> &'static str {
        "Probe"
    }

    fn start(&mut self, _: &mut Frame<'_>) -> Result<(), String> {
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        self.frame += 1;
        for (at, event) in self.script.borrow().iter() {
            if *at == self.frame {
                frame.events.push(event.clone());
            }
        }
    }
}

struct Recorder(Rc<RefCell<Vec<Request>>>);

impl System for Recorder {
    fn name(&self) -> &'static str {
        "Recorder"
    }

    fn start(&mut self, _: &mut Frame<'_>) -> Result<(), String> {
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        self.0.borrow_mut().extend(frame.requests.iter().cloned());
    }
}

struct Harness {
    runtime: Runtime,
    scene: Scene,
    input: Input,
    log: Vec<String>,
    events: Rc<RefCell<Vec<(usize, Event)>>>,
    requests: Rc<RefCell<Vec<Request>>>,
    root: ScriptRoot,
}

impl Harness {
    fn new(root: &Path, limits: Limits) -> Self {
        let root = ScriptRoot::new(root.to_path_buf());
        let mark = Rc::new(Cell::new(0));
        let mut scripts = system::ScriptSystem::new(root.clone(), Rc::clone(&mark), limits);
        scripts.poll_interval = Duration::ZERO;
        let events = Rc::new(RefCell::new(Vec::new()));
        let requests = Rc::new(RefCell::new(Vec::new()));
        let mut runtime = Runtime::default();
        runtime.register(Box::new(system::FrameStart::new(mark)));
        runtime.register(Box::new(Probe {
            script: Rc::clone(&events),
            frame: 0,
        }));
        runtime.register(Box::new(scripts));
        runtime.register(Box::new(Recorder(Rc::clone(&requests))));
        Self {
            runtime,
            scene: Scene::empty(),
            input: Input::default(),
            log: Vec::new(),
            events,
            requests,
            root,
        }
    }

    fn add(&mut self, name: &str, script: serde_json::Value) -> u32 {
        let id = self.scene.entities.len() as u32 + 1;
        let mut entity = Entity {
            id,
            name: name.into(),
            ..Default::default()
        };
        if !script.is_null() {
            entity.components.insert(SCRIPT.into(), script);
        }
        self.scene.entities.push(entity);
        id
    }

    fn world(&mut self) -> (Geometry, Camera) {
        (Geometry::new(), Camera::default())
    }

    fn play(&mut self) {
        let (geometry, mut camera) = self.world();
        let world = World {
            scene: &mut self.scene,
            assets: &[],
            geometry: &geometry,
            camera: &mut camera,
            input: &self.input,
        };
        self.runtime.play(world).unwrap();
        self.log.extend(self.runtime.take_log());
    }

    fn step(&mut self, dt: f32) {
        let (geometry, mut camera) = self.world();
        let world = World {
            scene: &mut self.scene,
            assets: &[],
            geometry: &geometry,
            camera: &mut camera,
            input: &self.input,
        };
        self.runtime.update(world, dt);
        self.log.extend(self.runtime.take_log());
    }

    fn stop(&mut self) {
        self.runtime.stop(&mut self.scene);
    }

    fn entity(&self, id: u32) -> &Entity {
        self.scene.entity(id).unwrap()
    }

    fn logged(&self, text: &str) -> bool {
        self.log.iter().any(|line| line.contains(text))
    }
}

fn inline(source: &str) -> serde_json::Value {
    json!({"source": source})
}

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join(SCRIPTS_DIR)).unwrap();
    dir
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(SCRIPTS_DIR).join(name), text).unwrap();
}

#[test]
fn lifecycle_runs_hooks_in_order_with_separate_state_per_instance() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    let source = r#"
        let greeting = "loaded";
        print(greeting);
        fn start() { this.count = 0; log(`start ${this.step}`); }
        fn update(dt) { this.count += this.step; log(`update ${this.count}`); }
        fn stop() { log(`stop ${this.count}`); }
    "#;
    h.add("A", json!({"source": source, "params": {"step": 1}}));
    h.add("B", json!({"source": source, "params": {"step": 10}}));
    h.add(
        "Off",
        json!({"source": "fn start() { log(\"never\"); }", "enabled": false}),
    );
    h.play();
    h.step(0.1);
    h.step(0.1);
    for line in [
        "inline:A: loaded",
        "inline:A: start 1",
        "inline:B: start 10",
        "inline:A: update 2",
        "inline:B: update 20",
    ] {
        assert!(h.logged(line), "missing {line:?} in {:?}", h.log);
    }
    assert!(!h.logged("never"));
    h.stop();
    // stop() output is shown when Play next starts.
    h.log.clear();
    h.play();
    assert!(h.logged("[last play] inline:A: stop 2"), "{:?}", h.log);
    assert!(h.logged("[last play] inline:B: stop 20"), "{:?}", h.log);
}

#[test]
fn removing_a_script_while_playing_calls_stop_and_adding_one_starts_it() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    let id = h.add(
        "A",
        inline("fn start() { log(\"hi\"); } fn stop() { log(\"bye\"); }"),
    );
    h.play();
    h.scene.entities[0].components.remove(SCRIPT);
    h.step(0.1);
    assert!(h.logged("inline:A: bye"));
    h.log.clear();
    h.scene.entities[0]
        .components
        .insert(SCRIPT.into(), inline("fn start() { log(\"again\"); }"));
    h.step(0.1);
    assert!(h.logged("inline:A: again"), "{:?}", h.log);
    assert_eq!(h.entity(id).name, "A");
}

#[test]
fn scripts_move_entities_find_others_and_edit_components() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    let mover = h.add(
        "Mover",
        inline(
            r#"
            fn update(dt) {
                set_position(position() + vec3(0, 1, 0) * dt);
                set_rotation(vec3(0.0, 90.0, 0.0));
                let other = find("Target");
                set_position(other, vec3(1, 2, 3));
                set_scale(other, scale(other) * 2);
                let spin = get_component(other, "rotator");
                spin.degrees_per_second = 10;
                set_component(other, "rotator", spin);
                this.missing = find("Nobody");
                this.lerped = lerp(0, 10, 0.25);
                this.clamped = clamp(15, 0, 10);
                this.dot = dot(vec3(1, 0, 0), vec3(2, 3, 4));
            }
        "#,
        ),
    );
    let target = h.add("Target", serde_json::Value::Null);
    h.scene.entities[1].components.insert(
        "rotator".into(),
        json!({"axis": [0.0, 1.0, 0.0], "degrees_per_second": 45.0}),
    );
    h.play();
    h.step(0.1);
    h.step(0.1);
    assert!(h.log.is_empty(), "{:?}", h.log);
    let mover = h.entity(mover).transform;
    assert!((mover.position.y - 0.2).abs() < 1e-5, "{}", mover.position);
    assert_eq!(mover.rotation, Vec3::new(0.0, 90.0, 0.0));
    let target = h.entity(target);
    assert_eq!(target.transform.position, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(target.transform.scale, Vec3::splat(4.0));
    assert_eq!(
        target.components["rotator"]["degrees_per_second"],
        json!(10)
    );
}

#[test]
fn invalid_component_writes_are_rejected_with_the_line() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add(
        "Bad",
        inline("fn update(dt) {\n    set_component(\"rotator\", #{ axis: [0, 0, 0] });\n}"),
    );
    h.play();
    h.step(0.1);
    assert!(
        h.logged("inline:Bad:2: error: ") && h.logged("invalid rotator"),
        "{:?}",
        h.log
    );
    assert!(!h.entity(1).components.contains_key("rotator"));
}

#[test]
fn input_time_events_and_requests_reach_the_engine() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add(
        "Player",
        inline(
            r#"
            fn update(dt) {
                if key_pressed("Space") { apply_impulse(vec3(0, 5, 0)); }
                if key_held("w") { play_sound("step", 0.5); }
                this.axis = axis("a", "d");
                if this.axis != 0.0 { emit("moved", #{ axis: this.axis, t: time() }); }
                play_animation("walk", 0.3);
                request("custom_thing", [1, 2]);
            }
        "#,
        ),
    );
    h.play();
    h.input.pressed.insert("space".into());
    h.input.held.extend(["w".to_owned(), "d".to_owned()]);
    h.step(0.05);
    let requests = h.requests.borrow().clone();
    assert!(requests.contains(&Request::ApplyImpulse {
        entity: 1,
        impulse: Vec3::new(0.0, 5.0, 0.0)
    }));
    assert!(requests.contains(&Request::PlaySound {
        entity: Some(1),
        clip: "step".into(),
        volume: 0.5
    }));
    assert!(requests.contains(&Request::PlayAnimation {
        entity: 1,
        clip: "walk".into(),
        blend_seconds: 0.3
    }));
    assert!(requests.contains(&Request::Custom {
        name: "custom_thing".into(),
        entity: Some(1),
        data: json!([1, 2])
    }));
    // The emitted event is visible to systems in the next frame.
    h.input = Input::default();
    let seen = Rc::new(RefCell::new(Vec::new()));
    struct Watch(Rc<RefCell<Vec<Event>>>);
    impl System for Watch {
        fn name(&self) -> &'static str {
            "Watch"
        }
        fn start(&mut self, _: &mut Frame<'_>) -> Result<(), String> {
            Ok(())
        }
        fn update(&mut self, frame: &mut Frame<'_>) {
            self.0.borrow_mut().extend(frame.events.iter().cloned());
        }
    }
    h.runtime.register(Box::new(Watch(Rc::clone(&seen))));
    h.step(0.05);
    let seen = seen.borrow();
    let Some(Event::Custom { name, entity, data }) = seen.first() else {
        panic!("{seen:?}");
    };
    assert_eq!((name.as_str(), *entity), ("moved", Some(1)));
    assert_eq!(data["axis"], json!(1.0));
    assert!((data["t"].as_f64().unwrap() - 0.05).abs() < 1e-6);
}

#[test]
fn on_event_sees_each_event_exactly_once() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add(
        "Counter",
        inline(
            r#"
            fn start() { this.seen = []; emit("from_start"); }
            fn on_event(event) {
                this.seen.push(if event.type == "custom" { event.name } else { event.type });
            }
            fn update(dt) { log(`${this.seen}`); }
        "#,
        ),
    );
    // Two identical triggers in frame 2, another in frame 3.
    let enter = Event::TriggerEntered {
        trigger: 1,
        other: 9,
    };
    h.events
        .borrow_mut()
        .extend([(2, enter.clone()), (2, enter.clone()), (3, enter)]);
    h.play();
    for _ in 0..5 {
        h.step(0.1);
    }
    let last = h.log.last().unwrap();
    assert_eq!(
        last,
        "inline:Counter: [\"from_start\", \"trigger_entered\", \"trigger_entered\", \"trigger_entered\"]"
    );
}

#[test]
fn an_infinite_loop_is_stopped_with_an_error_and_not_rerun() {
    let dir = project();
    let limits = Limits {
        time: Duration::from_secs(30),
        ..Limits::default()
    };
    let mut h = Harness::new(dir.path(), limits);
    h.add(
        "Spinner",
        inline("fn update(dt) {\n    loop {\n        this.x = 1;\n    }\n}"),
    );
    h.add(
        "Fine",
        inline("fn update(dt) { set_position(vec3(1, 1, 1)); }"),
    );
    h.play();
    let begun = Instant::now();
    h.step(0.1);
    assert!(begun.elapsed() < Duration::from_secs(20));
    assert!(
        h.logged("inline:Spinner:3: error: stopped after 250000 operations"),
        "{:?}",
        h.log
    );
    // Other scripts keep running; the broken one isn't retried every frame.
    assert_eq!(h.entity(2).transform.position, Vec3::ONE);
    h.log.clear();
    h.step(0.1);
    assert!(h.log.is_empty(), "{:?}", h.log);
}

#[test]
fn the_time_limit_stops_slow_calls() {
    let dir = project();
    let limits = Limits {
        operations: u64::MAX / 2,
        time: Duration::from_millis(30),
        ..Limits::default()
    };
    let mut h = Harness::new(dir.path(), limits);
    h.add("Slow", inline("fn update(dt) { while true { } }"));
    h.play();
    h.step(0.1);
    assert!(h.logged("more than 30 ms"), "{:?}", h.log);
}

#[test]
fn sandbox_limits_cover_recursion_strings_arrays_and_maps() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add(
        "Deep",
        inline("fn down(n) { down(n + 1) } fn start() { down(0); }"),
    );
    h.add(
        "String",
        inline("fn start() { let s = \"xx\"; loop { s += s; } }"),
    );
    h.add(
        "Array",
        inline("fn start() { let a = []; loop { a.push(1); } }"),
    );
    h.add(
        "Map",
        inline("fn start() { let m = #{}; let i = 0; loop { m[`k${i}`] = i; i += 1; } }"),
    );
    h.play();
    let errors: Vec<_> = h.log.iter().filter(|l| l.contains(": error: ")).collect();
    assert_eq!(errors.len(), 4, "{:?}", h.log);
    assert!(
        h.logged("inline:Deep") && h.logged("Stack overflow"),
        "{:?}",
        h.log
    );
    for (name, what) in [
        ("String", "string"),
        ("Array", "array"),
        ("Map", "object map"),
    ] {
        assert!(
            h.log
                .iter()
                .any(|l| l.starts_with(&format!("inline:{name}"))
                    && l.to_lowercase().contains(&format!("{what} too large")))
                || h.log
                    .iter()
                    .any(|l| l.starts_with(&format!("inline:{name}")) && l.contains("too large")),
            "{name}: {:?}",
            h.log
        );
    }
}

#[test]
fn imports_only_resolve_inside_the_scripts_folder() {
    let dir = project();
    write(dir.path(), "util.rhai", "fn twice(x) { x * 2 }");
    std::fs::write(dir.path().join("secret.rhai"), "fn leak() { 42 }").unwrap();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add(
        "Good",
        inline("fn start() { import \"util\" as util; log(`${util::twice(21)}`); }"),
    );
    h.add("Up", inline("fn start() { import \"../secret\" as s; }"));
    let absolute = dir.path().join("secret.rhai");
    h.add(
        "Absolute",
        inline(&format!(
            "fn start() {{ import {:?} as s; }}",
            absolute.display().to_string()
        )),
    );
    h.add("Eval", inline("fn start() { eval(\"1\"); }"));
    h.add("Files", inline("fn start() { open_file(\"C:/x.txt\"); }"));
    h.play();
    assert!(h.logged("inline:Good: 42"), "{:?}", h.log);
    for name in ["Up", "Absolute"] {
        assert!(
            h.log
                .iter()
                .any(|l| l.starts_with(&format!("inline:{name}:"))
                    && l.contains("imports are limited to the project's scripts folder")),
            "{name}: {:?}",
            h.log
        );
    }
    assert!(
        h.log
            .iter()
            .any(|l| l.starts_with("inline:Eval:1: error:") && l.contains("eval")),
        "{:?}",
        h.log
    );
    assert!(
        h.log
            .iter()
            .any(|l| l.starts_with("inline:Files:1: error:") && l.contains("open_file")),
        "{:?}",
        h.log
    );
}

#[test]
fn script_paths_cannot_leave_the_project() {
    for path in [
        "../outside.rhai",
        "C:/outside.rhai",
        "/etc/x.rhai",
        "scripts/x.txt",
    ] {
        let data = json!({"path": path});
        assert!(
            (COMPONENTS[0].validate)(&data).is_err(),
            "{path} was accepted"
        );
    }
    assert!((COMPONENTS[0].validate)(&json!({"path": "scripts/door.rhai"})).is_ok());
    assert!((COMPONENTS[0].validate)(&json!({"source": ""})).is_err());
}

#[test]
fn hot_reload_swaps_code_keeps_state_and_survives_broken_edits() {
    let dir = project();
    let v1 = "fn start() { this.count = 0; }\nfn update(dt) { this.count += 1; set_position(vec3(1, this.count, 0)); }";
    write(dir.path(), "mover.rhai", v1);
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add("Mover", json!({"path": "scripts/mover.rhai"}));
    h.play();
    h.step(0.1);
    h.step(0.1);
    assert_eq!(h.entity(1).transform.position, Vec3::new(1.0, 2.0, 0.0));

    let v2 = "fn start() { this.count = 100; }\nfn update(dt) { this.count += 1; set_position(vec3(2, this.count, 0)); }\nfn on_reload() { log(\"hello again\"); }";
    write(dir.path(), "mover.rhai", v2);
    h.step(0.1);
    assert!(h.logged("scripts/mover.rhai: reloaded"), "{:?}", h.log);
    assert!(h.logged("scripts/mover.rhai: hello again"));
    // New code, old state: start() is not re-run.
    assert_eq!(h.entity(1).transform.position, Vec3::new(2.0, 3.0, 0.0));

    // A broken edit is reported with its line and the last good code keeps running.
    h.log.clear();
    write(
        dir.path(),
        "mover.rhai",
        "fn update(dt) {\n    this.count += 1;\n    let = 5;\n}",
    );
    h.step(0.1);
    assert!(h.logged("scripts/mover.rhai:3: error:"), "{:?}", h.log);
    h.step(0.1);
    assert_eq!(h.entity(1).transform.position, Vec3::new(2.0, 5.0, 0.0));

    // Fixing it resumes with the state intact.
    write(
        dir.path(),
        "mover.rhai",
        "fn update(dt) { this.count += 1; set_position(vec3(3, this.count, 0)); }",
    );
    h.step(0.1);
    assert_eq!(h.entity(1).transform.position, Vec3::new(3.0, 6.0, 0.0));
}

#[test]
fn editing_an_imported_module_reloads_its_users() {
    let dir = project();
    write(dir.path(), "numbers.rhai", "fn value() { 1 }");
    write(
        dir.path(),
        "user.rhai",
        "fn update(dt) { import \"numbers\" as n; set_position(vec3(n::value(), 0, 0)); }",
    );
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add("User", json!({"path": "scripts/user.rhai"}));
    h.play();
    h.step(0.1);
    assert_eq!(h.entity(1).transform.position.x, 1.0);
    write(dir.path(), "numbers.rhai", "fn value() { 7 }");
    h.step(0.1);
    assert_eq!(h.entity(1).transform.position.x, 7.0, "{:?}", h.log);
}

#[test]
fn errors_report_the_file_and_line() {
    let dir = project();
    write(
        dir.path(),
        "broken.rhai",
        "fn start() {\n    let a = 1;\n    let b = a + missing_function();\n}\n",
    );
    write(
        dir.path(),
        "typo.rhai",
        "fn update(dt) {\n\n    let x = ;\n}\n",
    );
    write(
        dir.path(),
        "lib.rhai",
        "fn explode() {\n    throw \"boom\";\n}",
    );
    write(
        dir.path(),
        "caller.rhai",
        "fn start() {\n    import \"lib\" as lib;\n    lib::explode();\n}",
    );
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add("Broken", json!({"path": "scripts/broken.rhai"}));
    h.add("Typo", json!({"path": "scripts/typo.rhai"}));
    h.add("Caller", json!({"path": "scripts/caller.rhai"}));
    h.add("Missing", json!({"path": "scripts/nope.rhai"}));
    h.play();
    let line = |prefix: &str| {
        h.log
            .iter()
            .find(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix:?} in {:?}", h.log))
            .clone()
    };
    assert!(line("scripts/broken.rhai:3: error:").contains("missing_function"));
    assert!(line("scripts/broken.rhai:3: error:").ends_with("[on Broken]"));
    line("scripts/typo.rhai:3: error:");
    assert!(line("scripts/lib.rhai:2: error:").contains("boom"));
    assert!(line("scripts/nope.rhai: error:").contains("not found"));
    let parsed = Diagnostic::from_log(&line("scripts/typo.rhai:3")).unwrap();
    assert_eq!(
        (parsed.source.as_str(), parsed.line),
        ("scripts/typo.rhai", Some(3))
    );
}

/// The example scripts in assets/scripts, run against the real files.
mod examples {
    use super::*;

    fn harness() -> Harness {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
        Harness::new(&root, Limits::default())
    }

    #[test]
    fn door_opens_while_its_trigger_is_occupied() {
        let mut h = harness();
        let door = h.add(
            "Door",
            json!({"path": "scripts/door.rhai", "params": {"trigger": "Door trigger", "offset": [0, 2, 0], "speed": 2.0}}),
        );
        let trigger = h.add("Door trigger", serde_json::Value::Null);
        h.events.borrow_mut().extend([
            (2, Event::TriggerEntered { trigger, other: 99 }),
            (10, Event::TriggerExited { trigger, other: 99 }),
        ]);
        h.play();
        h.step(0.1);
        assert_eq!(h.entity(door).transform.position, Vec3::ZERO);
        for _ in 0..7 {
            h.step(0.1);
        }
        // Fully open after 0.5 s at speed 2.
        assert!(
            (h.entity(door).transform.position.y - 2.0).abs() < 1e-4,
            "{:?}",
            h.log
        );
        assert!(h.logged("scripts/door.rhai: door opening"));
        assert!(h.requests.borrow().contains(&Request::PlaySound {
            entity: Some(door),
            clip: "door_open".into(),
            volume: 1.0
        }));
        for _ in 0..8 {
            h.step(0.1);
        }
        assert!(h.entity(door).transform.position.y.abs() < 1e-4);
        assert!(!h.log.iter().any(|l| l.contains("error")), "{:?}", h.log);
    }

    #[test]
    fn pickup_bobs_spins_and_is_collected() {
        let mut h = harness();
        let pickup = h.add(
            "Gem",
            json!({"path": "scripts/bob_pickup.rhai", "params": {"height": 0.5}}),
        );
        h.scene.entities[0].transform.position = Vec3::new(0.0, 1.0, 0.0);
        h.events.borrow_mut().push((
            20,
            Event::TriggerEntered {
                trigger: pickup,
                other: 5,
            },
        ));
        h.play();
        let mut heights = Vec::new();
        for _ in 0..16 {
            h.step(0.1);
            heights.push(h.entity(pickup).transform.position.y);
        }
        let (low, high) = heights
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &y| (lo.min(y), hi.max(y)));
        assert!(low < 0.6 && high > 1.4, "{heights:?}");
        assert!(h.entity(pickup).transform.rotation.y > 0.0);
        for _ in 0..6 {
            h.step(0.1);
        }
        assert!(h.entity(pickup).hidden);
        assert!(h.requests.borrow().contains(&Request::PlaySound {
            entity: Some(pickup),
            clip: "pickup".into(),
            volume: 1.0
        }));
        assert!(!h.log.iter().any(|l| l.contains("error")), "{:?}", h.log);
    }

    #[test]
    fn light_toggles_on_its_key() {
        let mut h = harness();
        let lamp = h.add("Lamp", json!({"path": "scripts/light_toggle.rhai"}));
        h.scene.entities[0].material.color = [1.0, 0.8, 0.4];
        h.scene.entities[0]
            .components
            .insert("light".into(), json!({"enabled": true, "intensity": 3.0}));
        h.play();
        h.step(0.1);
        assert_eq!(h.entity(lamp).material.color, [1.0, 0.8, 0.4]);
        h.input.pressed.insert("l".into());
        h.step(0.1);
        h.input = Input::default();
        h.step(0.1);
        let dim = h.entity(lamp).material.color;
        assert!((dim[0] - 0.15).abs() < 1e-5, "{dim:?} {:?}", h.log);
        assert_eq!(h.entity(lamp).components["light"]["enabled"], json!(false));
        assert_eq!(h.entity(lamp).components["light"]["intensity"], json!(3.0));
        h.input.pressed.insert("l".into());
        h.step(0.1);
        assert_eq!(h.entity(lamp).material.color, [1.0, 0.8, 0.4]);
        assert!(!h.log.iter().any(|l| l.contains("error")), "{:?}", h.log);
    }
}

#[test]
fn project_root_prefers_the_scene_folder() {
    let root = project_root(Some(Path::new("C:/games/level/main.fw3d")));
    assert_eq!(root, Path::new("C:/games/level"));
    let _ = Harness::new(&root, Limits::default()).root.scripts_dir();
}

#[test]
fn shared_nested_imports_reload_without_repeating_initialization_each_frame() {
    let dir = project();
    write(dir.path(), "inner.rhai", "fn value() { 1 }");
    write(
        dir.path(),
        "outer.rhai",
        r#"import "inner" as i; fn value() { i::value() }"#,
    );
    let mut h = Harness::new(dir.path(), Limits::default());
    for name in ["A", "B"] {
        h.add(
            name,
            inline(
                r#"
            import "outer" as o;
            log("loaded");
            fn update(dt) { set_position(vec3(o::value(), 0, 0)); }
        "#,
            ),
        );
    }
    h.play();
    h.step(0.1);
    h.step(0.1);
    assert_eq!(h.log.len(), 2, "{:?}", h.log);
    for id in [1, 2] {
        assert_eq!(h.entity(id).transform.position.x, 1.0);
    }
    write(dir.path(), "inner.rhai", "fn value() { 42 }");
    h.step(0.1);
    for id in [1, 2] {
        assert_eq!(h.entity(id).transform.position.x, 42.0, "{:?}", h.log);
    }
}

#[test]
fn circular_imports_stop_at_the_module_budget() {
    let dir = project();
    write(dir.path(), "cycle.rhai", r#"import "cycle" as c;"#);
    let mut h = Harness::new(
        dir.path(),
        Limits {
            modules: 3,
            ..Default::default()
        },
    );
    h.add("Cycle", inline(r#"import "cycle" as c;"#));
    h.play();
    assert!(h.logged("scripts/cycle.rhai:1: error:"), "{:?}", h.log);
}

#[test]
fn editor_checks_syntax_without_running_code() {
    let checker = engine::checker();
    assert!(checker.compile("loop {}").is_ok());
    let error = checker.compile("fn start() {\n let x = ; }").unwrap_err();
    assert_eq!(Diagnostic::parse(&error, "inline").line, Some(2));
    let ctx = egui::Context::default();
    let mut source = INLINE_TEMPLATE.to_string();
    let _ = ctx.run(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            assert!(!script_editor_ui(
                ui,
                "inline",
                &mut source,
                &["inline:2: error: test".into()]
            ));
        });
    });
    assert_eq!(source, INLINE_TEMPLATE);
}

#[test]
fn inline_edit_survives_history_and_scene_storage() {
    let dir = project();
    let mut h = Harness::new(dir.path(), Limits::default());
    h.add("Editor", script_default());
    let mut history = crate::history::History::default();
    history.record("Edit script", None, h.scene.clone(), Instant::now());
    let source = r#"fn start() { log("restored"); }"#;
    h.scene.entities[0].components.get_mut(SCRIPT).unwrap()["source"] = json!(source);
    history.undo(&mut h.scene).unwrap();
    assert_eq!(h.entity(1).components[SCRIPT]["source"], INLINE_TEMPLATE);
    history.redo(&mut h.scene).unwrap();
    let path = dir.path().join("test.fw3d");
    crate::storage::save(&path, &h.scene, &[]).unwrap();
    h.scene = crate::storage::load(&path).unwrap().0;
    assert_eq!(h.entity(1).components[SCRIPT]["source"], source);
    h.play();
    assert!(h.logged("inline:Editor: restored"), "{:?}", h.log);
}
