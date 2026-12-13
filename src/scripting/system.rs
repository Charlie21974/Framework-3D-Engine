//! The play-mode system that runs script components.

use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    path::PathBuf,
    rc::Rc,
    time::{Duration, Instant, SystemTime},
};

use rhai::{AST, Dynamic, Engine, FLOAT, FnPtr, FuncArgs, Map, Module, Scope};
use serde_json::Value;

use super::{
    SCRIPT, Script, ScriptRoot,
    api::{self, Host, SharedHost},
    engine::{Deadline, Diagnostic, Limits, ModuleCache, ScriptsResolver, sandbox},
    read_source, resolve_inside,
};
use crate::{
    runtime::{Field, Frame, System, Variables},
    scene::Scene,
};

/// How often script files are checked for changes while playing.
const POLL_INTERVAL: Duration = Duration::from_millis(300);

/// Records where the current frame's events start. Register it before every other system
/// so the script system can deliver each event to `on_event` exactly once.
pub struct FrameStart(Rc<Cell<usize>>);

impl FrameStart {
    pub(crate) fn new(mark: Rc<Cell<usize>>) -> Self {
        Self(mark)
    }
}

impl System for FrameStart {
    fn name(&self) -> &'static str {
        "Script event cursor"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.0.set(frame.events.len());
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        self.0.set(frame.events.len());
    }
}

/// The event cursor and the script system, sharing the project root with the app.
/// Register the cursor first and the script system after the systems that feed it events.
pub fn systems(root: &ScriptRoot) -> (FrameStart, ScriptSystem) {
    let mark = Rc::new(Cell::new(0));
    (
        FrameStart::new(Rc::clone(&mark)),
        ScriptSystem::new(root.clone(), mark, Limits::default()),
    )
}

#[derive(Clone, Copy, Default)]
struct Hooks {
    start: bool,
    update: bool,
    on_event: bool,
    stop: bool,
    on_reload: bool,
}

impl Hooks {
    fn of(ast: &AST) -> Self {
        let mut hooks = Self::default();
        for function in ast.iter_functions() {
            match (function.name, function.params.len()) {
                ("start", 0) => hooks.start = true,
                ("update", 1) => hooks.update = true,
                ("on_event", 1) => hooks.on_event = true,
                ("stop", 0) => hooks.stop = true,
                ("on_reload", 0) => hooks.on_reload = true,
                _ => {}
            }
        }
        hooks
    }
}

/// One running script component.
struct Instance {
    entity: u32,
    config: Script,
    /// "scripts/door.rhai" or "inline:<entity name>".
    label: String,
    /// The script file and the modules it imported, with what they looked like when loaded.
    files: Vec<(PathBuf, Option<(SystemTime, u64)>)>,
    ast: Option<AST>,
    hooks: Hooks,
    /// `this` in every hook; survives hot reloads.
    state: Dynamic,
    started: bool,
    /// Stopped by an error until its source changes.
    failed: bool,
}

fn stamp(path: &PathBuf) -> Option<(SystemTime, u64)> {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.modified().ok()?, metadata.len()))
}

pub struct ScriptSystem {
    payload: RefCell<std::collections::BTreeMap<String, Value>>,
    engine: Engine,
    host: SharedHost,
    root: ScriptRoot,
    cache: ModuleCache,
    deadline: Deadline,
    limits: Limits,
    mark: Rc<Cell<usize>>,
    /// Events of the previous frame already delivered.
    seen: usize,
    instances: Vec<Instance>,
    /// Entities whose script data is invalid, logged once.
    invalid: HashSet<u32>,
    last_poll: Option<Instant>,
    pub(crate) poll_interval: Duration,
    /// Output of stop() hooks when Play ends, shown at the next start.
    pending_log: Vec<String>,
}

impl ScriptSystem {
    pub(crate) fn new(root: ScriptRoot, mark: Rc<Cell<usize>>, limits: Limits) -> Self {
        let host: SharedHost = Rc::new(RefCell::new(None));
        let cache = ModuleCache::default();
        let deadline = Deadline::default();
        let mut engine = Engine::new();
        sandbox(&mut engine, &limits);
        engine.set_module_resolver(ScriptsResolver {
            root: root.clone(),
            cache: cache.clone(),
        });
        deadline.install(&mut engine);
        api::register(&mut engine, &host);
        Self {
            payload: Default::default(),
            engine,
            host,
            root,
            cache,
            deadline,
            limits,
            mark,
            seen: 0,
            instances: Vec::new(),
            invalid: HashSet::new(),
            last_poll: None,
            poll_interval: POLL_INTERVAL,
            pending_log: Vec::new(),
        }
    }

    /// Move the frame's scene into the host so script functions can reach it.
    fn enter(&self, frame: &mut Frame<'_>) {
        let scene = std::mem::replace(frame.scene, Scene::empty());
        let mut host = Host::new(scene, frame.input.clone(), frame.dt, frame.time);
        host.payload = self.payload.take();
        *self.host.borrow_mut() = Some(host);
    }

    fn leave(&self, frame: &mut Frame<'_>) {
        if let Some(host) = self.host.borrow_mut().take() {
            self.payload.replace(host.payload);
            *frame.scene = host.scene;
            frame.events.extend(host.events);
            frame.requests.extend(host.requests);
            frame.log.extend(host.log);
        }
    }

    fn log(&self, message: String) {
        // Every caller runs with a host installed; this is a fallback only.
        match self.host.borrow_mut().as_mut() {
            Some(host) => host.log.push(message),
            None => eprintln!("{message}"),
        }
    }

    /// The enabled script components in scene order.
    fn configs(&mut self) -> Vec<(u32, String, Script)> {
        let mut configs = Vec::new();
        let mut invalid = Vec::new();
        if let Some(host) = self.host.borrow().as_ref() {
            for entity in &host.scene.entities {
                match entity
                    .component::<Script>(SCRIPT)
                    .map(|script| script.and_then(Script::checked))
                {
                    Some(Ok(script)) if script.enabled => {
                        configs.push((entity.id, entity.name.clone(), script));
                    }
                    Some(Err(error)) => invalid.push((entity.id, entity.name.clone(), error)),
                    _ => {}
                }
            }
        }
        for (id, name, error) in invalid {
            if self.invalid.insert(id) {
                self.log(format!("Script on {name} is ignored: {error}"));
            }
        }
        configs
    }

    /// Bring the instances in line with the scene's script components.
    fn sync(&mut self) {
        let configs = self.configs();
        let mut old = std::mem::take(&mut self.instances);
        for (entity, name, config) in configs {
            let instance = match old.iter().position(|i| i.entity == entity) {
                Some(index) => {
                    let mut instance = old.swap_remove(index);
                    if instance.config.params != config.params {
                        apply_params(&mut instance.state, &instance.config.params, &config.params);
                    }
                    if instance.config.path != config.path
                        || instance.config.source != config.source
                    {
                        instance.config = config;
                        instance.label = label(&instance.config, &name);
                        self.reload(&mut instance);
                    } else {
                        instance.config = config;
                    }
                    instance
                }
                None => {
                    let mut instance = Instance {
                        entity,
                        label: label(&config, &name),
                        config,
                        files: Vec::new(),
                        ast: None,
                        hooks: Hooks::default(),
                        state: Dynamic::from_map(Map::new()),
                        started: false,
                        failed: false,
                    };
                    apply_params(
                        &mut instance.state,
                        &Default::default(),
                        &instance.config.params,
                    );
                    self.reload(&mut instance);
                    instance
                }
            };
            self.instances.push(instance);
        }
        // Removed, disabled, or their entity is gone.
        for mut instance in old {
            self.call_stop(&mut instance);
        }
    }

    /// Compile and run top-level code. On success the new code replaces the old and the
    /// state is kept; on failure the previous code (if any) keeps running.
    fn reload(&mut self, instance: &mut Instance) {
        let (source, files) = match self.read(instance) {
            Ok(found) => found,
            Err(diagnostic) => {
                self.report(instance, &diagnostic);
                return;
            }
        };
        instance.files = files
            .iter()
            .map(|file| (file.clone(), stamp(file)))
            .collect();
        let mut ast = match self.engine.compile(&source) {
            Ok(ast) => ast,
            Err(error) => {
                self.report(instance, &Diagnostic::parse(&error, &instance.label));
                return;
            }
        };
        ast.set_source(instance.label.as_str());
        // A module captures the imports and constants evaluated at load time.
        self.set_current(instance);
        self.deadline.arm(self.limits.time);
        let result = Module::eval_ast_as_new(Scope::new(), &ast, &self.engine);
        self.deadline.disarm();
        self.track_imports(instance);
        let module = match result {
            Ok(module) => module,
            Err(error) => {
                let mut diagnostic = Diagnostic::runtime(&error, &instance.label, &self.limits);
                diagnostic.line = diagnostic.line.or(self.deadline.last_line());
                self.report(instance, &diagnostic);
                return;
            }
        };
        let reloaded = instance.ast.is_some();
        let ast = AST::new_from_module(module);
        instance.hooks = Hooks::of(&ast);
        instance.ast = Some(ast);
        instance.failed = false;
        if reloaded && instance.started {
            self.log(format!("{}: reloaded", instance.label));
            if instance.hooks.on_reload {
                self.call(instance, "on_reload", ());
            }
        }
    }

    fn read(&self, instance: &Instance) -> Result<(String, Vec<PathBuf>), Diagnostic> {
        if instance.config.path.is_empty() {
            return Ok((instance.config.source.clone(), Vec::new()));
        }
        let failure = |message: String| Diagnostic {
            source: instance.label.clone(),
            line: None,
            message,
        };
        let file = resolve_inside(&self.root.get(), &instance.config.path).map_err(failure)?;
        let text = read_source(&file, &instance.label).map_err(failure)?;
        Ok((text, vec![file]))
    }

    fn track_imports(&self, instance: &mut Instance) {
        for file in self.cache.take_touched() {
            if !instance.files.iter().any(|(known, _)| *known == file) {
                let stamp = stamp(&file);
                instance.files.push((file, stamp));
            }
        }
    }

    fn report(&self, instance: &Instance, diagnostic: &Diagnostic) {
        let name = self
            .host
            .borrow()
            .as_ref()
            .and_then(|host| host.scene.entity(instance.entity).map(|e| e.name.clone()))
            .unwrap_or_default();
        self.log(format!("{} [on {name}]", diagnostic.render()));
    }

    fn set_current(&self, instance: &Instance) {
        if let Some(host) = self.host.borrow_mut().as_mut() {
            host.entity = instance.entity;
            host.label.clone_from(&instance.label);
        }
    }

    /// Call a hook. A failure stops the instance until its source changes.
    fn call(&self, instance: &mut Instance, name: &str, args: impl FuncArgs) -> bool {
        let Some(ast) = instance.ast.as_ref() else {
            return false;
        };
        self.set_current(instance);
        self.deadline.arm(self.limits.time);
        let result = FnPtr::new(name).and_then(|hook| {
            hook.call_as_method::<Dynamic>(&self.engine, ast, &mut instance.state, args)
        });
        self.deadline.disarm();
        self.track_imports(instance);
        match result {
            Ok(_) => true,
            Err(error) => {
                instance.failed = true;
                let mut diagnostic = Diagnostic::runtime(&error, &instance.label, &self.limits);
                diagnostic.line = diagnostic.line.or(self.deadline.last_line());
                self.report(instance, &diagnostic);
                false
            }
        }
    }

    fn call_stop(&self, instance: &mut Instance) {
        if instance.started && !instance.failed && instance.hooks.stop {
            self.call(instance, "stop", ());
        }
        instance.started = false;
    }

    /// Reload instances whose script or imported modules changed on disk.
    fn poll(&mut self) {
        let now = Instant::now();
        if self
            .last_poll
            .is_some_and(|last| now.duration_since(last) < self.poll_interval)
        {
            return;
        }
        self.last_poll = Some(now);
        let mut instances = std::mem::take(&mut self.instances);
        for instance in &mut instances {
            let changed: Vec<PathBuf> = instance
                .files
                .iter()
                .filter(|(file, seen)| stamp(file) != *seen)
                .map(|(file, _)| file.clone())
                .collect();
            if changed.is_empty() {
                continue;
            }
            for file in &changed {
                self.cache.forget(file);
            }
            self.reload(instance);
            // A failed reload keeps the old stamps' successors so it isn't retried every poll.
            for (file, seen) in &mut instance.files {
                if changed.contains(file) {
                    *seen = stamp(file);
                }
            }
        }
        self.instances = instances;
    }

    fn run(&mut self, frame: &mut Frame<'_>, fresh: &[Map]) {
        let dt = FLOAT::from(frame.dt);
        let mut instances = std::mem::take(&mut self.instances);
        for instance in &mut instances {
            if instance.failed || instance.ast.is_none() {
                continue;
            }
            if !instance.started {
                instance.started = true;
                if instance.hooks.start && !self.call(instance, "start", ()) {
                    continue;
                }
            }
            if instance.hooks.on_event {
                for event in fresh {
                    if !self.call(instance, "on_event", (event.clone(),)) {
                        break;
                    }
                }
            }
            if instance.hooks.update && !instance.failed {
                self.call(instance, "update", (dt,));
            }
        }
        self.instances = instances;
    }
}

fn label(config: &Script, entity: &str) -> String {
    if config.path.is_empty() {
        format!("inline:{entity}")
    } else {
        config.path.replace('\\', "/")
    }
}

/// Copy changed parameters into the state map.
fn apply_params(
    state: &mut Dynamic,
    before: &serde_json::Map<String, Value>,
    after: &serde_json::Map<String, Value>,
) {
    let Some(mut map) = state.write_lock::<Map>() else {
        return;
    };
    for key in before.keys().filter(|key| !after.contains_key(*key)) {
        map.remove(key.as_str());
    }
    for (key, value) in after {
        if before.get(key) != Some(value) {
            map.insert(key.as_str().into(), api::to_dynamic(value));
        }
    }
}

impl System for ScriptSystem {
    fn name(&self) -> &'static str {
        "Scripts"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.payload.get_mut().clear();
        self.instances.clear();
        self.invalid.clear();
        self.cache.clear();
        self.last_poll = Some(Instant::now());
        frame.log.append(&mut self.pending_log);
        self.enter(frame);
        self.sync();
        let mut instances = std::mem::take(&mut self.instances);
        for instance in &mut instances {
            if instance.ast.is_some() && !instance.failed {
                instance.started = true;
                if instance.hooks.start {
                    self.call(instance, "start", ());
                }
            }
        }
        self.instances = instances;
        self.seen = frame.events.len().saturating_sub(self.mark.get());
        self.leave(frame);
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        let length = frame.events.len();
        let fresh: Vec<Map> = frame.events[self.seen.min(length)..]
            .iter()
            .map(api::event_map)
            .collect();
        // Next frame, this frame's events start at index 0; we have seen those up to here.
        self.seen = length.saturating_sub(self.mark.get());
        self.enter(frame);
        self.poll();
        self.sync();
        self.run(frame, &fresh);
        self.leave(frame);
    }

    fn save_variables(&self) -> Result<Option<Variables>, String> {
        Ok(Some(Variables {
            payload: self.payload.borrow().clone(),
            scripts: self
                .instances
                .iter()
                .map(|i| Ok((i.entity, encode(&i.state)?)))
                .collect::<Result<_, String>>()?,
        }))
    }
    fn load_variables(&mut self, state: &Variables) -> Result<(), String> {
        if self.instances.len() != state.scripts.len()
            || self
                .instances
                .iter()
                .any(|i| !state.scripts.contains_key(&i.entity))
        {
            return Err("Saved scripts do not match".into());
        }
        for i in &mut self.instances {
            i.state = decode(&state.scripts[&i.entity]);
        }
        self.payload.replace(state.payload.clone());
        self.seen = 0;
        Ok(())
    }
    fn stop(&mut self) {
        // The scene is about to be restored, so stop() sees an empty one; its log output is
        // shown when Play next starts.
        *self.host.borrow_mut() = Some(Host::new(Scene::empty(), Default::default(), 0.0, 0.0));
        let mut instances = std::mem::take(&mut self.instances);
        for instance in &mut instances {
            self.call_stop(instance);
        }
        if let Some(host) = self.host.borrow_mut().take() {
            self.pending_log.extend(
                host.log
                    .into_iter()
                    .map(|line| format!("[last play] {line}")),
            );
        }
        self.cache.clear();
    }
}

fn encode(v: &Dynamic) -> Result<Field, String> {
    if let Some(vec) = v.clone().try_cast::<glam::Vec3>() {
        return Ok(Field::Vector(vec));
    }
    if let Ok(ch) = v.as_char() {
        return Ok(Field::Character(ch));
    }
    if let Some(map) = v.clone().try_cast::<Map>() {
        return Ok(Field::Map(
            map.iter()
                .map(|(k, v)| Ok((k.to_string(), encode(v)?)))
                .collect::<Result<_, String>>()?,
        ));
    }
    if v.is_array() {
        return Ok(Field::Array(
            v.clone()
                .into_array()
                .unwrap_or_default()
                .iter()
                .map(encode)
                .collect::<Result<_, _>>()?,
        ));
    }
    api::to_json(v).map(Field::Scalar)
}
fn decode(field: &Field) -> Dynamic {
    match field {
        Field::Scalar(v) => api::to_dynamic(v),
        Field::Vector(v) => Dynamic::from(*v),
        Field::Character(c) => (*c).into(),
        Field::Array(a) => Dynamic::from_array(a.iter().map(decode).collect()),
        Field::Map(m) => Dynamic::from_map(
            m.iter()
                .map(|(k, v)| (k.as_str().into(), decode(v)))
                .collect(),
        ),
    }
}
