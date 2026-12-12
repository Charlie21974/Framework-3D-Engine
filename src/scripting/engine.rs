//! The sandboxed Rhai engine: resource limits, a runaway guard, an `import` resolver that
//! only reads the project's scripts folder, and error formatting with file:line.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::PathBuf,
    rc::Rc,
    time::{Duration, Instant},
};

use rhai::{
    Dynamic, Engine, EvalAltResult, Module, ModuleResolver, ParseError, Position, Scope, Shared,
};

type SharedModule = Shared<Module>;

use super::{ScriptRoot, read_source, resolve_inside};

/// Resource limits for untrusted scripts.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Operations per call of a script function (or per load of top-level code).
    pub operations: u64,
    /// Wall-clock time per call, a backstop for slow native work.
    pub time: Duration,
    pub call_levels: usize,
    pub expression_depth: usize,
    pub function_expression_depth: usize,
    pub string_bytes: usize,
    pub array_items: usize,
    pub map_items: usize,
    pub modules: usize,
    pub variables: usize,
    pub functions: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            operations: 250_000,
            time: Duration::from_millis(200),
            call_levels: 32,
            expression_depth: 64,
            function_expression_depth: 32,
            string_bytes: 64 * 1024,
            array_items: 512,
            map_items: 512,
            modules: 16,
            variables: 512,
            functions: 256,
        }
    }
}

/// Apply the limits and remove language features scripts must not use.
pub fn sandbox(engine: &mut Engine, limits: &Limits) {
    engine
        .set_max_operations(limits.operations)
        .set_max_call_levels(limits.call_levels)
        .set_max_expr_depths(limits.expression_depth, limits.function_expression_depth)
        .set_max_string_size(limits.string_bytes)
        .set_max_array_size(limits.array_items)
        .set_max_map_size(limits.map_items)
        .set_max_modules(limits.modules)
        .set_max_variables(limits.variables)
        .set_max_functions(limits.functions)
        .set_strict_variables(true);
    // `eval` would run code the compile-time checks never saw.
    engine.disable_symbol("eval");
    // Without this, Engine::new() would resolve imports from anywhere on disk.
    engine.set_module_resolver(rhai::module_resolvers::DummyModuleResolver::new());
}

/// An engine for checking syntax only, as the script editor does.
pub fn checker() -> Engine {
    let mut engine = Engine::new();
    sandbox(&mut engine, &Limits::default());
    super::api::declare(&mut engine);
    engine
}

/// Stops a call that runs longer than its time budget.
#[derive(Clone, Default)]
pub struct Deadline {
    end: Rc<Cell<Option<Instant>>>,
    line: Rc<Cell<Option<usize>>>,
}

impl Deadline {
    pub fn arm(&self, budget: Duration) {
        self.line.set(None);
        self.end.set(Some(Instant::now() + budget));
    }

    pub fn disarm(&self) {
        self.end.set(None);
    }

    pub fn last_line(&self) -> Option<usize> {
        self.line.get()
    }

    pub fn install(&self, engine: &mut Engine) {
        // Rhai replaces system error positions with the native caller position
        // (none) when unwinding a hook. Remember the last executed line.
        let line = self.line.clone();
        let max_map = engine.max_map_size();
        #[allow(deprecated)] // Rhai marks its debugger API as volatile.
        engine.register_debugger(
            |_, debugger| debugger,
            move |ctx, event, node, _, pos| {
                // Indexed assignment checks the value, not the containing map in Rhai 1.27.
                // Check live maps at statement boundaries without cloning their contents.
                if matches!(node, rhai::ASTNode::Stmt(_))
                    && max_map > 0
                    && ctx
                        .scope()
                        .iter_raw()
                        .map(|(_, _, v)| v)
                        .chain(ctx.this_ptr())
                        .any(|v| {
                            v.is_map()
                                && v.read_lock::<rhai::Map>()
                                    .is_some_and(|m| m.len() > max_map)
                        })
                {
                    return Err(Box::new(EvalAltResult::ErrorDataTooLarge(
                        "Object map".into(),
                        pos,
                    )));
                }
                if matches!(
                    event,
                    rhai::debugger::DebuggerEvent::Step | rhai::debugger::DebuggerEvent::Start
                ) && pos.line().is_some()
                {
                    line.set(pos.line());
                }
                Ok(rhai::debugger::DebuggerCommand::StepInto)
            },
        );
        let deadline = self.clone();
        engine.on_progress(move |operations| {
            if operations % 512 != 0 {
                return None;
            }
            match deadline.end.get() {
                Some(end) if Instant::now() > end => Some(Dynamic::from("time limit")),
                _ => None,
            }
        });
    }
}

struct CachedModule {
    module: SharedModule,
    dependencies: Vec<PathBuf>,
}

/// Loaded modules by file, and the files resolved since the last [`ModuleCache::take_touched`].
#[derive(Clone, Default)]
pub struct ModuleCache {
    modules: Rc<RefCell<HashMap<PathBuf, CachedModule>>>,
    touched: Rc<RefCell<Vec<PathBuf>>>,
}

impl ModuleCache {
    pub fn take_touched(&self) -> Vec<PathBuf> {
        std::mem::take(&mut self.touched.borrow_mut())
    }

    pub fn forget(&self, file: &PathBuf) {
        self.modules
            .borrow_mut()
            .retain(|path, entry| path != file && !entry.dependencies.contains(file));
    }

    pub fn clear(&self) {
        self.modules.borrow_mut().clear();
        self.touched.borrow_mut().clear();
    }
}

/// Resolves `import "name"` to `<project>/scripts/name.rhai` and nothing else.
pub struct ScriptsResolver {
    pub root: ScriptRoot,
    pub cache: ModuleCache,
}

impl ModuleResolver for ScriptsResolver {
    fn resolve(
        &self,
        engine: &Engine,
        _source: Option<&str>,
        path: &str,
        pos: Position,
    ) -> Result<SharedModule, Box<EvalAltResult>> {
        let relative = if path.ends_with(".rhai") {
            path.to_owned()
        } else {
            format!("{path}.rhai")
        };
        let forbidden = |reason: String| {
            Box::new(EvalAltResult::ErrorRuntime(
                format!("{path} ({reason}; imports are limited to the project's scripts folder)")
                    .into(),
                pos,
            ))
        };
        let scripts = self.root.scripts_dir();
        let file = resolve_inside(&scripts, &relative).map_err(forbidden)?;
        if !self
            .root
            .get()
            .canonicalize()
            .is_ok_and(|base| file.starts_with(base))
        {
            return Err(forbidden("outside the project".into()));
        }
        // Each nested module evaluation starts a fresh Rhai operation counter.
        // Bound the entire chain, including circular imports, before descending.
        let count = self.cache.touched.borrow().len();
        if count >= engine.max_modules() {
            return Err(Box::new(EvalAltResult::ErrorTooManyModules(pos)));
        }
        self.cache.touched.borrow_mut().push(file.clone());
        if let Some(entry) = self.cache.modules.borrow().get(&file) {
            if count + 1 + entry.dependencies.len() > engine.max_modules() {
                return Err(Box::new(EvalAltResult::ErrorTooManyModules(pos)));
            }
            self.cache
                .touched
                .borrow_mut()
                .extend_from_slice(&entry.dependencies);
            return Ok(entry.module.clone());
        }
        let label = format!("{}/{}", super::SCRIPTS_DIR, relative.replace('\\', "/"));
        let in_module = |error: Box<EvalAltResult>| {
            Box::new(EvalAltResult::ErrorInModule(label.clone(), error, pos))
        };
        let text = read_source(&file, &label).map_err(|error| in_module(error.into()))?;
        let mut ast = engine
            .compile(&text)
            .map_err(|error| in_module(error.into()))?;
        ast.set_source(label.as_str());
        let module: SharedModule = Module::eval_ast_as_new(Scope::new(), &ast, engine)
            .map_err(in_module)?
            .into();
        let dependencies = self.cache.touched.borrow()[count + 1..].to_vec();
        self.cache.modules.borrow_mut().insert(
            file,
            CachedModule {
                module: module.clone(),
                dependencies,
            },
        );
        Ok(module)
    }
}

/// Display adds ` (line N, position M)`; the line is reported separately.
fn strip_position(text: &str) -> String {
    match text.rfind(" (line ") {
        Some(index) if text.ends_with(')') => text[..index].to_owned(),
        _ => text.to_owned(),
    }
}

/// A script problem located in a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Project-relative file, or an "inline:" label.
    pub source: String,
    pub line: Option<usize>,
    pub message: String,
}

impl Diagnostic {
    pub fn parse(error: &ParseError, source: &str) -> Self {
        Self {
            source: source.into(),
            line: error.position().line(),
            message: error.err_type().to_string(),
        }
    }

    /// The innermost error, with the file and line where it happened.
    pub fn runtime(error: &EvalAltResult, source: &str, limits: &Limits) -> Self {
        let mut source = source.to_owned();
        let mut current = error;
        let mut line = current.position().line();
        loop {
            match current {
                EvalAltResult::ErrorInFunctionCall(_, module, inner, _) => {
                    if !module.is_empty() {
                        source.clone_from(module);
                    }
                    current = inner;
                }
                EvalAltResult::ErrorInModule(module, inner, _) => {
                    source.clone_from(module);
                    current = inner;
                }
                _ => break,
            }
            line = current.position().line().or(line);
        }
        let message = match current {
            EvalAltResult::ErrorTooManyOperations(_) => format!(
                "stopped after {} operations in one call (an infinite loop?)",
                limits.operations
            ),
            EvalAltResult::ErrorTerminated(..) => format!(
                "stopped after running for more than {} ms in one call",
                limits.time.as_millis()
            ),
            EvalAltResult::ErrorParsing(error, _) => error.to_string(),
            other => strip_position(&other.to_string()),
        };
        Self {
            source,
            line,
            message,
        }
    }

    /// "scripts/door.rhai:12: error: message". The script editor parses this format.
    pub fn render(&self) -> String {
        match self.line {
            Some(line) => format!("{}:{line}: error: {}", self.source, self.message),
            None => format!("{}: error: {}", self.source, self.message),
        }
    }

    /// The inverse of [`Diagnostic::render`].
    pub fn from_log(text: &str) -> Option<Self> {
        let (location, message) = text.split_once(": error: ")?;
        let (source, line) = match location.rsplit_once(':') {
            Some((source, line)) if line.parse::<usize>().is_ok() => {
                (source, line.parse::<usize>().ok())
            }
            _ => (location, None),
        };
        Some(Self {
            source: source.into(),
            line,
            message: message.into(),
        })
    }
}
