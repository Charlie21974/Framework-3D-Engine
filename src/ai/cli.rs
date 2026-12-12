//! Command-line subcommands for agents and scripts:
//!
//! ```text
//! framework3d tools
//! framework3d tool <name> [--scene FILE] [--input JSON | --input @FILE] [--confirm] [--project DIR] [--live]
//! framework3d mcp [--scene FILE] [--project DIR] [--live]
//! framework3d docs [--project DIR] [--check]
//! ```

use std::{
    io::{self, BufWriter},
    path::{Path, PathBuf},
};

use serde_json::{Value, json};

use super::{Source, bridge, docs, find_root, mcp, registry, security, session::Session};

pub const USAGE: &str = "\
AI tool commands:
  framework3d tools                                   List every tool as JSON
  framework3d tool <name> [--scene FILE] [--input JSON|@FILE] [--confirm] [--project DIR] [--live]
                                                      Run one tool. Headless: load FILE, apply, save it
  framework3d mcp [--scene FILE] [--project DIR] [--live]
                                                      MCP server (JSON-RPC 2.0 over stdio)
  framework3d docs [--project DIR] [--check]          Regenerate docs/ai/tools.md and components.md";

const SUBCOMMANDS: &[&str] = &["tools", "tool", "mcp", "docs"];

struct Options {
    name: Option<String>,
    scene: Option<String>,
    input: Option<String>,
    project: Option<PathBuf>,
    confirm: bool,
    live: bool,
    check: bool,
}

fn parse(args: &mut impl Iterator<Item = String>, positional: bool) -> Result<Options, String> {
    let mut options = Options {
        name: None,
        scene: None,
        input: None,
        project: None,
        confirm: false,
        live: false,
        check: false,
    };
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--scene" => options.scene = Some(value("--scene")?),
            "--input" => options.input = Some(value("--input")?),
            "--project" => options.project = Some(PathBuf::from(value("--project")?)),
            "--confirm" => options.confirm = true,
            "--live" => options.live = true,
            "--check" => options.check = true,
            other if positional && options.name.is_none() && !other.starts_with("--") => {
                options.name = Some(other.to_owned());
            }
            other => return Err(format!("Unknown argument {other}")),
        }
    }
    Ok(options)
}

/// Handle an AI subcommand. Returns None when the arguments are not one, so the editor
/// starts as usual; otherwise the process exit code.
pub fn run(args: impl IntoIterator<Item = String>) -> Option<i32> {
    let mut args = args.into_iter().peekable();
    let command = args.peek()?.clone();
    if !SUBCOMMANDS.contains(&command.as_str()) {
        return None;
    }
    args.next();
    let result = match command.as_str() {
        "tools" => match args.next() {
            Some(extra) => Err(format!("Unknown argument {extra}")),
            None => {
                let list: Vec<Value> = registry().iter().map(|tool| tool.describe()).collect();
                print_json(&Value::Array(list));
                Ok(0)
            }
        },
        "tool" => parse(&mut args, true).and_then(run_tool),
        "mcp" => parse(&mut args, false).and_then(run_mcp),
        "docs" => parse(&mut args, false).and_then(run_docs),
        _ => unreachable!("checked above"),
    };
    Some(result.unwrap_or_else(|error| {
        eprintln!("{}\n\n{USAGE}", security::redact(&error));
        2
    }))
}

fn print_json(value: &Value) {
    println!(
        "{}",
        serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
    );
}

/// A CLI scene path is relative to the current directory.
fn absolute(path: &str) -> Result<PathBuf, String> {
    let path = Path::new(path);
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path))
    }
}

fn project_root(options: &Options) -> Result<PathBuf, String> {
    if let Some(project) = &options.project {
        return project
            .canonicalize()
            .map_err(|error| format!("--project {}: {error}", project.display()));
    }
    // A caller-supplied scene must never redefine the permission boundary.
    let start = std::env::current_dir().map_err(|error| error.to_string())?;
    Ok(find_root(&start))
}

fn read_input(options: &Options) -> Result<Value, String> {
    let mut input = match options.input.as_deref() {
        None => json!({}),
        Some(text) => {
            let text = match text.strip_prefix('@') {
                Some(file) => std::fs::read_to_string(security::confine(
                    &project_root(options)?,
                    &absolute(file)?.to_string_lossy(),
                )?)
                .map_err(|error| format!("--input @{file}: {error}"))?,
                None => text.to_owned(),
            };
            serde_json::from_str(&text).map_err(|error| format!("--input is not JSON: {error}"))?
        }
    };
    if options.confirm {
        match input.as_object_mut() {
            Some(map) => {
                map.insert("confirm".into(), Value::Bool(true));
            }
            None => return Err("--input must be a JSON object".into()),
        }
    }
    Ok(input)
}

fn run_tool(options: Options) -> Result<i32, String> {
    let name = options.name.clone().ok_or("tool needs a tool name")?;
    let input = read_input(&options)?;
    let (outcome, saved) = if options.live {
        (bridge::forward(&name, input, Source::Cli), None)
    } else {
        let root = project_root(&options)?;
        let scene = options.scene.as_deref().map(absolute).transpose()?;
        let scene = scene
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned());
        let mut session = Session::open(&root, scene.as_deref())?;
        let outcome = session.call(&name, input, Source::Cli);
        let saved = if outcome.is_ok() {
            session.save_if_dirty()?
        } else {
            None
        };
        (outcome, saved.map(|path| security::display(&root, &path)))
    };
    let ok = outcome.is_ok();
    let mut report = match outcome {
        Ok(result) => json!({"ok": true, "result": result}),
        Err(error) => json!({"ok": false, "error": error}),
    };
    if let Some(saved) = saved {
        report["saved"] = json!(security::redact(&saved));
    }
    print_json(&report);
    Ok(if ok { 0 } else { 1 })
}

fn run_mcp(options: Options) -> Result<i32, String> {
    let backend = if options.live {
        mcp::Backend::Live
    } else {
        let root = project_root(&options)?;
        let scene = options.scene.as_deref().map(absolute).transpose()?;
        let scene = scene
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned());
        mcp::Backend::Headless(Box::new(Session::open(&root, scene.as_deref())?))
    };
    let stdin = io::stdin().lock();
    let stdout = BufWriter::new(io::stdout().lock());
    mcp::serve(stdin, stdout, backend).map_err(|error| error.to_string())?;
    Ok(0)
}

fn run_docs(options: Options) -> Result<i32, String> {
    let root = project_root(&options)?;
    if options.check {
        let stale = docs::stale(&root);
        if stale.is_empty() {
            println!("docs/ai is up to date");
            return Ok(0);
        }
        eprintln!("Out of date: {}. Run `framework3d docs`.", stale.join(", "));
        return Ok(1);
    }
    for path in docs::write(&root).map_err(|error| error.to_string())? {
        println!("Wrote {}", security::display(&root, &path));
    }
    Ok(0)
}
