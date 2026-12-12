//! The live editor bridge. While the editor runs it listens on 127.0.0.1 on a random port
//! and writes the port and a random token to `%LOCALAPPDATA%\Framework3D\bridge.json`
//! (override with `FRAMEWORK3D_BRIDGE_FILE`). Clients send one JSON line per connection:
//! `{"token", "tool", "input", "source"}` and read one line back: `{"ok", "result"|"error"}`.
//!
//! Engine tools are handed to the UI thread through a channel and applied in the editor's
//! update loop, so edits land in History as `"AI: <tool>"`. Project tools (docs, build,
//! inspection) run on the connection thread so a long build never freezes the editor.

use std::{
    collections::hash_map::RandomState,
    fs,
    hash::{BuildHasher, Hasher},
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use eframe::egui;
use serde_json::{Value, json};

use super::{
    EngineContext, Outcome, Source, dispatch, dispatch_project, find_root, is_project_tool,
    panel::AiPanel,
};

const MAX_REQUEST: u64 = 4 * 1024 * 1024;
/// How long a connection waits for the UI thread.
const UI_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a client waits for a reply (builds and tests can be slow).
const CLIENT_TIMEOUT: Duration = Duration::from_secs(60 * 60);

/// One engine tool call waiting for the UI thread.
pub struct Call {
    pub tool: String,
    pub input: Value,
    pub source: Source,
    expires: Instant,
    reply: Sender<Outcome>,
}

/// Where the bridge's port and token are published.
pub fn info_file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("FRAMEWORK3D_BRIDGE_FILE") {
        return Some(PathBuf::from(path));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return Some(PathBuf::from(local).join("Framework3D").join("bridge.json"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".local")
            .join("state")
            .join("framework3d")
            .join("bridge.json")
    })
}

/// 128 random bits as hex. `RandomState` keys come from the operating system's random
/// source, so SipHash output under them is unpredictable to other processes.
fn random_token() -> String {
    let mut token = String::new();
    for round in 0..2u64 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(round);
        hasher.write_u32(std::process::id());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        token.push_str(&format!("{:016x}", hasher.finish()));
    }
    token
}

fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |diff, (x, y)| diff | (x ^ y))
            == 0
}

pub struct Bridge {
    calls: Receiver<Call>,
    port: u16,
    token: String,
    file: PathBuf,
    stop: Arc<AtomicBool>,
}

impl Bridge {
    /// Listen on a random local port and publish it with a fresh token in `file`.
    pub fn start(root: PathBuf, file: PathBuf, wake: Option<egui::Context>) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = listener.local_addr()?.port();
        let token = random_token();
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        let info = json!({
            "port": port,
            "token": token,
            "pid": std::process::id(),
            "root": root.to_string_lossy(),
            "version": env!("CARGO_PKG_VERSION"),
        });
        let mut publication =
            tempfile::NamedTempFile::new_in(file.parent().unwrap_or(Path::new(".")))?;
        publication.write_all(&serde_json::to_vec_pretty(&info)?)?;
        publication.persist(&file)?;
        let (sender, calls) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = (token.clone(), root, Arc::clone(&stop));
        thread::Builder::new()
            .name("ai-bridge".into())
            .spawn(move || {
                let (token, root, stop) = shared;
                for stream in listener.incoming() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(stream) = stream else {
                        continue;
                    };
                    let (token, root, sender, wake) =
                        (token.clone(), root.clone(), sender.clone(), wake.clone());
                    thread::spawn(move || {
                        let _ = connection(stream, &token, &root, &sender, wake.as_ref());
                    });
                }
            })?;
        Ok(Self {
            calls,
            port,
            token,
            file,
            stop,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// Engine calls received since the last poll.
    pub fn poll(&self) -> Vec<Call> {
        self.calls.try_iter().collect()
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake the accept loop so it sees the stop flag.
        let _ = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port));
        // Remove the info file unless another editor has replaced it.
        if fs::read_to_string(&self.file).is_ok_and(|text| text.contains(&self.token)) {
            let _ = fs::remove_file(&self.file);
        }
    }
}

fn connection(
    stream: TcpStream,
    token: &str,
    root: &Path,
    sender: &Sender<Call>,
    wake: Option<&egui::Context>,
) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut line = String::new();
    BufReader::new((&stream).take(MAX_REQUEST)).read_line(&mut line)?;
    if !line.ends_with('\n') {
        return writeln!(
            &stream,
            "{}",
            json!({"ok":false,"error":"Incomplete or oversized bridge request"})
        );
    }
    let reply = match serde_json::from_str::<Value>(&line) {
        Err(error) => json!({"ok": false, "error": format!("Invalid request: {error}")}),
        Ok(request) => {
            let given = request["token"].as_str().unwrap_or("");
            if !same_token(given, token) {
                thread::sleep(Duration::from_millis(200));
                json!({"ok": false, "error": "Invalid bridge token"})
            } else {
                answer(&request, root, sender, wake)
            }
        }
    };
    let mut stream = stream;
    writeln!(stream, "{reply}")?;
    stream.flush()
}

fn answer(
    request: &Value,
    root: &Path,
    sender: &Sender<Call>,
    wake: Option<&egui::Context>,
) -> Value {
    if request["method"] == "ping" {
        return json!({"ok": true, "result": {"pid": std::process::id(), "root": root.to_string_lossy()}});
    }
    let tool = request["tool"].as_str().unwrap_or("").to_owned();
    let input = request.get("input").cloned().unwrap_or(json!({}));
    let source = Source::parse(request["source"].as_str().unwrap_or("bridge"));
    let outcome = if is_project_tool(&tool) {
        dispatch_project(root, &tool, input, source)
    } else {
        let (reply, response) = mpsc::channel();
        let call = Call {
            tool,
            input,
            source,
            reply,
            expires: Instant::now() + UI_TIMEOUT,
        };
        if sender.send(call).is_err() {
            Err("The editor is shutting down".into())
        } else {
            if let Some(ctx) = wake {
                ctx.request_repaint();
            }
            response
                .recv_timeout(UI_TIMEOUT)
                .unwrap_or_else(|_| Err("The editor did not answer in time".into()))
        }
    };
    match outcome {
        Ok(result) => json!({"ok": true, "result": result}),
        Err(error) => json!({"ok": false, "error": error}),
    }
}

fn read_info() -> Result<Value, String> {
    let file = info_file().ok_or("No location for bridge.json (LOCALAPPDATA is not set)")?;
    let text = fs::read_to_string(&file).map_err(|_| {
        format!(
            "No running editor found ({} is missing). Start the editor first.",
            file.display()
        )
    })?;
    serde_json::from_str(&text).map_err(|error| format!("{} is invalid: {error}", file.display()))
}

/// The running editor's project root.
pub fn live_root() -> Option<PathBuf> {
    read_info().ok()?.get("root")?.as_str().map(PathBuf::from)
}

fn request(message: &Value) -> Outcome {
    let info = read_info()?;
    let port = info["port"]
        .as_u64()
        .and_then(|port| u16::try_from(port).ok())
        .ok_or("bridge.json has no port")?;
    let token = info["token"].as_str().ok_or("bridge.json has no token")?;
    let mut message = message.clone();
    message["token"] = json!(token);
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).map_err(|error| {
        format!("Could not reach the editor on port {port}: {error}. Is it still running?")
    })?;
    stream
        .set_read_timeout(Some(CLIENT_TIMEOUT))
        .map_err(|error| error.to_string())?;
    writeln!(stream, "{message}").map_err(|error| error.to_string())?;
    let mut line = String::new();
    BufReader::new(stream)
        .read_line(&mut line)
        .map_err(|error| format!("No reply from the editor: {error}"))?;
    let reply: Value =
        serde_json::from_str(&line).map_err(|error| format!("Invalid reply: {error}"))?;
    if reply["ok"] == true {
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    } else {
        Err(reply["error"]
            .as_str()
            .unwrap_or("Unknown error")
            .to_owned())
    }
}

/// Send a tool call to the running editor.
pub fn forward(tool: &str, input: Value, source: Source) -> Outcome {
    request(&json!({"tool": tool, "input": input, "source": source.as_str()}))
}

/// The editor side: the bridge (if running) and the AI panel.
pub struct Live {
    pub root: PathBuf,
    pub panel: AiPanel,
    bridge: Option<Bridge>,
}

impl Live {
    /// Start the bridge for the project around the current directory. `enabled` is false
    /// for capture and benchmark runs, which must not replace a real editor's bridge.
    pub fn start(wake: &egui::Context, enabled: bool) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root = find_root(&cwd);
        let bridge = if !enabled {
            Err("disabled for capture and benchmark runs".to_owned())
        } else {
            match info_file() {
                None => Err("no location for bridge.json".to_owned()),
                Some(file) => Bridge::start(root.clone(), file, Some(wake.clone()))
                    .map_err(|error| error.to_string()),
            }
        };
        let status = bridge.as_ref().map(Bridge::port).map_err(Clone::clone);
        Self {
            panel: AiPanel::new(root.clone(), status),
            root,
            bridge: bridge.ok(),
        }
    }

    /// Engine calls waiting for the UI thread.
    pub fn take_calls(&self) -> Vec<Call> {
        self.bridge.as_ref().map(Bridge::poll).unwrap_or_default()
    }

    /// Apply one call to the editor's state and answer it.
    pub fn serve(&mut self, ctx: &mut EngineContext<'_>, call: Call) {
        let Call {
            tool,
            input,
            source,
            reply,
            expires,
        } = call;
        if Instant::now() >= expires {
            let _ = reply.send(Err("Bridge call expired in the editor queue".into()));
            return;
        }
        let _ = reply.send(dispatch(ctx, &tool, input, source));
        self.panel.refresh(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::session::Session;

    #[test]
    fn forwards_calls_to_the_ui_thread_with_the_token() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let file = root.join("bridge.json");
        let bridge = Bridge::start(root.clone(), file.clone(), None).unwrap();
        let info: Value = serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        let token = info["token"].as_str().unwrap().to_owned();
        assert_eq!(token.len(), 32);
        assert_ne!(token, random_token());

        // A stand-in for the editor's update loop.
        let mut session = Session::open(&root, None).unwrap();
        let send = |message: Value| {
            let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, bridge.port())).unwrap();
            writeln!(stream, "{message}").unwrap();
            stream
        };
        let read = |stream: TcpStream| -> Value {
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line).unwrap();
            serde_json::from_str(&line).unwrap()
        };

        let stream = send(
            json!({"token": token, "tool": "entity_create", "input": {"name": "Lamp"}, "source": "cli"}),
        );
        let call = bridge.calls.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(call.source, Source::Cli);
        let mut live = Live {
            root: root.clone(),
            panel: AiPanel::new(root.clone(), Ok(bridge.port())),
            bridge: None,
        };
        let mut context = session.context();
        context.live = true;
        live.serve(&mut context, call);
        let reply = read(stream);
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(session.history.undo_label(), Some("AI: entity_create"));

        // Project tools are answered on the connection thread.
        let reply = read(send(
            json!({"token": token, "tool": "docs_search", "input": {"query": "x"}}),
        ));
        assert_eq!(reply["ok"], true, "{reply}");

        let reply = read(send(json!({"token": "wrong", "tool": "scene_info"})));
        assert_eq!(reply["error"], "Invalid bridge token");
        assert!(bridge.poll().is_empty());

        drop(bridge);
        assert!(!file.exists());
    }
}
