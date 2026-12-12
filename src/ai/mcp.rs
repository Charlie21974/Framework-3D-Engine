//! A Model Context Protocol server over stdio: newline-delimited JSON-RPC 2.0 with
//! `initialize`, `ping`, `tools/list` and `tools/call`. Written by hand on serde_json,
//! with no async runtime. Logs go to stderr; stdout carries only protocol messages.

use std::{
    io::{self, BufRead, Write},
    path::Path,
};

use base64::Engine as _;
use serde_json::{Value, json};

use super::{Outcome, Source, bridge, registry, security, session::Session, tools};

const PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const INSTRUCTIONS: &str = "Framework 3D Engine tools. Start with scene_info and \
scene_list_entities, look up component data with component_types and docs_search. Edits are \
undoable (history_undo) and labelled \"AI: <tool>\". Destructive tools need \"confirm\": true; \
ask the user before setting it. Headless sessions keep edits in memory until file_save.";

pub enum Backend {
    /// A scene loaded in this process.
    Headless(Box<Session>),
    /// Forward every call to the running editor through the live bridge.
    Live,
}

impl Backend {
    fn call(&mut self, name: &str, input: Value) -> Outcome {
        match self {
            Self::Headless(session) => session.call(name, input, Source::Mcp),
            Self::Live => bridge::forward(name, input, Source::Mcp),
        }
    }

    fn root(&self) -> Option<std::path::PathBuf> {
        match self {
            Self::Headless(session) => Some(session.root.clone()),
            Self::Live => bridge::live_root(),
        }
    }
}

/// Serve until stdin closes.
pub fn serve(reader: impl BufRead, mut writer: impl Write, mut backend: Backend) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(message) => handle(&message, &mut backend),
            Err(error) => Some(error_reply(
                Value::Null,
                -32700,
                &format!("Parse error: {error}"),
            )),
        };
        if let Some(reply) = reply {
            writeln!(writer, "{reply}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

fn error_reply(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": security::redact(message)}})
}

/// Handle one message. Notifications (no id) get no reply.
pub fn handle(message: &Value, backend: &mut Backend) -> Option<Value> {
    if message.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(error_reply(Value::Null, -32600, "Invalid JSON-RPC version"));
    }
    let id = message.get("id").cloned();
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        // A response from the client, or an invalid request.
        return Some(error_reply(
            id.unwrap_or(Value::Null),
            -32600,
            "Invalid request",
        ));
    };
    let id = id?;
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let result = match method {
        "initialize" => {
            let requested = params.get("protocolVersion").and_then(Value::as_str);
            let version = requested
                .filter(|v| PROTOCOL_VERSIONS.contains(v))
                .unwrap_or(PROTOCOL_VERSIONS[0]);
            Ok(json!({
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "framework3d", "title": "Framework 3D Engine", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS,
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": registry().iter().map(mcp_tool).collect::<Vec<_>>()})),
        "tools/call" => call_tool(&params, backend),
        _ => Err((-32601, format!("Method not found: {method}"))),
    };
    Some(match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => error_reply(id, code, &message),
    })
}

fn mcp_tool(tool: &tools::Tool) -> Value {
    json!({
        "name": tool.name,
        "title": tool.name.replace('_', " "),
        "description": tool.description,
        "inputSchema": tool.input_schema(),
        "annotations": {
            "readOnlyHint": tool.read_only(),
            "destructiveHint": tool.needs_confirm(),
            "idempotentHint": tool.read_only(),
            "openWorldHint": false,
        },
    })
}

fn call_tool(params: &Value, backend: &mut Backend) -> Result<Value, (i64, String)> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or((-32602, "params.name is required".to_owned()))?;
    if tools::find(name).is_none() {
        return Err((-32602, format!("Unknown tool: {name}")));
    }
    let input = params.get("arguments").cloned().unwrap_or(json!({}));
    Ok(match backend.call(name, input) {
        Ok(result) => {
            let text = serde_json::to_string_pretty(&result).unwrap_or_default();
            let mut content = vec![json!({"type": "text", "text": text})];
            if name == "viewport_capture"
                && let Some(image) = capture_image(backend.root().as_deref(), &result)
            {
                content.push(image);
            }
            json!({"content": content, "structuredContent": result, "isError": false})
        }
        Err(error) => json!({"content": [{"type": "text", "text": error}], "isError": true}),
    })
}

/// Attach a captured PNG (confined to the project root) as MCP image content.
fn capture_image(root: Option<&Path>, result: &Value) -> Option<Value> {
    let root = root?;
    let path = security::confine(root, result.get("path")?.as_str()?).ok()?;
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() > 8 * 1024 * 1024 {
        return None;
    }
    Some(json!({
        "type": "image",
        "data": base64::engine::general_purpose::STANDARD.encode(bytes),
        "mimeType": "image/png",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> (tempfile::TempDir, Backend) {
        let directory = tempfile::tempdir().unwrap();
        let session = Session::open(directory.path(), None).unwrap();
        (directory, Backend::Headless(Box::new(session)))
    }

    #[test]
    fn speaks_the_mcp_handshake_and_tool_calls() {
        let (_dir, mut backend) = session();
        let init = handle(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
            &mut backend,
        )
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert!(
            handle(
                &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                &mut backend
            )
            .is_none()
        );

        let list = handle(
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            &mut backend,
        )
        .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), registry().len());
        let delete = tools.iter().find(|t| t["name"] == "entity_delete").unwrap();
        assert_eq!(delete["annotations"]["destructiveHint"], true);
        assert!(delete["inputSchema"]["properties"]["confirm"].is_object());

        let created = handle(
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "entity_create", "arguments": {"name": "Crate", "mesh": "Cube"}}}),
            &mut backend,
        )
        .unwrap();
        assert_eq!(created["result"]["isError"], false);
        assert_eq!(created["result"]["structuredContent"]["id"], 1);

        let refused = handle(
            &json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "entity_delete", "arguments": {"id": 1}}}),
            &mut backend,
        )
        .unwrap();
        assert_eq!(refused["result"]["isError"], true);

        let unknown = handle(
            &json!({"jsonrpc": "2.0", "id": 5, "method": "nope"}),
            &mut backend,
        )
        .unwrap();
        assert_eq!(unknown["error"]["code"], -32601);
        let bad_tool = handle(
            &json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "nope"}}),
            &mut backend,
        )
        .unwrap();
        assert_eq!(bad_tool["error"]["code"], -32602);
    }

    #[test]
    fn reports_parse_errors_over_the_stream() {
        let (_dir, backend) = session();
        let input = b"not json\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n";
        let mut output = Vec::new();
        serve(&input[..], &mut output, backend).unwrap();
        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines[0]["error"]["code"], -32700);
        assert_eq!(lines[1]["id"], 7);
        assert_eq!(lines[1]["result"], json!({}));
    }
}
