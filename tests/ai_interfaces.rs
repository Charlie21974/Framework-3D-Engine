use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

fn engine(root: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_framework3d"));
    command.current_dir(root);
    command
}

fn cli(root: &Path, args: &[&str], code: i32) -> Value {
    let output = engine(root).args(args).output().unwrap();
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn cli_persists_edits_checks_permissions_and_generates_docs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("Cargo.toml"), "").unwrap();
    let tools = cli(root, &["tools"], 0);
    assert!(
        tools
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "entity_delete" && t["destructive"] == true)
    );
    let scene = "scenes/example.fw3d";
    let created = cli(
        root,
        &[
            "tool",
            "entity_create",
            "--scene",
            scene,
            "--input",
            r#"{"name":"Box","mesh":"Cube"}"#,
        ],
        0,
    );
    assert_eq!(created["saved"], scene);
    let list = cli(root, &["tool", "scene_list_entities", "--scene", scene], 0);
    assert_eq!(list["result"]["entities"][0]["name"], "Box");
    fs::write(root.join("args.json"), r#"{"id":1}"#).unwrap();
    let mut delete = vec![
        "tool",
        "entity_delete",
        "--scene",
        scene,
        "--input",
        "@args.json",
    ];
    assert_eq!(cli(root, &delete, 1)["ok"], false);
    delete.push("--confirm");
    assert_eq!(cli(root, &delete, 0)["result"]["deleted"], json!([1]));
    for args in [vec!["docs"], vec!["docs", "--check"]] {
        assert!(engine(root).args(args).output().unwrap().status.success());
    }
    fs::write(root.join("docs/ai/tools.md"), "stale").unwrap();
    assert_eq!(
        engine(root)
            .args(["docs", "--check"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(1)
    );
    for args in [
        vec!["tool", "scene_info", "--input", "@../args.json"],
        vec![
            "tool",
            "entity_create",
            "--scene",
            "../outside.fw3d",
            "--input",
            "{}",
        ],
        vec!["tool", "scene_info", "--scene", "settings.json"],
    ] {
        assert_eq!(
            engine(root)
                .args(args)
                .arg("--project")
                .arg(root)
                .output()
                .unwrap()
                .status
                .code(),
            Some(2)
        );
    }
}

#[test]
fn mcp_stdio_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = engine(dir.path())
        .args(["mcp", "--scene", "sample.fw3d"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for message in [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"fixture","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"entity_create","arguments":{"name":"Box"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"entity_delete","arguments":{"id":1}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"file_save"}}),
    ] {
        writeln!(stdin, "{message}").unwrap();
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 5);
    for (index, r) in replies.iter().enumerate() {
        assert_eq!(r["id"], index + 1);
        assert_eq!(r["jsonrpc"], "2.0");
    }
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
    assert!(
        replies[1]["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "file_save")
    );
    assert_eq!(replies[2]["result"]["structuredContent"]["id"], 1);
    assert_eq!(replies[3]["result"]["isError"], true);
    assert_eq!(replies[4]["result"]["structuredContent"]["entities"], 1);
    assert!(dir.path().join("sample.fw3d").is_file());
}
