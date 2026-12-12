# Using Framework 3D Engine tools

Run `cargo build --locked` in the project and put the directory containing the built `framework3d` executable on PATH. You can also replace `framework3d` with `cargo run --locked --` in the commands below.

## Edit a disposable scene

These examples use PowerShell 7.3+ or a POSIX shell. Start in the project root and use a fresh scene filename.

```sh
framework3d tools
framework3d tool entity_create --scene scenes/tutorial.fw3d --input '{"name":"Turntable","mesh":"Cylinder"}'
framework3d tool component_set --scene scenes/tutorial.fw3d --input '{"id":1,"key":"rotator"}'
framework3d tool scene_get_entity --scene scenes/tutorial.fw3d --input '{"id":1}'
framework3d tool play_start --scene scenes/tutorial.fw3d --input '{"seconds":1}'
```

A missing scene starts empty. Use the ID returned by `entity_create`. Each command opens its own session and saves successful edits to the supplied scene. Play runs temporarily and leaves the edited scene intact. Without a file, changes disappear when the process exits. For a JSON file inside the project, use `--input @args.json`.

Paths supplied to `--scene` and `@FILE` are relative to the working directory. Tool arguments such as `file_open.path` are relative to the project root. The root defaults to the nearest ancestor of the working directory containing Cargo.toml or .framework3d, falling back to the working directory. Use `--project DIR` to select it explicitly. Parent traversal is rejected.

## Keep a session open

Configure an MCP client to launch the executable with arguments `["mcp","--scene","scenes/tutorial.fw3d"]` and the project as its working directory. Send newline-delimited JSON-RPC on stdin. The server replies on stdout.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"example","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene_info","arguments":{}}}
```

Headless MCP keeps edits and history in memory. Call `file_save` or `file_save_as` before closing stdin. Use `history_list`, `history_undo` and `history_redo` within the same session.

## Connect to the editor

Launch `framework3d --scene scenes/tutorial.fw3d` from the project. In a second terminal run `framework3d tool scene_info --live`. Check the returned scene before editing. For MCP use `framework3d mcp --live`. The last editor to publish its bridge file receives calls. The editor owns the project root and the scene. Save explicitly.

`graphics_set` requires a live editor. Live captures use the last presented frame. Headless `viewport_capture` launches a short-lived graphics window and needs a working graphics adapter and display.

## Permissions and reference

Review the requested action before passing `"confirm":true` or CLI `--confirm`. Check [permissions and logging](architecture.md) before granting ongoing access. Read the [tool schemas](tools.md) and [component defaults](components.md). Run `framework3d docs` after registry changes and `framework3d docs --check` to verify both generated files.
