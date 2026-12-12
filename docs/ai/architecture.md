# AI core architecture

The [getting started guide](getting-started.md) covers the command line and MCP setup. The [tool reference](tools.md) and [component catalog](components.md) come from the Rust registries.

## Call flow

1. `cli.rs` routes subcommands before eframe starts. `mcp.rs` handles JSON-RPC requests on stdio. Both can call a headless `Session` or forward requests to the running editor.
2. `tools.rs` defines each tool's name, category, access, confirmation rules, input schema and handler. The CLI, MCP and documentation use the same registry. `schema.rs` validates the subset of JSON Schema used here and implements JSON merge patch.
3. `ai/mod.rs` checks permissions and confirmation before invoking a handler. Project handlers only receive project context. Engine handlers borrow the open scene, assets, runtime, camera, history and optional live resources.
4. An edit snapshots the scene, rolls back errors and records one changed scene under `AI: <tool>`. No-op edits leave history untouched. The dispatcher updates the editor baseline and dirty flag. File replacement clears history. Graphics, play, capture and save are actions outside scene undo.
5. The dispatcher redacts results and errors and appends a JSON line to `.framework3d/ai-log.jsonl`. Each record includes time, source, tool, clipped input, success, summary and elapsed milliseconds. Logging failures go to stderr. CLI automatic persistence occurs after dispatch, so check the CLI status and saved path too.

## Engine behavior

A headless session owns the same runtime and history types as the editor. Play uses registered systems and restores the edited scene on Stop. Scene edits and history navigation are blocked during play. Saving during play writes the pre-play snapshot. Headless stepping uses 60 updates per second. The editor uses its frame clock.

The editor polls bridge calls in its update loop. It handles scene replacement, GPU mesh registration, environment loading and timing after dispatch. The live renderer supplies viewport pixels. A headless capture serializes the current scene into a private temporary directory and runs the same executable with `--capture`. It publishes the PNG after checking dimensions. MCP can include PNG content up to 8 MiB.

## Live transport

Normal editor launches listen on an ephemeral port on 127.0.0.1. Capture and benchmark launches leave discovery alone. The discovery file is `%LOCALAPPDATA%\Framework3D\bridge.json` on Windows or `$HOME/.local/state/framework3d/bridge.json` when LOCALAPPDATA is absent. Set `FRAMEWORK3D_BRIDGE_FILE` for an isolated instance. Protect the file like a credential. It contains the port, token, process ID, project root and version.

Each TCP connection carries one newline-delimited JSON request with `token`, `tool`, `input` and optional `source`. The reply contains `ok` and either `result` or `error`. The token is checked before dispatch. Project work runs on the connection thread. Engine calls wake the UI thread through a channel. Normal shutdown removes the discovery file if the token still belongs to that instance.

## Permissions and logging

The project owner can create `.framework3d/permissions.json`. This example allows repeat component removals while blocking project execution.

```json
{"allow":["component_remove"],"deny":["build"]}
```

Entries match a tool name, category or `*`. Deny wins even if the request includes confirmation. Invalid permission files block all tools. Without an allow rule, destructive actions require explicit boolean confirmation. Deleting a subtree, removing a component and running Cargo always require authorization. Replacing dirty scenes, removing components by patch, overwriting another scene and overwriting a PNG require it when the operation would discard data. Saving the current scene is an ordinary write.

Treat the project, permissions file and authenticated clients as trusted. Confirmation is a caller assertion. Review proposed inputs before approving them. Cargo runs project code with the user's privileges and may access dependencies, environment variables and build directories beyond the project. Its timeout kills the direct process and cannot guarantee descendant cleanup.

Tool file paths are checked against the canonical project root. Discovery and toolchain files have their own locations. Avoid concurrent changes to links or paths during calls. Redaction covers common credential prefixes, private keys, secret fields and assignments. It cannot recognize every credential or inspect pixels. Keep secrets out of scenes, documentation, build output and captures. Restrict access to the project log.

## Extending the core

Register handlers and schemas in `src/ai/tools.rs`. Add a successful invocation and relevant rejection checks to `src/ai/tests.rs`. Component owners expose a `COMPONENTS` constant in the component registry's `GROUPS`. Gameplay systems use `System`, `Frame`, `Event` and `Request` from `runtime.rs`. Regenerate the reference files with `framework3d docs`. The sync test compares both files against registry output.
