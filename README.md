# Framework 3D Engine

Framework is a Rust 2024 desktop scene editor with an egui interface and a wgpu renderer.
It edits versioned `.fw3d` scenes and opens legacy `.mosswood` scenes.

## Download

Windows builds are published on the [Releases page](https://github.com/Charlie21974/Framework-3D-Engine/releases) when available. Unzip and run `framework3d.exe`; Rust is not needed. The download includes the woodland showcase, characters and audio. The larger asset library is optional: run `tools/fetch_library.ps1` with PowerShell 7 (see [Asset library](docs/asset-library.md)).

## Build and run

Install stable Rust, a native linker and a graphics driver. On Windows, use the MSVC Rust toolchain and C++ build tools. From the repository root, run:

```powershell
cargo build --release --locked
cargo run --release --locked
```

Append editor arguments after `--` when running through Cargo.

| Editor flag | Effect |
| --- | --- |
| `--scene FILE.fw3d` | Open a scene file. |
| `--demo` | Open the Pinewatch demo. |
| `--showcase` | Open the showcase scene. |
| `--stress` | Open the visibility stress scene. |
| `--play` | Start in Play mode. |
| `--physics-demo` | Add falling physics objects to the starting scene. |
| `--view EX,EY,EZ,TX,TY,TZ` | Set the camera eye and target. |
| `--capture OUT.png` | Render the viewport offscreen, write a PNG and exit. |
| `--capture-size WxH` | Set viewport capture size. Default 1280×720. |
| `--frames N` | Set the number of frames rendered before viewport capture readback. Default 30. |
| `--benchmark` | Run the editor benchmark and report frame intervals. |
| `--compact` | Start with a 1100×720 window instead of 1440×900. |
| `--scale 50..100` | Set viewport render scale as a percentage. |
| `--no-visibility` | Disable frustum culling and distance LOD. |
| `--quality low\|medium\|high\|ultra\|cinematic` | Apply a graphics preset. |
| `--layout default\|level-design\|lighting\|scripting` | Start from a workspace preset. |
| `--capture-ui OUT.png` | Save the whole window and exit. |
| `--library` | Open Content Browser on its Library tab. |

Choose at most one scene source. Benchmark, viewport capture and whole-window capture are mutually exclusive.

```text
framework3d tools
framework3d tool NAME [--scene FILE] [--input JSON|@FILE] [--confirm] [--project DIR] [--live]
framework3d mcp [--scene FILE] [--project DIR] [--live]
framework3d docs [--project DIR] [--check]
```

`tools` lists the tools as JSON. `tool` runs one tool. `mcp` serves tools over stdio. `--live` connects to the running editor. `docs` regenerates the tool and component references. Its `--check` option checks whether those files are current.

## Systems

| System | Guide |
| --- | --- |
| Editor | [Panels, layouts and shortcuts](docs/editor.md) |
| Rendering | [Graphics and captures](docs/rendering.md) |
| Vegetation | [Terrain, grass and plant scatter](docs/vegetation.md) |
| Sky | [Atmosphere and time of day](docs/sky.md) |
| Physics | [Components and simulation](docs/physics.md) |
| Audio | [Sources and mixer](docs/audio.md) |
| Scripting | [Rhai and Script Editor](docs/scripting.md) |
| Animation | [Clips and controllers](docs/animation.md) |
| Asset library | [Browse and install assets](docs/asset-library.md) |
| Agent tools | [AI docs](docs/ai/), [Getting started](docs/ai/getting-started.md) |

## Verification

```powershell
cargo fmt --all -- --check
cargo check --locked
cargo test --locked
cargo run --locked -- docs --check
git diff --check
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the [Apache License 2.0](LICENSE). This covers the engine code. Third-party files keep their own terms: AMD FidelityFX binaries and headers ([licenses](licenses/)), and bundled assets (CC0, credited under [assets](assets/)).
