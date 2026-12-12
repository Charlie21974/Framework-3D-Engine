# Framework 3D Engine

*Beautiful worlds, uncompromising performance.*

Framework 3D Engine (formerly Mosswood) Phase 2 is a native Rust desktop editor with a real-time 3D viewport, scene files, model import, an asset browser, and transform gizmos. The built-in **Pinewatch Observatory** scene is a floating island assembled from procedural meshes, with a conifer grove and a metallic armillary sculpture.

## Run

Install stable Rust with Cargo and your platform's native linker. On Windows, use the MSVC Rust toolchain and the MSVC C++ build tools. Use a graphics driver with Direct3D 12 or Vulkan on Windows, Vulkan on Linux, or Metal on macOS. The prototype was built and verified on Windows.

```powershell
cargo run --release --locked
```

After a release build, run `target/release/framework3d.exe` on Windows or `target/release/framework3d` on Linux and macOS. Set `FRAMEWORK3D_ASSET_PACK` to a directory to load the woodland item pack from somewhere other than `assets/woodland`.

| Action | Control |
|---|---|
| Select a mesh | Left-click it in the viewport |
| Select an object or group | Click its entry in the hierarchy |
| Orbit | Right-drag in the viewport |
| Pan | Middle-drag in the viewport |
| Zoom | Mouse wheel over the viewport |
| Frame selection | `F` or **Frame Selection** |
| Reset the camera | `Home` or **Reset View** |
| Create, open, or save a scene | **File** menu or `Ctrl+N`, `Ctrl+O`, `Ctrl+S` |
| Save another copy | **File → Save Scene As** or `Ctrl+Shift+S` |
| Add a model | **Import Model**, then select it in **Asset Browser** and click **Place in Scene** |
| Transform in the viewport | Press `W`, `E`, or `R` for Move, Rotate, or Scale, then drag a colored handle |
| Edit an object | Use the Inspector to rename it or adjust its local transform and material |
| Edit the light | Expand the directional light section and adjust its angle or intensity |

Move uses world axes. Rotate and Scale use local axes. `Esc` cancels an active gizmo drag. You can place an asset multiple times and edit each instance independently.

The `.fw3d` file stores the entity hierarchy, transforms, material values, sun settings, and embedded model geometry. It can reopen without the original source assets. Scene files use a versioned JSON format and saves replace the destination atomically. **Open Scene** also accepts `.mosswood` files saved before the rename; the format is identical, and saving writes `.fw3d`. Use **File → Open Pinewatch Demo** to return to the original sample scene.

### Model import

The importer accepts static triangle geometry from glTF 2.0 (`.gltf`, `.glb`) and Wavefront OBJ (`.obj`). It reads local glTF buffer files and OBJ material files where available. Imported glTF node transforms are baked into the meshes and scalar PBR material factors are preserved. Each placement keeps source scale and puts the model's bottom center at the scene origin. Image textures, animation, skinning, and morph targets are outside the current importer. [glTF format](https://www.khronos.org/gltf/) · [OBJ parser](https://docs.rs/tobj/latest/tobj/)

## Architecture

- **Runtime**. `scene.rs` holds entity IDs, parent relationships, local transforms, mesh references, and material parameters. `geometry.rs` generates reusable indexed meshes. The runtime has no UI or GPU API dependency. The renderer and exact CPU triangle picking use the same geometry and world transforms.
- **Rendering**. `render.rs` owns the native wgpu resources and `scene.wgsl` owns shading. The editor composites an offscreen viewport through a registered egui GPU texture. The forward pass uses depth testing, metallic/roughness shading, a procedural sky, distance fog, and four-sample MSAA where supported. The directional light uses a 1024² shadow map covering a fixed 18-by-18 area around the demo. Scene instances are batched by mesh. Future backend work can retain the runtime data and replace the renderer behind the viewport boundary.
- **Editor**. `editor.rs` owns panel layout and editing widgets. `camera.rs` handles view and projection math plus viewport ray construction. `main.rs` routes input, renders the viewport at its physical pixel size, and manages the application lifecycle.
- **Scenes and assets**. `storage.rs` validates and serializes the scene and asset data. `assets.rs` reads source models on a background worker, and `asset_browser.rs` builds cached thumbnails from mesh geometry. Embedded CPU meshes are shared with viewport picking, and uploaded GPU meshes are reused by all placements.
- **Transform gizmos**. `gizmo.rs` projects interactive handles into the editor viewport and writes the selected entity's local transform. Translation converts world-space movement through the parent transform.
- **Performance**. `performance.rs` samples elapsed monotonic time between editor updates. The status shows the mean of the last 30 intervals and its reciprocal in FPS, with a frame history of up to 120 intervals. The draw count covers indexed scene groups in the color pass. The timing includes editor work and presentation pacing and is an end-to-end frame interval.

The initial backend choice uses eframe for native windows, input and UI composition, and wgpu for an independent 3D pipeline on the same graphics device. Rust and glam keep scene and camera data outside the GPU integration. The shading model follows the usual GGX metallic/roughness approach. [egui-wgpu renderer](https://github.com/emilk/egui/blob/0.33.3/crates/egui-wgpu/src/renderer.rs) · [WebGPU coordinate systems](https://www.w3.org/TR/webgpu/#coordinate-systems) · [Filament PBR reference](https://google.github.io/filament/Filament.md.html)

## Verification

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo run --release --locked -- --benchmark
cargo run --release --locked -- --benchmark --compact
```

The benchmark runs the desktop editor at a fixed window size and rotates around Pinewatch. It requests unsynchronized presentation, warms up for two seconds, then records eight seconds of editor update intervals. The report includes the actual viewport pixel size, mean FPS, mean frame interval, and p50, p95 and p99 intervals. The system compositor can still affect presentation pacing. GPU pass timing and hardware coverage are future profiler work.

Phase 1 release baseline on Windows 11 with a Ryzen 7 5700X and Radeon RX 9070 GRE. The scene used eight indexed draws in the viewport color pass.

| Backend | Viewport | Frames | Mean FPS | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vulkan | 946 × 808 px | 6,099 | 762.3 | 1.31 ms | 0.75 ms | 2.98 ms | 3.23 ms |
| Vulkan | 606 × 628 px | 6,967 | 870.7 | 1.15 ms | 0.72 ms | 2.86 ms | 3.17 ms |
| Direct3D 12 | 946 × 808 px | 11,403 | 1,425.4 | 0.70 ms | 0.50 ms | 2.05 ms | 2.38 ms |

Use the `WGPU_BACKEND` environment variable with `vulkan` or `dx12` to select the Windows backend for a run. These figures describe the Pinewatch editor workload on this machine.

The Phase 2 Vulkan check used the same 946 × 808 px Pinewatch viewport. It recorded 7,476 frames at 934.4 FPS, with a 1.07 ms mean interval, 2.46 ms p95, and 2.76 ms p99. The benchmark hides the asset browser and measures the built-in scene. The Windows desktop smoke test imported an OBJ, placed it from the browser, used all three gizmos, and reopened the saved scene after moving the source OBJ. It also checked that a malformed file left the active scene open.
