# Rendering

Use **Graphics** to apply a quality preset or adjust individual settings. High is the default. Applying a preset retains the upscaler, sharpness, render scale, adaptive resolution, culling, LOD and shadow softness.

| Preset | Anti-aliasing | Shadow cascades | Range | Filter / samples | AO resolution / directions × steps | Contact steps | Bloom mips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low | FXAA | 2 × 1024² | 40 m | PCF / 8 | Off | Off | 0 |
| Medium | 4× MSAA | 3 × 2048² | 60 m | PCF / 12 | Half / 2 × 4 | Off | 5 |
| High | TAA | 4 × 2048² | 80 m | PCSS / 16 | Half / 3 × 6 | 12 | 6 |
| Ultra | TAA | 4 × 3072² | 120 m | PCSS / 24 | Full / 3 × 8 | 16 | 7 |
| Cinematic | TAA | 4 × 4096² | 160 m | PCSS / 32 | Half / 4 × 12 | 24 | 8 |

Temporal anti-aliasing (TAA) uses a 16-frame Halton sequence to shift the camera projection by less than half a pixel per axis. It combines single-sample HDR frames before exposure, bloom and tone mapping. The resolve rejects mismatched depths, clips history to the local YCoCg color range and lightly sharpens the display result. Resizing, switching presets or AA modes, reloading the scene and large camera jumps restart accumulation. FXAA, 4× MSAA and their combined mode remain available under Graphics.

Motion vectors combine camera and object motion. The forward pass writes each object's own displacement to a velocity target: moving or animated entities use their previous-frame transform, skinned characters their previous-frame skinned vertices, and grass, procedural plants and plant models re-evaluate the wind at the previous frame's time. A full-screen pass then adds camera reprojection from depth, which also covers the sky. Static instances cost no extra vertex work. Newly shown or spawned entities, jumps of more than 8 m in one frame (teleports), the first frame, camera cuts and disabled TAA all give zero object motion. Grass pushed by characters through the interaction field still relies on the resolve's depth and color rejection. Set `FRAMEWORK_DEBUG_VIEW=motion` before launch to visualize the previous pixel position minus the current one, excluding jitter. Gray indicates no motion. Red increases to the right and green increases downward, saturating at eight render pixels per frame. This view forces single-sample depth and bypasses post-processing. For still comparisons, `FRAMEWORK_DEBUG_VIEW=fxaa` forces FXAA while retaining the other preset settings.

Sun shadows split the view into cascades. PCF filters the depth comparisons over a fixed world-space radius. PCSS searches for blockers first so shadows soften farther from the caster. Screen-space ambient occlusion (AO) uses depth to shade nearby surfaces. Contact shadows add short-range screen-space shadow detail. The first two cascades redraw every frame. Farther cascades alternate frames and keep the matrix they were drawn with, so distant moving shadows can trail by one frame.

## Upscaling

Choose **Graphics → Upscaling**. Off is the default and keeps the existing render scale and AA path. The menu lists three families.

- **FSR 4** uses AMD’s machine learning upscaler with the same temporal inputs and modes as FSR 3.1.

- **FSR 3.1** (AMD FidelityFX Super Resolution 3.1) is a temporal upscaler that replaces TAA while selected. The scene renders jittered at the render size, and FSR 3.1 combines this frame's color, depth, motion vectors and exposure with its own history to produce an anti-aliased image at the output size. Native AA runs it at 100% scale as anti-aliasing only.
- **FSR 1** ([FidelityFX Super Resolution 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR)) is spatial and works with the selected AA method. For FSR 1 Native AA, select TAA to accumulate native samples at 100% scale.

| Mode | Per-axis divisor | Render pixels at 1920×1080 and 100% scale |
| --- | ---: | ---: |
| FSR 4, FSR 3.1 or FSR 1 Native AA | 1.0 | 1920×1080 |
| FSR 4, FSR 3.1 or FSR 1 Quality | 1.5 | 1280×720 |
| FSR 4, FSR 3.1 or FSR 1 Balanced | 1.7 | 1129×635 |
| FSR 4, FSR 3.1 or FSR 1 Performance | 2.0 | 960×540 |
| FSR 4 or FSR 3.1 Ultra Performance | 3.0 | 640×360 |

Manual or adaptive resolution first scales the viewport, rounding to whole pixels. FSR divides these dimensions again, rounding to the nearest pixel with a minimum of one. For example, 75% scale with Quality renders at half the viewport width and height. Leave scale at 100% and adaptive resolution off for the ratios above. Texture samplers have no LOD bias hook, so mip selection stays unchanged.

Depth, AO, contact shadows, motion vectors, jitter and TAA history use render dimensions. With FSR 1, **FSR EASU** reconstructs the native grid after TAA when the sizes differ, and **FSR RCAS** then sharpens it. These are separate GPU timing labels. With temporal upscaling, the **FSR 4** or **FSR 3.1** timing label covers the whole upscale, and its jitter sequence lengthens with the ratio (8 × ratio² positions, for example 18 for Quality). Sharpness ranges from 0 (no sharpening) to 1 (maximum), with a default of 0.5, and drives the RCAS pass of either family. Exposure, bloom, tone mapping, optional FXAA, viewport captures and the editor overlay use output dimensions. The overlay appears only in window captures.

### FSR 4 and 3.1 requirements

On Windows with Vulkan, Framework loads the signed [AMD FSR SDK 2.4.0](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v2.4.0) loader beside the executable or in `third_party/ffx/`. Exports include `amd_fidelityfx_loader_vk.dll`, `amd_fidelityfx_upscaler_vk.dll`, `amd_fidelityfx_framegeneration_vk.dll` and AMD’s complete notice in `licenses/FidelityFX-SDK.txt`. The [SDK licence](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v2.4.0/Kits/FidelityFX/docs/license.md) explicitly lists these three binaries and the vendored headers under the permission notice at the end of the file.

The renderer queries the device’s providers and creates a test context for each family. Disabled buttons explain failures on hover. A saved FSR 4 choice tries FSR 3.1 at the same ratio if ML is unavailable. Both fall back to FSR 1 (Performance for Ultra Performance). Set `FRAMEWORK_FSR3_DEBUG=1` for SDK parameter checks. Both temporal upscalers read previous-frame exposure. Without reactive or transparency masks, particles and alpha-blended surfaces can ghost.

For `--capture` and `--benchmark`, set `FRAMEWORK_UPSCALER` to `Off`, `FsrNativeAa`, `FsrQuality`, `FsrBalanced` or `FsrPerformance` for the spatial path. For temporal modes, combine `Fsr3` or `Fsr4` with `NativeAa`, `Quality`, `Balanced`, `Performance` or `UltraPerformance`, for example `Fsr4Quality`. Set `FRAMEWORK_FSR_TIMINGS=1` to log viewport and temporal upscale GPU milliseconds for each completed timing sample. The live `graphics_set` tool accepts `fsr_sharpness`. The motion-vector debug view bypasses upscaling to show one velocity sample per render pixel.

## Display processing

Manual exposure uses EV100. Auto exposure meters the rendered scene and adapts over time, with compensation in stops and separate speeds for brightening and darkening. Bloom spreads light into neighboring pixels. Its strength and radius are scene settings, and the preset controls the number of mip levels. The tone mappers are AgX, Khronos PBR Neutral and fitted ACES.

HDRI environments use equirectangular panoramas for the background and image-based lighting. Choose one in the [Library](asset-library.md) and adjust its rotation in the Atmosphere inspector. Enabling the [physical sky](sky.md) overrides the panorama.

The Profiler shows per-pass GPU timings on devices that support timestamp queries. Timed work includes shadow cascades, depth prepass, forward shading, AO, AO denoising with contact shadows, motion vectors, TAA, exposure, bloom, tone mapping and FXAA with sharpening. The timings depend on which passes run. Editor frame intervals include work beyond the GPU passes.

## Command line

- `--quality low|medium|high|ultra|cinematic` applies a preset at launch.
- `--benchmark` runs a two-second warmup and takes eight seconds of frame interval samples. It reports viewport size, FPS and frame interval statistics.
- `--capture OUT.png` writes an offscreen viewport PNG and exits. Set `--capture-size WxH` and `--frames N` to override 1280×720 and 30 frames. Each dimension can be 16–8192 pixels. The frame count can be 1–10,000. Use `--view EX,EY,EZ,TX,TY,TZ` to set the camera.

Source entry points are [graphics settings](../src/graphics.rs), [post settings](../src/post.rs), [post passes](../src/postfx.rs), [AO](../src/ao.rs), [shadows](../src/shadow.rs), [environments](../src/environment.rs), [renderer](../src/render.rs) and [launch parsing](../src/launch.rs).

## Frame pacing

Editor preferences and the export wizard offer an FPS cap of Off, 30, 60, 120,
144, or a custom rate. Editor changes apply on restart. Exports save the
settings in the game manifest. Older manifests default to Off for both options.

The CPU limiter sleeps and then spins briefly at the start of `App::update`, and the
Anti-Lag 2 INPUT marker is sent there. eframe collects window events before
`update`, so this is close to, not exactly at, input sampling. eframe has no
pre-present callback, so the PRESENT marker is sent from `App::clear_color`, which
eframe calls once per painted frame after tessellation and before egui-wgpu
submits and presents. The marker therefore precedes the egui render pass
encoding by a small margin. The Anti-Lag 2 control appears when the Vulkan
device enables VK_AMD_anti_lag.
With Anti-Lag 2 active, the driver handles the FPS cap. VSync can still limit
presentation to the display refresh rate.

To measure the CPU limiter over 120 frame intervals with simulated work, run
`cargo test --locked benchmark_60_fps -- --ignored --nocapture`.

## Native Vulkan game presentation

On Windows and Linux, set `FRAMEWORK3D_RUNNER=native` to opt an exported game
into one present per rendered frame. The editor and default game path use eframe.
Games exported with frame generation enabled select this runner automatically.

eframe 0.33 exposes only a test constructor for Frame. Share engine initialization
via the egui context and RenderState, and pass a Frame only for editor dialogs
after the game update returns. The native winit loop feeds egui-winit input to
Context::run, then egui-wgpu draws the scene texture and HUD together into a
non-sRGB wgpu color target. Apply window commands and platform output each frame.

Use gpu::setup's existing device. Borrow the Vulkan surface from an unconfigured
wgpu surface created from the window and own the swapchain in ash. Require
presentation support on wgpu's queue family. Game queue submissions and raw
submit/present calls run serially on the event-loop thread. Keep background
workers off this queue. Ordinary 1:1 presentation needs only this queue.

End the wgpu pass with an explicit COPY_SRC transition so its tracker agrees
with Vulkan. On the same queue, wait for acquisition at TRANSFER, discard the
acquired image's previous contents (UNDEFINED to TRANSFER_DST_OPTIMAL), copy
matching pixels, then transition to PRESENT_SRC_KHR. Leave the source in
TRANSFER_SRC_OPTIMAL for wgpu's next transition. Reuse command buffers and
acquire semaphores only after their submission fence signals, and use one
present semaphore per swapchain image so reacquisition protects reuse. Mark
Anti-Lag INPUT before input and PRESENT immediately before queue present.
Drain the queue on recreation or teardown and suspend drawing at zero size.

### Frame generation

The export wizard writes `frame_generation` in `game.json` as `"off"`, `"fsr3.1"` or `"fsr4"`. Legacy true selects FSR 3.1. False and missing values select Off. The editor checks queue support, the effect context and matching swapchain provider in the background. The wizard shows available modes once the check finishes. The game checks again on its own GPU and creates the replacement swapchain at presentation time. [ML frame generation](https://gpuopen.com/manuals/fsr_sdk/techniques/frame-interpolation-ml/) requires Windows 11 and Radeon RX 9000 series or later. When the ML provider or effect is unavailable, the game tries FSR 3.1.

The Windows Vulkan path needs
Vulkan 1.2, timeline semaphores, a presentation-capable graphics/compute
family with four queues and an 8-bit UNORM storage-capable swapchain format.
Framework uses distinct handles. Queue 0 stays with wgpu. Queues 1, 2 and 3 serve
FFX compute, present and acquisition respectively. Asynchronous interpolation
is disabled. The SDK owns the real swapchain and exposes replacement images,
acquire and present functions. Its images end the copy in shader-read layout.
On resize, drain outstanding work and recreate both FFX contexts. If setup
or a checked FFX operation fails, the game logs the reason and falls back
to ordinary presentation. Loading screens without scene inputs use 1:1.

The game renders the viewport separately from the transparent, premultiplied
egui HUD. FFX double-buffers the HUD internally and composites it over both
real and generated frames. Only scene color enters interpolation. Framework configures each frame, dispatches PrepareV2 with world-space camera position and normalized up, right and forward vectors, then dispatches interpolation from the SDK callback. PrepareV2
uses the same single-sample depth, previous-minus-current motion in render
pixels, jitter and camera as temporal reconstruction. Camera cuts and size
changes reset history. With upscaling off, TAA supplies native-resolution
inputs. All FSR modes use the selected ratio relative to native size.
Native AA keeps native dimensions. Frame generation does not select an
upscaler or change the simulation tick rate.

The limiter and Anti-Lag markers apply once per rendered frame. The SDK
present thread schedules the intermediate and real frames. Vulkan has no
waitable swapchain here. A 60 FPS base cap targets 120 presents per second
when rendering and display timing allow it. VSync and display refresh can
limit what reaches the screen. The startup diagnostic after 120 rendered
frames reads the SDK present counter, which can trail by an in-flight pair.
It counts API presents, not physical scanouts.
