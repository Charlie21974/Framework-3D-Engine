# Rendering

Use **Graphics** to apply a quality preset or adjust individual settings. High is the default. Applying a preset retains render scale, adaptive resolution, culling, LOD and shadow softness.

| Preset | Anti-aliasing | Shadow cascades | Range | Filter / samples | AO resolution / directions × steps | Contact steps | Bloom mips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low | FXAA | 2 × 1024² | 40 m | PCF / 8 | Off | Off | 0 |
| Medium | 4× MSAA | 3 × 2048² | 60 m | PCF / 12 | Half / 2 × 4 | Off | 5 |
| High | 4× MSAA + FXAA | 4 × 2048² | 80 m | PCSS / 16 | Half / 3 × 6 | 12 | 6 |
| Ultra | 4× MSAA + FXAA | 4 × 3072² | 120 m | PCSS / 24 | Full / 3 × 8 | 16 | 7 |
| Cinematic | 4× MSAA + FXAA | 4 × 4096² | 160 m | PCSS / 32 | Full / 4 × 12 | 24 | 8 |

Sun shadows split the view into cascades. PCF filters the depth comparisons over a fixed world-space radius. PCSS searches for blockers first so shadows soften farther from the caster. Screen-space ambient occlusion (AO) uses depth to shade nearby surfaces. Contact shadows add short-range screen-space shadow detail. The first two cascades redraw every frame. Farther cascades alternate frames and keep the matrix they were drawn with, so distant moving shadows can trail by one frame.

Manual exposure uses EV100. Auto exposure meters the rendered scene and adapts over time, with compensation in stops and separate speeds for brightening and darkening. Bloom spreads light into neighboring pixels. Its strength and radius are scene settings, and the preset controls the number of mip levels. The tone mappers are AgX, Khronos PBR Neutral and fitted ACES.

HDRI environments use equirectangular panoramas for the background and image-based lighting. Choose one in the [Library](asset-library.md) and adjust its rotation in the Atmosphere inspector. Enabling the [physical sky](sky.md) overrides the panorama.

The Profiler shows per-pass GPU timings on devices that support timestamp queries. Timed work includes shadow cascades, depth prepass, forward shading, AO, AO denoising with contact shadows, exposure, bloom, tone mapping and FXAA with sharpening. The timings depend on which passes run. Editor frame intervals include work beyond the GPU passes.

## Command line

- `--quality low|medium|high|ultra|cinematic` applies a preset at launch.
- `--benchmark` runs a two-second warmup and takes eight seconds of frame interval samples. It reports viewport size, FPS and frame interval statistics.
- `--capture OUT.png` writes an offscreen viewport PNG and exits. Set `--capture-size WxH` and `--frames N` to override 1280×720 and 30 frames. Each dimension can be 16–8192 pixels. The frame count can be 1–10,000. Use `--view EX,EY,EZ,TX,TY,TZ` to set the camera.

Source entry points are [graphics settings](../src/graphics.rs), [post settings](../src/post.rs), [post passes](../src/postfx.rs), [AO](../src/ao.rs), [shadows](../src/shadow.rs), [environments](../src/environment.rs), [renderer](../src/render.rs) and [launch parsing](../src/launch.rs).
