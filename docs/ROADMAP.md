# Framework roadmap

Framework is an engine for third-person open-world games set in lush nature with heightened, painterly lighting. It provides systems and visual tools; it does not ship game content.

## Targets

- 60 FPS natively at 1440p on a mid-range GPU (RX 9070-class), and 120+ FPS with FSR and frame generation.
- Every feature ships with documentation, tests and a before/after benchmark, and the AI core can use it within its permissions.
- No control ships before the engine feature behind it works.

## Starting point (December 2026)

- **Rendering:** physically based rendering, volumetric clouds, cascaded shadows (far cascades refresh on alternate frames), AO, bloom and tone mapping.
- **Grass:** GPU grass with wind, culling, compaction, per-blade precompute and distance-based segments.
- **Plants and performance:** plant models with LOD chains, GPU culling, BC7 textures and threaded loading.
- **Systems:** Rapier physics, Kira audio, Rhai scripting, the AI core, the editor and the CC0 asset library.
- **Heavy cinematic benchmark:** about 2.7 ms of GPU time per frame.

## Working method

- **Roles:** Codex does all engine work, Sonnet does GUI, Haiku gathers context. The Opus lead writes briefs, reviews diffs and merges.
- **Assignments:** related work is bundled into one assignment. Each worker gets its own worktree and one writer per file.
- **Checks:** once per wave, one benchmark script runs every scene before and after, followed by one combined round of `cargo fmt`, `clippy` and `test`.
- **Screenshots:** captured and inspected for every visual change.
- **Opus advisers:** only for frame generation and world streaming.
- **Shared editor tools:**
  - **Automatic inspector:** builds editor panels straight from engine settings.
  - **Node canvas:** shared by every graph editor.
  - **Spline tool:** shared by rivers and roads.

## Waves

| Wave | Engine (Codex) | GUI (Sonnet) | Tasks |
| --- | --- | --- | --- |
| 1 | Character controller, third-person camera, grass and bushes reacting to the player; motion vectors, camera jitter and TAA; global guided wind field that also sways plant models (stem bend and leaf flutter; ferns, flowers and bushes are static today) | Theme, saved layouts, command palette, accessibility; Play-mode tools and operation-log viewer; automatic inspector and debug-views menu | ~9 |
| 2 | Animated character (locomotion blending, foot placement); generic upscaler framework and FSR upscaling (Native AA, Quality, Balanced, Performance); standalone game export with save/load | Animation preview; export wizard; graphics settings and performance overlay | ~9 |
| 3 | FSR frame generation with the UI excluded from interpolation and even frame pacing; Anti-Lag 2, FPS limiter | Covered by the inspector and settings | ~5 |
| 4 | Time of day and weather; volumetric fog and god rays; colour grading by biome and time; probe global illumination; **realistic water:** rivers that follow their spline with flow speed, rapids, foam around rocks and banks, and waterfalls; lakes and ponds with waves driven by the global wind field (from calm ripples to choppy water); physically based optics (Fresnel reflections from screen space with a sky and probe fallback, refraction, colour and clarity changing with depth, light scattering in waves, caustics on the bed); shorelines with foam and wet banks; interaction (character and object ripples, splashes, rain rings from the weather system, buoyancy for physics objects, swimming using the animation library's swim clips); underwater view with fog, caustics and light shafts; motion vectors and an FSR reactive mask so water stays sharp when upscaled; quality presets that keep it in the frame budget; GPU particles; plant LOD by on-screen size and grass occlusion; **procedural trees:** a generator with species presets (pine, spruce, oak, birch, willow, dead tree) growing trunks, branches and leaf cards from parameters and a seed, with layered wind sway (trunk bend, branch sway, leaf flutter) driven by the global wind field, plus generated LODs; **game UI:** a runtime UI system for games (text, images, buttons, sliders, toggles, dropdowns, text input, progress bars, scroll areas, anchored layouts that scale with resolution, custom fonts and styles, mouse, keyboard and gamepad navigation), built and driven from scripts and event graphs; **runtime settings API:** scripts can read and change every engine setting while the game runs (graphics quality, upscaling and sharpness, FPS cap, VSync, frame generation, Anti-Lag, screen resolution and refresh rate from the list the monitor reports, render scale, window mode and the remaining renderer settings), applied without restarting where the engine allows and saved between launches; **project defaults:** the game developer chooses the starting value of every setting (window mode, resolution or Auto to match the monitor, frame generation and so on) and which settings players may change, with nothing fixed by the engine; an optional settings-menu template built from the same UI system that developers can edit, restyle or replace; **no console window:** exported games and the editor start as normal Windows apps without opening a Command Prompt or PowerShell window, with logs written to a file instead | Time-of-day and weather timeline; grading editor with split view; spline tool for rivers; water material editor with live preview (colour by depth, clarity, waves, foam); particle curve editor; tree editor with species parameters, seed and live wind preview, saving trees as library assets; **UI editor:** a canvas for designing menus and HUDs with drag-and-drop widgets, anchors, styles and live preview, saving UI as project assets; project settings page for the defaults and which settings players may change | ~34 |
| 5 | Graph runtime with behaviour trees and Blueprint-style event graphs (Rhai custom nodes); navmesh with crowd avoidance; perception; animation state machine; spawning rules with agent LOD; editable template graphs; **physical motion:** ragdolls on Rapier joints, blending between animation and physics (hit reactions, stumbles, partial ragdoll), spring bones for hair, tails and accessories, simulated cloth for capes and clothing | Node canvas with search and live debugging; behaviour tree view; state machine editor; ragdoll setup (body shapes and joint limits on the skeleton) | ~23 |
| 6 | World streaming and large terrain with a floating origin; tree impostors; biome rules; road splines; gameplay framework (interaction, inventory data, quest/dialogue runtime, save games); **cutscenes:** sequencer runtime with camera, animation, audio, event and time-of-day tracks, cinematic camera (depth of field, focus pulls, letterbox, rails), skippable playback triggered from event graphs | World map with streaming cells; biome painter; quest/dialogue graph; sequencer timeline editor with viewport camera keyframing | ~28 |

Total: about 94 tasks plus about 17 fix-up rounds, an estimated 10–13 hours of working time over 4–5 sessions.

**Milestone after Wave 3:** a playable, exportable nature scene with FSR and frame generation.

## Risks

- **Frame generation:** wgpu controls how frames reach the screen. Presentation pacing may take extra rounds.
- **Global illumination and world streaming:** these are the hardest systems and may each need another round.

## Out of scope for now

- **DLSS:** deferred. The upscaler interface stays generic so DLSS or XeSS can be added later.
- **Not planned:** multiplayer, consoles and mobile, hardware ray tracing, facial animation and lip sync, strand-based hair, destruction, vehicles, deformable snow and mud, localisation, VR.
