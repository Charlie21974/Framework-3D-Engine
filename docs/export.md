# Standalone games

Save the project before exporting. Use the folder containing the game's assets as the project root. Supply scene paths relative to that folder, including subdirectories. The exporter reads saved files. Unsaved editor changes are excluded.

## Export wizard integration

Use `spawn_export` from the UI and forward progress through a channel. Poll the handle with `is_finished()` before joining it. The blocking entry point is for an existing worker. Both take the same request. The executable is the current process, so distribute exports made with a release build on the target platform.

```rust
// crate::export
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub struct GameManifest {
    pub name: String,
    pub start_scene: PathBuf,
    pub window_size: [u32; 2],
    pub fullscreen: bool,
    pub graphics: crate::graphics::Quality,
    pub version: String,
}
impl GameManifest {
    pub fn validate(&self) -> Result<()>;
}
pub struct ExportRequest {
    pub project_root: PathBuf,
    pub library_root: Option<PathBuf>,
    pub destination: PathBuf,
    pub manifest: GameManifest,
    pub additional_scenes: Vec<PathBuf>,
}
pub struct ExportProgress {
    pub path: PathBuf,
    pub completed: usize,
    pub total: usize,
}
pub struct ExportReport {
    pub destination: PathBuf,
    pub sizes: std::collections::BTreeMap<PathBuf, u64>,
    pub total_bytes: u64,
    pub warnings: Vec<String>,
}
pub fn export_game(request: &ExportRequest, progress: &dyn Fn(ExportProgress))
    -> Result<ExportReport>;
pub fn spawn_export(request: ExportRequest, progress: impl Fn(ExportProgress) + Send + 'static)
    -> std::thread::JoinHandle<Result<ExportReport>>;
```

- Choose a new destination directory. A sibling temporary directory is renamed only after all writes succeed. An existing destination is preserved.
- Use letters, numbers, spaces, underscores and hyphens for the game name, up to 100 UTF-8 bytes. Leading or trailing whitespace and reserved Windows device names are invalid. The game version is a nonempty string. Each window dimension is 1–16384.
- `library_root: None` selects `assets/library` under the project. An explicit trusted library directory must contain `library.json`. Referenced models, material variants and skies retain their selected tiers. Embedded meshes and textures stay in the scene. The exporter removes unused assets and library previews.
- Animator components export the animation libraries they use, and an empty model means the built-in default character. Absolute paths stored in a scene that point into the project or the asset library are rewritten as relative paths in the exported copy. When the project has no default sky HDR, the exporter takes it from the installed asset pack.
- Progress counts copied files including the executable. The final size map also includes generated files. Show all warnings before distribution. A missing required library file can prevent launch.
- Keep audio and animated models relative to the project root. Scripts and material graphs resolve relative to the scene directory. Use literal Rhai imports and literal `play_sound` paths. Computed paths cannot be inferred. Add explicit component references for dynamically selected clips. Test the result away from the editor installation.
- Absolute paths, traversal, links below the roots, hidden directories, common secret/configuration paths and unsupported file types are rejected. Only distribute trusted projects. Review embedded content and scripts for private data and verify redistribution rights. Export records use the existing project operation log under `.framework3d`.

## Launch

Run `<GameName>.exe` in the output directory or use `framework3d --game <directory>`. A manifest beside the executable takes precedence over command-line options. Invalid manifests stop startup. The player starts the specified scene in Play, routes keyboard input including Escape to gameplay, and disables editor commands, panels and the live AI bridge. Close the window to quit.

Example `game.json`

```json
{
  "name": "Pine Trail",
  "version": "1.0",
  "start_scene": "scenes/start.fw3d",
  "window_size": [1280, 720],
  "fullscreen": false,
  "graphics": "High"
}
```

Graphics values are `Low`, `Medium`, `High`, `Ultra` and `Cinematic`. See [script saves](scripting.md#save-and-load) for storage and compatibility.

## Runtime integration

`Runtime::save_game(&mut self, slot: &str) -> Result<(), String>` and `Runtime::load_game(&mut self, slot: &str) -> Result<(), String>` queue work for the next playing frame. Check `Runtime::take_log()` for completion errors. Only one request can be pending. Paused sessions need to resume. The AI tools [save_game](ai/tools.md#save_game) and [load_game](ai/tools.md#load_game) take a required string `slot`, for example `{"slot":"checkpoint_1"}`. Use them in a running or paused Play session. They complete between frames and return the slot and simulation time or an error. Saving replaces any existing file in that slot.

## Save compatibility

Save format 2 contains a version 1 physics snapshot. The previous experimental replay format is incompatible. The manifest's game version is separate from both format versions.

Each physics body has one record keyed by entity ID. It stores the world pose, linear and angular velocity, sleep state and interpolation data. Characters also preserve movement, grounding, jump timers, view direction and camera follow state. Loading restores matching transforms and script fields and rebuilds the physics world once from the current scene. It applies the snapshot without simulating earlier frames or invoking script hooks. The paired animation system stays registered. Save size depends on entity count and script data, independent of play duration.

Keep scene names and entity IDs stable between releases. A different scene name or unsupported save version fails before applying the save. Removed IDs are ignored. New entities retain their current scene values and receive fresh physics state. A changed body type also starts with fresh physics state. Contact caches and animation playback time are outside the physics snapshot.

## Export wizard

File → Export Game… opens a modal wizard (`src/ui/export_wizard.rs`) that drives `spawn_export`.

1. **Game**: name (same rules as the exporter), version, start scene, optional additional scenes found under the project folder, windowed size or fullscreen, graphics preset, the FPS limiter and Anti-Lag settings (see [Frame pacing](rendering.md#frame-pacing)) and frame generation (Off, FSR 3.1 or FSR 4). Only modes this GPU supports are offered. An exported game starts with that choice and has no in-game switch for it yet (see [Frame generation](rendering.md#frame-generation)).
2. **Destination**: pick a folder. The game is written to `<folder>/<game name>`. The output folder must not exist, because the exporter never overwrites or merges, and it cannot be inside the project folder. Files are staged in a sibling temporary folder and moved into place only after every write succeeds.
3. **Review**: a summary of every choice. If an included scene has unsaved changes, the button reads "Save and Export" and saves first. An untitled scene must be saved into the project folder before the wizard continues. If the save is cancelled, nothing is exported.
4. **Export**: a progress bar with the current file. The exporter has no cancel support, so there is no cancel button. The result page shows file count, total size, the output path with a copy button and every warning. A failure shows the error with Retry.

The last name, version and folder are remembered per project for the current session.
