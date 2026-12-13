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

`Runtime::save_game(&mut self, slot: &str) -> Result<(), String>` and `Runtime::load_game(&mut self, slot: &str) -> Result<(), String>` queue work for the next playing frame. Check `Runtime::take_log()` for completion errors. Only one request can be pending. Paused sessions need to resume. These calls are available to engine handlers. Separate AI tool registration is pending.
