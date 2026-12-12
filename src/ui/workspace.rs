//! The docking workspace: which panels are open, how they are split, layout presets and
//! named layouts saved to the user's config directory.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use eframe::egui;
use egui_dock::{DockState, NodeIndex, SurfaceIndex};
use serde::{Deserialize, Serialize};

/// A dockable panel. Subsystem panels (terrain, sky, mixer, script editor, AI, material
/// graph, animation) are [`Panel::Extension`]s keyed by the name they register with.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Panel {
    Viewport,
    Outliner,
    Inspector,
    ContentBrowser,
    Console,
    Profiler,
    ProjectSettings,
    History,
    Extension(String),
}

impl Panel {
    pub const BUILTIN: [Panel; 8] = [
        Panel::Viewport,
        Panel::Outliner,
        Panel::Inspector,
        Panel::ContentBrowser,
        Panel::Console,
        Panel::Profiler,
        Panel::ProjectSettings,
        Panel::History,
    ];

    pub fn title(&self) -> &str {
        match self {
            Panel::Viewport => "Viewport",
            Panel::Outliner => "Outliner",
            Panel::Inspector => "Inspector",
            Panel::ContentBrowser => "Content Browser",
            Panel::Console => "Console",
            Panel::Profiler => "Profiler",
            Panel::ProjectSettings => "Project Settings",
            Panel::History => "History",
            Panel::Extension(key) => key,
        }
    }

    /// Panels that usually share a tab group with this one, used to place a reopened panel.
    fn neighbours(&self) -> &'static [Panel] {
        match self {
            Panel::Outliner => &[Panel::History],
            Panel::Inspector | Panel::ProjectSettings | Panel::History => {
                &[Panel::Inspector, Panel::ProjectSettings, Panel::History]
            }
            Panel::ContentBrowser | Panel::Console | Panel::Profiler | Panel::Extension(_) => {
                &[Panel::Console, Panel::ContentBrowser, Panel::Profiler]
            }
            Panel::Viewport => &[],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Default,
    LevelDesign,
    Lighting,
    Scripting,
}

impl Preset {
    pub const ALL: [Preset; 4] = [
        Preset::Default,
        Preset::LevelDesign,
        Preset::Lighting,
        Preset::Scripting,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Default => "Default",
            Preset::LevelDesign => "Level Design",
            Preset::Lighting => "Lighting",
            Preset::Scripting => "Scripting",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        let key: String = text
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect::<String>()
            .to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|preset| preset.label().replace(' ', "").to_ascii_lowercase() == key)
    }

    /// The subsystem panel this preset is built around, when that subsystem is present.
    fn extension(self) -> Option<&'static str> {
        match self {
            Preset::Default => None,
            Preset::LevelDesign => Some("terrain"),
            Preset::Lighting => Some("sky"),
            Preset::Scripting => Some("script_editor"),
        }
    }

    /// Build the layout. `extensions` are the registered subsystem panel keys.
    pub fn build(self, extensions: &[&str]) -> DockState<Panel> {
        let extension = self
            .extension()
            .filter(|key| extensions.contains(key))
            .map(|key| Panel::Extension(key.to_owned()));
        let mut dock = DockState::new(vec![Panel::Viewport]);
        let tree = dock.main_surface_mut();
        let root = NodeIndex::root();
        match self {
            Preset::Default => {
                let [center, _] = tree.split_left(root, 0.17, vec![Panel::Outliner]);
                let [center, _] = tree.split_right(
                    center,
                    0.76,
                    vec![Panel::Inspector, Panel::ProjectSettings, Panel::History],
                );
                tree.split_below(
                    center,
                    0.72,
                    vec![Panel::ContentBrowser, Panel::Console, Panel::Profiler],
                );
            }
            Preset::LevelDesign => {
                let [center, left] = tree.split_left(root, 0.19, vec![Panel::Outliner]);
                tree.split_below(left, 0.62, vec![Panel::History]);
                let [center, _] = tree.split_right(center, 0.75, vec![Panel::Inspector]);
                let mut bottom = vec![Panel::ContentBrowser, Panel::Console];
                bottom.extend(extension.clone());
                tree.split_below(center, 0.7, bottom);
            }
            Preset::Lighting => {
                let [center, _] = tree.split_left(root, 0.16, vec![Panel::Outliner]);
                let mut settings = vec![Panel::ProjectSettings];
                settings.extend(extension.clone());
                let [center, right] = tree.split_right(center, 0.7, settings);
                tree.split_below(right, 0.55, vec![Panel::Inspector]);
                tree.split_below(center, 0.76, vec![Panel::Profiler, Panel::Console]);
            }
            Preset::Scripting => {
                let [center, _] = tree.split_left(root, 0.17, vec![Panel::Outliner]);
                let [center, _] = tree.split_right(center, 0.75, vec![Panel::Inspector]);
                let mut bottom: Vec<Panel> = extension.clone().into_iter().collect();
                bottom.extend([Panel::Console, Panel::Profiler]);
                tree.split_below(center, 0.58, bottom);
            }
        }
        dock
    }
}

#[derive(Default, Serialize, Deserialize)]
struct LayoutFile {
    version: u32,
    current: Option<DockState<Panel>>,
    #[serde(default)]
    saved: BTreeMap<String, DockState<Panel>>,
}

const LAYOUT_VERSION: u32 = 1;
const PERSIST_INTERVAL: Duration = Duration::from_secs(1);

pub struct Workspace {
    pub dock: DockState<Panel>,
    saved: BTreeMap<String, DockState<Panel>>,
    /// Where layouts are stored; None in captures, benchmarks and tests.
    path: Option<PathBuf>,
    written: Option<String>,
    checked: Option<Instant>,
    /// Name typed into "Save Layout As".
    pub new_name: String,
}

impl Workspace {
    pub fn new(preset: Preset) -> Self {
        Self {
            dock: preset.build(&[]),
            saved: BTreeMap::new(),
            path: None,
            written: None,
            checked: None,
            new_name: String::new(),
        }
    }

    /// Restore the last layout and the saved layouts from `path`. Returns a warning if the
    /// file exists but can't be used.
    pub fn load(path: PathBuf) -> (Self, Option<String>) {
        let mut workspace = Self::new(Preset::Default);
        let mut warning = None;
        match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<LayoutFile>(&text) {
                Ok(file) if file.version == LAYOUT_VERSION => {
                    if let Some(current) = file.current.filter(valid) {
                        workspace.dock = current;
                    }
                    workspace.saved = file.saved.into_iter().filter(|(_, d)| valid(d)).collect();
                    workspace.written = Some(text);
                }
                Ok(_) => warning = Some("Saved layouts use an older format; using Default.".into()),
                Err(error) => {
                    warning = Some(format!(
                        "Could not read saved layouts ({error}); using Default."
                    ));
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => warning = Some(format!("Could not read saved layouts: {error}")),
        }
        workspace.path = Some(path);
        (workspace, warning)
    }

    pub fn apply_preset(&mut self, preset: Preset, extensions: &[&str]) {
        self.dock = preset.build(extensions);
    }

    pub fn saved_names(&self) -> impl Iterator<Item = &str> {
        self.saved.keys().map(String::as_str)
    }

    pub fn save_as(&mut self, name: &str) -> Result<(), String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("Enter a layout name.".into());
        }
        if name.chars().count() > 40 {
            return Err("Layout names are limited to 40 characters.".into());
        }
        self.saved.insert(name.to_owned(), portable(&self.dock));
        self.checked = None;
        Ok(())
    }

    pub fn load_saved(&mut self, name: &str) -> bool {
        match self.saved.get(name) {
            Some(dock) => {
                self.dock = dock.clone();
                true
            }
            None => false,
        }
    }

    pub fn delete_saved(&mut self, name: &str) {
        self.saved.remove(name);
        self.checked = None;
    }

    pub fn is_open(&self, panel: &Panel) -> bool {
        self.dock.find_tab(panel).is_some()
    }

    /// Bring a panel to the front, opening it next to related panels if it is closed.
    pub fn focus(&mut self, panel: Panel) {
        if self.dock.find_tab(&panel).is_none() {
            let home = panel
                .neighbours()
                .iter()
                .find_map(|neighbour| self.dock.find_tab(neighbour));
            match home {
                Some((surface, node, _)) => {
                    if let Some(leaf) = self.dock[surface][node].get_leaf_mut() {
                        leaf.append_tab(panel.clone());
                    }
                }
                None => {
                    let tree = self.dock.main_surface_mut();
                    let viewport = tree.find_tab(&Panel::Viewport).map(|(node, _)| node);
                    match viewport {
                        Some(node) => {
                            tree.split_right(node, 0.72, vec![panel.clone()]);
                        }
                        None => tree.push_to_first_leaf(panel.clone()),
                    }
                }
            }
        }
        if let Some((surface, node, tab)) = self.dock.find_tab(&panel) {
            self.dock.set_active_tab((surface, node, tab));
            self.dock.set_focused_node_and_surface((surface, node));
        }
    }

    pub fn close(&mut self, panel: &Panel) {
        if let Some(location) = self.dock.find_tab(panel) {
            self.dock.remove_tab(location);
        }
    }

    /// The viewport can't be closed, but make sure a layout always has one.
    pub fn ensure_viewport(&mut self) {
        if !self.is_open(&Panel::Viewport) {
            let tree = &mut self.dock[SurfaceIndex::main()];
            tree.push_to_first_leaf(Panel::Viewport);
        }
    }

    /// Write the layouts to disk at most once a second, and only when they changed.
    pub fn persist(&mut self, now: Instant) -> Option<String> {
        let path = self.path.clone()?;
        if self
            .checked
            .is_some_and(|checked| now.duration_since(checked) < PERSIST_INTERVAL)
        {
            return None;
        }
        self.checked = Some(now);
        let file = LayoutFile {
            version: LAYOUT_VERSION,
            current: Some(portable(&self.dock)),
            saved: self.saved.clone(),
        };
        let text = serde_json::to_string_pretty(&file).ok()?;
        if self.written.as_deref() == Some(text.as_str()) {
            return None;
        }
        let result = write_atomically(&path, &text);
        self.written = Some(text);
        result
            .err()
            .map(|error| format!("Could not save the layout: {error}"))
    }
}

/// A copy that serializes: nodes that were never drawn hold infinite rectangles, which
/// JSON writes as null and refuses to read back.
fn portable(dock: &DockState<Panel>) -> DockState<Panel> {
    use egui_dock::Node;
    let mut dock = dock.clone();
    for (_, node) in dock.iter_all_nodes_mut() {
        match node {
            Node::Leaf(leaf) => {
                for rect in [&mut leaf.rect, &mut leaf.viewport] {
                    if !rect.is_finite() {
                        *rect = egui::Rect::ZERO;
                    }
                }
                if !leaf.scroll.is_finite() {
                    leaf.scroll = 0.0;
                }
            }
            Node::Horizontal(split) | Node::Vertical(split) => {
                if !split.rect.is_finite() {
                    split.rect = egui::Rect::ZERO;
                }
                if !split.fraction.is_finite() {
                    split.fraction = 0.5;
                }
            }
            Node::Empty => {}
        }
    }
    dock
}

fn valid(dock: &DockState<Panel>) -> bool {
    dock.find_tab(&Panel::Viewport).is_some()
}

fn write_atomically(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text)?;
    std::fs::rename(&temporary, path)
}

/// `<config>/Framework3D/layouts.json`. `FRAMEWORK3D_CONFIG_DIR` overrides the directory.
pub fn default_path() -> Option<PathBuf> {
    if let Some(directory) = std::env::var_os("FRAMEWORK3D_CONFIG_DIR") {
        return Some(PathBuf::from(directory).join("layouts.json"));
    }
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))?;
    Some(base.join("Framework3D").join("layouts.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panels(dock: &DockState<Panel>) -> Vec<Panel> {
        dock.iter_all_tabs().map(|(_, tab)| tab.clone()).collect()
    }

    #[test]
    fn presets_contain_the_viewport_once_and_their_subsystem_panel_when_present() {
        for preset in Preset::ALL {
            let dock = preset.build(&[]);
            let open = panels(&dock);
            assert_eq!(
                open.iter().filter(|p| **p == Panel::Viewport).count(),
                1,
                "{preset:?}"
            );
            assert!(open.contains(&Panel::Outliner) && open.contains(&Panel::Inspector));
            assert!(!open.iter().any(|p| matches!(p, Panel::Extension(_))));
            assert_eq!(Preset::parse(preset.label()), Some(preset));
        }
        let default = panels(&Preset::Default.build(&[]));
        for panel in Panel::BUILTIN {
            assert!(default.contains(&panel), "Default is missing {panel:?}");
        }
        let scripting = panels(&Preset::Scripting.build(&["script_editor", "sky"]));
        assert!(scripting.contains(&Panel::Extension("script_editor".into())));
        assert!(!scripting.contains(&Panel::Extension("sky".into())));
        assert_eq!(Preset::parse("level-design"), Some(Preset::LevelDesign));
        assert_eq!(Preset::parse("nope"), None);
    }

    #[test]
    fn focusing_a_closed_panel_reopens_it_beside_related_panels() {
        let mut workspace = Workspace::new(Preset::Default);
        workspace.close(&Panel::Profiler);
        assert!(!workspace.is_open(&Panel::Profiler));
        workspace.focus(Panel::Profiler);
        let (surface, node, _) = workspace.dock.find_tab(&Panel::Profiler).unwrap();
        let siblings = workspace.dock[surface][node].tabs().unwrap();
        assert!(siblings.contains(&Panel::Console));

        let extension = Panel::Extension("mixer".into());
        workspace.focus(extension.clone());
        assert!(workspace.is_open(&extension));
    }

    #[test]
    fn layouts_save_load_and_persist_round_trip() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("nested").join("layouts.json");
        let (mut workspace, warning) = Workspace::load(path.clone());
        assert!(warning.is_none());
        workspace.apply_preset(Preset::Lighting, &[]);
        assert!(workspace.save_as("  ").is_err());
        workspace.save_as("Mine").unwrap();
        workspace.apply_preset(Preset::Scripting, &[]);
        let now = Instant::now();
        assert!(workspace.persist(now).is_none());
        assert!(path.is_file());

        let (mut restored, warning) = Workspace::load(path.clone());
        assert!(warning.is_none(), "{warning:?}");
        assert_eq!(
            panels(&restored.dock),
            panels(&Preset::Scripting.build(&[]))
        );
        assert_eq!(restored.saved_names().collect::<Vec<_>>(), ["Mine"]);
        assert!(restored.load_saved("Mine"));
        assert_eq!(panels(&restored.dock), panels(&Preset::Lighting.build(&[])));

        std::fs::write(&path, "not json").unwrap();
        let (fallback, warning) = Workspace::load(path);
        assert!(warning.is_some());
        assert!(fallback.is_open(&Panel::Viewport));
    }
}
