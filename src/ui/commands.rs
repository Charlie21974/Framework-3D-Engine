//! The command registry: every editor action in one searchable list with rebindable shortcuts.
//!
//! Menus, the command palette ([`super::palette`]) and keyboard shortcuts all go through
//! this registry, so an action has one label, one enabled rule and one set of key bindings.
//! Bindings that differ from the defaults are saved to `keybindings.json` in the config
//! directory (`FRAMEWORK3D_CONFIG_DIR` overrides it, like `layouts.json`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use eframe::egui::{self, Event, Key, Modifiers};
use serde::{Deserialize, Serialize};

use crate::{
    editor::{EditCommand, PRIMITIVES, PlayCommand},
    gizmo::Mode,
    project::Action,
    runtime::PlayState,
    ui::workspace::{Panel, Preset},
};

/// Shown when a structure-changing command is unavailable during Play.
pub const PLAY_REASON: &str = "Stop play mode to change the scene structure";

/// Ids of commands that menus and tests refer to.
pub mod id {
    pub const NEW: &str = "file.new";
    pub const OPEN: &str = "file.open";
    pub const SAVE: &str = "file.save";
    pub const SAVE_AS: &str = "file.save_as";
    pub const EXPORT: &str = "file.export";
    pub const IMPORT: &str = "file.import";
    pub const DEMO: &str = "file.demo";
    pub const SHOWCASE: &str = "file.showcase";
    pub const UNDO: &str = "edit.undo";
    pub const REDO: &str = "edit.redo";
    pub const RENAME: &str = "edit.rename";
    pub const DUPLICATE: &str = "edit.duplicate";
    pub const DELETE: &str = "edit.delete";
    pub const GROUP: &str = "edit.group";
    pub const UNPARENT: &str = "edit.unparent";
    pub const CREATE_FOLDER: &str = "create.folder";
    pub const FRAME: &str = "view.frame";
    pub const RESET_VIEW: &str = "view.reset";
    pub const PERF_OVERLAY: &str = "view.perf_overlay";
    pub const TOOL_MOVE: &str = "tool.move";
    pub const TOOL_ROTATE: &str = "tool.rotate";
    pub const TOOL_SCALE: &str = "tool.scale";
    pub const PLAY_TOGGLE: &str = "play.toggle";
    pub const PLAY: &str = "play.play";
    pub const PAUSE: &str = "play.pause";
    pub const STOP: &str = "play.stop";
    pub const PALETTE: &str = "palette.open";
    pub const SHORTCUTS: &str = "shortcuts.open";
    pub const SHOW_HISTORY: &str = "panel.history";
}

/// A key with modifiers. `command` is Ctrl on Windows and Linux, Cmd on macOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shortcut {
    pub command: bool,
    pub shift: bool,
    pub alt: bool,
    pub key: Key,
}

impl Shortcut {
    pub const fn key(key: Key) -> Self {
        Self {
            command: false,
            shift: false,
            alt: false,
            key,
        }
    }

    pub const fn ctrl(key: Key) -> Self {
        Self {
            command: true,
            ..Self::key(key)
        }
    }

    pub const fn ctrl_shift(key: Key) -> Self {
        Self {
            command: true,
            shift: true,
            ..Self::key(key)
        }
    }

    pub fn modifiers(self) -> Modifiers {
        let mut modifiers = if self.command {
            Modifiers::COMMAND
        } else {
            Modifiers::NONE
        };
        if self.shift {
            modifiers = modifiers.plus(Modifiers::SHIFT);
        }
        if self.alt {
            modifiers = modifiers.plus(Modifiers::ALT);
        }
        modifiers
    }

    /// The shortcut for a key press, or None for a bare modifier.
    pub fn from_press(key: Key, modifiers: Modifiers) -> Self {
        Self {
            command: modifiers.command,
            shift: modifiers.shift,
            alt: modifiers.alt,
            key,
        }
    }

    /// Text such as `Ctrl+Shift+S`, also the format of `keybindings.json`.
    pub fn label(self) -> String {
        let mut text = String::new();
        if self.command {
            text.push_str("Ctrl+");
        }
        if self.alt {
            text.push_str("Alt+");
        }
        if self.shift {
            text.push_str("Shift+");
        }
        text.push_str(self.key.name());
        text
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut shortcut = Self::key(Key::A);
        let mut parts: Vec<&str> = text.split('+').map(str::trim).collect();
        let key = parts.pop().filter(|key| !key.is_empty())?;
        shortcut.key = Key::from_name(key)?;
        for part in parts {
            match part.to_ascii_lowercase().as_str() {
                "ctrl" | "cmd" | "command" => shortcut.command = true,
                "shift" => shortcut.shift = true,
                "alt" => shortcut.alt = true,
                _ => return None,
            }
        }
        Some(shortcut)
    }
}

/// What a command does. The editor turns this into the matching request for the app.
#[derive(Clone)]
pub enum Do {
    Action(Action),
    Edit(EditCommand),
    Rename,
    Frame,
    ResetView,
    CyclePerfOverlay,
    Tool(Mode),
    Play(PlayCommand),
    TogglePlay,
    ShowPanel(Panel),
    Layout(Preset),
    OpenPalette,
    OpenShortcuts,
}

/// The editor state a command's enabled rule looks at.
#[derive(Clone, Copy)]
pub struct CommandState {
    pub has_selection: bool,
    pub play: PlayState,
    pub can_undo: bool,
    pub can_redo: bool,
    pub importing: bool,
}

/// When a command is available.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    Always,
    Selection,
    /// Changes the scene structure: unavailable during Play.
    Structural,
    StructuralSelection,
    Undo,
    Redo,
    Import,
    /// Gizmo tools; gameplay owns the keyboard while playing.
    Tool,
    PlayStart,
    Pause,
    Stop,
}

impl Gate {
    /// Why the command is unavailable, or None when it can run.
    pub fn disabled(self, state: &CommandState) -> Option<&'static str> {
        let playing = state.play != PlayState::Editing;
        let select = (!state.has_selection).then_some("Select an object first");
        let structural = playing.then_some(PLAY_REASON);
        match self {
            Gate::Always => None,
            Gate::Selection => select,
            Gate::Structural => structural,
            Gate::StructuralSelection => structural.or(select),
            Gate::Undo => structural.or((!state.can_undo).then_some("Nothing to undo")),
            Gate::Redo => structural.or((!state.can_redo).then_some("Nothing to redo")),
            Gate::Import => state.importing.then_some("An import is already running"),
            Gate::Tool => playing.then_some("Gizmo tools are unavailable while playing"),
            Gate::PlayStart => {
                (state.play == PlayState::Playing).then_some("The simulation is already running")
            }
            Gate::Pause => (state.play != PlayState::Playing).then_some("Not playing"),
            Gate::Stop => (!playing).then_some("Not playing"),
        }
    }
}

#[derive(Clone)]
pub struct Command {
    pub id: String,
    pub label: String,
    pub category: &'static str,
    pub defaults: Vec<Shortcut>,
    pub action: Do,
    pub gate: Gate,
    /// Fires even while a text field has focus (file commands, the palette).
    pub global: bool,
}

impl Command {
    fn new(
        id: &str,
        category: &'static str,
        label: &str,
        defaults: &[Shortcut],
        action: Do,
        gate: Gate,
    ) -> Self {
        Self {
            id: id.to_owned(),
            label: label.to_owned(),
            category,
            defaults: defaults.to_vec(),
            action,
            gate,
            global: false,
        }
    }

    fn global(mut self) -> Self {
        self.global = true;
        self
    }
}

/// Category names, in palette order.
pub const CATEGORIES: [&str; 7] = ["File", "Edit", "Create", "Tools", "View", "Play", "Window"];

fn builtin() -> Vec<Command> {
    use Gate::{
        Always, Import, Pause, PlayStart, Redo, Selection, Stop, Structural, StructuralSelection,
        Tool, Undo,
    };
    let c = Command::new;
    let mut list = vec![
        c(
            id::NEW,
            "File",
            "New Scene",
            &[Shortcut::ctrl(Key::N)],
            Do::Action(Action::New),
            Always,
        )
        .global(),
        c(
            id::OPEN,
            "File",
            "Open Scene…",
            &[Shortcut::ctrl(Key::O)],
            Do::Action(Action::Open),
            Always,
        )
        .global(),
        c(
            id::SAVE,
            "File",
            "Save Scene",
            &[Shortcut::ctrl(Key::S)],
            Do::Action(Action::Save),
            Always,
        )
        .global(),
        c(
            id::SAVE_AS,
            "File",
            "Save Scene As…",
            &[Shortcut::ctrl_shift(Key::S)],
            Do::Action(Action::SaveAs),
            Always,
        )
        .global(),
        c(
            id::EXPORT,
            "File",
            "Export Game…",
            &[Shortcut::ctrl_shift(Key::E)],
            Do::Action(Action::Export),
            Structural,
        )
        .global(),
        c(
            id::IMPORT,
            "File",
            "Import Model…",
            &[],
            Do::Action(Action::Import),
            Import,
        ),
        c(
            id::DEMO,
            "File",
            "Open Pinewatch Demo",
            &[],
            Do::Action(Action::Demo),
            Always,
        ),
        c(
            id::SHOWCASE,
            "File",
            "Open Fernbrook Woodland",
            &[],
            Do::Action(Action::Showcase),
            Always,
        ),
        c(
            id::UNDO,
            "Edit",
            "Undo",
            &[Shortcut::ctrl(Key::Z)],
            Do::Edit(EditCommand::Undo),
            Undo,
        ),
        c(
            id::REDO,
            "Edit",
            "Redo",
            &[Shortcut::ctrl(Key::Y), Shortcut::ctrl_shift(Key::Z)],
            Do::Edit(EditCommand::Redo),
            Redo,
        ),
        c(
            id::RENAME,
            "Edit",
            "Rename",
            &[Shortcut::key(Key::F2)],
            Do::Rename,
            StructuralSelection,
        ),
        c(
            id::DUPLICATE,
            "Edit",
            "Duplicate",
            &[Shortcut::ctrl(Key::D)],
            Do::Edit(EditCommand::Duplicate),
            StructuralSelection,
        ),
        c(
            id::DELETE,
            "Edit",
            "Delete",
            &[Shortcut::key(Key::Delete)],
            Do::Edit(EditCommand::Delete),
            StructuralSelection,
        ),
        c(
            id::GROUP,
            "Edit",
            "Group",
            &[],
            Do::Edit(EditCommand::Group),
            StructuralSelection,
        ),
        c(
            id::UNPARENT,
            "Edit",
            "Move to Root",
            &[],
            Do::Edit(EditCommand::Unparent),
            StructuralSelection,
        ),
    ];
    for (label, mesh) in PRIMITIVES {
        list.push(c(
            &create_id(label),
            "Create",
            &format!("Create {label}"),
            &[],
            Do::Edit(EditCommand::Create(mesh)),
            Structural,
        ));
    }
    list.extend([
        c(
            id::CREATE_FOLDER,
            "Create",
            "Create Folder",
            &[],
            Do::Edit(EditCommand::CreateFolder),
            Structural,
        ),
        c(
            id::TOOL_MOVE,
            "Tools",
            "Move Tool",
            &[Shortcut::key(Key::W)],
            Do::Tool(Mode::Translate),
            Tool,
        ),
        c(
            id::TOOL_ROTATE,
            "Tools",
            "Rotate Tool",
            &[Shortcut::key(Key::E)],
            Do::Tool(Mode::Rotate),
            Tool,
        ),
        c(
            id::TOOL_SCALE,
            "Tools",
            "Scale Tool",
            &[Shortcut::key(Key::R)],
            Do::Tool(Mode::Scale),
            Tool,
        ),
        c(
            id::FRAME,
            "View",
            "Frame Selection",
            &[Shortcut::key(Key::F)],
            Do::Frame,
            Selection,
        ),
        c(
            id::RESET_VIEW,
            "View",
            "Reset View",
            &[Shortcut::key(Key::Home)],
            Do::ResetView,
            Always,
        ),
        c(
            id::PERF_OVERLAY,
            "View",
            "Cycle Performance Overlay",
            &[],
            Do::CyclePerfOverlay,
            Always,
        ),
        c(
            id::PALETTE,
            "View",
            "Command Palette",
            &[Shortcut::ctrl_shift(Key::P), Shortcut::key(Key::F1)],
            Do::OpenPalette,
            Always,
        )
        .global(),
        c(
            id::SHORTCUTS,
            "View",
            "Keyboard Shortcuts",
            &[],
            Do::OpenShortcuts,
            Always,
        )
        .global(),
        c(
            id::PLAY_TOGGLE,
            "Play",
            "Start or Stop Play",
            &[Shortcut::ctrl(Key::P)],
            Do::TogglePlay,
            Always,
        ),
        c(
            id::PLAY,
            "Play",
            "Play or Resume",
            &[],
            Do::Play(PlayCommand::Play),
            PlayStart,
        ),
        c(
            id::PAUSE,
            "Play",
            "Pause",
            &[],
            Do::Play(PlayCommand::Pause),
            Pause,
        ),
        c(
            id::STOP,
            "Play",
            "Stop",
            &[],
            Do::Play(PlayCommand::Stop),
            Stop,
        ),
    ]);
    list
}

/// The id of the Create command for a [`PRIMITIVES`] label.
pub fn create_id(label: &str) -> String {
    format!("create.{}", label.to_ascii_lowercase().replace(' ', "_"))
}

fn slug(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            c if c.is_ascii_alphanumeric() => Some(c.to_ascii_lowercase()),
            ' ' | '_' | '-' => Some('_'),
            _ => None,
        })
        .collect()
}

/// A registered subsystem panel: key and title.
pub type PanelInfo = (&'static str, &'static str);

/// Commands, their default shortcuts and the user's changes.
pub struct Registry {
    commands: Vec<Command>,
    fixed: usize,
    overrides: BTreeMap<String, Vec<Shortcut>>,
    path: Option<PathBuf>,
    panels: Option<Vec<PanelInfo>>,
}

impl Registry {
    /// Load saved bindings from `path` (None keeps them in memory only). A damaged file
    /// leaves the defaults and returns a warning.
    pub fn new(path: Option<PathBuf>) -> (Self, Option<String>) {
        let commands = builtin();
        let (overrides, warning) = match path.as_deref().filter(|path| path.exists()) {
            Some(path) => match load(path) {
                Ok((map, warning)) => (map, warning),
                Err(error) => (BTreeMap::new(), Some(error)),
            },
            None => (BTreeMap::new(), None),
        };
        let fixed = commands.len();
        (
            Self {
                commands,
                fixed,
                overrides,
                path,
                panels: None,
            },
            warning,
        )
    }

    /// Add the panel and layout commands. Cheap when the panel list is unchanged.
    pub fn sync(&mut self, panels: &[PanelInfo]) {
        if self.panels.as_deref() == Some(panels) {
            return;
        }
        self.commands.truncate(self.fixed);
        let mut push = |id: String, label: String, action: Do| {
            self.commands.push(Command::new(
                &id,
                "Window",
                &label,
                &[],
                action,
                Gate::Always,
            ));
        };
        for panel in Panel::BUILTIN.into_iter().filter(|p| *p != Panel::Viewport) {
            push(
                format!("panel.{}", slug(panel.title())),
                format!("Show {}", panel.title()),
                Do::ShowPanel(panel),
            );
        }
        for (key, title) in panels {
            push(
                format!("panel.ext.{key}"),
                format!("Show {title}"),
                Do::ShowPanel(Panel::Extension((*key).to_owned())),
            );
        }
        for preset in Preset::ALL {
            push(
                format!("layout.{}", slug(preset.label())),
                format!("Apply Layout: {}", preset.label()),
                Do::Layout(preset),
            );
        }
        self.panels = Some(panels.to_vec());
    }

    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    pub fn command(&self, id: &str) -> Option<&Command> {
        self.commands.iter().find(|command| command.id == id)
    }

    /// The current bindings: the saved ones, else the defaults.
    pub fn bindings(&self, id: &str) -> &[Shortcut] {
        match (self.overrides.get(id), self.command(id)) {
            (Some(saved), _) => saved,
            (None, Some(command)) => &command.defaults,
            (None, None) => &[],
        }
    }

    /// The first binding as text, for menus and tooltips; empty when unbound.
    pub fn hint(&self, id: &str) -> String {
        self.bindings(id)
            .first()
            .map(|shortcut| shortcut.label())
            .unwrap_or_default()
    }

    /// `"Label (Ctrl+S)"` or just the label.
    pub fn tip(&self, text: &str, id: &str) -> String {
        match self.hint(id) {
            hint if hint.is_empty() => text.to_owned(),
            hint => format!("{text} ({hint})"),
        }
    }

    pub fn is_default(&self, id: &str) -> bool {
        !self.overrides.contains_key(id)
    }

    /// Replace a command's bindings. Returns a warning if saving failed.
    pub fn set_bindings(&mut self, id: &str, shortcuts: Vec<Shortcut>) -> Option<String> {
        let default = self.command(id).map(|command| command.defaults.clone());
        if default.as_deref() == Some(shortcuts.as_slice()) {
            self.overrides.remove(id);
        } else {
            self.overrides.insert(id.to_owned(), shortcuts);
        }
        self.save()
    }

    pub fn reset(&mut self, id: &str) -> Option<String> {
        self.overrides.remove(id);
        self.save()
    }

    pub fn reset_all(&mut self) -> Option<String> {
        self.overrides.clear();
        self.save()
    }

    /// Other commands that already use `shortcut`.
    pub fn conflicts(&self, id: &str, shortcut: Shortcut) -> Vec<&Command> {
        self.commands
            .iter()
            .filter(|other| other.id != id && self.bindings(&other.id).contains(&shortcut))
            .collect()
    }

    /// Bind `shortcut` to `id`, taking it from any command that has it. With `add` the
    /// command's other bindings stay.
    pub fn assign(&mut self, id: &str, shortcut: Shortcut, add: bool) -> Option<String> {
        let taken: Vec<String> = self
            .conflicts(id, shortcut)
            .into_iter()
            .map(|other| other.id.clone())
            .collect();
        for other in taken {
            let rest = self
                .bindings(&other)
                .iter()
                .copied()
                .filter(|existing| *existing != shortcut)
                .collect();
            self.set_bindings(&other, rest);
        }
        let mut bindings = if add {
            self.bindings(id).to_vec()
        } else {
            Vec::new()
        };
        if !bindings.contains(&shortcut) {
            bindings.push(shortcut);
        }
        self.set_bindings(id, bindings)
    }

    /// Consume the key press that triggers a command and return the command's id. Disabled
    /// commands do not fire and leave the key alone. While `typing`, only global commands
    /// fire so text fields keep their own shortcuts.
    pub fn poll(&self, ctx: &egui::Context, state: &CommandState, typing: bool) -> Option<String> {
        ctx.input_mut(|input| {
            for command in &self.commands {
                if (typing && !command.global) || command.gate.disabled(state).is_some() {
                    continue;
                }
                for shortcut in self.bindings(&command.id) {
                    let pattern = shortcut.modifiers();
                    let hit = input.events.iter().position(|event| {
                        matches!(event, Event::Key { key, pressed: true, modifiers, .. }
                            if *key == shortcut.key && modifiers.matches_exact(pattern))
                    });
                    if let Some(index) = hit {
                        input.events.remove(index);
                        return Some(command.id.clone());
                    }
                }
            }
            None
        })
    }

    fn save(&mut self) -> Option<String> {
        let path = self.path.as_deref()?;
        write(path, &self.overrides)
            .err()
            .map(|error| format!("Could not save keybindings: {error}"))
    }
}

#[derive(Serialize, Deserialize)]
struct File {
    version: u32,
    bindings: BTreeMap<String, Vec<String>>,
}

/// Saved bindings by command id, and a warning about anything skipped.
type Loaded = Result<(BTreeMap<String, Vec<Shortcut>>, Option<String>), String>;

/// Parse a keybindings file. Unreadable shortcuts are skipped and described in the warning.
fn parse(text: &str) -> Loaded {
    let file: File = serde_json::from_str(text).map_err(|error| error.to_string())?;
    let mut map = BTreeMap::new();
    let mut skipped = Vec::new();
    for (id, labels) in file.bindings {
        let mut shortcuts = Vec::new();
        for label in labels {
            match Shortcut::parse(&label) {
                Some(shortcut) if !shortcuts.contains(&shortcut) => shortcuts.push(shortcut),
                Some(_) => {}
                None => skipped.push(format!("{id}: {label}")),
            }
        }
        map.insert(id, shortcuts);
    }
    let warning = (!skipped.is_empty())
        .then(|| format!("Ignored unreadable keybindings ({})", skipped.join(", ")));
    Ok((map, warning))
}

fn load(path: &Path) -> Loaded {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("Could not read keybindings: {error}"))?;
    parse(&text).map_err(|error| format!("Keybindings were ignored, using defaults ({error})"))
}

fn write(path: &Path, overrides: &BTreeMap<String, Vec<Shortcut>>) -> std::io::Result<()> {
    if overrides.is_empty() && !path.exists() {
        return Ok(());
    }
    let file = File {
        version: 1,
        bindings: overrides
            .iter()
            .map(|(id, shortcuts)| (id.clone(), shortcuts.iter().map(|s| s.label()).collect()))
            .collect(),
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(&file).map_err(std::io::Error::other)?;
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text)?;
    std::fs::rename(&temporary, path)
}

/// `<config>/Framework3D/keybindings.json`, next to `layouts.json`.
pub fn default_path() -> Option<PathBuf> {
    super::workspace::default_path().map(|path| path.with_file_name("keybindings.json"))
}

/// A fuzzy match: higher scores are better.
#[derive(Debug, PartialEq, Eq)]
pub struct Match {
    pub score: i32,
    /// Character indices of the text that matched the query.
    pub positions: Vec<usize>,
}

/// Match `query` as a case-insensitive subsequence of `text`, preferring runs of
/// consecutive characters and word starts. Spaces in the query are ignored.
pub fn fuzzy(query: &str, text: &str) -> Option<Match> {
    let query: Vec<char> = query
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    if query.is_empty() {
        return Some(Match {
            score: 0,
            positions: Vec::new(),
        });
    }
    let chars: Vec<char> = text.chars().collect();
    let lower: Vec<char> = chars.iter().map(|c| c.to_ascii_lowercase()).collect();
    if query.len() > chars.len() {
        return None;
    }
    let word_start = |i: usize| {
        i == 0
            || !chars[i - 1].is_alphanumeric()
            || (chars[i - 1].is_lowercase() && chars[i].is_uppercase())
    };
    // best[q][t]: the best score with query[q] matched at text[t], and the previous match.
    let mut best: Vec<Vec<Option<(i32, usize)>>> = vec![vec![None; chars.len()]; query.len()];
    for q in 0..query.len() {
        for t in 0..chars.len() {
            if lower[t] != query[q] {
                continue;
            }
            let bonus = 1 + if word_start(t) { 8 } else { 0 };
            if q == 0 {
                // A late first match costs a little, so "ed" prefers "Edit" to "Undo Edit".
                best[q][t] = Some((bonus - (t as i32).min(6), usize::MAX));
                continue;
            }
            let mut choice: Option<(i32, usize)> = None;
            for (p, previous) in best[q - 1][..t].iter().enumerate() {
                let Some((score, _)) = previous else { continue };
                let gap = (t - p - 1) as i32;
                let link = if gap == 0 { 6 } else { -gap.min(4) };
                let total = score + bonus + link;
                if choice.is_none_or(|(top, _)| total > top) {
                    choice = Some((total, p));
                }
            }
            best[q][t] = choice;
        }
    }
    let last = query.len() - 1;
    let (mut at, (score, _)) = best[last]
        .iter()
        .enumerate()
        .filter_map(|(t, entry)| entry.map(|entry| (t, entry)))
        .max_by_key(|(_, (score, _))| *score)?;
    let mut positions = vec![at];
    for q in (1..=last).rev() {
        at = best[q][at]?.1;
        positions.push(at);
    }
    positions.reverse();
    Some(Match { score, positions })
}

/// A command that matched a palette query.
pub struct Hit {
    /// Index into [`Registry::commands`].
    pub index: usize,
    pub score: i32,
    /// Matched character indices within the command's label.
    pub label_positions: Vec<usize>,
}

/// Rank commands for a palette query. An empty query lists them all in registry order.
pub fn search(registry: &Registry, query: &str) -> Vec<Hit> {
    let mut hits: Vec<Hit> = registry
        .commands()
        .iter()
        .enumerate()
        .filter_map(|(index, command)| {
            let prefix = command.category.chars().count() + 1;
            let text = format!("{} {}", command.category, command.label);
            let found = fuzzy(query, &text)?;
            Some(Hit {
                index,
                score: found.score,
                label_positions: found
                    .positions
                    .into_iter()
                    .filter_map(|position| position.checked_sub(prefix))
                    .collect(),
            })
        })
        .collect();
    if !query.trim().is_empty() {
        hits.sort_by_key(|hit| std::cmp::Reverse(hit.score));
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> CommandState {
        CommandState {
            has_selection: true,
            play: PlayState::Editing,
            can_undo: true,
            can_redo: true,
            importing: false,
        }
    }

    fn registry() -> Registry {
        let (mut registry, warning) = Registry::new(None);
        assert!(warning.is_none());
        registry.sync(&[("sky", "Sky")]);
        registry
    }

    #[test]
    fn fuzzy_matches_subsequences_and_rejects_the_rest() {
        let found = fuzzy("dup", "Edit Duplicate").expect("matches");
        assert_eq!(found.positions, vec![5, 6, 7]);
        assert!(fuzzy("DUP", "edit duplicate").is_some());
        assert!(fuzzy("zzz", "Edit Duplicate").is_none());
        assert!(fuzzy("ab", "ba").is_none());
        assert!(fuzzy("longer than text", "text").is_none());
        let all = fuzzy("", "anything").expect("empty query matches");
        assert!(all.positions.is_empty());
    }

    #[test]
    fn fuzzy_prefers_word_starts_and_consecutive_runs() {
        let word = fuzzy("fs", "Frame Selection").expect("matches");
        let scattered = fuzzy("fs", "Offset").expect("matches");
        assert!(word.score > scattered.score);
        let run = fuzzy("sel", "Select").expect("matches");
        let spread = fuzzy("sel", "Save Layout").expect("matches");
        assert!(run.score > spread.score);
    }

    #[test]
    fn search_ranks_the_closest_command_first() {
        let registry = registry();
        let hits = search(&registry, "dup");
        let first = &registry.commands()[hits[0].index];
        assert_eq!(first.id, id::DUPLICATE);
        let hits = search(&registry, "save as");
        assert_eq!(registry.commands()[hits[0].index].id, id::SAVE_AS);
        // Category words match too, and the extension panel is searchable.
        assert!(
            search(&registry, "show sky")
                .iter()
                .any(|hit| registry.commands()[hit.index].id == "panel.ext.sky")
        );
        assert_eq!(search(&registry, "").len(), registry.commands().len());
    }

    #[test]
    fn shortcuts_round_trip_through_text() {
        for text in ["Ctrl+Shift+S", "F2", "Delete", "Ctrl+Alt+Z", "Home"] {
            let shortcut = Shortcut::parse(text).expect(text);
            assert_eq!(shortcut.label(), text);
        }
        assert_eq!(Shortcut::parse("cmd+d"), Some(Shortcut::ctrl(Key::D)));
        assert!(Shortcut::parse("Ctrl+").is_none());
        assert!(Shortcut::parse("Hyper+Q").is_none());
        assert!(Shortcut::parse("Ctrl+NotAKey").is_none());
    }

    #[test]
    fn default_shortcuts_are_unique() {
        let registry = registry();
        for command in registry.commands() {
            for shortcut in &command.defaults {
                assert!(
                    registry.conflicts(&command.id, *shortcut).is_empty(),
                    "{} clashes on {}",
                    command.id,
                    shortcut.label()
                );
            }
        }
        // Every hard-coded shortcut the editor shipped with is still bound.
        for (id, label) in [
            (id::SAVE_AS, "Ctrl+Shift+S"),
            (id::SAVE, "Ctrl+S"),
            (id::OPEN, "Ctrl+O"),
            (id::NEW, "Ctrl+N"),
            (id::REDO, "Ctrl+Shift+Z"),
            (id::REDO, "Ctrl+Y"),
            (id::UNDO, "Ctrl+Z"),
            (id::DUPLICATE, "Ctrl+D"),
            (id::DELETE, "Delete"),
            (id::PLAY_TOGGLE, "Ctrl+P"),
            (id::RENAME, "F2"),
            (id::FRAME, "F"),
            (id::RESET_VIEW, "Home"),
            (id::TOOL_MOVE, "W"),
            (id::PALETTE, "Ctrl+Shift+P"),
            (id::PALETTE, "F1"),
        ] {
            let shortcut = Shortcut::parse(label).expect(label);
            assert!(registry.bindings(id).contains(&shortcut), "{id} {label}");
        }
    }

    #[test]
    fn conflicts_are_detected_and_assign_takes_the_key_over() {
        let mut registry = registry();
        let duplicate = Shortcut::ctrl(Key::D);
        let clashes = registry.conflicts(id::GROUP, duplicate);
        assert_eq!(clashes.len(), 1);
        assert_eq!(clashes[0].id, id::DUPLICATE);
        assert!(registry.conflicts(id::DUPLICATE, duplicate).is_empty());

        registry.assign(id::GROUP, duplicate, false);
        assert_eq!(registry.bindings(id::GROUP), [duplicate]);
        assert!(registry.bindings(id::DUPLICATE).is_empty());
        // Adding keeps the existing binding.
        registry.assign(id::GROUP, Shortcut::ctrl(Key::G), true);
        assert_eq!(registry.bindings(id::GROUP).len(), 2);
        registry.reset_all();
        assert_eq!(registry.bindings(id::DUPLICATE), [duplicate]);
        assert!(registry.bindings(id::GROUP).is_empty());
        assert!(registry.is_default(id::GROUP));
    }

    #[test]
    fn disabled_reasons_explain_play_and_selection() {
        let mut state = state();
        assert!(Gate::StructuralSelection.disabled(&state).is_none());
        state.play = PlayState::Playing;
        for gate in [
            Gate::Structural,
            Gate::StructuralSelection,
            Gate::Undo,
            Gate::Redo,
        ] {
            assert_eq!(gate.disabled(&state), Some(PLAY_REASON));
        }
        assert!(Gate::Stop.disabled(&state).is_none());
        assert!(Gate::PlayStart.disabled(&state).is_some());
        assert!(Gate::Tool.disabled(&state).is_some());
        state.play = PlayState::Editing;
        state.has_selection = false;
        assert_eq!(
            Gate::Selection.disabled(&state),
            Some("Select an object first")
        );
        assert!(Gate::Stop.disabled(&state).is_some());
    }

    #[test]
    fn keybindings_save_and_load_across_restarts() {
        let directory = tempfile::tempdir().expect("temp dir");
        let path = directory
            .path()
            .join("Framework3D")
            .join("keybindings.json");

        let (mut first, warning) = Registry::new(Some(path.clone()));
        assert!(warning.is_none());
        assert!(!path.exists(), "defaults write nothing");
        assert!(
            first
                .assign(id::GROUP, Shortcut::ctrl(Key::G), false)
                .is_none()
        );
        first.assign(id::DELETE, Shortcut::key(Key::Backspace), false);
        first.set_bindings(id::SHOW_HISTORY, Vec::new());
        assert!(path.exists());

        let (second, warning) = Registry::new(Some(path.clone()));
        assert!(warning.is_none());
        assert_eq!(second.bindings(id::GROUP), [Shortcut::ctrl(Key::G)]);
        assert_eq!(second.bindings(id::DELETE), [Shortcut::key(Key::Backspace)]);
        assert_eq!(second.bindings(id::UNDO), [Shortcut::ctrl(Key::Z)]);
        assert!(!second.is_default(id::DELETE));

        // Resetting rewrites the file, so a third start is back to defaults.
        let mut second = second;
        second.reset_all();
        let (third, _) = Registry::new(Some(path));
        assert_eq!(third.bindings(id::DELETE), [Shortcut::key(Key::Delete)]);
    }

    #[test]
    fn a_damaged_or_partly_unreadable_file_falls_back_with_a_warning() {
        let directory = tempfile::tempdir().expect("temp dir");
        let path = directory.path().join("keybindings.json");

        std::fs::write(&path, "not json").expect("write");
        let (registry, warning) = Registry::new(Some(path.clone()));
        assert!(warning.expect("warned").contains("using defaults"));
        assert_eq!(registry.bindings(id::SAVE), [Shortcut::ctrl(Key::S)]);

        std::fs::write(
            &path,
            r#"{"version":1,"bindings":{"edit.group":["Ctrl+G","Bogus+Q"],"edit.delete":[]}}"#,
        )
        .expect("write");
        let (registry, warning) = Registry::new(Some(path));
        assert!(warning.expect("warned").contains("Bogus+Q"));
        assert_eq!(registry.bindings(id::GROUP), [Shortcut::ctrl(Key::G)]);
        assert!(
            registry.bindings(id::DELETE).is_empty(),
            "explicitly unbound"
        );
    }

    /// Run one frame with `key` pressed and return the command that fired.
    fn press(
        registry: &Registry,
        key: Key,
        modifiers: Modifiers,
        state: CommandState,
        typing: bool,
    ) -> Option<String> {
        let ctx = egui::Context::default();
        let mut fired = None;
        let _ = ctx.run(
            egui::RawInput {
                modifiers,
                events: vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                }],
                ..Default::default()
            },
            |ctx| fired = registry.poll(ctx, &state, typing),
        );
        fired
    }

    #[test]
    fn poll_fires_exact_matches_and_respects_gates_and_typing() {
        let registry = registry();
        let ctrl = Modifiers::COMMAND;
        let shift_ctrl = Modifiers::COMMAND.plus(Modifiers::SHIFT);
        assert_eq!(
            press(&registry, Key::Z, ctrl, state(), false).as_deref(),
            Some(id::UNDO)
        );
        assert_eq!(
            press(&registry, Key::Z, shift_ctrl, state(), false).as_deref(),
            Some(id::REDO)
        );
        assert_eq!(
            press(&registry, Key::S, shift_ctrl, state(), false).as_deref(),
            Some(id::SAVE_AS)
        );
        assert_eq!(
            press(&registry, Key::W, Modifiers::NONE, state(), false).as_deref(),
            Some(id::TOOL_MOVE)
        );
        // Shift+W is not W.
        assert_eq!(
            press(&registry, Key::W, Modifiers::SHIFT, state(), false),
            None
        );
        assert_eq!(
            press(&registry, Key::F1, Modifiers::NONE, state(), true).as_deref(),
            Some(id::PALETTE)
        );

        // Typing keeps plain and edit keys for the text field; file commands still work.
        assert_eq!(press(&registry, Key::Z, ctrl, state(), true), None);
        assert_eq!(
            press(&registry, Key::S, ctrl, state(), true).as_deref(),
            Some(id::SAVE)
        );

        // Delete does nothing without a selection or while playing.
        let mut idle = state();
        idle.has_selection = false;
        assert_eq!(
            press(&registry, Key::Delete, Modifiers::NONE, idle, false),
            None
        );
        let mut playing = state();
        playing.play = PlayState::Playing;
        assert_eq!(
            press(&registry, Key::Delete, Modifiers::NONE, playing, false),
            None
        );
        assert_eq!(
            press(&registry, Key::P, ctrl, playing, false).as_deref(),
            Some(id::PLAY_TOGGLE)
        );
    }
}
