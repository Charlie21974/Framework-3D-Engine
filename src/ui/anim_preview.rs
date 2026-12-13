//! The Animation panel: preview clips and locomotion on the selected character in the editor,
//! and edit the real `animator` component (locomotion mapping, strides, libraries, foot IK).
//!
//! Preview never touches the scene. It skins the character to a chosen pose through
//! [`Preview`] and hands the parts to the renderer; clearing them restores the bind pose.
//! Only edits to the component data are reported as scene changes (one undo step each).

use std::time::Duration;

use eframe::egui::{self, Color32, ProgressBar, RichText, Ui};
use serde_json::{Map, Value};

use crate::{
    animation::{
        locomotion::{Facing, Input},
        pose::Skeleton,
        system::{ANIMATOR, Animation, Preview, SharedOutput},
    },
    assets::Asset,
    components,
    scene::Scene,
    scripting::ScriptRoot,
};

/// Frame rate used for the frame readout. Clips store seconds, so this is display only.
pub const DISPLAY_FPS: f32 = 30.0;

/// Locomotion slots in blend order, with the aliases the runtime matches (see
/// `animation::locomotion`). Explicit names match whole names, ignoring case.
pub const SLOTS: [(&str, &[&str]); 5] = [
    ("idle", &["idle", "idle_loop"]),
    ("walk", &["walk", "walk_loop"]),
    ("run", &["run", "sprint_loop", "jog", "sprint"]),
    ("jump", &["jump_start", "jump"]),
    ("fall", &["fall", "jump_loop"]),
];

const LEG_PARTS: [(&str, &[&str]); 3] = [
    ("thigh", &["upperleg", "thigh", "upleg"]),
    ("calf", &["lowerleg", "calf", "leg", "shin"]),
    ("foot", &["foot", "ankle"]),
];

// ---------------------------------------------------------------------------------------
// Pure logic (unit tested)
// ---------------------------------------------------------------------------------------

/// One line of the clip list.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub name: String,
    pub source: String,
    pub duration: f32,
}

/// Indices of rows whose name or source contains every word of `query`, ignoring case.
pub fn filter_rows(rows: &[Row], query: &str) -> Vec<usize> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    rows.iter()
        .enumerate()
        .filter(|(_, row)| {
            let hay = format!("{} {}", row.name, row.source).to_lowercase();
            words.iter().all(|word| hay.contains(word))
        })
        .map(|(i, _)| i)
        .collect()
}

/// Frame number shown for `time` seconds.
pub fn frame_at(time: f32, fps: f32) -> u32 {
    (time.max(0.0) * fps).round() as u32
}

/// Seconds at the start of `frame`.
#[cfg(test)]
pub fn time_at(frame: u32, fps: f32) -> f32 {
    frame as f32 / fps
}

/// Advance a preview clock. Returns the new time and whether a non-looping clip ended.
pub fn advance(time: f32, delta: f32, duration: f32, looping: bool) -> (f32, bool) {
    if duration <= 0.0 {
        return (0.0, !looping);
    }
    let next = time + delta;
    if looping {
        (next.rem_euclid(duration), false)
    } else if next >= duration {
        (duration, true)
    } else {
        (next.max(0.0), false)
    }
}

/// Set (`Some`) or clear (`None`) one `locomotion` field of an animator component value.
/// An emptied `locomotion` object is removed so default components stay default.
pub fn set_locomotion_field(animator: &mut Value, path: &[&str], value: Option<Value>) {
    let Some(root) = animator.as_object_mut() else {
        return;
    };
    let loco = root
        .entry("locomotion")
        .or_insert_with(|| Value::Object(Map::new()));
    let mut cursor = loco;
    for (i, key) in path.iter().enumerate() {
        let Some(map) = cursor.as_object_mut() else {
            return;
        };
        if i + 1 == path.len() {
            match value {
                Some(value) => {
                    map.insert((*key).to_owned(), value);
                }
                None => {
                    map.remove(*key);
                }
            }
            break;
        }
        cursor = map
            .entry((*key).to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
    }
    prune(root);
}

fn prune(root: &mut Map<String, Value>) {
    fn empty(value: &mut Value) -> bool {
        if let Some(map) = value.as_object_mut() {
            map.retain(|_, v| !empty(v));
            map.is_empty()
        } else {
            false
        }
    }
    if root.get_mut("locomotion").is_some_and(empty) {
        root.remove("locomotion");
    }
}

/// A string field of the animator's `locomotion` object (empty when unset).
pub fn locomotion_str<'a>(animator: &'a Value, path: &[&str]) -> &'a str {
    let mut cursor = animator.get("locomotion");
    for key in path {
        cursor = cursor.and_then(|v| v.get(*key));
    }
    cursor.and_then(Value::as_str).unwrap_or("")
}

fn locomotion_bool(animator: &Value, key: &str) -> bool {
    animator
        .get("locomotion")
        .and_then(|v| v.get(key))
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

fn locomotion_f32(animator: &Value, key: &str, default: f32) -> f32 {
    animator
        .get("locomotion")
        .and_then(|v| v.get(key))
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

/// The clip a locomotion slot resolves to: the explicit name when set, else the best alias
/// match. Mirrors the runtime's matching so the panel shows what Play will use.
pub fn resolve_slot(names: &[&str], explicit: &str, aliases: &[&str]) -> Option<usize> {
    if !explicit.is_empty() {
        return names.iter().position(|n| n.eq_ignore_ascii_case(explicit));
    }
    names
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let name = n.to_ascii_lowercase();
            aliases
                .iter()
                .enumerate()
                .filter(|(_, key)| name.contains(**key))
                .map(|(priority, key)| (name != **key, priority, name.len(), i))
                .min()
        })
        .min()
        .map(|(.., i)| i)
}

fn normalized(name: &str) -> String {
    name.rsplit(':')
        .next()
        .unwrap_or(name)
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The joint an IK role resolves to: the explicit name, else a Left/Right (or L/R) match.
pub fn detect_bone(names: &[String], explicit: &str, side: &str, keys: &[&str]) -> Option<usize> {
    names.iter().position(|name| {
        if !explicit.is_empty() {
            return name.eq_ignore_ascii_case(explicit);
        }
        let n = normalized(name);
        keys.iter().any(|key| {
            if side.is_empty() {
                return n == *key;
            }
            [side, &side[..1]]
                .iter()
                .any(|p| n == format!("{p}{key}") || n == format!("{key}{p}"))
        })
    })
}

/// Walk speed, run speed and rising flag to target blend weights `[idle, walk, run, jump,
/// fall]`, the same shaping the runtime applies before smoothing.
pub fn target_weights(speed: f32, walk: f32, run: f32, air: f32, rising: f32) -> [f32; 5] {
    let walk = walk.max(0.1);
    let moving = (speed / (walk * 0.4)).clamp(0.0, 1.0);
    let fast = ((speed - walk) / (run - walk).max(0.1)).clamp(0.0, 1.0);
    let ground = 1.0 - air;
    [
        (1.0 - moving) * ground,
        (moving - fast) * ground,
        fast * ground,
        rising * air,
        (1.0 - rising) * air,
    ]
}

/// Smoothed display weights, converging on [`target_weights`] like the runtime's parameters.
#[derive(Default)]
struct Smoothed {
    speed: f32,
    air: f32,
    rising: f32,
}

impl Smoothed {
    fn step(
        &mut self,
        speed: f32,
        air: bool,
        vertical: f32,
        dt: f32,
        walk: f32,
        run: f32,
    ) -> [f32; 5] {
        let t = 1.0 - (-14.0 * dt).exp();
        self.speed += (speed - self.speed) * t;
        self.air += (if air { 1.0 } else { 0.0 } - self.air) * t;
        let rising = (0.5 + vertical * 0.5).clamp(0.0, 1.0);
        self.rising += (rising - self.rising) * t;
        target_weights(self.speed, walk, run, self.air, self.rising)
    }
}

/// Make a library path for the component: relative to the project folder when inside it.
pub fn library_reference(path: &std::path::Path, root: &std::path::Path) -> String {
    // Files in the installed asset library are stored relative to it, which the animation
    // system resolves on any machine (and the exporter can package).
    let library = crate::library::installed().map(|library| library.root());
    path.strip_prefix(root)
        .ok()
        .or_else(|| library.and_then(|library| path.strip_prefix(library).ok()))
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

// ---------------------------------------------------------------------------------------
// Panel
// ---------------------------------------------------------------------------------------

/// What the host lends the panel each frame.
pub struct Env<'a> {
    pub assets: &'a [Asset],
    pub root: &'a ScriptRoot,
    /// The renderer's skinned-parts channel (`Animation::output()` of the runtime).
    pub output: &'a SharedOutput,
    /// True while the game is running; preview then yields to the runtime.
    pub playing: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Clip,
    Locomotion,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Air {
    Grounded,
    Rising,
    Falling,
}

struct Active {
    key: (u32, String, usize),
    preview: Preview,
    rows: Vec<Row>,
}

/// Editor state of the Animation panel. Keep one in the app and call [`Self::ui`] from an
/// `Extension` and [`Self::end_frame`] once per frame.
pub struct AnimationPanel {
    loader: Animation,
    active: Option<Active>,
    failed: Option<((u32, String, usize), String)>,
    filter: String,
    clip: Option<String>,
    mode: Mode,
    playing: bool,
    looping: bool,
    rate: f32,
    time: f32,
    loco_speed: f32,
    air: Air,
    smoothed: Smoothed,
    weights: [f32; 5],
    model_buf: String,
    editing_model: bool,
    dirty: bool,
    shown: bool,
    drawn: bool,
}

impl Default for AnimationPanel {
    fn default() -> Self {
        Self {
            loader: Animation::default(),
            active: None,
            failed: None,
            filter: String::new(),
            clip: None,
            mode: Mode::Clip,
            playing: true,
            looping: true,
            rate: 1.0,
            time: 0.0,
            loco_speed: 0.0,
            air: Air::Grounded,
            smoothed: Smoothed::default(),
            weights: [0.0; 5],
            model_buf: String::new(),
            editing_model: false,
            dirty: true,
            shown: false,
            drawn: false,
        }
    }
}

impl AnimationPanel {
    /// Call once per frame after the editor UI ran. If the panel was not drawn (tab closed
    /// or hidden) the preview is removed so the character returns to its bind pose.
    pub fn end_frame(&mut self, output: &SharedOutput) {
        if !self.drawn {
            self.release(output);
        }
        self.drawn = false;
    }

    fn release(&mut self, output: &SharedOutput) {
        if self.shown {
            *output.borrow_mut() = Some(Vec::new());
            self.shown = false;
        }
        self.active = None;
        self.dirty = true;
    }

    /// Draw the panel. Returns true when the animator component changed.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        scene: &mut Scene,
        selected: Option<u32>,
        env: &Env<'_>,
    ) -> bool {
        self.drawn = true;
        self.loader.project_root = Some(env.root.clone());
        let Some(id) = selected.filter(|id| scene.entity(*id).is_some()) else {
            self.release(env.output);
            empty_state(
                ui,
                "Select a character to preview and set up its animation.",
            );
            return false;
        };
        // Clicking a character picks one of its mesh parts: use the nearest animator ancestor.
        let id = animator_owner(scene, id).unwrap_or(id);
        let component = scene
            .entity(id)
            .and_then(|e| e.components.get(ANIMATOR))
            .cloned();
        let Some(mut animator) = component else {
            self.release(env.output);
            return add_animator(ui, scene, id);
        };
        if env.playing {
            // The runtime owns the skinned output now; do not clear it.
            self.shown = false;
            self.active = None;
            self.dirty = true;
            empty_state(
                ui,
                "Preview is paused while the game is playing. Stop to preview again.",
            );
            return false;
        }

        self.sync(scene, id, &animator, env);
        let mut changed = false;
        changed |= self.model_section(ui, &mut animator, env);
        let loaded = self.active.is_some();
        if let Some((_, error)) = &self.failed
            && !loaded
        {
            ui.colored_label(Color32::LIGHT_RED, error);
        }
        if loaded {
            self.clip_section(ui);
            changed |= self.locomotion_section(ui, scene, id, &mut animator, env);
            changed |= self.ik_section(ui, &mut animator);
        }
        if changed {
            match components::info(ANIMATOR).map(|info| (info.validate)(&animator)) {
                Some(Ok(())) => {
                    if let Some(entity) = scene.entity_mut(id) {
                        entity.components.insert(ANIMATOR.into(), animator);
                    }
                }
                Some(Err(error)) => {
                    ui.colored_label(Color32::LIGHT_RED, error);
                    changed = false;
                }
                None => changed = false,
            }
        }
        self.drive(ui, scene, env);
        changed
    }

    /// Rebuild the preview when the entity or its component data changed.
    fn sync(&mut self, scene: &Scene, id: u32, animator: &Value, env: &Env<'_>) {
        let key = (id, animator.to_string(), env.assets.len());
        if self.active.as_ref().is_some_and(|a| a.key == key)
            || self.failed.as_ref().is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let same_entity = self.active.as_ref().is_some_and(|a| a.key.0 == id);
        if !same_entity {
            self.release(env.output);
            self.clip = None;
            self.time = 0.0;
            self.loco_speed = 0.0;
        }
        match self.loader.preview(scene, env.assets, id) {
            Ok(preview) => {
                let rows = preview
                    .model
                    .clips
                    .iter()
                    .zip(&preview.sources)
                    .map(|(clip, source)| Row {
                        name: clip.name.clone(),
                        source: source.clone(),
                        duration: clip.duration,
                    })
                    .collect();
                self.failed = None;
                self.active = Some(Active { key, preview, rows });
            }
            Err(error) => {
                self.active = None;
                self.failed = Some((key, error));
            }
        }
        self.dirty = true;
    }

    fn model_section(&mut self, ui: &mut Ui, animator: &mut Value, env: &Env<'_>) -> bool {
        let current = animator
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !self.editing_model {
            self.model_buf = current.clone();
        }
        let mut model = None;
        ui.horizontal(|ui| {
            ui.label("Model");
            let edit = ui
                .add(egui::TextEdit::singleline(&mut self.model_buf).desired_width(f32::INFINITY));
            self.editing_model = edit.has_focus();
            if edit.lost_focus() && self.model_buf != current {
                model = Some(self.model_buf.clone());
            }
        });
        if ui.button("Browse model…").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_directory(env.root.get())
                .add_filter("glTF", &["glb", "gltf"])
                .pick_file()
        {
            model = Some(library_reference(&path, &env.root.get()));
        }
        if let Some(model) = model
            && let Some(map) = animator.as_object_mut()
        {
            map.insert("model".into(), Value::String(model));
            return true;
        }
        false
    }

    fn clip_section(&mut self, ui: &mut Ui) {
        let Some(active) = &self.active else { return };
        let rows = active.rows.clone();
        egui::CollapsingHeader::new("Clips")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Search");
                    ui.text_edit_singleline(&mut self.filter);
                });
                let visible = filter_rows(&rows, &self.filter);
                ui.weak(format!("{} of {} clips", visible.len(), rows.len()));
                egui::ScrollArea::vertical()
                    .id_salt("anim_clips")
                    .max_height(180.0)
                    .show(ui, |ui| {
                        for &i in &visible {
                            let row = &rows[i];
                            let on = self.clip.as_deref() == Some(row.name.as_str())
                                && self.mode == Mode::Clip;
                            let label =
                                format!("{}   [{}]   {:.2}s", row.name, row.source, row.duration);
                            if ui.selectable_label(on, label).clicked() {
                                self.clip = Some(row.name.clone());
                                self.mode = Mode::Clip;
                                self.time = 0.0;
                                self.playing = true;
                                self.dirty = true;
                            }
                        }
                    });
                if self.mode == Mode::Clip {
                    self.transport(ui, &rows);
                }
            });
    }

    fn transport(&mut self, ui: &mut Ui, rows: &[Row]) {
        let Some(row) = self
            .clip
            .as_ref()
            .and_then(|name| rows.iter().find(|r| &r.name == name))
        else {
            ui.weak("Select a clip to preview it on the character.");
            return;
        };
        let duration = row.duration;
        ui.horizontal(|ui| {
            if ui
                .button(if self.playing { "Pause" } else { "Play" })
                .clicked()
            {
                if !self.playing && !self.looping && self.time >= duration {
                    self.time = 0.0;
                }
                self.playing = !self.playing;
            }
            ui.checkbox(&mut self.looping, "Loop");
            ui.label("Speed");
            ui.add(
                egui::DragValue::new(&mut self.rate)
                    .range(0.1..=4.0)
                    .speed(0.02)
                    .suffix("x"),
            );
        });
        let mut time = self.time;
        let scrub = ui.add(
            egui::Slider::new(&mut time, 0.0..=duration.max(0.001))
                .show_value(false)
                .text("Time"),
        );
        if scrub.changed() {
            self.time = time;
            self.playing = false;
            self.dirty = true;
        }
        ui.monospace(format!(
            "{:.2}s / {:.2}s    frame {} / {} @ {DISPLAY_FPS:.0} fps",
            self.time,
            duration,
            frame_at(self.time, DISPLAY_FPS),
            frame_at(duration, DISPLAY_FPS)
        ));
    }

    fn locomotion_section(
        &mut self,
        ui: &mut Ui,
        scene: &Scene,
        id: u32,
        animator: &mut Value,
        env: &Env<'_>,
    ) -> bool {
        let Some(active) = &self.active else {
            return false;
        };
        let names: Vec<String> = active.rows.iter().map(|r| r.name.clone()).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let has_driver = active.preview.has_locomotion();
        let mut changed = false;
        egui::CollapsingHeader::new("Locomotion")
            .default_open(true)
            .show(ui, |ui| {
                ui.weak(
                    "Applies to a model that also has a Character Controller. Empty overrides \
                     use the automatic match.",
                );
                let current = locomotion_str(animator, &["facing"]).to_owned();
                let mut facing = Facing::ALL
                    .iter()
                    .find(|(f, _)| serde_json::to_value(f).ok().and_then(|v| v.as_str().map(str::to_owned)).as_deref() == Some(current.as_str()))
                    .map_or(Facing::Auto, |(f, _)| *f);
                let label = Facing::ALL.iter().find(|(f, _)| *f == facing).map_or("Auto", |(_, l)| *l);
                let before = facing;
                egui::ComboBox::from_label("Model facing")
                    .selected_text(label)
                    .show_ui(ui, |ui| {
                        for (value, text) in Facing::ALL {
                            ui.selectable_value(&mut facing, value, text);
                        }
                    })
                    .response
                    .on_hover_text("If the character walks backwards (looks the wrong way while moving), switch between Faces forward and Faces backward.");
                if facing != before {
                    set_locomotion_field(
                        animator,
                        &["facing"],
                        (facing != Facing::Auto).then(|| serde_json::to_value(facing).unwrap()),
                    );
                    changed = true;
                }
                let mut enabled = locomotion_bool(animator, "enabled");
                if ui.checkbox(&mut enabled, "Automatic locomotion").changed() {
                    set_locomotion_field(
                        animator,
                        &["enabled"],
                        (!enabled).then_some(Value::Bool(false)),
                    );
                    changed = true;
                }
                for (slot, aliases) in SLOTS {
                    let explicit = locomotion_str(animator, &[slot]).to_owned();
                    let auto = resolve_slot(&refs, "", aliases).map(|i| names[i].as_str());
                    let shown = if explicit.is_empty() {
                        match auto {
                            Some(name) => format!("Auto: {name}"),
                            None => "Auto: none found".to_owned(),
                        }
                    } else {
                        explicit.clone()
                    };
                    ui.horizontal(|ui| {
                        ui.label(format!("{:<5}", capitalize(slot)));
                        egui::ComboBox::from_id_salt(("loco_slot", slot))
                            .width(220.0)
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(explicit.is_empty(), "Auto").clicked() {
                                    set_locomotion_field(animator, &[slot], None);
                                    changed = true;
                                }
                                for name in &names {
                                    if ui.selectable_label(&explicit == name, name).clicked() {
                                        set_locomotion_field(
                                            animator,
                                            &[slot],
                                            Some(Value::String(name.clone())),
                                        );
                                        changed = true;
                                    }
                                }
                            });
                        if !explicit.is_empty() && resolve_slot(&refs, &explicit, aliases).is_none()
                        {
                            ui.colored_label(Color32::LIGHT_RED, "not found");
                        }
                    });
                }
                for (key, default, label) in [
                    ("walk_stride", 1.3, "Walk stride (m per loop)"),
                    ("run_stride", 5.5, "Run stride (m per loop)"),
                ] {
                    let mut value = locomotion_f32(animator, key, default);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::DragValue::new(&mut value)
                                    .range(0.01..=50.0)
                                    .speed(0.05)
                                    .suffix(" m"),
                            )
                            .changed()
                        {
                            let stored = ((value - default).abs() > f32::EPSILON)
                                .then(|| serde_json::json!(value));
                            set_locomotion_field(animator, &[key], stored);
                            changed = true;
                        }
                        ui.label(label);
                    });
                }
                changed |= self.libraries(ui, animator, env);
                ui.separator();
                self.locomotion_preview(ui, scene, id, has_driver);
            });
        changed
    }

    fn libraries(&mut self, ui: &mut Ui, animator: &mut Value, env: &Env<'_>) -> bool {
        let mut changed = false;
        ui.label(RichText::new("Animation libraries").strong());
        let mut libraries: Vec<String> = animator
            .get("libraries")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let mut remove = None;
        for (i, path) in libraries.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui.small_button("Remove").clicked() {
                    remove = Some(i);
                }
                ui.label(path).on_hover_text(path);
            });
        }
        if libraries.is_empty() {
            ui.weak("None linked. Clips from a library are retargeted by joint name.");
        }
        if let Some(i) = remove {
            libraries.remove(i);
            changed = true;
        }
        if ui.button("Add animation library…").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_directory(env.root.get())
                .add_filter("glTF animation library", &["glb", "gltf"])
                .pick_file()
        {
            let reference = library_reference(&path, &env.root.get());
            if !libraries.contains(&reference) {
                libraries.push(reference);
                changed = true;
            }
        }
        if changed && let Some(map) = animator.as_object_mut() {
            if libraries.is_empty() {
                map.remove("libraries");
            } else {
                map.insert("libraries".into(), serde_json::json!(libraries));
            }
        }
        changed
    }

    fn locomotion_preview(&mut self, ui: &mut Ui, scene: &Scene, id: u32, has_driver: bool) {
        ui.label(RichText::new("Locomotion preview").strong());
        if !has_driver {
            ui.weak("Needs an idle clip and at least one walk or run clip.");
            return;
        }
        let (_, run) = character_speeds(scene, id);
        let on = self.mode == Mode::Locomotion;
        if ui.selectable_label(on, "Preview locomotion").clicked() {
            self.mode = if on { Mode::Clip } else { Mode::Locomotion };
            self.smoothed = Smoothed::default();
            self.dirty = true;
        }
        if self.mode != Mode::Locomotion {
            return;
        }
        ui.add(egui::Slider::new(&mut self.loco_speed, 0.0..=run.max(0.1)).text("Speed (m/s)"));
        ui.horizontal(|ui| {
            for (air, label) in [
                (Air::Grounded, "Grounded"),
                (Air::Rising, "Jumping"),
                (Air::Falling, "Falling"),
            ] {
                ui.selectable_value(&mut self.air, air, label);
            }
        });
        for ((name, _), w) in SLOTS.iter().zip(self.weights) {
            ui.horizontal(|ui| {
                ui.label(format!("{:<5}", capitalize(name)));
                ui.add(
                    ProgressBar::new(w)
                        .desired_width(160.0)
                        .text(format!("{w:.2}")),
                );
            });
        }
    }

    fn ik_section(&mut self, ui: &mut Ui, animator: &mut Value) -> bool {
        let Some(active) = &self.active else {
            return false;
        };
        let skeleton: &Skeleton = &active.preview.model.skeleton;
        let names: Vec<String> = skeleton.joints.iter().map(|j| j.name.clone()).collect();
        let mut changed = false;
        egui::CollapsingHeader::new("Foot IK")
            .default_open(false)
            .show(ui, |ui| {
                let mut ik = locomotion_bool(animator, "ik");
                if ui.checkbox(&mut ik, "Foot IK (two-bone, ground adaptation)").changed() {
                    set_locomotion_field(animator, &["ik"], (!ik).then_some(Value::Bool(false)));
                    changed = true;
                }
                let pelvis_explicit = locomotion_str(animator, &["pelvis"]).to_owned();
                let mut found_all = true;
                for side in ["left", "right"] {
                    ui.label(RichText::new(capitalize(side)).strong());
                    for (part, keys) in LEG_PARTS {
                        let explicit = locomotion_str(animator, &[side, part]).to_owned();
                        let detected = detect_bone(&names, &explicit, side, keys);
                        found_all &= detected.is_some();
                        let text = match (detected, explicit.is_empty()) {
                            (Some(i), true) => format!("Auto: {}", names[i]),
                            (Some(i), false) => names[i].clone(),
                            (None, true) => "Auto: not found".to_owned(),
                            (None, false) => format!("{explicit} (not found)"),
                        };
                        changed |= bone_picker(ui, animator, &names, &[side, part], part, &explicit, &text);
                    }
                }
                let auto_pelvis = {
                    let l = detect_bone(&names, locomotion_str(animator, &["left", "thigh"]), "left", LEG_PARTS[0].1);
                    let r = detect_bone(&names, locomotion_str(animator, &["right", "thigh"]), "right", LEG_PARTS[0].1);
                    l.zip(r).and_then(|(a, b)| {
                        std::iter::successors(skeleton.joints[a].parent, |&i| skeleton.joints[i].parent)
                            .find(|&i| skeleton.is_descendant(b, i))
                    })
                };
                let pelvis_text = if pelvis_explicit.is_empty() {
                    auto_pelvis.map_or("Auto: not found".to_owned(), |i| format!("Auto: {}", names[i]))
                } else {
                    pelvis_explicit.clone()
                };
                changed |= bone_picker(ui, animator, &names, &["pelvis"], "pelvis", &pelvis_explicit, &pelvis_text);
                if found_all && auto_pelvis.is_some() || !pelvis_explicit.is_empty() {
                    ui.weak("All leg bones found. IK adjusts feet to the ground in Play.");
                } else {
                    ui.colored_label(
                        Color32::YELLOW,
                        "Some leg bones were not found. Gait animation works; set them above to enable IK.",
                    );
                }
            });
        changed
    }

    /// Advance the preview clock and push the skinned pose to the renderer when it changed.
    fn drive(&mut self, ui: &Ui, scene: &Scene, env: &Env<'_>) {
        let dt = ui.input(|i| i.unstable_dt).min(0.1);
        let Some(active) = &mut self.active else {
            return;
        };
        let preview = &mut active.preview;
        let pose = match self.mode {
            Mode::Clip => {
                let Some(clip) = self.clip.as_ref().and_then(|name| preview.model.clip(name))
                else {
                    if self.shown {
                        *env.output.borrow_mut() = Some(Vec::new());
                        self.shown = false;
                    }
                    return;
                };
                let duration = preview.model.clips[clip].duration;
                if self.playing {
                    let (time, ended) = advance(self.time, dt * self.rate, duration, self.looping);
                    self.time = time;
                    if ended {
                        self.playing = false;
                    }
                    self.dirty = true;
                }
                if !self.dirty {
                    return;
                }
                let clip = &preview.model.clips[clip];
                clip.pose_at(
                    &preview.model.skeleton,
                    clip.local_time(self.time, self.looping),
                )
            }
            Mode::Locomotion => {
                let input = Input {
                    speed: self.loco_speed,
                    vertical: match self.air {
                        Air::Rising => 1.0,
                        Air::Falling => -1.0,
                        Air::Grounded => 0.0,
                    },
                    grounded: self.air == Air::Grounded,
                    feet_offset: 0.0,
                    walk_speed: character_speeds(scene, preview.entity).0,
                    run_speed: character_speeds(scene, preview.entity).1,
                };
                let (walk, run) = character_speeds(scene, preview.entity);
                self.weights = self.smoothed.step(
                    self.loco_speed,
                    !input.grounded,
                    input.vertical,
                    dt.max(1e-3),
                    walk,
                    run,
                );
                let Some(pose) = preview.locomotion_pose(scene, input, dt.max(1e-3)) else {
                    return;
                };
                self.dirty = true;
                pose
            }
        };
        *env.output.borrow_mut() = Some(preview.skin(&pose));
        self.shown = true;
        self.dirty = false;
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }
}

/// The entity itself or its nearest ancestor that carries an `animator` component.
pub fn animator_owner(scene: &Scene, id: u32) -> Option<u32> {
    let mut current = Some(id);
    for _ in 0..scene.entities.len() {
        let entity = scene.entity(current?)?;
        if entity.has_component(ANIMATOR) {
            return Some(entity.id);
        }
        current = entity.parent;
    }
    None
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default()
}

/// Walk and run speed of the entity's Character Controller (engine defaults without one).
fn character_speeds(scene: &Scene, id: u32) -> (f32, f32) {
    let data = scene
        .entity(id)
        .and_then(|e| e.components.get(crate::physics::components::CHARACTER));
    let read = |key: &str, default: f32| {
        data.and_then(|v| v.get(key))
            .and_then(Value::as_f64)
            .map_or(default, |v| v as f32)
    };
    let walk = read("speed", 4.0);
    (walk, walk * read("sprint", 1.8))
}

fn empty_state(ui: &mut Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new("Animation").heading());
    ui.weak(text);
}

/// Empty state for an entity without an animator, with the real "add component" action.
fn add_animator(ui: &mut Ui, scene: &mut Scene, id: u32) -> bool {
    empty_state(
        ui,
        "This entity has no Animator component. Add one to a placed, skinned glTF model root \
         to preview its clips and set up locomotion.",
    );
    let Some(info) = components::info(ANIMATOR) else {
        return false;
    };
    if ui.button("Add Animator component").clicked()
        && let Some(entity) = scene.entity_mut(id)
    {
        entity.components.insert(ANIMATOR.into(), (info.default)());
        return true;
    }
    false
}

/// A joint dropdown writing `locomotion.<path>`; "Auto" clears the override.
fn bone_picker(
    ui: &mut Ui,
    animator: &mut Value,
    names: &[String],
    path: &[&str],
    label: &str,
    explicit: &str,
    shown: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(format!("{:<6}", capitalize(label)));
        egui::ComboBox::from_id_salt(("ik_bone", path.join(".")))
            .width(220.0)
            .selected_text(shown)
            .show_ui(ui, |ui| {
                if ui.selectable_label(explicit.is_empty(), "Auto").clicked() {
                    set_locomotion_field(animator, path, None);
                    changed = true;
                }
                egui::ScrollArea::vertical()
                    .max_height(240.0)
                    .show(ui, |ui| {
                        for name in names {
                            if ui.selectable_label(explicit == name, name).clicked() {
                                set_locomotion_field(
                                    animator,
                                    path,
                                    Some(Value::String(name.clone())),
                                );
                                changed = true;
                            }
                        }
                    });
            });
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rows() -> Vec<Row> {
        ["Idle_Loop", "Walk_Loop", "Sprint_Loop", "Jump_Start"]
            .iter()
            .enumerate()
            .map(|(i, n)| Row {
                name: (*n).into(),
                source: if i < 2 {
                    "Embedded"
                } else {
                    "UAL1_Standard.glb"
                }
                .into(),
                duration: 1.0 + i as f32,
            })
            .collect()
    }

    #[test]
    fn filtering_matches_name_and_source_words_ignoring_case() {
        let rows = rows();
        assert_eq!(filter_rows(&rows, ""), vec![0, 1, 2, 3]);
        assert_eq!(filter_rows(&rows, "WALK"), vec![1]);
        assert_eq!(filter_rows(&rows, "loop ual1"), vec![2]);
        assert!(filter_rows(&rows, "swim").is_empty());
    }

    #[test]
    fn frames_and_times_convert_and_the_clock_loops_or_stops() {
        assert_eq!(frame_at(1.0, 30.0), 30);
        assert_eq!(frame_at(-1.0, 30.0), 0);
        assert!((time_at(15, 30.0) - 0.5).abs() < 1e-6);
        let (t, ended) = advance(0.9, 0.3, 1.0, true);
        assert!((t - 0.2).abs() < 1e-5 && !ended);
        assert_eq!(advance(0.9, 0.3, 1.0, false), (1.0, true));
        assert!(!advance(0.1, 0.2, 1.0, false).1);
    }

    #[test]
    fn overrides_write_explicit_names_and_clear_back_to_the_default_shape() {
        let mut animator = json!({"model": "a.glb"});
        set_locomotion_field(&mut animator, &["run"], Some(json!("Jog_Fwd_Loop")));
        set_locomotion_field(&mut animator, &["left", "foot"], Some(json!("Foot.L")));
        assert_eq!(animator["locomotion"]["run"], "Jog_Fwd_Loop");
        assert_eq!(locomotion_str(&animator, &["left", "foot"]), "Foot.L");
        assert!(crate::components::info(ANIMATOR).is_some_and(|i| (i.validate)(&animator).is_ok()));
        set_locomotion_field(&mut animator, &["run"], None);
        set_locomotion_field(&mut animator, &["left", "foot"], None);
        assert!(animator.get("locomotion").is_none());
    }

    #[test]
    fn slots_resolve_like_the_runtime() {
        let names = [
            "Idle_Loop",
            "Walk_Loop",
            "Sprint_Loop",
            "Jog_Fwd_Loop",
            "Jump_Start",
            "Jump_Loop",
        ];
        let find = |slot: usize, explicit: &str| resolve_slot(&names, explicit, SLOTS[slot].1);
        assert_eq!(find(0, ""), Some(0));
        assert_eq!(find(2, ""), Some(2));
        assert_eq!(find(2, "jog_fwd_loop"), Some(3));
        assert_eq!(find(3, ""), Some(4));
        assert_eq!(find(4, ""), Some(5));
        assert_eq!(find(1, "Missing"), None);
    }

    #[test]
    fn leg_bones_are_detected_by_side_and_overridden_by_name() {
        let names: Vec<String> = [
            "Hips", "thigh_l", "calf_l", "foot_l", "thigh_r", "calf_r", "foot_r",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (thigh, _) = LEG_PARTS[0];
        assert_eq!(
            detect_bone(&names, "", "left", LEG_PARTS[0].1),
            Some(1),
            "{thigh}"
        );
        assert_eq!(detect_bone(&names, "", "right", LEG_PARTS[2].1), Some(6));
        assert_eq!(detect_bone(&names, "Hips", "", &[]), Some(0));
        assert_eq!(detect_bone(&names, "nope", "left", LEG_PARTS[0].1), None);
    }

    #[test]
    fn target_blend_weights_sum_to_one() {
        for (speed, air, rising) in [
            (0.0, 0.0, 0.5),
            (2.0, 0.0, 0.5),
            (6.0, 0.0, 0.5),
            (3.0, 1.0, 1.0),
            (3.0, 1.0, 0.0),
        ] {
            let w = target_weights(speed, 4.0, 7.2, air, rising);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{w:?}");
        }
        assert_eq!(target_weights(0.0, 4.0, 7.2, 0.0, 0.5)[0], 1.0);
        assert_eq!(target_weights(7.2, 4.0, 7.2, 0.0, 0.5)[2], 1.0);
    }

    #[test]
    fn library_paths_are_stored_relative_to_the_project() {
        let root = std::path::Path::new("C:/proj");
        assert_eq!(
            library_reference(std::path::Path::new("C:/proj/anims/a.glb"), root),
            "anims/a.glb"
        );
        assert_eq!(
            library_reference(std::path::Path::new("D:/x/a.glb"), root),
            "D:/x/a.glb"
        );
    }
}
