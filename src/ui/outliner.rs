//! Scene outliner: the entity tree with visibility and lock toggles, drag-and-drop
//! reparenting, search, inline rename and a context menu. Folders are empty groups.
//!
//! The outliner never edits the scene itself. It returns an [`EditCommand`] so every change
//! goes through the app's undo history.

use std::collections::{HashMap, HashSet};

use eframe::egui::{
    self, Align2, Color32, Id, Key, LayerId, Order, Painter, Pos2, Rect, RichText, Sense, Stroke,
    TextEdit, Ui, WidgetInfo, WidgetType, pos2, vec2,
};

use super::{commands::PLAY_REASON, icons, theme};
use crate::{
    editor::{EditCommand, PRIMITIVES},
    scene::{Entity, Scene},
};

/// Drag-and-drop payload: the entity being moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dragged(u32);

struct Rename {
    id: u32,
    text: String,
    focused: bool,
}

/// Shortcut text the context menu shows, kept in step with the keybindings.
#[derive(Default, Clone)]
pub struct Hints {
    pub rename: String,
    pub duplicate: String,
    pub delete: String,
    pub frame: String,
}

#[derive(Default)]
pub struct Outliner {
    /// Play mode is on: structure-changing items are disabled.
    pub playing: bool,
    pub hints: Hints,
    collapsed: HashSet<u32>,
    initialized: bool,
    last_selection: Option<u32>,
    pub filter: String,
    renaming: Option<Rename>,
}

#[derive(Default)]
pub struct Output {
    pub command: Option<EditCommand>,
    /// Frame the selection in the viewport.
    pub frame: bool,
}

/// Parent → child indices, in scene order.
type Children = HashMap<Option<u32>, Vec<usize>>;

impl Outliner {
    /// Forget per-scene state (collapsed groups, rename in progress) after a scene change.
    pub fn reset(&mut self) {
        *self = Self {
            filter: std::mem::take(&mut self.filter),
            ..Self::default()
        };
    }

    pub fn start_rename(&mut self, scene: &Scene, id: u32) {
        if let Some(entity) = scene.entity(id) {
            self.renaming = Some(Rename {
                id,
                text: entity.name.clone(),
                focused: false,
            });
        }
    }

    pub fn ui(
        &mut self,
        ui: &mut Ui,
        scene: &Scene,
        selected: &mut Option<u32>,
        dirty: bool,
    ) -> Output {
        let mut output = Output::default();
        let mut children: Children = HashMap::new();
        for (index, entity) in scene.entities.iter().enumerate() {
            children.entry(entity.parent).or_default().push(index);
        }
        if !self.initialized {
            // Start with large groups closed so the tree fits on screen.
            for entity in &scene.entities {
                let count = children.get(&Some(entity.id)).map_or(0, Vec::len);
                let limit = if entity.parent.is_some() { 3 } else { 10 };
                if count > limit {
                    self.collapsed.insert(entity.id);
                }
            }
            self.initialized = true;
        }
        let reveal = selected.filter(|id| Some(*id) != self.last_selection);
        if let Some(id) = reveal {
            let mut cursor = scene.entity(id).and_then(|entity| entity.parent);
            for _ in 0..scene.entities.len() {
                let Some(parent) = cursor else { break };
                self.collapsed.remove(&parent);
                cursor = scene.entity(parent).and_then(|entity| entity.parent);
            }
        }
        self.last_selection = *selected;

        self.header(ui, scene, dirty, &mut output);
        let shown = filtered(scene, &self.filter);

        egui::ScrollArea::vertical()
            .id_salt("outliner_tree")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                let mut context = Context {
                    scene,
                    children: &children,
                    shown: shown.as_ref(),
                    selected,
                    reveal,
                    output: &mut output,
                    playing: self.playing,
                    hints: self.hints.clone(),
                };
                self.branch(ui, &mut context, None, 0);
                if scene.entities.is_empty() {
                    ui.add_space(theme::SPACE_S);
                    ui.label(
                        RichText::new("The scene is empty. Right-click to create objects.")
                            .color(theme::TEXT_FAINT),
                    );
                } else if shown.as_ref().is_some_and(HashSet::is_empty) {
                    ui.add_space(theme::SPACE_S);
                    ui.label(
                        RichText::new("No objects match the search.").color(theme::TEXT_FAINT),
                    );
                }
                background(ui, scene, selected, &mut output, self.playing);
            });
        drag_ghost(ui, scene);
        output
    }

    fn header(&mut self, ui: &mut Ui, scene: &Scene, dirty: bool, output: &mut Output) {
        let playing = self.playing;
        ui.horizontal(|ui| {
            icons::paint(ui, icons::Icon::Scene, theme::TEXT_MUTED);
            ui.add(egui::Label::new(RichText::new(&scene.name).strong()).truncate())
                .on_hover_text(&scene.name);
            if dirty {
                let (dot, response) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.0, theme::ACCENT);
                response.on_hover_text("Unsaved changes");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button("+", |ui| {
                    create_menu(ui, None, output, playing);
                })
                .response
                .on_hover_text("Create an object or folder");
                ui.label(
                    RichText::new(scene.entities.len().to_string())
                        .font(theme::small())
                        .color(theme::TEXT_FAINT),
                )
                .on_hover_text("Objects in the scene");
            });
        });
        ui.horizontal(|ui| {
            let clear = !self.filter.is_empty();
            let width = ui.available_width() - if clear { 28.0 } else { 0.0 };
            ui.add(
                TextEdit::singleline(&mut self.filter)
                    .hint_text("Search objects")
                    .desired_width(width),
            );
            if clear && ui.small_button("×").on_hover_text("Clear search").clicked() {
                self.filter.clear();
            }
        });
        ui.add_space(theme::SPACE_XS);
    }

    fn branch(
        &mut self,
        ui: &mut Ui,
        context: &mut Context<'_>,
        parent: Option<u32>,
        depth: usize,
    ) {
        let Some(indices) = context.children.get(&parent) else {
            return;
        };
        for &index in indices {
            let entity = &context.scene.entities[index];
            if context
                .shown
                .is_some_and(|shown| !shown.contains(&entity.id))
            {
                continue;
            }
            let has_children = context.children.contains_key(&Some(entity.id));
            // A search shows every match, so it opens the groups on the way.
            let open = context.shown.is_some() || !self.collapsed.contains(&entity.id);
            self.row(ui, context, entity, depth, has_children, open);
            if has_children && open {
                self.branch(ui, context, Some(entity.id), depth + 1);
            }
        }
    }

    fn row(
        &mut self,
        ui: &mut Ui,
        context: &mut Context<'_>,
        entity: &Entity,
        depth: usize,
        has_children: bool,
        open: bool,
    ) {
        let scene = context.scene;
        let id = entity.id;
        let active = *context.selected == Some(id);
        let (row, _) = ui.allocate_exact_size(
            vec2(ui.available_width(), theme::ROW_HEIGHT),
            Sense::hover(),
        );
        if context.reveal == Some(id) {
            ui.scroll_to_rect(row, None);
        }
        if !ui.is_rect_visible(row) {
            return;
        }
        let indent = (depth as f32 * 14.0).min((row.width() - 120.0).max(0.0));
        let caret =
            Rect::from_min_size(row.min + vec2(indent + 2.0, 0.0), vec2(16.0, row.height()));
        let lock =
            Rect::from_center_size(pos2(row.right() - 12.0, row.center().y), vec2(20.0, 20.0));
        let eye = lock.translate(vec2(-22.0, 0.0));
        let label = Rect::from_min_max(
            pos2(caret.right() + 2.0, row.top()),
            pos2(eye.left() - 2.0, row.bottom()),
        );

        let row_id = ui.make_persistent_id(("outliner", id));
        let item = ui.interact(row, row_id, Sense::click_and_drag());
        item.widget_info(|| {
            WidgetInfo::selected(WidgetType::SelectableLabel, true, active, &entity.name)
        });
        let caret_response =
            has_children.then(|| ui.interact(caret, row_id.with("caret"), Sense::click()));
        let eye_response = ui.interact(eye, row_id.with("eye"), Sense::click());
        let lock_response = ui.interact(lock, row_id.with("lock"), Sense::click());

        // Selection, rename and context menu.
        if item.clicked() || item.secondary_clicked() {
            *context.selected = Some(id);
        }
        if item.double_clicked() && !context.playing {
            self.start_rename(scene, id);
        }
        item.context_menu(|ui| {
            *context.selected = Some(id);
            let menu = row_menu(
                ui,
                scene,
                entity,
                &mut context.output.frame,
                context.playing,
                &context.hints,
            );
            if let Some(command) = menu {
                if matches!(command, EditCommand::Rename(..)) {
                    self.start_rename(scene, id);
                } else {
                    context.output.command = Some(command);
                }
            }
        });

        if let Some(response) = &caret_response
            && response.clicked()
        {
            if open {
                self.collapsed.insert(id);
            } else {
                self.collapsed.remove(&id);
            }
        }
        if context.playing {
            // Visibility, locks and parents are structure: read-only during Play.
            eye_response.clone().on_hover_text(PLAY_REASON);
            lock_response.clone().on_hover_text(PLAY_REASON);
        } else {
            if eye_response.clicked() {
                context.output.command = Some(EditCommand::SetHidden(id, !entity.hidden));
            }
            if lock_response.clicked() {
                context.output.command = Some(EditCommand::SetLocked(id, !entity.locked));
            }
        }

        // Drag-and-drop reparenting.
        if !context.playing {
            item.dnd_set_drag_payload(Dragged(id));
        }
        let hovered_drop = item.dnd_hover_payload::<Dragged>().map(|payload| payload.0);
        let drop_valid = |dragged: u32| can_reparent(scene, dragged, Some(id));
        if let Some(payload) = item.dnd_release_payload::<Dragged>()
            && drop_valid(payload.0)
        {
            context.output.command = Some(EditCommand::Reparent(payload.0, Some(id)));
            self.collapsed.remove(&id);
        }

        // Paint.
        let painter = ui.painter_at(row);
        let hovered = item.hovered() || eye_response.hovered() || lock_response.hovered();
        if active {
            painter.rect_filled(row, theme::RADIUS, theme::SELECTED);
            painter.rect_filled(
                Rect::from_min_max(
                    row.min + vec2(0.0, 4.0),
                    pos2(row.left() + 2.0, row.bottom() - 4.0),
                ),
                1.0,
                theme::ACCENT,
            );
        } else if hovered || item.has_focus() {
            painter.rect_filled(row, theme::RADIUS, theme::HOVER);
        }
        if let Some(dragged) = hovered_drop.filter(|dragged| *dragged != id) {
            let color = if drop_valid(dragged) {
                theme::ACCENT
            } else {
                theme::ERROR
            };
            painter.rect_stroke(
                row.shrink(1.0),
                theme::RADIUS,
                Stroke::new(1.0_f32, color),
                egui::StrokeKind::Inside,
            );
        }
        if has_children {
            icons::caret(&painter, caret.center(), open, theme::TEXT_MUTED);
        }
        let visible = scene.is_visible(id);
        let locked = scene.is_locked(id);
        let name_color = if !visible {
            theme::TEXT_FAINT
        } else if active {
            theme::TEXT
        } else {
            theme::TEXT.gamma_multiply(0.92)
        };
        let kind = if entity.mesh.is_some() {
            icons::Icon::Mesh
        } else {
            icons::Icon::Folder
        };
        icons::draw(
            &painter,
            pos2(label.left() + 8.0, row.center().y),
            kind,
            if active {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
        );
        let text_rect = Rect::from_min_max(pos2(label.left() + 20.0, row.top()), label.max);
        if self.renaming.as_ref().is_some_and(|rename| rename.id == id) {
            self.rename_field(ui, text_rect, context.output);
        } else {
            painter.with_clip_rect(text_rect).text(
                pos2(text_rect.left(), row.center().y),
                Align2::LEFT_CENTER,
                &entity.name,
                theme::body(),
                name_color,
            );
        }

        // Eye: always shown. Lock: shown when set, inherited, or on hover.
        let eye_color = toggle_color(entity.hidden, !visible, eye_response.hovered());
        icons::eye(&painter, eye.center(), !entity.hidden && visible, eye_color);
        eye_response.on_hover_text(if entity.hidden {
            "Show"
        } else if !visible {
            "Hidden by a parent group"
        } else {
            "Hide"
        });
        if locked || hovered {
            let lock_color = toggle_color(entity.locked, locked, lock_response.hovered());
            icons::lock(&painter, lock.center(), locked, lock_color);
        }
        lock_response.on_hover_text(if entity.locked {
            "Unlock"
        } else if locked {
            "Locked by a parent group"
        } else {
            "Lock: block selection and gizmo moves in the viewport"
        });
    }

    fn rename_field(&mut self, ui: &mut Ui, rect: Rect, output: &mut Output) {
        let Some(rename) = &mut self.renaming else {
            return;
        };
        let response = ui.put(
            rect.shrink2(vec2(0.0, 2.0)),
            TextEdit::singleline(&mut rename.text)
                .font(theme::body())
                .char_limit(64)
                .margin(vec2(4.0, 1.0)),
        );
        if !rename.focused {
            response.request_focus();
            rename.focused = true;
            return;
        }
        if response.lost_focus() || !response.has_focus() {
            let cancelled = ui.input(|input| input.key_pressed(Key::Escape));
            let name = rename.text.trim().to_owned();
            if !cancelled && !name.is_empty() {
                output.command = Some(EditCommand::Rename(rename.id, name));
            }
            self.renaming = None;
        }
    }
}

struct Context<'a> {
    scene: &'a Scene,
    children: &'a Children,
    shown: Option<&'a HashSet<u32>>,
    selected: &'a mut Option<u32>,
    reveal: Option<u32>,
    output: &'a mut Output,
    playing: bool,
    hints: Hints,
}

/// Explicitly set toggles are bright; inherited ones are faint; unset ones show on hover.
fn toggle_color(set: bool, effective: bool, hovered: bool) -> Color32 {
    if hovered {
        theme::TEXT
    } else if set {
        theme::TEXT_MUTED
    } else if effective {
        theme::TEXT_FAINT.gamma_multiply(0.7)
    } else {
        theme::TEXT_FAINT
    }
}

/// Entities to show for a search: every match plus its ancestors. None when not searching.
fn filtered(scene: &Scene, filter: &str) -> Option<HashSet<u32>> {
    let needle = filter.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let mut shown = HashSet::new();
    for entity in &scene.entities {
        if entity.name.to_lowercase().contains(&needle) {
            let mut cursor = Some(entity.id);
            for _ in 0..scene.entities.len() {
                let Some(id) = cursor else { break };
                if !shown.insert(id) {
                    break;
                }
                cursor = scene.entity(id).and_then(|entity| entity.parent);
            }
        }
    }
    Some(shown)
}

/// Whether `dragged` can move under `parent` (None = the scene root) and that changes something.
fn can_reparent(scene: &Scene, dragged: u32, parent: Option<u32>) -> bool {
    let Some(entity) = scene.entity(dragged) else {
        return false;
    };
    if entity.parent == parent {
        return false;
    }
    match parent {
        None => true,
        Some(parent) => parent != dragged && !scene.subtree(dragged).contains(&parent),
    }
}

fn row_menu(
    ui: &mut Ui,
    scene: &Scene,
    entity: &Entity,
    frame: &mut bool,
    playing: bool,
    hints: &Hints,
) -> Option<EditCommand> {
    ui.set_min_width(190.0);
    let mut command = None;
    let mut item = |ui: &mut Ui, label: &str, shortcut: &str, value: EditCommand| {
        let button = egui::Button::new(label).shortcut_text(shortcut);
        let response = ui.add_enabled(!playing, button);
        if playing {
            response.on_disabled_hover_text(PLAY_REASON);
        } else if response.clicked() {
            command = Some(value);
            ui.close();
        }
    };
    item(
        ui,
        "Rename",
        &hints.rename,
        EditCommand::Rename(entity.id, String::new()),
    );
    item(ui, "Duplicate", &hints.duplicate, EditCommand::Duplicate);
    item(ui, "Delete", &hints.delete, EditCommand::Delete);
    item(ui, "Group", "", EditCommand::Group);
    if entity.parent.is_some() {
        item(ui, "Move to Root", "", EditCommand::Unparent);
    }
    let mut child = None;
    if playing {
        ui.add_enabled(false, egui::Button::new("Create Child"))
            .on_disabled_hover_text(PLAY_REASON);
    } else {
        ui.menu_button("Create Child", |ui| {
            for (label, mesh) in PRIMITIVES {
                if ui.button(label).clicked() {
                    child = Some(EditCommand::CreateChild(mesh));
                    ui.close();
                }
            }
        });
    }
    ui.separator();
    let hide = if entity.hidden { "Show" } else { "Hide" };
    let lock = if entity.locked { "Unlock" } else { "Lock" };
    for (label, value) in [
        (hide, EditCommand::SetHidden(entity.id, !entity.hidden)),
        (lock, EditCommand::SetLocked(entity.id, !entity.locked)),
    ] {
        item(ui, label, "", value);
    }
    ui.separator();
    if ui
        .add_enabled(
            scene.is_visible(entity.id),
            egui::Button::new("Frame in Viewport").shortcut_text(&hints.frame),
        )
        .clicked()
    {
        *frame = true;
        ui.close();
    }
    command.or(child)
}

/// "New Folder" and the primitive list. `parent` None creates at the root.
fn create_menu(ui: &mut Ui, parent: Option<u32>, output: &mut Output, playing: bool) {
    ui.set_min_width(160.0);
    let button = |ui: &mut Ui, label: &str| {
        let response = ui.add_enabled(!playing, egui::Button::new(label));
        if playing {
            response.on_disabled_hover_text(PLAY_REASON);
            false
        } else {
            response.clicked()
        }
    };
    if button(ui, "New Folder") {
        output.command = Some(EditCommand::CreateFolder);
        ui.close();
    }
    ui.separator();
    for (label, mesh) in PRIMITIVES.into_iter().skip(1) {
        if button(ui, label) {
            output.command = Some(match parent {
                Some(_) => EditCommand::CreateChild(mesh),
                None => EditCommand::Create(mesh),
            });
            ui.close();
        }
    }
}

/// The empty space under the tree: click to deselect, drop to move to the root, right-click to create.
fn background(
    ui: &mut Ui,
    scene: &Scene,
    selected: &mut Option<u32>,
    output: &mut Output,
    playing: bool,
) {
    let height = ui.available_height().max(theme::ROW_HEIGHT * 2.0);
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
    if response.clicked() {
        *selected = None;
    }
    if let Some(payload) = response.dnd_hover_payload::<Dragged>()
        && can_reparent(scene, payload.0, None)
    {
        let painter = ui.painter_at(rect);
        painter.rect_stroke(
            rect.shrink(1.0),
            theme::RADIUS,
            Stroke::new(1.0_f32, theme::ACCENT),
            egui::StrokeKind::Inside,
        );
        painter.text(
            rect.center_top() + vec2(0.0, 14.0),
            Align2::CENTER_CENTER,
            "Drop to move to the scene root",
            theme::small(),
            theme::TEXT_MUTED,
        );
    }
    if let Some(payload) = response.dnd_release_payload::<Dragged>()
        && can_reparent(scene, payload.0, None)
    {
        output.command = Some(EditCommand::Reparent(payload.0, None));
    }
    response.context_menu(|ui| create_menu(ui, None, output, playing));
}

fn drag_ghost(ui: &Ui, scene: &Scene) {
    let ctx = ui.ctx();
    let Some(payload) = egui::DragAndDrop::payload::<Dragged>(ctx) else {
        return;
    };
    let (Some(pointer), Some(entity)) = (ctx.pointer_interact_pos(), scene.entity(payload.0))
    else {
        return;
    };
    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    let painter = Painter::new(
        ctx.clone(),
        LayerId::new(Order::Tooltip, Id::new("outliner_drag")),
        ctx.content_rect(),
    );
    ghost_label(&painter, pointer + vec2(14.0, 6.0), &entity.name);
}

fn ghost_label(painter: &Painter, anchor: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(text.to_owned(), theme::body(), theme::TEXT);
    let rect = Rect::from_min_size(anchor, galley.size() + vec2(12.0, 6.0));
    painter.rect(
        rect,
        theme::RADIUS,
        theme::FIELD,
        Stroke::new(1.0_f32, theme::ACCENT),
        egui::StrokeKind::Inside,
    );
    painter.galley(rect.min + vec2(6.0, 3.0), galley, theme::TEXT);
}

#[cfg(test)]
mod tests {
    use eframe::egui::{Event, Modifiers, PointerButton, RawInput};

    use super::*;

    struct Harness {
        ctx: egui::Context,
        outliner: Outliner,
        scene: Scene,
        selected: Option<u32>,
    }

    impl Harness {
        fn new() -> Self {
            let scene = Scene::demo();
            let ctx = egui::Context::default();
            theme::apply(&ctx);
            Self {
                ctx,
                outliner: Outliner::default(),
                scene,
                selected: None,
            }
        }

        /// Run one frame; returns the command and every row's rect by entity name.
        fn frame(&mut self, events: Vec<Event>) -> (Option<EditCommand>, HashMap<String, Rect>) {
            let mut command = None;
            let output = self.ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(320.0, 2400.0))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        command = self
                            .outliner
                            .ui(ui, &self.scene, &mut self.selected, false)
                            .command;
                    });
                },
            );
            let mut rows = HashMap::new();
            for clipped in &output.shapes {
                if let egui::Shape::Text(text) = &clipped.shape {
                    let rect = clipped.shape.visual_bounding_rect();
                    // Row text starts after the icon; widen to the whole row.
                    let row = Rect::from_min_max(pos2(0.0, rect.top()), pos2(320.0, rect.bottom()));
                    rows.entry(text.galley.text().to_owned()).or_insert(row);
                }
            }
            (command, rows)
        }

        fn id(&self, name: &str) -> u32 {
            self.scene
                .entities
                .iter()
                .find(|e| e.name == name)
                .unwrap()
                .id
        }
    }

    fn click(pos: Pos2) -> Vec<Vec<Event>> {
        let button = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        vec![
            vec![Event::PointerMoved(pos), button(true)],
            vec![button(false)],
        ]
    }

    #[test]
    fn eye_and_lock_toggles_emit_commands_and_rows_select() {
        let mut harness = Harness::new();
        let (_, rows) = harness.frame(vec![]);
        let row = rows["Observatory"];
        let observatory = harness.id("Observatory");
        let mut last = None;
        for events in click(row.center()) {
            last = harness.frame(events).0;
        }
        assert!(last.is_none());
        assert_eq!(harness.selected, Some(observatory));

        // The eye sits 34 points from the right edge of the row, the lock 12.
        let eye = pos2(row.right() - 34.0, row.center().y);
        let mut command = None;
        for events in click(eye) {
            command = harness.frame(events).0.or(command);
        }
        assert!(matches!(command, Some(EditCommand::SetHidden(id, true)) if id == observatory));

        let lock = pos2(row.right() - 12.0, row.center().y);
        let mut command = None;
        for events in click(lock) {
            command = harness.frame(events).0.or(command);
        }
        assert!(matches!(command, Some(EditCommand::SetLocked(id, true)) if id == observatory));
    }

    #[test]
    fn dragging_a_row_onto_another_reparents_it_and_rejects_cycles() {
        let mut harness = Harness::new();
        let (_, rows) = harness.frame(vec![]);
        let (from, to) = (rows["Trail Garden"].center(), rows["Observatory"].center());
        let garden = harness.id("Trail Garden");
        let observatory = harness.id("Observatory");
        let press = Event::PointerButton {
            pos: from,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::NONE,
        };
        let release = Event::PointerButton {
            pos: to,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        };
        let mut command = None;
        for events in [
            vec![Event::PointerMoved(from), press],
            vec![Event::PointerMoved(from + vec2(0.0, 12.0))],
            vec![Event::PointerMoved(to)],
            vec![Event::PointerMoved(to)],
            vec![release],
            vec![],
        ] {
            command = harness.frame(events).0.or(command);
        }
        assert!(
            matches!(command, Some(EditCommand::Reparent(id, Some(parent))) if id == garden && parent == observatory)
        );

        let armillary = harness.id("Armillary");
        assert!(!can_reparent(&harness.scene, observatory, Some(armillary)));
        assert!(can_reparent(&harness.scene, armillary, None));
        assert!(!can_reparent(&harness.scene, observatory, None));
    }

    #[test]
    fn search_keeps_matches_and_their_ancestors() {
        let scene = Scene::demo();
        let shown = filtered(&scene, "  meridian ").unwrap();
        let names: HashSet<&str> = shown
            .iter()
            .map(|id| scene.entity(*id).unwrap().name.as_str())
            .collect();
        assert_eq!(
            names,
            HashSet::from(["Meridian ring", "Armillary", "Observatory"])
        );
        assert!(filtered(&scene, " ").is_none());

        let mut harness = Harness::new();
        harness.outliner.filter = "meridian".into();
        let (_, rows) = harness.frame(vec![]);
        assert!(rows.contains_key("Meridian ring"));
        assert!(!rows.contains_key("Pine Grove"));
    }

    #[test]
    fn double_click_renames_and_enter_commits() {
        let mut harness = Harness::new();
        let (_, rows) = harness.frame(vec![]);
        let pos = rows["Pine Grove"].center();
        let grove = harness.id("Pine Grove");
        let mut clicks = click(pos);
        clicks.extend(click(pos));
        for events in clicks {
            harness.frame(events);
        }
        assert!(
            harness
                .outliner
                .renaming
                .as_ref()
                .is_some_and(|r| r.id == grove)
        );
        harness.frame(vec![]);
        let select_all = Event::Key {
            key: Key::A,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        };
        harness.frame(vec![select_all, Event::Text("Conifers".into())]);
        let enter = Event::Key {
            key: Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let (command, _) = harness.frame(vec![enter]);
        assert!(
            matches!(command, Some(EditCommand::Rename(id, ref name)) if id == grove && name == "Conifers")
        );
        assert!(harness.outliner.renaming.is_none());
    }
}
