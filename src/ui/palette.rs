//! The command palette and the Keyboard Shortcuts window.

use eframe::egui::{
    self, Align2, Context, Event, FontId, Frame, Id, Key, Margin, Modifiers, RichText, ScrollArea,
    Sense, Stroke, TextEdit, TextFormat, text::LayoutJob, vec2,
};

use super::{
    commands::{CATEGORIES, CommandState, Registry, Shortcut, search},
    theme,
};

/// Fuzzy command search. Ctrl+Shift+P or F1 opens it; Enter runs the highlighted command.
#[derive(Default)]
pub struct Palette {
    open: bool,
    query: String,
    selected: usize,
    focus: bool,
    scroll: bool,
}

const WIDTH: f32 = 680.0;
const ROW: f32 = 26.0;

impl Palette {
    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn open(&mut self) {
        self.open = true;
        self.query.clear();
        self.selected = 0;
        self.focus = true;
        self.scroll = true;
    }

    pub fn close(&mut self) {
        self.open = false;
    }

    /// Draw the palette. Returns the id of the command the user chose.
    pub fn ui(
        &mut self,
        ctx: &Context,
        registry: &Registry,
        state: &CommandState,
    ) -> Option<String> {
        if !self.open {
            return None;
        }
        let hits = search(registry, &self.query);
        let count = hits.len();
        // Keys first, so the text field never sees arrows or Enter.
        let (up, down, page_up, page_down, enter, escape) = ctx.input_mut(|input| {
            let mut take = |key| input.consume_key(Modifiers::NONE, key);
            (
                take(Key::ArrowUp),
                take(Key::ArrowDown),
                take(Key::PageUp),
                take(Key::PageDown),
                take(Key::Enter),
                take(Key::Escape),
            )
        });
        if escape {
            self.close();
            return None;
        }
        let before = self.selected;
        if count > 0 {
            if down {
                self.selected = (self.selected + 1) % count;
            }
            if up {
                self.selected = (self.selected + count - 1) % count;
            }
            if page_down {
                self.selected = (self.selected + 8).min(count - 1);
            }
            if page_up {
                self.selected = self.selected.saturating_sub(8);
            }
        }
        self.scroll |= self.selected != before;
        self.selected = self.selected.min(count.saturating_sub(1));

        let mut chosen = None;
        let area = egui::Area::new(Id::new("framework3d_command_palette"))
            .order(egui::Order::Foreground)
            .anchor(Align2::CENTER_TOP, vec2(0.0, 72.0))
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .fill(theme::PANEL)
                    .stroke(Stroke::new(1.0_f32, theme::LINE_STRONG))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(WIDTH);
                        let field = ui.add(
                            TextEdit::singleline(&mut self.query)
                                .hint_text("Type a command…")
                                .desired_width(f32::INFINITY)
                                .font(FontId::proportional(14.0))
                                .id(Id::new("framework3d_palette_query")),
                        );
                        if self.focus {
                            field.request_focus();
                            self.focus = false;
                        }
                        if field.changed() {
                            self.selected = 0;
                            self.scroll = true;
                        }
                        ui.add_space(theme::SPACE_XS);
                        let height = (count as f32 * ROW).clamp(ROW, 8.5 * ROW);
                        ScrollArea::vertical()
                            .max_height(height)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 0.0;
                                for (position, hit) in hits.iter().enumerate() {
                                    let command = &registry.commands()[hit.index];
                                    let reason = command.gate.disabled(state);
                                    let row =
                                        row(ui, registry, hit, position == self.selected, reason);
                                    if position == self.selected && self.scroll {
                                        row.scroll_to_me(None);
                                    }
                                    if row.clicked() && reason.is_none() {
                                        chosen = Some(command.id.clone());
                                    }
                                    if let Some(reason) = reason {
                                        row.on_hover_text(reason);
                                    }
                                }
                                if count == 0 {
                                    ui.add_space(theme::SPACE_S);
                                    ui.label(
                                        RichText::new("No commands match.")
                                            .color(theme::TEXT_FAINT),
                                    );
                                }
                            });
                        self.scroll = false;
                        ui.add_space(theme::SPACE_XS);
                        let footer = hits
                            .get(self.selected)
                            .and_then(|hit| registry.commands()[hit.index].gate.disabled(state));
                        ui.horizontal(|ui| {
                            let (text, color) = match footer {
                                Some(reason) => (reason.to_owned(), theme::WARNING),
                                None => (
                                    "Up/Down to move, Enter to run, Esc to close".to_owned(),
                                    theme::TEXT_FAINT,
                                ),
                            };
                            ui.label(RichText::new(text).font(theme::small()).color(color));
                        });
                    });
            });
        if enter
            && let Some(hit) = hits.get(self.selected)
            && registry.commands()[hit.index]
                .gate
                .disabled(state)
                .is_none()
        {
            chosen = Some(registry.commands()[hit.index].id.clone());
        }
        let clicked_outside = ctx.input(|input| input.pointer.any_pressed())
            && !ctx
                .pointer_interact_pos()
                .is_some_and(|pointer| area.response.rect.contains(pointer));
        if chosen.is_some() || clicked_outside {
            self.close();
        }
        chosen
    }
}

fn row(
    ui: &mut egui::Ui,
    registry: &Registry,
    hit: &super::commands::Hit,
    selected: bool,
    reason: Option<&'static str>,
) -> egui::Response {
    let command = &registry.commands()[hit.index];
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::click());
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let painter = ui.painter_at(rect);
    if selected {
        painter.rect_filled(rect, theme::RADIUS, theme::SELECTED);
    } else if response.hovered() {
        painter.rect_filled(rect, theme::RADIUS, theme::HOVER);
    }
    let (text, faint, accent) = if reason.is_some() {
        (theme::TEXT_FAINT, theme::TEXT_FAINT, theme::TEXT_MUTED)
    } else {
        (theme::TEXT, theme::TEXT_FAINT, theme::ACCENT)
    };
    painter.text(
        rect.left_center() + vec2(8.0, 0.0),
        Align2::LEFT_CENTER,
        command.category,
        theme::small(),
        faint,
    );
    let mut job = LayoutJob::default();
    for (index, character) in command.label.chars().enumerate() {
        let matched = hit.label_positions.contains(&index);
        job.append(
            &character.to_string(),
            0.0,
            TextFormat {
                font_id: theme::body(),
                color: if matched { accent } else { text },
                underline: if matched {
                    Stroke::new(1.0_f32, accent)
                } else {
                    Stroke::NONE
                },
                ..Default::default()
            },
        );
    }
    let galley = painter.layout_job(job);
    painter.galley(
        rect.left_center() + vec2(74.0, -galley.size().y / 2.0),
        galley,
        text,
    );
    let right = match reason {
        Some(reason) => (reason.to_owned(), theme::TEXT_FAINT, theme::small()),
        None => (registry.hint(&command.id), theme::TEXT_MUTED, theme::mono()),
    };
    if !right.0.is_empty() {
        painter.text(
            rect.right_center() - vec2(8.0, 0.0),
            Align2::RIGHT_CENTER,
            right.0,
            right.2,
            right.1,
        );
    }
    response
}

/// A key capture in progress: which command, and whether it adds a binding.
struct Capture {
    id: String,
    add: bool,
}

/// A captured shortcut that another command already uses.
struct Clash {
    id: String,
    shortcut: Shortcut,
    add: bool,
    others: Vec<String>,
}

/// The Keyboard Shortcuts window: view, search and rebind every command.
#[derive(Default)]
pub struct ShortcutsWindow {
    open: bool,
    search: String,
    capture: Option<Capture>,
    clash: Option<Clash>,
}

impl ShortcutsWindow {
    pub fn open(&mut self) {
        self.open = true;
    }

    /// While capturing a key, no command may fire.
    pub fn capturing(&self) -> bool {
        self.capture.is_some()
    }

    /// Draw the window. Returns a warning when saving the bindings failed.
    pub fn ui(&mut self, ctx: &Context, registry: &mut Registry) -> Option<String> {
        if !self.open {
            self.capture = None;
            self.clash = None;
            return None;
        }
        let mut warning = None;
        if let Some(capture) = &self.capture
            && let Some(press) = take_press(ctx)
        {
            match press {
                None => self.capture = None,
                Some(shortcut) => {
                    let id = capture.id.clone();
                    let add = capture.add;
                    let others: Vec<String> = registry
                        .conflicts(&id, shortcut)
                        .iter()
                        .map(|command| command.id.clone())
                        .collect();
                    self.capture = None;
                    if others.is_empty() {
                        warning = registry.assign(&id, shortcut, add);
                    } else {
                        self.clash = Some(Clash {
                            id,
                            shortcut,
                            add,
                            others,
                        });
                    }
                }
            }
        }
        let mut open = self.open;
        egui::Window::new("Keyboard Shortcuts")
            .open(&mut open)
            .default_size(vec2(620.0, 520.0))
            .min_width(480.0)
            .show(ctx, |ui| {
                warning = warning.take().or(self.contents(ui, registry));
            });
        self.open = open;
        warning
    }

    fn contents(&mut self, ui: &mut egui::Ui, registry: &mut Registry) -> Option<String> {
        let mut warning = None;
        ui.horizontal(|ui| {
            ui.add(
                TextEdit::singleline(&mut self.search)
                    .hint_text("Search commands or keys")
                    .desired_width(260.0),
            );
            if ui
                .button("Reset All to Defaults")
                .on_hover_text("Restore every default shortcut")
                .clicked()
            {
                warning = registry.reset_all();
                self.clash = None;
            }
        });
        if let Some(clash) = &self.clash {
            let names: Vec<String> = clash
                .others
                .iter()
                .filter_map(|id| registry.command(id))
                .map(|command| format!("{} {}", command.category, command.label))
                .collect();
            let (id, shortcut, add) = (clash.id.clone(), clash.shortcut, clash.add);
            Frame::new()
                .fill(theme::FIELD)
                .stroke(Stroke::new(1.0_f32, theme::WARNING))
                .corner_radius(theme::RADIUS)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} is already used by {}.",
                            shortcut.label(),
                            names.join(", ")
                        ))
                        .color(theme::WARNING),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("Reassign").clicked() {
                            warning = registry.assign(&id, shortcut, add);
                            self.clash = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.clash = None;
                        }
                    });
                });
        }
        ui.label(
            RichText::new(match &self.capture {
                Some(_) => "Press the new shortcut. Esc cancels.",
                None => "Set replaces the bindings, Add keeps them. Changes save automatically.",
            })
            .font(theme::small())
            .color(theme::TEXT_FAINT),
        );
        ui.add_space(theme::SPACE_XS);

        let query = self.search.trim().to_ascii_lowercase();
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for category in CATEGORIES {
                    let rows: Vec<usize> = registry
                        .commands()
                        .iter()
                        .enumerate()
                        .filter(|(_, command)| command.category == category)
                        .filter(|(_, command)| {
                            query.is_empty()
                                || command.label.to_ascii_lowercase().contains(&query)
                                || registry
                                    .bindings(&command.id)
                                    .iter()
                                    .any(|s| s.label().to_ascii_lowercase().contains(&query))
                                || super::commands::fuzzy(&query, &command.label).is_some()
                        })
                        .map(|(index, _)| index)
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    ui.add_space(theme::SPACE_S);
                    ui.label(RichText::new(category).strong().color(theme::TEXT_MUTED));
                    egui::Grid::new(("shortcut_grid", category))
                        .num_columns(3)
                        .striped(true)
                        .spacing(vec2(12.0, 4.0))
                        .show(ui, |ui| {
                            for index in rows {
                                if let Some(message) = self.row(ui, registry, index) {
                                    warning = Some(message);
                                }
                                ui.end_row();
                            }
                        });
                }
            });
        warning
    }

    fn row(&mut self, ui: &mut egui::Ui, registry: &mut Registry, index: usize) -> Option<String> {
        let command = registry.commands()[index].clone();
        let bindings = registry.bindings(&command.id).to_vec();
        let clashing: Vec<String> = bindings
            .iter()
            .flat_map(|shortcut| registry.conflicts(&command.id, *shortcut))
            .map(|other| other.label.clone())
            .collect();
        let mut warning = None;
        let label = ui.label(RichText::new(&command.label).color(if clashing.is_empty() {
            theme::TEXT
        } else {
            theme::WARNING
        }));
        if !clashing.is_empty() {
            label.on_hover_text(format!("Shares a shortcut with {}", clashing.join(", ")));
        }
        let capturing = self
            .capture
            .as_ref()
            .map(|capture| (capture.id == command.id, capture.add));
        let text = if capturing.is_some_and(|(mine, _)| mine) {
            "Press keys…".to_owned()
        } else if bindings.is_empty() {
            "Unbound".to_owned()
        } else {
            bindings
                .iter()
                .map(|shortcut| shortcut.label())
                .collect::<Vec<_>>()
                .join("   ")
        };
        let color = match (bindings.is_empty(), capturing.is_some_and(|(mine, _)| mine)) {
            (_, true) => theme::ACCENT,
            (true, _) => theme::TEXT_FAINT,
            _ => theme::TEXT_MUTED,
        };
        ui.label(RichText::new(text).font(theme::mono()).color(color));
        ui.horizontal(|ui| {
            for (name, add) in [("Set", false), ("Add", true)] {
                let active = capturing == Some((true, add));
                if ui.selectable_label(active, name).clicked() {
                    self.capture = (!active).then(|| Capture {
                        id: command.id.clone(),
                        add,
                    });
                    self.clash = None;
                }
            }
            if ui
                .add_enabled(!bindings.is_empty(), egui::Button::new("Clear"))
                .clicked()
            {
                warning = registry.set_bindings(&command.id, Vec::new());
            }
            if ui
                .add_enabled(
                    !registry.is_default(&command.id),
                    egui::Button::new("Reset"),
                )
                .on_hover_text("Restore the default shortcut")
                .clicked()
            {
                warning = registry.reset(&command.id);
            }
        });
        warning
    }
}

/// The next key press while capturing: `Some(None)` for Esc (cancel), `Some(Some(_))` for a
/// shortcut, None when nothing was pressed. The press is consumed.
fn take_press(ctx: &Context) -> Option<Option<Shortcut>> {
    ctx.input_mut(|input| {
        let index = input.events.iter().position(|event| {
            matches!(
                event,
                Event::Key {
                    pressed: true,
                    repeat: false,
                    ..
                }
            )
        })?;
        let Event::Key { key, modifiers, .. } = input.events.remove(index) else {
            return None;
        };
        Some((key != Key::Escape).then(|| Shortcut::from_press(key, modifiers)))
    })
}

#[cfg(test)]
mod tests {
    use eframe::egui::{Pos2, RawInput, Rect};

    use super::*;
    use crate::{runtime::PlayState, ui::commands::id};

    fn state() -> CommandState {
        CommandState {
            has_selection: true,
            play: PlayState::Editing,
            can_undo: true,
            can_redo: true,
            importing: false,
        }
    }

    fn key(key: Key) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    fn run(ctx: &Context, events: Vec<Event>, mut ui: impl FnMut(&Context)) {
        let _ = ctx.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1200.0, 800.0))),
                events,
                ..Default::default()
            },
            |ctx| ui(ctx),
        );
    }

    #[test]
    fn palette_is_keyboard_driven() {
        let (mut registry, _) = Registry::new(None);
        registry.sync(&[]);
        let ctx = Context::default();
        let mut palette = Palette::default();
        palette.open();
        let mut chosen = None;
        let frame = |palette: &mut Palette, events: Vec<Event>, chosen: &mut Option<String>| {
            run(&ctx, events, |ctx| {
                *chosen = palette.ui(ctx, &registry, &state());
            });
        };
        // Type a query, as the text field would.
        palette.query = "dupl".into();
        frame(&mut palette, vec![], &mut chosen);
        assert!(palette.is_open());
        assert!(chosen.is_none());
        frame(&mut palette, vec![key(Key::Enter)], &mut chosen);
        assert_eq!(chosen.as_deref(), Some(id::DUPLICATE));
        assert!(!palette.is_open(), "running a command closes the palette");

        // Esc closes without running.
        palette.open();
        frame(&mut palette, vec![key(Key::Escape)], &mut chosen);
        assert!(!palette.is_open());

        // Down moves the highlight; Enter runs the second result.
        palette.open();
        palette.query = "tool".into();
        frame(&mut palette, vec![key(Key::ArrowDown)], &mut chosen);
        assert_eq!(palette.selected, 1);
        frame(&mut palette, vec![key(Key::Enter)], &mut chosen);
        let hits = search(&registry, "tool");
        assert_eq!(
            chosen.as_deref(),
            Some(registry.commands()[hits[1].index].id.as_str())
        );
    }

    #[test]
    fn palette_does_not_run_disabled_commands() {
        let (mut registry, _) = Registry::new(None);
        registry.sync(&[]);
        let ctx = Context::default();
        let mut palette = Palette::default();
        palette.open();
        palette.query = "delete".into();
        let mut playing = state();
        playing.play = PlayState::Playing;
        let mut chosen = None;
        run(&ctx, vec![key(Key::Enter)], |ctx| {
            chosen = palette.ui(ctx, &registry, &playing);
        });
        assert!(chosen.is_none());
        assert!(palette.is_open(), "stays open so the reason can be read");
    }

    #[test]
    fn capturing_a_taken_shortcut_asks_before_reassigning() {
        let (mut registry, _) = Registry::new(None);
        registry.sync(&[]);
        let ctx = Context::default();
        let mut window = ShortcutsWindow::default();
        window.open();
        window.capture = Some(Capture {
            id: id::GROUP.into(),
            add: false,
        });
        let ctrl_d = Event::Key {
            key: Key::D,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        };
        run(&ctx, vec![ctrl_d], |ctx| {
            window.ui(ctx, &mut registry);
        });
        assert!(!window.capturing());
        let clash = window.clash.as_ref().expect("clash is reported");
        assert_eq!(clash.others, vec![id::DUPLICATE.to_owned()]);
        assert!(
            registry.bindings(id::GROUP).is_empty(),
            "nothing changed yet"
        );
        assert_eq!(registry.bindings(id::DUPLICATE), [Shortcut::ctrl(Key::D)]);

        // A free shortcut binds at once.
        window.clash = None;
        window.capture = Some(Capture {
            id: id::GROUP.into(),
            add: false,
        });
        let ctrl_g = Event::Key {
            key: Key::G,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        };
        run(&ctx, vec![ctrl_g], |ctx| {
            window.ui(ctx, &mut registry);
        });
        assert_eq!(registry.bindings(id::GROUP), [Shortcut::ctrl(Key::G)]);
    }
}
