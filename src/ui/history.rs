//! History panel: the undo stack, oldest first, with the redo branch after it.
//! Clicking an entry undoes or redoes to that point.

use eframe::egui::{self, Align2, Rect, RichText, Sense, Ui, pos2, vec2};

use super::theme;
use crate::{editor::EditCommand, history::History};

pub fn history_ui(ui: &mut Ui, history: &History) -> Option<EditCommand> {
    let undo: Vec<&str> = history.labels().collect();
    let redo: Vec<&str> = history.redo_labels().collect();
    let mut command = None;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{} steps · {} to redo", undo.len(), redo.len()))
                .font(theme::small())
                .color(theme::TEXT_MUTED),
        );
    });
    ui.add_space(theme::SPACE_XS);
    egui::ScrollArea::vertical()
        .id_salt("history_rows")
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            // Row 0 is the state before the oldest recorded step.
            let current = undo.len();
            let rows = std::iter::once("Opened scene")
                .chain(undo.iter().rev().copied())
                .chain(redo.iter().copied());
            for (index, label) in rows.enumerate() {
                let (rect, response) = ui.allocate_exact_size(
                    vec2(ui.available_width(), theme::ROW_HEIGHT - 2.0),
                    Sense::click(),
                );
                let painter = ui.painter_at(rect);
                let is_current = index == current;
                if is_current {
                    painter.rect_filled(rect, theme::RADIUS, theme::SELECTED);
                    painter.rect_filled(
                        Rect::from_min_max(
                            rect.min + vec2(0.0, 4.0),
                            pos2(rect.left() + 2.0, rect.bottom() - 4.0),
                        ),
                        1.0,
                        theme::ACCENT,
                    );
                } else if response.hovered() {
                    painter.rect_filled(rect, theme::RADIUS, theme::HOVER);
                }
                let color = if index > current {
                    theme::TEXT_FAINT
                } else {
                    theme::TEXT
                };
                painter.text(
                    rect.left_center() + vec2(10.0, 0.0),
                    Align2::LEFT_CENTER,
                    label,
                    theme::body(),
                    color,
                );
                if response.clicked() && !is_current {
                    command = Some(if index < current {
                        EditCommand::UndoSteps(current - index)
                    } else {
                        EditCommand::RedoSteps(index - current)
                    });
                }
                response.on_hover_text(if index < current {
                    "Undo to here"
                } else if index > current {
                    "Redo to here"
                } else {
                    "Current state"
                });
            }
        });
    command
}
