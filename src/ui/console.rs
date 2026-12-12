//! The editor console: editor notices, import results, runtime logs and errors, with
//! severity filters, text search and repeat folding.

use std::{collections::VecDeque, time::Instant};

use eframe::egui::{self, Align, Layout, RichText, TextEdit, Ui};

use super::theme;

const LIMIT: usize = 2_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Info,
    Warning,
    Error,
}

impl Severity {
    const ALL: [Severity; 3] = [Severity::Info, Severity::Warning, Severity::Error];

    fn index(self) -> usize {
        self as usize
    }

    fn label(self) -> &'static str {
        match self {
            Severity::Info => "Info",
            Severity::Warning => "Warnings",
            Severity::Error => "Errors",
        }
    }

    pub fn color(self) -> egui::Color32 {
        match self {
            Severity::Info => theme::TEXT,
            Severity::Warning => theme::WARNING,
            Severity::Error => theme::ERROR,
        }
    }

    /// Runtime systems write plain strings. "error: ..." and "warning: ..." prefixes set
    /// the severity; anything else is information.
    pub fn of_message(message: &str) -> Self {
        let lower = message.trim_start().to_ascii_lowercase();
        if lower.starts_with("error") {
            Severity::Error
        } else if lower.starts_with("warning") || lower.starts_with("warn:") {
            Severity::Warning
        } else {
            Severity::Info
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub severity: Severity,
    pub source: String,
    pub message: String,
    /// Seconds since the console was created.
    pub time: f64,
    /// Identical consecutive messages fold into one entry.
    pub count: u32,
}

pub struct Console {
    entries: VecDeque<Entry>,
    show: [bool; 3],
    filter: String,
    start: Instant,
    follow: bool,
}

impl Default for Console {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            show: [true; 3],
            filter: String::new(),
            start: Instant::now(),
            follow: true,
        }
    }
}

impl Console {
    pub fn log(&mut self, severity: Severity, source: &str, message: impl Into<String>) {
        let message = message.into();
        let time = self.start.elapsed().as_secs_f64();
        if let Some(last) = self.entries.back_mut()
            && last.severity == severity
            && last.source == source
            && last.message == message
        {
            last.count = last.count.saturating_add(1);
            last.time = time;
            return;
        }
        if self.entries.len() == LIMIT {
            self.entries.pop_front();
        }
        self.entries.push_back(Entry {
            severity,
            source: source.to_owned(),
            message,
            time,
            count: 1,
        });
    }

    pub fn info(&mut self, source: &str, message: impl Into<String>) {
        self.log(Severity::Info, source, message);
    }

    pub fn error(&mut self, source: &str, message: impl Into<String>) {
        self.log(Severity::Error, source, message);
    }

    pub fn latest(&self) -> Option<&Entry> {
        self.entries.back()
    }

    pub fn count(&self, severity: Severity) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.severity == severity)
            .count()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn visible(&self) -> impl Iterator<Item = &Entry> {
        let needle = self.filter.trim().to_lowercase();
        self.entries.iter().filter(move |entry| {
            self.show[entry.severity.index()]
                && (needle.is_empty()
                    || entry.message.to_lowercase().contains(&needle)
                    || entry.source.to_lowercase().contains(&needle))
        })
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            for severity in Severity::ALL {
                let count = self.count(severity);
                let text = RichText::new(format!("{} {count}", severity.label())).color(
                    if count > 0 && severity != Severity::Info {
                        severity.color()
                    } else {
                        theme::TEXT
                    },
                );
                ui.toggle_value(&mut self.show[severity.index()], text)
                    .on_hover_text(format!("Show {}", severity.label().to_lowercase()));
            }
            ui.add_space(theme::SPACE_XS);
            ui.add(
                TextEdit::singleline(&mut self.filter)
                    .hint_text("Filter messages")
                    .desired_width(180.0),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.entries.is_empty(), egui::Button::new("Clear"))
                    .on_hover_text("Remove every message")
                    .clicked()
                {
                    self.clear();
                }
                if ui
                    .add_enabled(!self.entries.is_empty(), egui::Button::new("Copy"))
                    .on_hover_text("Copy the visible messages to the clipboard")
                    .clicked()
                {
                    let text = self
                        .visible()
                        .map(format_entry)
                        .collect::<Vec<_>>()
                        .join("\n");
                    ui.ctx().copy_text(text);
                }
                ui.checkbox(&mut self.follow, "Follow")
                    .on_hover_text("Keep the newest message in view");
            });
        });
        ui.add_space(theme::SPACE_XS);
        ui.separator();
        let visible: Vec<&Entry> = self.visible().collect();
        if visible.is_empty() {
            let text = if self.entries.is_empty() {
                "No messages yet."
            } else {
                "No messages match the filters."
            };
            ui.label(RichText::new(text).color(theme::TEXT_FAINT));
            return;
        }
        let row_height = theme::ROW_HEIGHT - 4.0;
        egui::ScrollArea::vertical()
            .id_salt("console_rows")
            .auto_shrink([false, false])
            .stick_to_bottom(self.follow)
            .show_rows(ui, row_height, visible.len(), |ui, rows| {
                for entry in &visible[rows] {
                    ui.horizontal(|ui| {
                        ui.set_height(row_height);
                        ui.label(
                            RichText::new(clock(entry.time))
                                .font(theme::mono())
                                .color(theme::TEXT_FAINT),
                        );
                        let marker = match entry.severity {
                            Severity::Info => "·",
                            Severity::Warning => "!",
                            Severity::Error => "×",
                        };
                        ui.label(
                            RichText::new(marker)
                                .font(theme::mono())
                                .color(entry.severity.color()),
                        );
                        ui.label(
                            RichText::new(&entry.source)
                                .font(theme::small())
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(&entry.message).color(entry.severity.color()),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&entry.message);
                        if entry.count > 1 {
                            ui.label(
                                RichText::new(format!("×{}", entry.count))
                                    .font(theme::small())
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    });
                }
            });
    }
}

fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    format!(
        "{:02}:{:02}:{:02}",
        total / 3600,
        total / 60 % 60,
        total % 60
    )
}

fn format_entry(entry: &Entry) -> String {
    let repeat = if entry.count > 1 {
        format!(" (×{})", entry.count)
    } else {
        String::new()
    };
    format!(
        "[{}] {:?} {}: {}{repeat}",
        clock(entry.time),
        entry.severity,
        entry.source,
        entry.message
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_repeats_filters_by_severity_and_text_and_clears() {
        let mut console = Console::default();
        console.info("Editor", "Saved scene");
        console.info("Editor", "Saved scene");
        console.log(
            Severity::of_message("warning: slow frame"),
            "Runtime",
            "warning: slow frame",
        );
        console.error("Import", "Could not import rock.obj");
        assert_eq!(console.entries.len(), 3);
        assert_eq!(console.entries[0].count, 2);
        assert_eq!(console.count(Severity::Warning), 1);
        assert_eq!(console.latest().unwrap().severity, Severity::Error);

        console.show[Severity::Info.index()] = false;
        assert_eq!(console.visible().count(), 2);
        console.filter = "IMPORT".into();
        assert_eq!(console.visible().count(), 1);
        console.clear();
        assert!(console.latest().is_none());
        assert_eq!(Severity::of_message("Error: boom"), Severity::Error);
        assert_eq!(Severity::of_message("Rotator started"), Severity::Info);
        assert_eq!(clock(3725.2), "01:02:05");
    }

    #[test]
    fn keeps_a_bounded_history() {
        let mut console = Console::default();
        for index in 0..LIMIT + 10 {
            console.info("Runtime", format!("tick {index}"));
        }
        assert_eq!(console.entries.len(), LIMIT);
        assert_eq!(console.entries[0].message, "tick 10");
    }
}
