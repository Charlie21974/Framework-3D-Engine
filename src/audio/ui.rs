//! Editor UI: the bus mixer and the clip preview player.

use std::path::{Path, PathBuf};

use eframe::egui::{self, RichText, Ui};
use kira::{DefaultBackend, backend::Backend};

use super::{
    Bus, BusSettings, MixerSettings,
    clip::{self, ClipInfo},
    engine::{AudioEngine, SharedAudio, Status},
};

/// The editor's handle on audio: fader settings plus the shared engine the play-mode
/// [`super::AudioSystem`] also uses.
pub struct AudioMixer<B: Backend = DefaultBackend> {
    engine: SharedAudio<B>,
    pub settings: MixerSettings,
    preview: Preview,
}

#[derive(Default)]
struct Preview {
    /// Clips under `assets/audio`, scanned on first show.
    clips: Option<Vec<PathBuf>>,
    root: Option<PathBuf>,
    filter: String,
    selected: Option<PathBuf>,
    info: Option<Result<ClipInfo, String>>,
    error: Option<String>,
}

impl AudioMixer<DefaultBackend> {
    /// A mixer on the default output device, which opens on first use.
    pub fn with_default_device() -> Self {
        Self::new(AudioEngine::with_default_device().shared())
    }
}

impl<B: Backend> AudioMixer<B> {
    pub fn new(engine: SharedAudio<B>) -> Self {
        let settings = engine.borrow().mixer();
        Self {
            engine,
            settings,
            preview: Preview::default(),
        }
    }

    /// The engine, for registering the play-mode system and for pause/resume.
    pub fn engine(&self) -> SharedAudio<B> {
        SharedAudio::clone(&self.engine)
    }

    /// Push the fader settings to the engine. `mixer_ui` does this itself.
    pub fn apply(&mut self) {
        self.engine.borrow_mut().set_mixer(self.settings);
    }

    /// Audition a file on the master bus. Content browsers call this directly.
    pub fn preview(&mut self, path: &Path) -> Result<(), String> {
        let result = self.engine.borrow_mut().preview(path);
        self.preview.error = result.as_ref().err().cloned();
        result
    }

    pub fn stop_preview(&mut self) {
        self.engine.borrow_mut().stop_preview();
    }

    pub fn preview_playing(&self) -> bool {
        self.engine.borrow_mut().preview_playing()
    }
}

fn status_line<B: Backend>(ui: &mut Ui, mixer: &mut AudioMixer<B>) {
    let status = mixer.engine.borrow().status();
    ui.horizontal(|ui| match status {
        Status::Open => {
            ui.label(RichText::new("Output open").weak());
        }
        Status::Closed => {
            ui.label(RichText::new("Output opens on first use").weak());
        }
        Status::Unavailable(error) => {
            ui.label(RichText::new(format!("Silent: {error}")).weak());
            if ui.small_button("Retry").clicked() {
                let _ = mixer.engine.borrow_mut().open(true);
            }
        }
    });
}

/// Bus faders and mutes. Returns true when a setting changed.
pub fn mixer_ui<B: Backend>(ui: &mut Ui, mixer: &mut AudioMixer<B>) -> bool {
    status_line(ui, mixer);
    let mut changed = false;
    egui::Grid::new("audio_mixer")
        .num_columns(3)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            for bus in Bus::ALL {
                let heard = super::amplitude_to_db(mixer.settings.effective_gain(bus));
                let settings = mixer.settings.bus_mut(bus);
                changed |= bus_row(ui, bus, settings, heard);
                ui.end_row();
            }
        });
    if ui.small_button("Reset").clicked() && mixer.settings != MixerSettings::default() {
        mixer.settings = MixerSettings::default();
        changed = true;
    }
    if changed {
        mixer.apply();
    }
    changed
}

fn format_db(db: f32) -> String {
    if db <= super::SILENCE_DB {
        "-inf dB".to_owned()
    } else {
        format!("{db:+.1} dB")
    }
}

/// One fader row. `heard` is the level after master, shown on hover.
fn bus_row(ui: &mut Ui, bus: Bus, settings: &mut BusSettings, heard: f32) -> bool {
    let mut changed = false;
    let label = RichText::new(bus.label());
    ui.label(if bus == Bus::Master {
        label.strong()
    } else {
        label
    });
    let db = settings.decibels();
    let response = ui
        .add(
            egui::Slider::new(&mut settings.volume, 0.0..=BusSettings::MAX_VOLUME)
                .show_value(false)
                .text(format_db(db)),
        )
        .on_hover_text(format!(
            "Heard at {} after master. Double-click for 0 dB.",
            format_db(heard)
        ));
    if response.double_clicked() {
        settings.volume = 1.0;
        changed = true;
    }
    changed |= response.changed();
    changed |= ui
        .selectable_label(settings.muted, "M")
        .on_hover_text("Mute")
        .clicked()
        .then(|| settings.muted = !settings.muted)
        .is_some();
    changed
}

/// Browse `assets/audio` and audition clips. Returns true when playback started or stopped.
pub fn clip_preview_ui<B: Backend>(ui: &mut Ui, mixer: &mut AudioMixer<B>) -> bool {
    if mixer.preview.clips.is_none() {
        mixer.preview.root = clip::library_root();
        mixer.preview.clips = Some(
            mixer
                .preview
                .root
                .as_deref()
                .map(clip::find_clips)
                .unwrap_or_default(),
        );
    }
    let mut toggled = false;
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut mixer.preview.filter)
                .hint_text("Filter clips")
                .desired_width(160.0),
        );
        if ui.small_button("Rescan").clicked() {
            mixer.preview.clips = None;
        }
        let playing = mixer.preview_playing();
        if ui
            .add_enabled(playing, egui::Button::new("Stop").small())
            .clicked()
        {
            mixer.stop_preview();
            toggled = true;
        }
    });
    let Some(clips) = mixer.preview.clips.clone() else {
        return toggled;
    };
    if clips.is_empty() {
        ui.label(RichText::new("No clips found in assets/audio.").weak());
        return toggled;
    }
    let filter = mixer.preview.filter.to_lowercase();
    let root = mixer.preview.root.clone().unwrap_or_default();
    let mut play = None;
    egui::ScrollArea::vertical()
        .max_height(220.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for path in &clips {
                let name = path
                    .strip_prefix(&root)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .replace('\\', "/");
                if !filter.is_empty() && !name.to_lowercase().contains(&filter) {
                    continue;
                }
                let selected = mixer.preview.selected.as_deref() == Some(path.as_path());
                let response = ui
                    .selectable_label(selected, &name)
                    .on_hover_text("Click to play");
                if response.clicked() {
                    play = Some(path.clone());
                }
            }
        });
    if let Some(path) = play {
        mixer.preview.info = Some(ClipInfo::of(&path));
        mixer.preview.selected = Some(path.clone());
        let _ = mixer.preview(&path);
        toggled = true;
    }
    if let Some(info) = &mixer.preview.info {
        match info {
            Ok(info) => {
                ui.label(
                    RichText::new(format!(
                        "{:.2} s · {} Hz · {:.0} KB",
                        info.duration.as_secs_f32(),
                        info.sample_rate,
                        info.bytes as f64 / 1024.0
                    ))
                    .weak(),
                );
            }
            Err(error) => {
                ui.label(RichText::new(error).weak());
            }
        }
    }
    if let Some(error) = &mixer.preview.error {
        ui.label(RichText::new(error).weak());
    }
    if let Some(path) = &mixer.preview.selected {
        // The path to paste into an Audio Source's clip field.
        let shown = std::env::current_dir()
            .ok()
            .and_then(|cwd| path.strip_prefix(cwd).ok().map(Path::to_path_buf))
            .unwrap_or_else(|| path.clone());
        ui.horizontal(|ui| {
            let text = shown.to_string_lossy().replace('\\', "/");
            ui.label(RichText::new(&text).monospace().small());
            if ui.small_button("Copy").clicked() {
                ui.ctx().copy_text(text);
            }
        });
    }
    toggled
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::engine::tests::{deviceless_engine, mock_engine};

    fn run(mixer: &mut AudioMixer<kira::backend::mock::MockBackend>, preview: bool) -> bool {
        let ctx = egui::Context::default();
        let mut changed = false;
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                changed = if preview {
                    clip_preview_ui(ui, mixer)
                } else {
                    mixer_ui(ui, mixer)
                };
            });
        });
        changed
    }

    #[test]
    fn panels_draw_without_a_device_and_report_no_change_when_idle() {
        let mut mixer = AudioMixer::new(deviceless_engine().shared());
        assert!(!run(&mut mixer, false));
        assert!(!run(&mut mixer, true));
        assert!(mixer.preview.clips.is_some());
        assert!(
            mixer
                .preview(Path::new("assets/audio/missing.ogg"))
                .is_err()
        );
    }

    #[test]
    fn applied_settings_reach_the_engine() {
        let mut mixer = AudioMixer::new(mock_engine().shared());
        mixer.settings.bus_mut(Bus::Music).muted = true;
        mixer.apply();
        assert!(mixer.engine().borrow().mixer().bus(Bus::Music).muted);
    }
}
