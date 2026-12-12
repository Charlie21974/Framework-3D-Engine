//! Audio components: `audio_source`, `audio_listener` and `reverb_zone`.

use eframe::egui::{self, RichText, Ui};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use super::{Bus, clip, spatial::Rolloff};
use crate::components::ComponentInfo;

pub const AUDIO_SOURCE: &str = "audio_source";
pub const AUDIO_LISTENER: &str = "audio_listener";
pub const REVERB_ZONE: &str = "reverb_zone";

pub const COMPONENTS: &[ComponentInfo] = &[
    ComponentInfo {
        key: AUDIO_SOURCE,
        label: "Audio Source",
        description: "Plays a WAV, OGG, FLAC or MP3 clip from this object while playing. \
                      Spatial sources pan and fade with distance from the listener; others \
                      play flat. Music and ambience stream from disk.",
        default: default_of::<AudioSource>,
        validate: validate_of::<AudioSource>,
        inspector: Some(source_inspector),
    },
    ComponentInfo {
        key: AUDIO_LISTENER,
        label: "Audio Listener",
        description: "Hears the scene from this object instead of the camera. The first \
                      enabled listener wins.",
        default: default_of::<AudioListener>,
        validate: validate_of::<AudioListener>,
        inspector: Some(listener_inspector),
    },
    ComponentInfo {
        key: REVERB_ZONE,
        label: "Reverb Zone",
        description: "Adds room reverb to sound effects and ambience while the listener is \
                      within the radius, fading out over the outer fifth.",
        default: default_of::<ReverbZone>,
        validate: validate_of::<ReverbZone>,
        inspector: Some(zone_inspector),
    },
];

/// A sound emitter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioSource {
    /// Path of the clip, absolute or relative to the project folder,
    /// e.g. `assets/audio/ambience/forest_day.mp3`. Empty means silent.
    pub clip: String,
    /// Linear gain, 0 to 4.
    pub volume: f32,
    /// Playback rate; also changes speed. 0.1 to 4.
    pub pitch: f32,
    #[serde(rename = "loop")]
    pub looping: bool,
    /// Start when Play starts. Otherwise only `Request::PlaySound` starts it.
    pub autoplay: bool,
    pub spatial: bool,
    /// Full volume inside this distance, in metres.
    pub min_distance: f32,
    /// Silent beyond this distance, in metres.
    pub max_distance: f32,
    pub rolloff: Rolloff,
    pub bus: Bus,
}

impl Default for AudioSource {
    fn default() -> Self {
        Self {
            clip: String::new(),
            volume: 1.0,
            pitch: 1.0,
            looping: false,
            autoplay: true,
            spatial: true,
            min_distance: 1.0,
            max_distance: 40.0,
            rolloff: Rolloff::Inverse,
            bus: Bus::Sfx,
        }
    }
}

impl AudioSource {
    pub const MAX_VOLUME: f32 = 4.0;
    pub const PITCH_RANGE: std::ops::RangeInclusive<f32> = 0.1..=4.0;
    pub const MAX_DISTANCE: f32 = 10_000.0;
}

/// Where the scene is heard from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioListener {
    pub enabled: bool,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// A spherical region of room reverb.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReverbZone {
    /// Metres.
    pub radius: f32,
    /// Reverb send level at the centre, 0 to 1.
    pub mix: f32,
}

impl Default for ReverbZone {
    fn default() -> Self {
        Self {
            radius: 10.0,
            mix: 0.5,
        }
    }
}

/// Typed component data that can reject values its system cannot use.
pub trait Checked: Sized + Default + Serialize + DeserializeOwned {
    fn check(&self) -> Result<(), String>;

    /// Parse and check component JSON.
    fn parse(value: &Value) -> Result<Self, String> {
        let data = Self::deserialize(value).map_err(|error| error.to_string())?;
        data.check()?;
        Ok(data)
    }
}

impl Checked for AudioSource {
    fn check(&self) -> Result<(), String> {
        if !self.clip.trim().is_empty() && !clip::is_supported(self.clip.trim()) {
            return Err(format!(
                "clip \"{}\" is not a supported format ({})",
                self.clip,
                clip::EXTENSIONS.join(", ")
            ));
        }
        if !(self.volume.is_finite() && (0.0..=Self::MAX_VOLUME).contains(&self.volume)) {
            return Err(format!("volume must be between 0 and {}", Self::MAX_VOLUME));
        }
        if !(self.pitch.is_finite() && Self::PITCH_RANGE.contains(&self.pitch)) {
            return Err("pitch must be between 0.1 and 4".into());
        }
        if !(self.min_distance.is_finite() && self.min_distance >= 0.0) {
            return Err("min_distance must be zero or more".into());
        }
        if !(self.max_distance.is_finite()
            && self.max_distance > self.min_distance
            && self.max_distance <= Self::MAX_DISTANCE)
        {
            return Err(format!(
                "max_distance must be greater than min_distance and at most {}",
                Self::MAX_DISTANCE
            ));
        }
        Ok(())
    }
}

impl Checked for AudioListener {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

impl Checked for ReverbZone {
    fn check(&self) -> Result<(), String> {
        if !(self.radius.is_finite() && self.radius > 0.0) {
            return Err("radius must be greater than zero".into());
        }
        if !(self.mix.is_finite() && (0.0..=1.0).contains(&self.mix)) {
            return Err("mix must be between 0 and 1".into());
        }
        Ok(())
    }
}

fn default_of<T: Checked>() -> Value {
    serde_json::to_value(T::default()).unwrap_or(Value::Null)
}

fn validate_of<T: Checked>(value: &Value) -> Result<(), String> {
    T::parse(value).map(drop)
}

/// Shared inspector plumbing: parse, edit a copy, write back if it changed.
fn edit<T: Checked + PartialEq + Clone>(
    ui: &mut Ui,
    value: &mut Value,
    body: impl FnOnce(&mut Ui, &mut T),
) -> bool {
    let Ok(mut data) = T::deserialize(&*value) else {
        ui.label(RichText::new("This component's data is invalid.").weak());
        return false;
    };
    let before = data.clone();
    body(ui, &mut data);
    if data == before {
        return false;
    }
    if let Err(error) = data.check() {
        ui.label(RichText::new(error).weak());
    }
    match serde_json::to_value(&data) {
        Ok(new) => {
            *value = new;
            true
        }
        Err(_) => false,
    }
}

fn source_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    edit::<AudioSource>(ui, value, |ui, source| {
        ui.horizontal(|ui| {
            ui.label("Clip");
            ui.add(
                egui::TextEdit::singleline(&mut source.clip)
                    .hint_text("assets/audio/...")
                    .desired_width(180.0),
            );
        });
        if !source.clip.trim().is_empty() && clip::resolve(source.clip.trim()).is_none() {
            ui.label(RichText::new("File not found").weak());
        }
        ui.horizontal(|ui| {
            ui.label("Bus");
            egui::ComboBox::from_id_salt("audio_source_bus")
                .selected_text(source.bus.label())
                .show_ui(ui, |ui| {
                    for bus in Bus::ALL {
                        ui.selectable_value(&mut source.bus, bus, bus.label());
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label("Volume");
            ui.add(
                egui::Slider::new(&mut source.volume, 0.0..=AudioSource::MAX_VOLUME)
                    .max_decimals(2),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Pitch");
            ui.add(egui::Slider::new(&mut source.pitch, AudioSource::PITCH_RANGE).max_decimals(2));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut source.looping, "Loop");
            ui.checkbox(&mut source.autoplay, "Autoplay");
            ui.checkbox(&mut source.spatial, "Spatial");
        });
        if source.spatial {
            ui.horizontal(|ui| {
                ui.label("Distance");
                ui.add(
                    egui::DragValue::new(&mut source.min_distance)
                        .range(0.0..=AudioSource::MAX_DISTANCE)
                        .speed(0.1)
                        .suffix(" m"),
                );
                ui.label("to");
                ui.add(
                    egui::DragValue::new(&mut source.max_distance)
                        .range(0.0..=AudioSource::MAX_DISTANCE)
                        .speed(0.5)
                        .suffix(" m"),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Rolloff");
                for rolloff in Rolloff::ALL {
                    ui.selectable_value(&mut source.rolloff, rolloff, rolloff.label());
                }
            });
        }
    })
}

fn listener_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    edit::<AudioListener>(ui, value, |ui, listener| {
        ui.checkbox(&mut listener.enabled, "Enabled");
    })
}

fn zone_inspector(ui: &mut Ui, value: &mut Value) -> bool {
    edit::<ReverbZone>(ui, value, |ui, zone| {
        ui.horizontal(|ui| {
            ui.label("Radius");
            ui.add(
                egui::DragValue::new(&mut zone.radius)
                    .range(0.1..=1000.0)
                    .speed(0.1)
                    .suffix(" m"),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Mix");
            ui.add(egui::Slider::new(&mut zone.mix, 0.0..=1.0));
        });
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{components, scene::Scene};

    #[test]
    fn defaults_are_valid_and_registered() {
        for info in COMPONENTS {
            (info.validate)(&(info.default)()).unwrap();
        }
        let source = AudioSource::parse(&default_of::<AudioSource>()).unwrap();
        assert_eq!(source, AudioSource::default());
        // "loop" is the JSON name, since `loop` is a Rust keyword.
        assert_eq!(default_of::<AudioSource>()["loop"], json!(false));
    }

    #[test]
    fn invalid_audio_components_are_rejected() {
        let mut entity = Scene::demo().entities.remove(0);
        for (key, bad) in [
            (AUDIO_SOURCE, json!({"clip": "song.mid"})),
            (AUDIO_SOURCE, json!({"volume": -1.0})),
            (AUDIO_SOURCE, json!({"volume": 9.0})),
            (AUDIO_SOURCE, json!({"pitch": 0.0})),
            (
                AUDIO_SOURCE,
                json!({"min_distance": 5.0, "max_distance": 5.0}),
            ),
            (AUDIO_SOURCE, json!({"min_distance": -1.0})),
            (AUDIO_SOURCE, json!({"bus": "voice"})),
            (AUDIO_SOURCE, json!({"rolloff": "cubic"})),
            (AUDIO_SOURCE, json!({"looping": true})),
            (AUDIO_LISTENER, json!({"enabled": "yes"})),
            (REVERB_ZONE, json!({"radius": 0.0})),
            (REVERB_ZONE, json!({"mix": 1.5})),
        ] {
            entity.components.clear();
            entity.components.insert(key.into(), bad.clone());
            assert!(components::validate(&entity).is_err(), "{key}: {bad}");
        }
        for good in [
            json!({"clip": "assets/audio/sfx/click.OGG", "loop": true, "bus": "ui"}),
            json!({"clip": "a.wav", "rolloff": "quadratic", "spatial": false}),
            json!({"clip": "b.flac", "pitch": 0.5}),
            json!({"clip": "c.mp3", "min_distance": 0.0, "max_distance": 0.1}),
        ] {
            entity.components.clear();
            entity.components.insert(AUDIO_SOURCE.into(), good.clone());
            components::validate(&entity).unwrap_or_else(|error| panic!("{good}: {error}"));
        }
    }
}
