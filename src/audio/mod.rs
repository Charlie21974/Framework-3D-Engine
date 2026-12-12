//! Audio: positional sound sources, a listener, mixer buses with reverb zones, a play-mode
//! [`AudioSystem`] and an editor mixer with a clip preview player.
//!
//! Playback uses `kira`. Every source gets its own mixer sub-track under its bus, so its
//! position, distance attenuation and stop-on-Stop are independent. Attenuation is computed
//! here ([`spatial::attenuation`]) and applied as track volume; kira only pans, and there is
//! no doppler shift. If no output device can be opened, everything keeps working silently and
//! the reason is logged once.

pub mod clip;
pub mod components;
pub mod engine;
pub mod spatial;
pub mod system;
pub mod ui;

use serde::{Deserialize, Serialize};

pub use components::COMPONENTS;
pub use system::AudioSystem;
pub use ui::{AudioMixer, clip_preview_ui, mixer_ui};

/// Quietest level kira plays; anything at or below it is silent.
pub const SILENCE_DB: f32 = -60.0;

/// Mixer buses. Every bus except `Master` feeds the master bus.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bus {
    Master,
    Music,
    #[default]
    Sfx,
    Ambience,
    Ui,
}

impl Bus {
    pub const ALL: [Bus; 5] = [Bus::Master, Bus::Music, Bus::Sfx, Bus::Ambience, Bus::Ui];

    pub fn label(self) -> &'static str {
        match self {
            Bus::Master => "Master",
            Bus::Music => "Music",
            Bus::Sfx => "SFX",
            Bus::Ambience => "Ambience",
            Bus::Ui => "UI",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// Long, continuous material is streamed from disk instead of decoded up front.
    pub fn streams(self) -> bool {
        matches!(self, Bus::Music | Bus::Ambience)
    }

    /// Buses whose sounds pick up reverb zones. Music and UI stay dry.
    pub fn reverberant(self) -> bool {
        matches!(self, Bus::Sfx | Bus::Ambience)
    }
}

/// One fader and mute button.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BusSettings {
    /// Linear gain, 0 to [`BusSettings::MAX_VOLUME`]. 1 is unity.
    pub volume: f32,
    pub muted: bool,
}

impl Default for BusSettings {
    fn default() -> Self {
        Self {
            volume: 1.0,
            muted: false,
        }
    }
}

impl BusSettings {
    pub const MAX_VOLUME: f32 = 2.0;

    /// Linear gain this bus applies on its own.
    pub fn gain(self) -> f32 {
        if self.muted || !self.volume.is_finite() {
            0.0
        } else {
            self.volume.clamp(0.0, Self::MAX_VOLUME)
        }
    }

    pub fn decibels(self) -> f32 {
        amplitude_to_db(self.gain())
    }
}

/// Fader positions for every bus. Serializable so a project can store it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MixerSettings {
    pub buses: [BusSettings; 5],
}

impl MixerSettings {
    pub fn bus(&self, bus: Bus) -> BusSettings {
        self.buses[bus.index()]
    }

    pub fn bus_mut(&mut self, bus: Bus) -> &mut BusSettings {
        &mut self.buses[bus.index()]
    }

    /// The gain a sound routed to `bus` finally gets from the mixer: its bus times master.
    pub fn effective_gain(&self, bus: Bus) -> f32 {
        let master = self.bus(Bus::Master).gain();
        if bus == Bus::Master {
            master
        } else {
            master * self.bus(bus).gain()
        }
    }
}

/// Linear gain to decibels, floored at [`SILENCE_DB`].
pub fn amplitude_to_db(amplitude: f32) -> f32 {
    if !amplitude.is_finite() || amplitude <= 0.0 {
        return SILENCE_DB;
    }
    (20.0 * amplitude.log10()).max(SILENCE_DB)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_to_amplitude(db: f32) -> f32 {
        if db <= SILENCE_DB {
            0.0
        } else {
            10.0f32.powf(db / 20.0)
        }
    }

    #[test]
    fn decibel_conversion_round_trips_and_floors_at_silence() {
        assert_eq!(amplitude_to_db(1.0), 0.0);
        assert!((amplitude_to_db(0.5) + 6.0206).abs() < 1e-3);
        assert!((amplitude_to_db(2.0) - 6.0206).abs() < 1e-3);
        assert_eq!(amplitude_to_db(0.0), SILENCE_DB);
        assert_eq!(amplitude_to_db(-1.0), SILENCE_DB);
        assert_eq!(amplitude_to_db(f32::NAN), SILENCE_DB);
        assert_eq!(amplitude_to_db(1e-6), SILENCE_DB);
        for gain in [0.01, 0.25, 0.7, 1.0, 1.9] {
            assert!((db_to_amplitude(amplitude_to_db(gain)) - gain).abs() < 1e-5);
        }
        assert_eq!(db_to_amplitude(SILENCE_DB), 0.0);
    }

    #[test]
    fn bus_gain_multiplies_with_master_and_respects_mutes() {
        let mut mixer = MixerSettings::default();
        assert_eq!(mixer.effective_gain(Bus::Sfx), 1.0);
        mixer.bus_mut(Bus::Master).volume = 0.5;
        mixer.bus_mut(Bus::Music).volume = 0.4;
        assert!((mixer.effective_gain(Bus::Music) - 0.2).abs() < 1e-6);
        assert_eq!(mixer.effective_gain(Bus::Master), 0.5);
        mixer.bus_mut(Bus::Music).muted = true;
        assert_eq!(mixer.effective_gain(Bus::Music), 0.0);
        assert_eq!(mixer.bus(Bus::Music).decibels(), SILENCE_DB);
        assert!((mixer.effective_gain(Bus::Ui) - 0.5).abs() < 1e-6);
        mixer.bus_mut(Bus::Master).muted = true;
        assert_eq!(mixer.effective_gain(Bus::Ui), 0.0);
        // Faders are clamped to the allowed range.
        let loud = BusSettings {
            volume: 10.0,
            muted: false,
        };
        assert_eq!(loud.gain(), BusSettings::MAX_VOLUME);
    }

    #[test]
    fn mixer_settings_serialize_with_lowercase_bus_names() {
        assert_eq!(serde_json::to_value(Bus::Ambience).unwrap(), "ambience");
        let settings: MixerSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(settings, MixerSettings::default());
    }
}
