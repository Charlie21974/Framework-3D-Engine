//! The kira audio graph: master (kira's main track), four bus sub-tracks, one reverb send
//! fed by the SFX and ambience buses, a single listener, per-source emitter tracks and the
//! editor's preview voice. The output device is opened lazily and a failure is remembered,
//! so a machine without audio pays nothing per frame.

use std::{
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
    rc::Rc,
    time::Duration,
};

use glam::{Quat, Vec3};
use kira::{
    AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Mix, Tween,
    backend::Backend,
    effect::reverb::{ReverbBuilder, ReverbHandle},
    listener::ListenerHandle,
    sound::{
        FromFileError, PlaybackState, Region,
        static_sound::{StaticSoundData, StaticSoundHandle},
        streaming::StreamingSoundHandle,
    },
    track::{
        SendTrackBuilder, SendTrackHandle, SpatialTrackBuilder, SpatialTrackHandle, TrackBuilder,
        TrackHandle,
    },
};

use super::{
    Bus, MixerSettings, amplitude_to_db,
    clip::{self, Clip},
};

/// The engine shared by the editor (mixer, preview) and the play-mode system.
pub type SharedAudio<B = DefaultBackend> = Rc<RefCell<AudioEngine<B>>>;

type Opener<B> = Box<dyn FnMut() -> Result<AudioManager<B>, String>>;

/// Short fade used for stops and per-frame parameter changes, to avoid clicks.
pub const FADE: Tween = Tween {
    start_time: kira::StartTime::Immediate,
    duration: Duration::from_millis(30),
    easing: kira::Easing::Linear,
};

/// Whether output is available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Not opened yet; it opens on first use.
    Closed,
    Open,
    /// Opening failed with this message; audio is silent until a retry succeeds.
    Unavailable(String),
}

enum Device<B: Backend> {
    Closed,
    Failed(String),
    Open(Box<Live<B>>),
}

struct Live<B: Backend> {
    // Handles are declared before the manager so they drop first.
    preview: Option<SoundHandle>,
    listener: ListenerHandle,
    /// Music, SFX, ambience and UI, in [`Bus`] order after master.
    buses: Vec<TrackHandle>,
    reverb_send: SendTrackHandle,
    _reverb: ReverbHandle,
    manager: AudioManager<B>,
}

impl<B: Backend> Live<B> {
    fn new(mut manager: AudioManager<B>, mixer: &MixerSettings) -> Result<Self, String> {
        let mut send = SendTrackBuilder::new();
        let reverb = send.add_effect(
            ReverbBuilder::new()
                .feedback(0.86)
                .damping(0.35)
                .mix(Mix::WET),
        );
        let reverb_send = manager
            .add_send_track(send)
            .map_err(|error| error.to_string())?;
        let mut buses = Vec::new();
        for bus in &Bus::ALL[1..] {
            let mut builder = TrackBuilder::new()
                .volume(mixer.bus(*bus).decibels())
                .sub_track_capacity(512);
            if bus.reverberant() {
                builder = builder.with_send(reverb_send.id(), Decibels::SILENCE);
            }
            buses.push(
                manager
                    .add_sub_track(builder)
                    .map_err(|error| error.to_string())?,
            );
        }
        manager
            .main_track()
            .set_volume(mixer.bus(Bus::Master).decibels(), Tween::default());
        let listener = manager
            .add_listener([0.0f32; 3], [0.0f32, 0.0, 0.0, 1.0])
            .map_err(|error| error.to_string())?;
        Ok(Self {
            preview: None,
            listener,
            buses,
            reverb_send,
            _reverb: reverb,
            manager,
        })
    }

    fn bus(&mut self, bus: Bus) -> Option<&mut TrackHandle> {
        bus.index()
            .checked_sub(1)
            .and_then(|index| self.buses.get_mut(index))
    }
}

/// A playing sound.
pub enum SoundHandle {
    Static(StaticSoundHandle),
    Streaming(StreamingSoundHandle<FromFileError>),
}

impl SoundHandle {
    pub fn state(&self) -> PlaybackState {
        match self {
            SoundHandle::Static(handle) => handle.state(),
            SoundHandle::Streaming(handle) => handle.state(),
        }
    }

    pub fn is_finished(&self) -> bool {
        self.state() == PlaybackState::Stopped
    }

    pub fn stop(&mut self) {
        match self {
            SoundHandle::Static(handle) => handle.stop(FADE),
            SoundHandle::Streaming(handle) => handle.stop(FADE),
        }
    }
}

/// How one sound plays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaySettings {
    /// Linear gain.
    pub volume: f32,
    pub pitch: f32,
    pub looping: bool,
}

impl Default for PlaySettings {
    fn default() -> Self {
        Self {
            volume: 1.0,
            pitch: 1.0,
            looping: false,
        }
    }
}

/// A mixer track owned by one source: spatial (panned from its position) or flat.
pub enum Emitter {
    Spatial(SpatialTrackHandle),
    Flat(TrackHandle),
}

impl Emitter {
    pub fn play(&mut self, clip: Clip, settings: PlaySettings) -> Result<SoundHandle, String> {
        let volume = Decibels(amplitude_to_db(settings.volume));
        let rate = f64::from(settings.pitch);
        let region: Option<Region> = settings.looping.then(|| (..).into());
        let failed = |error: &dyn std::fmt::Display| format!("could not play: {error}");
        match clip {
            Clip::Static(data) => {
                let data = data.volume(volume).playback_rate(rate).loop_region(region);
                match self {
                    Emitter::Spatial(track) => track.play(data),
                    Emitter::Flat(track) => track.play(data),
                }
                .map(SoundHandle::Static)
                .map_err(|error| failed(&error))
            }
            Clip::Streaming(data) => {
                let data = data.volume(volume).playback_rate(rate).loop_region(region);
                match self {
                    Emitter::Spatial(track) => track.play(data),
                    Emitter::Flat(track) => track.play(data),
                }
                .map(SoundHandle::Streaming)
                .map_err(|error| failed(&error))
            }
        }
    }

    pub fn set_position(&mut self, position: Vec3) {
        if let Emitter::Spatial(track) = self {
            track.set_position(position.to_array(), FADE);
        }
    }

    /// Track gain, used for distance attenuation.
    pub fn set_gain(&mut self, gain: f32) {
        let volume = amplitude_to_db(gain);
        match self {
            Emitter::Spatial(track) => track.set_volume(volume, FADE),
            Emitter::Flat(track) => track.set_volume(volume, FADE),
        }
    }

    #[cfg(test)]
    pub fn is_spatial(&self) -> bool {
        matches!(self, Emitter::Spatial(_))
    }
}

pub struct AudioEngine<B: Backend = DefaultBackend> {
    opener: Opener<B>,
    device: Device<B>,
    mixer: MixerSettings,
    paused: bool,
    /// Decoded short clips by file, shared between plays.
    cache: HashMap<PathBuf, StaticSoundData>,
}

impl AudioEngine<DefaultBackend> {
    /// The system's default output device.
    pub fn with_default_device() -> Self {
        Self::new(|| {
            AudioManager::<DefaultBackend>::new(AudioManagerSettings::default())
                .map_err(|error| error.to_string())
        })
    }
}

impl<B: Backend> AudioEngine<B> {
    pub fn new(opener: impl FnMut() -> Result<AudioManager<B>, String> + 'static) -> Self {
        Self {
            opener: Box::new(opener),
            device: Device::Closed,
            mixer: MixerSettings::default(),
            paused: false,
            cache: HashMap::new(),
        }
    }

    pub fn shared(self) -> SharedAudio<B> {
        Rc::new(RefCell::new(self))
    }

    pub fn status(&self) -> Status {
        match &self.device {
            Device::Closed => Status::Closed,
            Device::Open(_) => Status::Open,
            Device::Failed(error) => Status::Unavailable(error.clone()),
        }
    }

    /// Open the output device if needed. After a failure this keeps failing without
    /// touching the device again unless `retry` is set.
    pub fn open(&mut self, retry: bool) -> Result<(), String> {
        if retry && matches!(self.device, Device::Failed(_)) {
            self.device = Device::Closed;
        }
        match &self.device {
            Device::Open(_) => return Ok(()),
            Device::Failed(error) => return Err(error.clone()),
            Device::Closed => {}
        }
        let opened = (self.opener)().and_then(|manager| Live::new(manager, &self.mixer));
        match opened {
            Ok(live) => {
                self.device = Device::Open(Box::new(live));
                self.apply_pause();
                Ok(())
            }
            Err(error) => {
                let error = format!("no audio output ({error})");
                self.device = Device::Failed(error.clone());
                Err(error)
            }
        }
    }

    fn live(&mut self) -> Option<&mut Live<B>> {
        match &mut self.device {
            Device::Open(live) => Some(live),
            _ => None,
        }
    }

    pub fn mixer(&self) -> MixerSettings {
        self.mixer
    }

    pub fn set_mixer(&mut self, mixer: MixerSettings) {
        self.mixer = mixer;
        if let Some(live) = self.live() {
            live.manager
                .main_track()
                .set_volume(mixer.bus(Bus::Master).decibels(), FADE);
            for bus in &Bus::ALL[1..] {
                if let Some(track) = live.bus(*bus) {
                    track.set_volume(mixer.bus(*bus).decibels(), FADE);
                }
            }
        }
    }

    /// Pause or resume every bus. The preview voice is not affected.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.apply_pause();
    }

    fn apply_pause(&mut self) {
        let paused = self.paused;
        if let Some(live) = self.live() {
            for track in &mut live.buses {
                if paused {
                    track.pause(FADE);
                } else {
                    track.resume(FADE);
                }
            }
        }
    }

    pub fn set_listener(&mut self, position: Vec3, orientation: Quat) {
        if let Some(live) = self.live() {
            live.listener.set_position(position.to_array(), FADE);
            live.listener
                .set_orientation(orientation.normalize().to_array(), FADE);
        }
    }

    /// Reverb send level (linear, 0 to 1) for the SFX and ambience buses.
    pub fn set_reverb(&mut self, level: f32) {
        let volume = amplitude_to_db(level);
        if let Some(live) = self.live() {
            let id = live.reverb_send.id();
            for bus in Bus::ALL.into_iter().filter(|bus| bus.reverberant()) {
                if let Some(track) = live.bus(bus) {
                    // The route exists: every reverberant bus is built with this send.
                    let _ = track.set_send(id, volume, FADE);
                }
            }
        }
    }

    /// A new track for one source on `bus`. `position` makes it spatial.
    pub fn add_emitter(&mut self, bus: Bus, position: Option<Vec3>) -> Result<Emitter, String> {
        let live = self
            .live()
            .ok_or_else(|| "audio output is not open".to_string())?;
        let listener = live.listener.id();
        let spatial = || {
            SpatialTrackBuilder::new()
                // Attenuation is ours (spatial::attenuation via set_gain); kira only pans.
                .attenuation_function(None)
                .spatialization_strength(0.75)
        };
        let limit = |error: kira::ResourceLimitReached| error.to_string();
        Ok(match (live.bus(bus), position) {
            (Some(track), Some(position)) => Emitter::Spatial(
                track
                    .add_spatial_sub_track(listener, position.to_array(), spatial())
                    .map_err(limit)?,
            ),
            (Some(track), None) => {
                Emitter::Flat(track.add_sub_track(TrackBuilder::new()).map_err(limit)?)
            }
            (None, Some(position)) => Emitter::Spatial(
                live.manager
                    .add_spatial_sub_track(listener, position.to_array(), spatial())
                    .map_err(limit)?,
            ),
            (None, None) => Emitter::Flat(
                live.manager
                    .add_sub_track(TrackBuilder::new())
                    .map_err(limit)?,
            ),
        })
    }

    /// Load a clip for `bus`: streamed for music, ambience and large files, otherwise decoded
    /// once and cached.
    pub fn load(&mut self, path: &Path, bus: Bus) -> Result<Clip, String> {
        let bytes = std::fs::metadata(path)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .len();
        if clip::should_stream(bus, bytes) {
            return clip::open_stream(path).map(Clip::Streaming);
        }
        if let Some(data) = self.cache.get(path) {
            return Ok(Clip::Static(data.clone()));
        }
        let data = clip::decode(path)?;
        self.cache.insert(path.to_path_buf(), data.clone());
        Ok(Clip::Static(data))
    }

    #[cfg(test)]
    pub fn cached_clips(&self) -> usize {
        self.cache.len()
    }

    /// Play a file flat on the master bus for auditioning, replacing any previous preview.
    pub fn preview(&mut self, path: &Path) -> Result<(), String> {
        self.open(true)?;
        self.stop_preview();
        let bytes = std::fs::metadata(path).map_or(0, |meta| meta.len());
        let clip = if bytes >= clip::STREAM_BYTES {
            Clip::Streaming(clip::open_stream(path)?)
        } else {
            Clip::Static(clip::decode(path)?)
        };
        let live = self
            .live()
            .ok_or_else(|| "audio output is not open".to_string())?;
        let handle = match clip {
            Clip::Static(data) => live
                .manager
                .play(data)
                .map(SoundHandle::Static)
                .map_err(|error| error.to_string()),
            Clip::Streaming(data) => live
                .manager
                .play(data)
                .map(SoundHandle::Streaming)
                .map_err(|error| error.to_string()),
        }
        .map_err(|error| format!("could not preview: {error}"))?;
        live.preview = Some(handle);
        Ok(())
    }

    pub fn stop_preview(&mut self) {
        if let Some(live) = self.live()
            && let Some(mut preview) = live.preview.take()
        {
            preview.stop();
        }
    }

    pub fn preview_playing(&mut self) -> bool {
        self.live()
            .and_then(|live| live.preview.as_ref())
            .is_some_and(|preview| !preview.is_finished())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use kira::backend::mock::{MockBackend, MockBackendSettings};

    use super::*;

    /// An engine on kira's mock backend: the full graph, no device, no output.
    pub(crate) fn mock_engine() -> AudioEngine<MockBackend> {
        AudioEngine::new(|| {
            AudioManager::<MockBackend>::new(AudioManagerSettings {
                backend_settings: MockBackendSettings {
                    sample_rate: 48_000,
                },
                ..Default::default()
            })
            .map_err(|()| "mock backend failed".to_string())
        })
    }

    /// An engine whose device never opens, like a machine without audio hardware.
    pub(crate) fn deviceless_engine() -> AudioEngine<MockBackend> {
        AudioEngine::new(|| Err("no output device available".to_string()))
    }

    #[test]
    fn opening_builds_the_bus_graph() {
        let mut engine = mock_engine();
        assert_eq!(engine.status(), Status::Closed);
        engine.open(false).unwrap();
        assert_eq!(engine.status(), Status::Open);
        let Device::Open(live) = &engine.device else {
            unreachable!()
        };
        assert_eq!(live.buses.len(), 4);
        assert_eq!(live.manager.num_sub_tracks(), 4);
        assert_eq!(live.manager.num_send_tracks(), 1);
    }

    #[test]
    fn a_missing_device_fails_once_and_is_not_retried_every_frame() {
        let attempts = Rc::new(RefCell::new(0));
        let counter = Rc::clone(&attempts);
        let mut engine = AudioEngine::<MockBackend>::new(move || {
            *counter.borrow_mut() += 1;
            Err("no output device available".to_string())
        });
        assert!(engine.open(false).unwrap_err().contains("no output device"));
        assert!(engine.open(false).is_err());
        assert_eq!(*attempts.borrow(), 1);
        assert!(matches!(engine.status(), Status::Unavailable(_)));
        assert!(engine.open(true).is_err());
        assert_eq!(*attempts.borrow(), 2);
        // Everything else is a silent no-op.
        engine.set_listener(Vec3::ONE, Quat::IDENTITY);
        engine.set_reverb(0.5);
        engine.set_paused(true);
        engine.set_mixer(MixerSettings::default());
        assert!(engine.add_emitter(Bus::Sfx, None).is_err());
        assert!(!engine.preview_playing());
    }

    #[test]
    fn emitters_are_spatial_only_with_a_position() {
        let mut engine = mock_engine();
        engine.open(false).unwrap();
        assert!(
            engine
                .add_emitter(Bus::Sfx, Some(Vec3::X))
                .unwrap()
                .is_spatial()
        );
        assert!(!engine.add_emitter(Bus::Music, None).unwrap().is_spatial());
        assert!(
            engine
                .add_emitter(Bus::Master, Some(Vec3::Y))
                .unwrap()
                .is_spatial()
        );
    }
}
