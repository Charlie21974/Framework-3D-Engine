//! Play-mode audio: starts autoplay sources, handles `Request::PlaySound`, moves emitters and
//! the listener every frame, and silences everything on Stop.

use std::{collections::HashSet, path::PathBuf};

use glam::Vec3;
use kira::{DefaultBackend, backend::Backend};

use super::{
    Bus,
    clip::{self},
    components::{
        AUDIO_LISTENER, AUDIO_SOURCE, AudioListener, AudioSource, Checked, REVERB_ZONE, ReverbZone,
    },
    engine::{Emitter, PlaySettings, SharedAudio, SoundHandle},
    spatial,
};
use crate::{
    runtime::{Frame, Request, System},
    scene::Scene,
};

/// One entity's `audio_source` while playing.
struct Source {
    entity: u32,
    data: AudioSource,
    path: Option<PathBuf>,
    emitter: Emitter,
    sounds: Vec<SoundHandle>,
}

/// A sound started by a request for something without its own source.
struct OneShot {
    /// Followed while it plays; None plays flat.
    entity: Option<u32>,
    emitter: Emitter,
    sound: SoundHandle,
}

pub struct AudioSystem<B: Backend = DefaultBackend> {
    engine: SharedAudio<B>,
    available: bool,
    sources: Vec<Source>,
    one_shots: Vec<OneShot>,
    /// Problems already reported this session, so a bad clip doesn't flood the console.
    reported: HashSet<String>,
}

impl<B: Backend> AudioSystem<B> {
    pub fn new(engine: SharedAudio<B>) -> Self {
        Self {
            engine,
            available: false,
            sources: Vec::new(),
            one_shots: Vec::new(),
            reported: HashSet::new(),
        }
    }

    fn report(&mut self, log: &mut Vec<String>, message: String) {
        if self.reported.insert(message.clone()) {
            log.push(message);
        }
    }

    /// Sounds currently held (sources plus one-shots), for tests and stats.
    #[cfg(test)]
    fn voices(&self) -> usize {
        self.sources
            .iter()
            .map(|source| source.sounds.len())
            .sum::<usize>()
            + self.one_shots.len()
    }

    fn play_source(&mut self, index: usize, volume: f32, log: &mut Vec<String>) {
        let source = &self.sources[index];
        let Some(path) = source.path.clone() else {
            return;
        };
        let settings = PlaySettings {
            volume,
            pitch: source.data.pitch,
            looping: source.data.looping,
        };
        let bus = source.data.bus;
        let loaded = self.engine.borrow_mut().load(&path, bus);
        let source = &mut self.sources[index];
        match loaded.and_then(|clip| source.emitter.play(clip, settings)) {
            Ok(sound) => source.sounds.push(sound),
            Err(error) => {
                let message = format!("Audio: {error}");
                self.report(log, message);
            }
        }
    }

    fn play_request(
        &mut self,
        scene: &Scene,
        entity: Option<u32>,
        clip: &str,
        volume: f32,
        log: &mut Vec<String>,
    ) {
        let volume = if volume.is_finite() {
            volume.clamp(0.0, AudioSource::MAX_VOLUME)
        } else {
            1.0
        };
        let own = entity.and_then(|id| self.sources.iter().position(|s| s.entity == id));
        // An entity with a source plays its own clip (or the requested one) through its track.
        if let Some(index) = own {
            if clip.trim().is_empty() {
                self.play_source(index, volume, log);
                return;
            }
            let Some(path) = self.resolve(clip, log) else {
                return;
            };
            let source = &self.sources[index];
            let settings = PlaySettings {
                volume,
                pitch: source.data.pitch,
                looping: false,
            };
            let loaded = self.engine.borrow_mut().load(&path, source.data.bus);
            let source = &mut self.sources[index];
            match loaded.and_then(|clip| source.emitter.play(clip, settings)) {
                Ok(sound) => source.sounds.push(sound),
                Err(error) => self.report(log, format!("Audio: {error}")),
            }
            return;
        }
        let Some(path) = self.resolve(clip, log) else {
            return;
        };
        let entity = entity.filter(|id| scene.entity(*id).is_some());
        let position = entity.map(|id| world_position(scene, id));
        let mut engine = self.engine.borrow_mut();
        let started = engine
            .add_emitter(Bus::Sfx, position)
            .and_then(|mut emitter| {
                let clip = engine.load(&path, Bus::Sfx)?;
                let settings = PlaySettings {
                    volume,
                    ..PlaySettings::default()
                };
                let sound = emitter.play(clip, settings)?;
                Ok((emitter, sound))
            });
        drop(engine);
        match started {
            Ok((emitter, sound)) => self.one_shots.push(OneShot {
                entity,
                emitter,
                sound,
            }),
            Err(error) => self.report(log, format!("Audio: {error}")),
        }
    }

    fn resolve(&mut self, clip: &str, log: &mut Vec<String>) -> Option<PathBuf> {
        let path = clip::resolve(clip);
        if path.is_none() {
            self.report(log, format!("Audio: clip not found: {clip}"));
        }
        path
    }

    fn stop_all(&mut self) {
        for source in &mut self.sources {
            for sound in &mut source.sounds {
                sound.stop();
            }
        }
        for one_shot in &mut self.one_shots {
            one_shot.sound.stop();
        }
        self.sources.clear();
        self.one_shots.clear();
    }
}

fn world_position(scene: &Scene, id: u32) -> Vec3 {
    spatial::pose(scene.world_matrix(id)).0
}

/// Where the scene is heard from: the first enabled `audio_listener`, else the camera.
fn listener_pose(frame: &Frame<'_>) -> (Vec3, glam::Quat) {
    let listener = frame.scene.entities.iter().find(|entity| {
        entity
            .component::<AudioListener>(AUDIO_LISTENER)
            .is_some_and(|data| data.is_ok_and(|listener| listener.enabled))
    });
    match listener {
        Some(entity) => spatial::pose(frame.scene.world_matrix(entity.id)),
        None => {
            let eye = frame.camera.eye();
            (eye, spatial::look_rotation(frame.camera.target() - eye))
        }
    }
}

/// Reverb send level at the listener: the strongest zone wins.
fn reverb_level(scene: &Scene, listener: Vec3) -> f32 {
    scene
        .entities
        .iter()
        .filter_map(|entity| {
            let zone = ReverbZone::parse(entity.components.get(REVERB_ZONE)?).ok()?;
            let centre = world_position(scene, entity.id);
            Some(spatial::zone_weight(
                centre.distance(listener),
                zone.radius,
                zone.mix,
            ))
        })
        .fold(0.0, f32::max)
}

fn source_gain(data: &AudioSource, position: Vec3, listener: Vec3, audible: bool) -> f32 {
    if !audible {
        return 0.0;
    }
    let distance = if data.spatial {
        position.distance(listener)
    } else {
        0.0
    };
    let attenuation = if data.spatial {
        spatial::attenuation(distance, data.min_distance, data.max_distance, data.rolloff)
    } else {
        1.0
    };
    data.volume * attenuation
}

impl<B: Backend> System for AudioSystem<B> {
    fn name(&self) -> &'static str {
        "Audio"
    }

    fn start(&mut self, frame: &mut Frame<'_>) -> Result<(), String> {
        self.stop_all();
        self.reported.clear();
        {
            let mut engine = self.engine.borrow_mut();
            self.available = match engine.open(true) {
                Ok(()) => true,
                Err(error) => {
                    frame.log.push(format!(
                        "Audio disabled: {error}. Play continues without sound."
                    ));
                    false
                }
            };
            if !self.available {
                return Ok(());
            }
            engine.stop_preview();
            engine.set_paused(false);
            let (position, orientation) = listener_pose(frame);
            engine.set_listener(position, orientation);
            engine.set_reverb(reverb_level(frame.scene, position));
        }
        let (listener, _) = listener_pose(frame);
        for entity in &frame.scene.entities {
            let Some(value) = entity.components.get(AUDIO_SOURCE) else {
                continue;
            };
            let data = match AudioSource::parse(value) {
                Ok(data) => data,
                Err(error) => {
                    frame.log.push(format!(
                        "Audio Source on {} is ignored: {error}",
                        entity.name
                    ));
                    continue;
                }
            };
            let path = if data.clip.trim().is_empty() {
                None
            } else {
                let path = clip::resolve(&data.clip);
                if path.is_none() {
                    frame.log.push(format!(
                        "Audio Source on {}: clip not found: {}",
                        entity.name, data.clip
                    ));
                }
                path
            };
            let position = world_position(frame.scene, entity.id);
            let emitter = self
                .engine
                .borrow_mut()
                .add_emitter(data.bus, data.spatial.then_some(position));
            let mut emitter = match emitter {
                Ok(emitter) => emitter,
                Err(error) => {
                    frame
                        .log
                        .push(format!("Audio Source on {}: {error}", entity.name));
                    continue;
                }
            };
            emitter.set_gain(source_gain(
                &data,
                position,
                listener,
                frame.scene.is_visible(entity.id),
            ));
            let autoplay = data.autoplay;
            self.sources.push(Source {
                entity: entity.id,
                data,
                path,
                emitter,
                sounds: Vec::new(),
            });
            if autoplay {
                let index = self.sources.len() - 1;
                self.play_source(index, 1.0, frame.log);
            }
        }
        Ok(())
    }

    fn update(&mut self, frame: &mut Frame<'_>) {
        // Requests are consumed even without a device, so nothing else tries to handle them.
        let mut plays = Vec::new();
        frame.requests.retain(|request| match request {
            Request::PlaySound {
                entity,
                clip,
                volume,
            } => {
                plays.push((*entity, clip.clone(), *volume));
                false
            }
            _ => true,
        });
        if !self.available {
            return;
        }
        let (listener, orientation) = listener_pose(frame);
        {
            let mut engine = self.engine.borrow_mut();
            engine.set_listener(listener, orientation);
            engine.set_reverb(reverb_level(frame.scene, listener));
        }
        for (entity, clip, volume) in plays {
            self.play_request(frame.scene, entity, &clip, volume, frame.log);
        }
        let scene = &*frame.scene;
        self.sources.retain_mut(|source| {
            let Some(entity) = scene.entity(source.entity) else {
                // Removed while playing.
                for sound in &mut source.sounds {
                    sound.stop();
                }
                return false;
            };
            // Read every frame, so inspector edits made while playing apply at once.
            if let Some(Ok(data)) = entity.components.get(AUDIO_SOURCE).map(AudioSource::parse) {
                source.data.volume = data.volume;
                source.data.min_distance = data.min_distance;
                source.data.max_distance = data.max_distance;
                source.data.rolloff = data.rolloff;
            }
            let position = world_position(scene, source.entity);
            source.emitter.set_position(position);
            source.emitter.set_gain(source_gain(
                &source.data,
                position,
                listener,
                scene.is_visible(source.entity),
            ));
            source.sounds.retain(|sound| !sound.is_finished());
            true
        });
        let defaults = AudioSource::default();
        self.one_shots.retain_mut(|one_shot| {
            if one_shot.sound.is_finished() {
                return false;
            }
            if let Some(id) = one_shot.entity {
                let audible = scene.entity(id).is_some() && scene.is_visible(id);
                let position = if audible {
                    world_position(scene, id)
                } else {
                    listener
                };
                one_shot.emitter.set_position(position);
                let gain = source_gain(&defaults, position, listener, audible);
                one_shot.emitter.set_gain(gain);
            }
            true
        });
    }

    fn stop(&mut self) {
        self.stop_all();
        if self.available {
            let mut engine = self.engine.borrow_mut();
            engine.set_paused(false);
            engine.set_reverb(0.0);
        }
        self.available = false;
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::{Value, json};

    use super::*;
    use crate::{
        audio::{
            engine::tests::{deviceless_engine, mock_engine},
            spatial::Rolloff,
        },
        camera::Camera,
        geometry::Geometry,
        runtime::{Event, Input},
    };

    /// A 0.2 s 440 Hz mono 16-bit WAV.
    fn write_tone(path: &Path) {
        let rate = 22_050u32;
        let samples: Vec<i16> = (0..rate / 5)
            .map(|i| {
                let t = i as f32 / rate as f32;
                ((t * 440.0 * std::f32::consts::TAU).sin() * 12_000.0) as i16
            })
            .collect();
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    struct Harness {
        scene: Scene,
        geometry: Geometry,
        camera: Camera,
        input: Input,
        events: Vec<Event>,
        requests: Vec<Request>,
        log: Vec<String>,
    }

    impl Harness {
        fn new(scene: Scene) -> Self {
            Self {
                scene,
                geometry: Geometry::new(),
                camera: Camera::default(),
                input: Input::default(),
                events: Vec::new(),
                requests: Vec::new(),
                log: Vec::new(),
            }
        }

        fn frame(&mut self) -> Frame<'_> {
            Frame {
                scene: &mut self.scene,
                assets: &[],
                geometry: &self.geometry,
                camera: &mut self.camera,
                input: &self.input,
                dt: 1.0 / 60.0,
                time: 0.0,
                events: &mut self.events,
                requests: &mut self.requests,
                log: &mut self.log,
            }
        }
    }

    fn scene_with_source(source: Value) -> Scene {
        let mut scene = Scene::demo();
        scene.entities[0]
            .components
            .insert(AUDIO_SOURCE.into(), source);
        scene
    }

    #[test]
    fn autoplay_sources_start_and_stop_releases_them() {
        let dir = tempfile::tempdir().unwrap();
        let tone = dir.path().join("tone.wav");
        write_tone(&tone);
        let mut scene = scene_with_source(json!({
            "clip": tone.to_str().unwrap(),
            "loop": true,
        }));
        // A second source that waits for a request.
        scene.entities[1].components.insert(
            AUDIO_SOURCE.into(),
            json!({"clip": tone.to_str().unwrap(), "autoplay": false, "spatial": false}),
        );
        let engine = mock_engine().shared();
        let mut system = AudioSystem::new(engine.clone());
        let mut harness = Harness::new(scene);
        system.start(&mut harness.frame()).unwrap();
        assert!(harness.log.is_empty(), "{:?}", harness.log);
        assert_eq!(system.sources.len(), 2);
        assert_eq!(system.voices(), 1);
        assert!(system.sources[0].emitter.is_spatial());
        assert!(!system.sources[1].emitter.is_spatial());
        // The decoded clip is cached and shared by later plays.
        assert_eq!(engine.borrow().cached_clips(), 1);
        system.update(&mut harness.frame());
        assert_eq!(system.voices(), 1);
        system.stop();
        assert_eq!(system.voices(), 0);
        assert!(system.sources.is_empty());
    }

    #[test]
    fn play_sound_requests_are_consumed_and_routed() {
        let dir = tempfile::tempdir().unwrap();
        let tone = dir.path().join("tone.wav");
        write_tone(&tone);
        let clip = tone.to_str().unwrap().to_owned();
        let mut scene = scene_with_source(json!({"clip": clip, "autoplay": false}));
        let with_source = scene.entities[0].id;
        let without_source = scene.entities[1].id;
        scene.entities[1].components.clear();
        let mut system = AudioSystem::new(mock_engine().shared());
        let mut harness = Harness::new(scene);
        system.start(&mut harness.frame()).unwrap();
        assert_eq!(system.voices(), 0);
        harness.requests.extend([
            // The source's own clip through its own track.
            Request::PlaySound {
                entity: Some(with_source),
                clip: String::new(),
                volume: 1.0,
            },
            // A spatial one-shot that follows an entity without a source.
            Request::PlaySound {
                entity: Some(without_source),
                clip: clip.clone(),
                volume: 0.5,
            },
            // A flat one-shot.
            Request::PlaySound {
                entity: None,
                clip: clip.clone(),
                volume: 1.0,
            },
            // Unknown files are reported, not fatal.
            Request::PlaySound {
                entity: None,
                clip: "assets/audio/missing.ogg".into(),
                volume: 1.0,
            },
            Request::Teleport {
                entity: 1,
                position: Vec3::ZERO,
            },
        ]);
        system.update(&mut harness.frame());
        assert_eq!(system.sources[0].sounds.len(), 1);
        assert_eq!(system.one_shots.len(), 2);
        assert!(system.one_shots[0].emitter.is_spatial());
        assert!(!system.one_shots[1].emitter.is_spatial());
        // Only requests for other systems remain.
        assert_eq!(harness.requests.len(), 1);
        assert!(matches!(harness.requests[0], Request::Teleport { .. }));
        assert_eq!(harness.log.len(), 1);
        assert!(harness.log[0].contains("missing.ogg"), "{:?}", harness.log);
        // The same missing clip is reported once per session.
        harness.requests.push(Request::PlaySound {
            entity: None,
            clip: "assets/audio/missing.ogg".into(),
            volume: 1.0,
        });
        system.update(&mut harness.frame());
        assert_eq!(harness.log.len(), 1);
        system.stop();
        assert_eq!(system.voices(), 0);
    }

    #[test]
    fn without_a_device_play_continues_silently() {
        let mut system = AudioSystem::new(deviceless_engine().shared());
        let mut harness = Harness::new(scene_with_source(json!({"clip": "x.ogg"})));
        system.start(&mut harness.frame()).unwrap();
        assert_eq!(harness.log.len(), 1);
        assert!(
            harness.log[0].starts_with("Audio disabled"),
            "{:?}",
            harness.log
        );
        harness.requests.push(Request::PlaySound {
            entity: None,
            clip: "x.ogg".into(),
            volume: 1.0,
        });
        system.update(&mut harness.frame());
        assert!(harness.requests.is_empty());
        assert_eq!(system.voices(), 0);
        system.stop();
    }

    #[test]
    fn invalid_or_missing_sources_are_logged_and_skipped() {
        let mut scene = scene_with_source(json!({"volume": -3.0}));
        scene.entities[1].components.insert(
            AUDIO_SOURCE.into(),
            json!({"clip": "assets/audio/nothing_here.wav"}),
        );
        let mut system = AudioSystem::new(mock_engine().shared());
        let mut harness = Harness::new(scene);
        system.start(&mut harness.frame()).unwrap();
        assert_eq!(system.sources.len(), 1);
        assert_eq!(system.voices(), 0);
        assert_eq!(harness.log.len(), 2, "{:?}", harness.log);
    }

    #[test]
    fn listener_follows_an_entity_or_the_camera_and_zones_set_reverb() {
        let mut scene = Scene::demo();
        let mut harness = Harness::new(scene.clone());
        let (position, _) = listener_pose(&harness.frame());
        assert!((position - harness.camera.eye()).length() < 1e-5);

        let id = scene.entities[1].id;
        scene.entities[1].transform.position = Vec3::new(4.0, 1.0, -2.0);
        scene.entities[1]
            .components
            .insert(AUDIO_LISTENER.into(), json!({"enabled": true}));
        scene.entities[0].transform.position = Vec3::new(4.0, 1.0, 0.0);
        scene.entities[0]
            .components
            .insert(REVERB_ZONE.into(), json!({"radius": 10.0, "mix": 0.8}));
        let mut harness = Harness::new(scene);
        let (position, _) = listener_pose(&harness.frame());
        assert!((position - world_position(&harness.scene, id)).length() < 1e-5);
        let level = reverb_level(&harness.scene, position);
        let expected = spatial::zone_weight(
            position.distance(world_position(&harness.scene, harness.scene.entities[0].id)),
            10.0,
            0.8,
        );
        assert!(level > 0.0 && (level - expected).abs() < 1e-6);
        assert_eq!(reverb_level(&harness.scene, Vec3::splat(1000.0)), 0.0);
    }

    #[test]
    fn source_gain_combines_volume_distance_and_visibility() {
        let data = AudioSource {
            volume: 0.5,
            min_distance: 0.0,
            max_distance: 10.0,
            rolloff: Rolloff::Linear,
            ..AudioSource::default()
        };
        let gain = source_gain(&data, Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, true);
        assert!((gain - 0.25).abs() < 1e-6);
        assert_eq!(source_gain(&data, Vec3::X, Vec3::ZERO, false), 0.0);
        let flat = AudioSource {
            spatial: false,
            ..data
        };
        assert_eq!(source_gain(&flat, Vec3::splat(1e4), Vec3::ZERO, true), 0.5);
    }
}
