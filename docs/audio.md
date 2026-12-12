# Audio

Add audio components from the Inspector. Playback uses Kira.

| Component | Use |
| --- | --- |
| Audio Source (`audio_source`) | Set the clip, bus, volume and pitch. Choose Loop, Autoplay and Spatial as needed. Spatial sources expose a distance range and rolloff. |
| Audio Listener (`audio_listener`) | The first enabled listener supplies the listening position and orientation. The camera supplies them when there is no enabled listener. |
| Reverb Zone (`reverb_zone`) | Set radius and mix. The strongest zone at the listener sets the reverb send level. |

Spatial audio pans sources and attenuates them with distance. Stop ends scene playback. If the audio device fails to open, the engine logs the reason and continues silently.

Open **Window → Audio Mixer** for faders, mutes and clip preview. Music, SFX, Ambience and UI feed Master. SFX is the default source bus. Music and Ambience stream from disk. SFX and Ambience use reverb zones.

## Bundled clips

All bundled clips are CC0 1.0. [Audio attribution](../assets/audio/ATTRIBUTION.md) lists each file and its original source.

| Clips | Credit |
| --- | --- |
| Forest ambience, stream and wind | Thimras |
| Bird calls 01–04 | pauliuw |
| Grass footstep | Delta12 Studio |
| Mud and wood footsteps | TinyWorlds |
| Metal impacts | Brian MacIntosh (BMacZero) |
| UI and mouse clicks | Kenney |

See the [audio module](../src/audio/mod.rs) and [playback system](../src/audio/system.rs).
