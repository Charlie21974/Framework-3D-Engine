//! Finding and decoding audio clips. WAV, OGG Vorbis, FLAC and MP3 decode through kira's
//! symphonia support.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use kira::sound::{FromFileError, static_sound::StaticSoundData, streaming::StreamingSoundData};

use super::Bus;

/// Supported file extensions, lowercase.
pub const EXTENSIONS: [&str; 5] = ["wav", "ogg", "oga", "flac", "mp3"];

/// Files at least this large stream even on short-sound buses.
pub const STREAM_BYTES: u64 = 2 * 1024 * 1024;

pub fn is_supported(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()))
}

/// Folders relative clip paths are looked up in: the working directory, then the folders
/// above the executable (so `target/debug/framework3d.exe` finds the project's `assets/`).
fn roots() -> Vec<PathBuf> {
    let mut roots = vec![PathBuf::from(".")];
    if let Ok(exe) = std::env::current_exe() {
        roots.extend(exe.ancestors().skip(1).map(Path::to_path_buf));
    }
    roots
}

/// The file a component's clip path refers to, if it exists.
pub fn resolve(clip: &str) -> Option<PathBuf> {
    let path = Path::new(clip.trim());
    if path.as_os_str().is_empty() {
        return None;
    }
    if path.is_absolute() {
        return path.is_file().then(|| path.to_path_buf());
    }
    roots()
        .into_iter()
        .map(|root| root.join(path))
        .find(|candidate| candidate.is_file())
}

/// The bundled `assets/audio` folder.
pub fn library_root() -> Option<PathBuf> {
    roots()
        .into_iter()
        .map(|root| root.join("assets").join("audio"))
        .find(|candidate| candidate.is_dir())
}

/// Every supported clip under `root`, sorted.
pub fn find_clips(root: &Path) -> Vec<PathBuf> {
    let mut clips = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if is_supported(&path) {
                clips.push(path);
            }
        }
    }
    clips.sort();
    clips
}

/// Stream music and ambience, and anything large; decode short sounds up front.
pub fn should_stream(bus: Bus, file_bytes: u64) -> bool {
    bus.streams() || file_bytes >= STREAM_BYTES
}

/// Decoded or streaming sound data, ready to play once.
pub enum Clip {
    Static(StaticSoundData),
    Streaming(StreamingSoundData<FromFileError>),
}

/// Decode a whole file into memory.
pub fn decode(path: &Path) -> Result<StaticSoundData, String> {
    StaticSoundData::from_file(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Open a file for streaming. Only the header is read here.
pub fn open_stream(path: &Path) -> Result<StreamingSoundData<FromFileError>, String> {
    StreamingSoundData::from_file(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Facts shown by the preview player.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipInfo {
    pub duration: Duration,
    pub sample_rate: u32,
    pub bytes: u64,
    /// Peak sample magnitude, 0 to 1; 0 means the file decodes to silence.
    pub peak: f32,
}

impl ClipInfo {
    /// Fully decodes the file.
    pub fn of(path: &Path) -> Result<Self, String> {
        let data = decode(path)?;
        let peak = data
            .frames
            .iter()
            .map(|frame| frame.left.abs().max(frame.right.abs()))
            .fold(0.0f32, f32::max);
        Ok(Self {
            duration: data.duration(),
            sample_rate: data.sample_rate,
            peak,
            bytes: std::fs::metadata(path).map_or(0, |meta| meta.len()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_formats_are_case_insensitive() {
        for name in ["a.wav", "b.OGG", "c.oga", "d.Flac", "e.mp3", "dir.x/f.wav"] {
            assert!(is_supported(name), "{name}");
        }
        for name in ["a.mid", "b", "c.wav.txt", "d.aac"] {
            assert!(!is_supported(name), "{name}");
        }
    }

    #[test]
    fn long_material_streams_and_short_sounds_decode() {
        assert!(should_stream(Bus::Music, 10));
        assert!(should_stream(Bus::Ambience, 10));
        assert!(!should_stream(Bus::Sfx, 10_000));
        assert!(!should_stream(Bus::Ui, 10_000));
        assert!(should_stream(Bus::Sfx, STREAM_BYTES));
    }

    #[test]
    fn missing_clips_do_not_resolve() {
        assert!(resolve("").is_none());
        assert!(resolve("assets/audio/does_not_exist.ogg").is_none());
        assert!(decode(Path::new("assets/audio/does_not_exist.ogg")).is_err());
    }

    /// Decodes every bundled clip fully, so a broken or unsupported download fails here.
    #[test]
    fn every_bundled_clip_decodes() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("audio");
        let clips = find_clips(&root);
        assert!(
            clips.len() >= 20,
            "expected the bundled clips, found {}",
            clips.len()
        );
        let mut formats = std::collections::BTreeSet::new();
        for path in &clips {
            let info = ClipInfo::of(path).unwrap_or_else(|error| panic!("{error}"));
            assert!(
                info.duration > Duration::from_millis(20),
                "{} is empty",
                path.display()
            );
            assert!(info.sample_rate >= 8000, "{}", path.display());
            assert!(info.peak > 0.001, "{} decodes to silence", path.display());
            // Streaming opens the same file through the incremental decoder.
            let stream = open_stream(path).unwrap_or_else(|error| panic!("{error}"));
            assert!(stream.duration() > Duration::ZERO, "{}", path.display());
            formats.insert(
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase(),
            );
        }
        for format in ["wav", "ogg", "mp3", "flac"] {
            assert!(formats.contains(format), "no bundled {format} clip");
        }
        // The resolver finds bundled clips by their project-relative path.
        assert!(resolve("assets/audio/ATTRIBUTION.md").is_some());
    }
}
