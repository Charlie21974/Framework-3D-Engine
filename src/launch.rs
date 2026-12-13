use std::path::PathBuf;

use glam::Vec3;

use crate::graphics::{Quality, Settings};

pub const USAGE: &str = "Usage: framework3d --game DIR | framework3d [--scene FILE.fw3d | --demo | --showcase | --stress] [--play] [--physics-demo] [--view EX,EY,EZ,TX,TY,TZ] [--capture OUT.png [--capture-size WxH] [--frames N]] [--benchmark] [--compact] [--scale 50..100] [--no-visibility] [--quality low|medium|high|ultra|cinematic] [--grass-tier 0..4 | --no-grass] [--grass-interactor X,Z,RADIUS]";

/// Renders the viewport offscreen at a fixed size, writes a PNG and exits.
pub struct Capture {
    pub path: PathBuf,
    pub size: [u32; 2],
    /// Frames to render before reading back, so temporal effects can settle.
    pub frames: u32,
}

pub fn detect_game(
    exe: &std::path::Path,
    args: &[String],
) -> crate::export::Result<Option<(PathBuf, crate::export::GameManifest)>> {
    let beside = exe.parent().ok_or("Missing executable directory")?;
    let dir = if beside.join("game.json").try_exists()? {
        beside.to_owned()
    } else if let Some(i) = args.iter().position(|a| a == "--game") {
        PathBuf::from(args.get(i + 1).ok_or("Expected --game DIR")?)
    } else {
        return Ok(None);
    };
    let dir = dir.canonicalize()?;
    let game: crate::export::GameManifest =
        serde_json::from_slice(&std::fs::read(dir.join("game.json"))?)?;
    game.validate()?;
    Ok(Some((dir, game)))
}

pub struct Launch {
    pub game: Option<String>,
    pub benchmark: bool,
    pub stress: bool,
    pub showcase: bool,
    pub demo: bool,
    /// Add falling physics objects to the starting scene.
    pub physics_demo: bool,
    /// Start in play mode, e.g. to capture a simulated frame.
    pub play: bool,
    pub scene: Option<PathBuf>,
    pub view: Option<(Vec3, Vec3)>,
    pub capture: Option<Capture>,
    pub size: [f32; 2],
    /// Vegetation quality tier; Some(0..=4). Off with --no-grass.
    pub grass_tier: Option<u8>,
    pub no_grass: bool,
    /// Debug grass interactor: a sphere resting on the ground at X, Z.
    pub grass_interactor: Option<[f32; 3]>,
    pub settings: Settings,
}

impl Launch {
    pub fn parse(args: impl IntoIterator<Item = String>) -> Option<Self> {
        let mut launch = Self {
            game: None,
            benchmark: false,
            stress: false,
            showcase: false,
            demo: false,
            physics_demo: false,
            play: false,
            scene: None,
            view: None,
            capture: None,
            size: [1440.0, 900.0],
            grass_tier: None,
            no_grass: false,
            grass_interactor: None,
            settings: Settings::default(),
        };
        let mut capture_size = [1280, 720];
        let mut frames = 30;
        let mut capture_path = None;
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--benchmark" => launch.benchmark = true,
                "--compact" => launch.size = [1100.0, 720.0],
                "--stress" => launch.stress = true,
                "--showcase" => launch.showcase = true,
                "--demo" => launch.demo = true,
                "--physics-demo" => launch.physics_demo = true,
                "--play" => launch.play = true,
                "--scene" => launch.scene = Some(PathBuf::from(args.next()?)),
                "--no-visibility" => {
                    launch.settings.culling = false;
                    launch.settings.lod = false;
                }
                "--quality" => launch.settings.apply(Quality::parse(&args.next()?)?),
                "--scale" => {
                    let percent = args.next()?.parse::<u32>().ok()?;
                    if !(50..=100).contains(&percent) {
                        return None;
                    }
                    launch.settings.resolution = percent as f32 * 0.01;
                }
                "--no-grass" => launch.no_grass = true,
                "--grass-tier" => {
                    let tier = args.next()?.parse::<u8>().ok()?;
                    launch.grass_tier = Some(tier).filter(|tier| *tier <= 4);
                    launch.grass_tier?;
                }
                "--grass-interactor" => {
                    let values = args
                        .next()?
                        .split(',')
                        .map(|value| value.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
                        .collect::<Option<Vec<_>>>()?;
                    let [x, z, radius] = values.try_into().ok()?;
                    launch.grass_interactor = (radius > 0.0).then_some([x, z, radius]);
                    launch.grass_interactor?;
                }
                "--view" => launch.view = Some(parse_view(&args.next()?)?),
                "--capture" => capture_path = Some(PathBuf::from(args.next()?)),
                "--capture-size" => capture_size = parse_size(&args.next()?)?,
                "--frames" => {
                    frames = args.next()?.parse::<u32>().ok()?;
                    if !(1..=10_000).contains(&frames) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let sources = [
            launch.stress,
            launch.showcase,
            launch.demo,
            launch.scene.is_some(),
        ];
        if sources.into_iter().filter(|chosen| *chosen).count() > 1 {
            return None;
        }
        if let Some(path) = capture_path {
            if launch.benchmark {
                return None;
            }
            launch.capture = Some(Capture {
                path,
                size: capture_size,
                frames,
            });
        }
        Some(launch)
    }
}

fn parse_view(text: &str) -> Option<(Vec3, Vec3)> {
    let values = text
        .split(',')
        .map(|value| value.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<_>>>()?;
    let [ex, ey, ez, tx, ty, tz] = values.try_into().ok()?;
    let (eye, target) = (Vec3::new(ex, ey, ez), Vec3::new(tx, ty, tz));
    (eye.distance(target) > 1e-4).then_some((eye, target))
}

fn parse_size(text: &str) -> Option<[u32; 2]> {
    let (width, height) = text.split_once(['x', 'X'])?;
    let size = [width.parse().ok()?, height.parse().ok()?];
    size.iter()
        .all(|side| (16..=8192).contains(side))
        .then_some(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Option<Launch> {
        Launch::parse(text.split_whitespace().map(String::from))
    }

    #[test]
    fn grass_flags() {
        let grass = parse("--showcase --grass-tier 2 --grass-interactor 1.5,-2,0.6").unwrap();
        assert_eq!(grass.grass_tier, Some(2));
        assert_eq!(grass.grass_interactor, Some([1.5, -2.0, 0.6]));
        assert!(parse("--grass-tier 5").is_none());
        assert!(parse("--grass-interactor 1,2").is_none());
        assert!(parse("--no-grass").unwrap().no_grass);
    }
    #[test]
    fn keeps_existing_benchmark_flags() {
        let launch = parse("--benchmark --compact --scale 75 --showcase").unwrap();
        assert!(launch.benchmark && launch.showcase);
        assert_eq!(launch.size, [1100.0, 720.0]);
        assert_eq!(launch.settings.resolution, 0.75);
        assert!(parse("--benchmark --stress --showcase").is_none());
        assert!(parse("--benchmark --scale 20").is_none());
        assert!(parse("--bogus").is_none());
    }

    #[test]
    fn quality_presets_keep_viewport_overrides() {
        let launch = parse("--no-visibility --scale 80 --quality ultra").unwrap();
        assert_eq!(launch.settings.tier(), Some(Quality::Ultra));
        assert!(!launch.settings.culling && !launch.settings.lod);
        assert!((launch.settings.resolution - 0.8).abs() < 1e-6);
        assert_eq!(
            parse("--quality LOW").unwrap().settings.quality,
            Quality::Low
        );
        assert!(parse("--quality epic").is_none());
        assert!(parse("--quality").is_none());
    }

    #[test]
    fn parses_capture_view_and_scene_options() {
        let launch = parse(
            "--demo --capture out.png --capture-size 640x360 --frames 12 --view 1,2,3,0,0.5,0",
        )
        .unwrap();
        let capture = launch.capture.unwrap();
        assert_eq!(capture.path, PathBuf::from("out.png"));
        assert_eq!(capture.size, [640, 360]);
        assert_eq!(capture.frames, 12);
        assert_eq!(
            launch.view,
            Some((Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.5, 0.0)))
        );
        assert!(parse("--scene a.fw3d --demo").is_none());
        assert!(parse("--capture a.png --benchmark").is_none());
        assert!(parse("--capture a.png --capture-size 8x8").is_none());
        assert!(parse("--view 1,1,1,1,1,1").is_none());
        assert_eq!(
            parse("--scene level.fw3d").unwrap().scene,
            Some(PathBuf::from("level.fw3d"))
        );
    }
}
