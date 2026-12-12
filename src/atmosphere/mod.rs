//! Sky, time of day, volumetric clouds.
//!
//! * [`SkySettings`] lives in the scene (serde, `#[serde(default)]`).
//! * [`Atmosphere`] is the self-contained GPU object: it computes the sky LUTs, clouds and
//!   sky lighting in its own compute submission, draws the sky inside the renderer's
//!   forward pass, and supplies lighting for scene shading.
//! * [`sky_ui`] is the editor panel.

mod gpu;
pub mod model;
pub mod time_of_day;
mod ui;

use serde::{Deserialize, Serialize};

pub use gpu::Atmosphere;
pub use time_of_day::TimeOfDay;
pub use ui::sky_ui;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CloudQuality {
    /// Quarter-resolution raymarch (one ray per 4×4 pixels).
    Performance,
    /// Half-resolution raymarch (one ray per 2×2 pixels).
    #[default]
    Quality,
}

impl CloudQuality {
    pub fn divisor(self) -> u32 {
        match self {
            Self::Performance => 4,
            Self::Quality => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudSettings {
    pub enabled: bool,
    /// Fraction of the sky covered, 0 (clear) to 1 (overcast).
    pub coverage: f32,
    /// Density multiplier; higher clouds are darker and more opaque.
    pub density: f32,
    /// Cloud base above the ground in metres.
    pub altitude: f32,
    /// Layer thickness in metres.
    pub thickness: f32,
    /// Direction the wind blows toward, degrees clockwise from north.
    pub wind_direction: f32,
    /// Metres per second.
    pub wind_speed: f32,
    /// Clouds shade the scene.
    pub shadows: bool,
    pub quality: CloudQuality,
}

impl Default for CloudSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            coverage: 0.45,
            density: 1.0,
            altitude: 1500.0,
            thickness: 1800.0,
            wind_direction: 60.0,
            wind_speed: 12.0,
            shadows: true,
            quality: CloudQuality::Quality,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkySettings {
    pub enabled: bool,
    pub time_of_day: TimeOfDay,
    pub clouds: CloudSettings,
    /// Aerosol amount: 1 is a clear day, higher is hazier.
    pub haze: f32,
    /// Stars and airglow brightness.
    pub night_sky: f32,
    /// Height fog density per metre at the ground.
    pub fog_density: f32,
    /// How quickly fog thins with height, per metre.
    pub fog_falloff: f32,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            time_of_day: TimeOfDay::default(),
            clouds: CloudSettings::default(),
            haze: 1.0,
            night_sky: 1.0,
            fog_density: 0.012,
            fog_falloff: 0.2,
        }
    }
}

impl SkySettings {
    /// Clamp values loaded from files or edited elsewhere into the supported ranges.
    pub fn sanitized(&self) -> Self {
        let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        let defaults = Self::default();
        let mut s = *self;
        let t = &mut s.time_of_day;
        t.hour = finite(t.hour, 12.0).rem_euclid(24.0);
        t.day_of_year = t.day_of_year.clamp(1, 365);
        t.latitude = finite(t.latitude, 45.0).clamp(-89.0, 89.0);
        t.north = finite(t.north, 0.0);
        t.speed = finite(t.speed, 0.1).clamp(-24.0, 24.0);
        let c = &mut s.clouds;
        c.coverage = finite(c.coverage, 0.4).clamp(0.0, 1.0);
        c.density = finite(c.density, 1.0).clamp(0.0, 4.0);
        c.altitude = finite(c.altitude, 1500.0).clamp(200.0, 8000.0);
        c.thickness = finite(c.thickness, 1800.0).clamp(200.0, 6000.0);
        c.wind_direction = finite(c.wind_direction, 0.0);
        c.wind_speed = finite(c.wind_speed, 10.0).clamp(0.0, 200.0);
        s.haze = finite(s.haze, defaults.haze).clamp(0.0, 10.0);
        s.night_sky = finite(s.night_sky, 1.0).clamp(0.0, 10.0);
        s.fog_density = finite(s.fog_density, defaults.fog_density).clamp(0.0, 0.2);
        s.fog_falloff = finite(s.fog_falloff, defaults.fog_falloff).clamp(0.0, 2.0);
        s
    }
}

const FRAME_WGSL: &str = include_str!("frame.wgsl");
const COMMON_WGSL: &str = include_str!("common.wgsl");
const TRANSMITTANCE_WGSL: &str = include_str!("transmittance.wgsl");
const SCENE_BINDINGS_WGSL: &str = include_str!("scene_bindings.wgsl");

fn sky_wgsl() -> String {
    [
        FRAME_WGSL,
        COMMON_WGSL,
        &SCENE_BINDINGS_WGSL.replace("ATMOSPHERE_GROUP", "1"),
        TRANSMITTANCE_WGSL,
        include_str!("sky.wgsl"),
    ]
    .concat()
}

fn lut_wgsl() -> String {
    [
        FRAME_WGSL,
        COMMON_WGSL,
        include_str!("lut.wgsl"),
        TRANSMITTANCE_WGSL,
    ]
    .concat()
}

fn clouds_wgsl() -> String {
    [
        FRAME_WGSL,
        COMMON_WGSL,
        include_str!("clouds.wgsl"),
        TRANSMITTANCE_WGSL,
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_and_default_missing_fields() {
        let mut settings = SkySettings {
            enabled: true,
            ..SkySettings::default()
        };
        settings.clouds.coverage = 0.8;
        let json = serde_json::to_string(&settings).unwrap();
        let back: SkySettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back, settings);
        let partial: SkySettings =
            serde_json::from_str(r#"{"clouds": {"coverage": 0.2}, "time_of_day": {"hour": 18}}"#)
                .unwrap();
        assert_eq!(partial.clouds.coverage, 0.2);
        assert_eq!(partial.clouds.altitude, CloudSettings::default().altitude);
        assert_eq!(partial.time_of_day.hour, 18.0);
        assert!(!partial.enabled);
    }

    #[test]
    fn sanitizing_repairs_bad_values() {
        let mut settings = SkySettings::default();
        settings.time_of_day.hour = 27.0;
        settings.clouds.coverage = f32::NAN;
        settings.fog_density = 5.0;
        let clean = settings.sanitized();
        assert!((clean.time_of_day.hour - 3.0).abs() < 1e-5);
        assert_eq!(clean.clouds.coverage, 0.4);
        assert_eq!(clean.fog_density, 0.2);
    }

    fn validate(name: &str, source: &str) {
        use eframe::egui_wgpu::wgpu::naga;
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
    }

    #[test]
    fn atmosphere_shaders_parse_and_validate() {
        validate("lut", &lut_wgsl());
        validate("clouds", &clouds_wgsl());
        validate("sky", &sky_wgsl());
        validate("scene shading", include_str!("../scene.wgsl"));
    }
}
