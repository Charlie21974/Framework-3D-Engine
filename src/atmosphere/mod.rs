//! Sky, time of day, volumetric clouds and HDRI skies.
//!
//! * [`SkySettings`] lives in the scene (serde, `#[serde(default)]`).
//! * [`Atmosphere`] is the self-contained GPU object: it computes the sky LUTs, clouds and
//!   sky lighting in its own compute submission, draws the sky inside the renderer's
//!   forward pass, and exposes a bind group for scene shading (see `shading_wgsl`).
//! * [`sky_ui`] is the editor panel.

mod gpu;
mod hdri;
pub mod model;
pub mod time_of_day;
mod timing;
mod ui;

use serde::{Deserialize, Serialize};

pub use gpu::{Atmosphere, AtmosphereCamera, Light};
pub use time_of_day::TimeOfDay;
pub use ui::sky_ui;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkyMode {
    /// Physically based sky with time of day and volumetric clouds.
    #[default]
    Procedural,
    /// An HDR panorama (equirectangular) used for the background and sky lighting.
    Hdri,
}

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkySettings {
    pub mode: SkyMode,
    /// HDRI name (file stem) from the catalog, or a path to an `.hdr` file.
    pub hdri: Option<String>,
    /// Degrees.
    pub hdri_rotation: f32,
    /// Panorama brightness multiplier.
    pub hdri_intensity: f32,
    /// Strength of the directional light estimated from the panorama's sun (0 disables it).
    pub hdri_sun: f32,
    pub time_of_day: TimeOfDay,
    pub clouds: CloudSettings,
    /// Aerosol amount: 1 is a clear day, higher is hazier.
    pub haze: f32,
    /// Exposure offset in stops.
    pub exposure: f32,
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
            mode: SkyMode::Procedural,
            hdri: None,
            hdri_rotation: 0.0,
            hdri_intensity: 1.0,
            hdri_sun: 1.0,
            time_of_day: TimeOfDay::default(),
            clouds: CloudSettings::default(),
            haze: 1.0,
            exposure: 0.0,
            night_sky: 1.0,
            fog_density: 0.012,
            fog_falloff: 0.2,
        }
    }
}

impl SkySettings {
    /// Advance the day/night cycle by real seconds. Returns true when the time changed.
    pub fn advance(&mut self, seconds: f32) -> bool {
        self.mode == SkyMode::Procedural && self.time_of_day.advance(seconds)
    }

    /// Clamp values loaded from files or edited elsewhere into the supported ranges.
    pub fn sanitized(&self) -> Self {
        let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        let defaults = Self::default();
        let mut s = self.clone();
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
        s.hdri_rotation = finite(s.hdri_rotation, 0.0);
        s.hdri_intensity = finite(s.hdri_intensity, 1.0).clamp(0.0, 16.0);
        s.hdri_sun = finite(s.hdri_sun, 1.0).clamp(0.0, 8.0);
        s.haze = finite(s.haze, defaults.haze).clamp(0.0, 10.0);
        s.exposure = finite(s.exposure, 0.0).clamp(-6.0, 6.0);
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

/// WGSL to append to a scene shader so it can call the `atmosphere_*` shading functions,
/// with the atmosphere bind group ([`Atmosphere::scene_layout`]) at `group`.
pub fn shading_wgsl(group: u32) -> String {
    [
        FRAME_WGSL,
        &SCENE_BINDINGS_WGSL.replace("ATMOSPHERE_GROUP", &group.to_string()),
        include_str!("shading.wgsl"),
    ]
    .concat()
}

fn sky_wgsl() -> String {
    [
        FRAME_WGSL,
        COMMON_WGSL,
        &SCENE_BINDINGS_WGSL.replace("ATMOSPHERE_GROUP", "0"),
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
            mode: SkyMode::Hdri,
            hdri: Some("noon_grass".into()),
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
        assert_eq!(partial.mode, SkyMode::Procedural);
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
        let shading = shading_wgsl(2);
        assert!(shading.contains("@group(2) @binding(0) var<uniform> atmosphere"));
        validate("scene shading", &[include_str!("../scene.wgsl"), &shading].concat());
    }
}
