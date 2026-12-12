//! Sun and moon positions from local solar time, date and latitude.
//!
//! The world frame is Y up with +X east and -Z north before the `north` rotation.
//! Accuracy is about a degree for the sun (no equation of time, no refraction) and a few
//! degrees for the moon (circular orbit in the ecliptic). That is plenty for lighting.

use std::f32::consts::{PI, TAU};

use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

/// Axial tilt of the Earth.
const OBLIQUITY: f32 = 23.44 * PI / 180.0;
const SYNODIC_MONTH: f32 = 29.530_588;
const TROPICAL_YEAR: f32 = 365.2422;
/// Days from 1 January to the March equinox, when the sun's ecliptic longitude is 0.
const EQUINOX_DAY: f32 = 79.0;
/// Day of the year of a reference new moon (6 January 2000), so phases follow a real cycle.
const NEW_MOON_DAY: f32 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TimeOfDay {
    /// Local solar time in hours, 0 to 24. Noon is when the sun is highest.
    pub hour: f32,
    /// 1 to 365.
    pub day_of_year: u32,
    /// Degrees, -90 (south pole) to 90 (north pole).
    pub latitude: f32,
    /// Compass rotation of the scene in degrees: where north points, clockwise from -Z.
    pub north: f32,
    /// Simulated hours per real second while the cycle plays.
    pub speed: f32,
    /// Whether the day/night cycle advances.
    pub playing: bool,
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self {
            hour: 10.5,
            day_of_year: 172,
            latitude: 47.0,
            north: 0.0,
            speed: 0.1,
            playing: false,
        }
    }
}

impl TimeOfDay {
    /// Advance the cycle by real seconds. Returns true when the time changed.
    pub fn advance(&mut self, seconds: f32) -> bool {
        if !self.playing || self.speed == 0.0 || !seconds.is_finite() || seconds <= 0.0 {
            return false;
        }
        let hour = self.hour + self.speed * seconds.min(1.0);
        let days = (hour / 24.0).floor();
        self.hour = hour - days * 24.0;
        let day = (self.day_of_year.clamp(1, 365) as i64 - 1 + days as i64).rem_euclid(365);
        self.day_of_year = day as u32 + 1;
        true
    }

    fn day(&self) -> f32 {
        self.day_of_year.clamp(1, 365) as f32 - 1.0 + self.hour.clamp(0.0, 24.0) / 24.0
    }

    /// Ecliptic longitude of the sun in radians.
    fn sun_longitude(&self) -> f32 {
        TAU * (self.day() - EQUINOX_DAY) / TROPICAL_YEAR
    }

    /// Fraction of the lunar cycle: 0 new moon, 0.5 full moon.
    pub fn moon_phase(&self) -> f32 {
        ((self.day() - NEW_MOON_DAY) / SYNODIC_MONTH).rem_euclid(1.0)
    }

    /// Lit fraction of the moon's disc, 0 to 1.
    pub fn moon_illumination(&self) -> f32 {
        0.5 * (1.0 - (TAU * self.moon_phase()).cos())
    }

    /// Solar declination in radians.
    pub fn declination(&self) -> f32 {
        equatorial(self.sun_longitude()).1
    }

    fn hour_angle(&self) -> f32 {
        (self.hour.clamp(0.0, 24.0) - 12.0) * (TAU / 24.0)
    }

    /// Unit vector toward the sun in world space.
    pub fn sun_direction(&self) -> Vec3 {
        let (_, declination) = equatorial(self.sun_longitude());
        self.to_world(local(
            self.hour_angle(),
            declination,
            self.latitude_radians(),
        ))
    }

    /// Unit vector toward the moon in world space.
    pub fn moon_direction(&self) -> Vec3 {
        let sun = self.sun_longitude();
        let (sun_ascension, _) = equatorial(sun);
        let (ascension, declination) = equatorial(sun + TAU * self.moon_phase());
        let hour_angle = self.hour_angle() + sun_ascension - ascension;
        self.to_world(local(hour_angle, declination, self.latitude_radians()))
    }

    /// Rotation from world space to the celestial (equatorial) frame, for a star field that
    /// turns with the sky. The celestial pole is +Y of the result.
    pub fn celestial_frame(&self) -> Mat3 {
        let (sun_ascension, _) = equatorial(self.sun_longitude());
        let sidereal = self.hour_angle() + sun_ascension;
        let latitude = self.latitude_radians();
        // Columns: equatorial axes (x toward the vernal point, y toward the pole) in world space.
        let pole = self.to_world(Vec3::new(0.0, latitude.cos(), latitude.sin()));
        let vernal = self.to_world(local(sidereal, 0.0, latitude));
        let third = vernal.cross(pole).normalize();
        Mat3::from_cols(vernal, pole, third).transpose()
    }

    /// Sunrise and sunset in local solar hours, or None during polar day or night.
    pub fn sunrise_sunset(&self) -> Option<(f32, f32)> {
        let latitude = self.latitude_radians();
        let declination = self.declination();
        // The sun's upper limb touches the refracted horizon at -0.833°.
        let altitude = (-0.833f32).to_radians();
        let cosine = (altitude.sin() - latitude.sin() * declination.sin())
            / (latitude.cos() * declination.cos());
        if !(-1.0..=1.0).contains(&cosine) {
            return None;
        }
        let half_day = cosine.acos() * 24.0 / TAU;
        Some((12.0 - half_day, 12.0 + half_day))
    }

    fn latitude_radians(&self) -> f32 {
        self.latitude.clamp(-90.0, 90.0).to_radians()
    }

    /// Local (east, north, up) to world, applying the compass rotation.
    fn to_world(self, local: Vec3) -> Vec3 {
        let world = Vec3::new(local.x, local.z, -local.y);
        let rotation = Mat3::from_rotation_y(-self.north.to_radians());
        (rotation * world).normalize()
    }
}

/// Right ascension and declination of a body on the ecliptic.
fn equatorial(longitude: f32) -> (f32, f32) {
    let ascension = (OBLIQUITY.cos() * longitude.sin()).atan2(longitude.cos());
    let declination = (OBLIQUITY.sin() * longitude.sin()).asin();
    (ascension, declination)
}

/// Horizontal (east, north, up) direction of a body from its hour angle and declination.
fn local(hour_angle: f32, declination: f32, latitude: f32) -> Vec3 {
    Vec3::new(
        -declination.cos() * hour_angle.sin(),
        latitude.cos() * declination.sin() - latitude.sin() * declination.cos() * hour_angle.cos(),
        latitude.sin() * declination.sin() + latitude.cos() * declination.cos() * hour_angle.cos(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn time(hour: f32, day: u32, latitude: f32) -> TimeOfDay {
        TimeOfDay {
            hour,
            day_of_year: day,
            latitude,
            ..TimeOfDay::default()
        }
    }

    fn elevation(direction: Vec3) -> f32 {
        direction.y.asin().to_degrees()
    }

    #[test]
    fn noon_elevation_matches_latitude_and_declination() {
        // Equinox at the equator: the sun is overhead at noon.
        let equinox = time(12.0, 80, 0.0);
        assert!(elevation(equinox.sun_direction()) > 88.5);
        // June solstice at 47°N: 90 - 47 + 23.44.
        let summer = time(12.0, 172, 47.0);
        assert!((elevation(summer.sun_direction()) - 66.44).abs() < 0.6);
        // December solstice at 47°N: 90 - 47 - 23.44.
        let winter = time(12.0, 355, 47.0);
        assert!((elevation(winter.sun_direction()) - 19.56).abs() < 0.6);
    }

    #[test]
    fn sun_rises_in_the_east_and_culminates_south() {
        let morning = time(7.0, 80, 47.0).sun_direction();
        assert!(morning.x > 0.5, "morning sun is east: {morning}");
        let evening = time(17.0, 80, 47.0).sun_direction();
        assert!(evening.x < -0.5, "evening sun is west: {evening}");
        let noon = time(12.0, 80, 47.0).sun_direction();
        assert!(
            noon.z > 0.6 && noon.x.abs() < 1e-3,
            "noon sun is south (+Z): {noon}"
        );
        let southern = time(12.0, 80, -35.0).sun_direction();
        assert!(
            (southern.z + 35.0_f32.to_radians().sin()).abs() < 0.01,
            "southern hemisphere noon sun is north: {southern}"
        );
    }

    #[test]
    fn sunrise_and_sunset_bracket_the_day() {
        let summer = time(12.0, 172, 47.0);
        let (rise, set) = summer.sunrise_sunset().unwrap();
        // About 15.9 hours of daylight at 47°N in June.
        assert!((set - rise - 15.9).abs() < 0.3, "{rise} {set}");
        let at = |hour| time(hour, 172, 47.0).sun_direction().y;
        assert!(at(rise - 0.2) < 0.0 && at(rise + 0.2) > 0.0);
        assert!(at(set - 0.2) > 0.0 && at(set + 0.2) < 0.0);
        assert!(at(0.0) < -0.2, "midnight is dark");
        // Equinox: twelve hours (plus refraction) everywhere.
        let (rise, set) = time(12.0, 80, 20.0).sunrise_sunset().unwrap();
        assert!((set - rise - 12.1).abs() < 0.15);
        // Polar night.
        assert!(time(12.0, 355, 80.0).sunrise_sunset().is_none());
    }

    #[test]
    fn full_moon_rises_opposite_the_sun() {
        let mut clock = time(0.0, 1, 47.0);
        // Find a day near full moon.
        while (clock.moon_phase() - 0.5).abs() > 0.02 {
            clock.day_of_year += 1;
        }
        assert!(clock.moon_illumination() > 0.98);
        clock.hour = 0.0;
        let (sun, moon) = (clock.sun_direction(), clock.moon_direction());
        assert!(sun.dot(moon) < -0.9, "full moon is opposite the sun");
        assert!(moon.y > 0.1, "full moon is up at midnight");
        let new_moon = TimeOfDay {
            day_of_year: clock.day_of_year + 15,
            ..clock
        };
        assert!(new_moon.moon_illumination() < 0.03);
    }

    #[test]
    fn compass_rotation_turns_the_sky() {
        let base = time(12.0, 80, 47.0);
        let turned = TimeOfDay {
            north: 90.0,
            ..base
        };
        // North moved from -Z to +X, so the noon sun (south) moves from +Z to -X.
        assert!(turned.sun_direction().x < -0.6);
        assert!((turned.sun_direction().y - base.sun_direction().y).abs() < 1e-5);
    }

    #[test]
    fn celestial_frame_keeps_the_pole_fixed() {
        let pole_at = |hour| {
            let clock = time(hour, 120, 47.0);
            clock.celestial_frame().transpose() * Vec3::Y
        };
        let (a, b) = (pole_at(1.0), pole_at(13.0));
        assert!(a.dot(b) > 0.9999);
        assert!(
            (elevation(a) - 47.0).abs() < 0.01,
            "pole elevation equals latitude"
        );
        // The sun stays at the same celestial position over a few hours.
        let sun_at = |hour| {
            let clock = time(hour, 120, 47.0);
            clock.celestial_frame() * clock.sun_direction()
        };
        assert!(sun_at(9.0).dot(sun_at(15.0)) > 0.9999);
    }

    #[test]
    fn advancing_wraps_hours_and_days() {
        let mut clock = TimeOfDay {
            hour: 23.5,
            day_of_year: 365,
            speed: 1.0,
            playing: true,
            ..TimeOfDay::default()
        };
        assert!(clock.advance(1.0));
        assert!((clock.hour - 0.5).abs() < 1e-4);
        assert_eq!(clock.day_of_year, 1);
        clock.playing = false;
        assert!(!clock.advance(1.0));
    }
}
