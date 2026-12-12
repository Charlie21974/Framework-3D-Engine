//! The physical atmosphere (Hillaire 2020, "A Scalable and Production Ready Sky and
//! Atmosphere Rendering Technique") and CPU mirrors of the GPU LUT math.
//!
//! Distances are kilometres. Coefficients are per kilometre. The WGSL in `common.wgsl`
//! implements the same functions; the tests here pin the math both sides share.

use glam::Vec3;

pub const EARTH_RADIUS_KM: f32 = 6360.0;
pub const ATMOSPHERE_TOP_KM: f32 = 6460.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub bottom_radius: f32,
    pub top_radius: f32,
    pub rayleigh_scattering: Vec3,
    pub rayleigh_scale_height: f32,
    pub mie_scattering: f32,
    pub mie_absorption: f32,
    pub mie_scale_height: f32,
    pub mie_g: f32,
    pub ozone_absorption: Vec3,
    /// Ozone is a tent profile centered at this altitude.
    pub ozone_center: f32,
    pub ozone_half_width: f32,
    pub ground_albedo: Vec3,
}

impl Model {
    /// Earth's clear-sky atmosphere. `haze` scales the aerosol (Mie) density; 1 is the
    /// reference clear day, larger values are hazier.
    pub fn earth(haze: f32, ground_albedo: Vec3) -> Self {
        let haze = haze.clamp(0.0, 20.0);
        Self {
            bottom_radius: EARTH_RADIUS_KM,
            top_radius: ATMOSPHERE_TOP_KM,
            rayleigh_scattering: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3),
            rayleigh_scale_height: 8.0,
            mie_scattering: 3.996e-3 * haze,
            mie_absorption: 0.444e-3 * haze,
            mie_scale_height: 1.2,
            mie_g: 0.8,
            ozone_absorption: Vec3::new(0.650e-3, 1.881e-3, 0.085e-3),
            ozone_center: 25.0,
            ozone_half_width: 15.0,
            ground_albedo,
        }
    }

    /// Extinction coefficient at an altitude above the ground.
    pub fn extinction(&self, altitude: f32) -> Vec3 {
        let altitude = altitude.max(0.0);
        let rayleigh = self.rayleigh_scattering * (-altitude / self.rayleigh_scale_height).exp();
        let mie =
            (self.mie_scattering + self.mie_absorption) * (-altitude / self.mie_scale_height).exp();
        let ozone = self.ozone_absorption
            * (1.0 - (altitude - self.ozone_center).abs() / self.ozone_half_width).max(0.0);
        rayleigh + Vec3::splat(mie) + ozone
    }

    /// Transmittance from radius `r` to the top of the atmosphere along a ray with cosine
    /// `mu` to the local zenith, ignoring the planet. This is what the transmittance LUT stores.
    pub fn transmittance_to_top(&self, r: f32, mu: f32) -> Vec3 {
        let distance = distance_to_top(self, r, mu);
        const STEPS: usize = 256;
        let step = distance / STEPS as f32;
        let mut depth = Vec3::ZERO;
        for index in 0..STEPS {
            let t = (index as f32 + 0.5) * step;
            let height = (r * r + t * t + 2.0 * r * mu * t).sqrt();
            depth += self.extinction(height - self.bottom_radius) * step;
        }
        (-depth).exp()
    }

    /// Light from a body in direction `toward` that reaches a viewer `altitude` km above
    /// the ground: atmospheric transmittance times the planet's shadow.
    pub fn light_transmittance(&self, altitude: f32, toward: Vec3, angular_radius: f32) -> Vec3 {
        let r = self.bottom_radius + altitude.max(0.001);
        let mu = toward.normalize().y.clamp(-1.0, 1.0);
        // The planet's horizon from this height, softened across the light's disc.
        let horizon = -(1.0 - (self.bottom_radius / r).powi(2)).max(0.0).sqrt();
        let visible = smoothstep(
            horizon - angular_radius.sin(),
            horizon + angular_radius.sin(),
            mu,
        );
        if visible <= 0.0 {
            return Vec3::ZERO;
        }
        self.transmittance_to_top(r, mu.max(horizon)) * visible
    }
}

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn distance_to_top(model: &Model, r: f32, mu: f32) -> f32 {
    let discriminant = r * r * (mu * mu - 1.0) + model.top_radius * model.top_radius;
    (-r * mu + discriminant.max(0.0).sqrt()).max(0.0)
}

/// Bruneton's transmittance LUT parameterization: (r, mu) to uv.
#[cfg(test)]
pub fn transmittance_uv(model: &Model, r: f32, mu: f32) -> [f32; 2] {
    let (bottom, top) = (model.bottom_radius, model.top_radius);
    let h = (top * top - bottom * bottom).sqrt();
    let rho = (r * r - bottom * bottom).max(0.0).sqrt();
    let d = distance_to_top(model, r, mu);
    let (d_min, d_max) = (top - r, rho + h);
    [(d - d_min) / (d_max - d_min), rho / h]
}

/// Inverse of [`transmittance_uv`].
#[cfg(test)]
pub fn transmittance_r_mu(model: &Model, [x_mu, x_r]: [f32; 2]) -> (f32, f32) {
    let (bottom, top) = (model.bottom_radius, model.top_radius);
    let h = (top * top - bottom * bottom).sqrt();
    let rho = h * x_r;
    let r = (rho * rho + bottom * bottom).sqrt();
    let (d_min, d_max) = (top - r, rho + h);
    let d = d_min + x_mu * (d_max - d_min);
    let mu = if d == 0.0 {
        1.0
    } else {
        (h * h - rho * rho - d * d) / (2.0 * r * d)
    };
    (r, mu.clamp(-1.0, 1.0))
}

/// Sky-view LUT parameterization: a direction seen from radius `r` to uv. U is the absolute
/// azimuth (it wraps). V spends half of the texture above the horizon and half below,
/// with texels packed toward the horizon where the sky changes fastest.
#[cfg(test)]
pub fn sky_view_uv(model: &Model, r: f32, direction: Vec3) -> [f32; 2] {
    let horizon = horizon_zenith_angle(model, r);
    let theta = direction.y.clamp(-1.0, 1.0).acos();
    let v = if theta < horizon {
        let coord = theta / horizon;
        (1.0 - (1.0 - coord).sqrt()) * 0.5
    } else {
        let coord = (theta - horizon) / (std::f32::consts::PI - horizon);
        coord.sqrt() * 0.5 + 0.5
    };
    let azimuth = direction.z.atan2(direction.x) / std::f32::consts::TAU;
    [azimuth.rem_euclid(1.0), v]
}

/// Inverse of [`sky_view_uv`].
#[cfg(test)]
pub fn sky_view_direction(model: &Model, r: f32, [u, v]: [f32; 2]) -> Vec3 {
    let horizon = horizon_zenith_angle(model, r);
    let theta = if v < 0.5 {
        let coord = 1.0 - 2.0 * v;
        horizon * (1.0 - coord * coord)
    } else {
        let coord = 2.0 * v - 1.0;
        horizon + (std::f32::consts::PI - horizon) * coord * coord
    };
    let azimuth = u * std::f32::consts::TAU;
    Vec3::new(
        theta.sin() * azimuth.cos(),
        theta.cos(),
        theta.sin() * azimuth.sin(),
    )
}

/// Angle from the zenith to the geometric horizon, slightly over 90° above the ground.
#[cfg(test)]
pub fn horizon_zenith_angle(model: &Model, r: f32) -> f32 {
    let r = r.max(model.bottom_radius + 1e-4);
    std::f32::consts::PI - (model.bottom_radius / r).clamp(-1.0, 1.0).asin()
}

/// Luminance with Rec. 709 weights.
pub fn luminance(color: Vec3) -> f32 {
    color.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear() -> Model {
        Model::earth(1.0, Vec3::splat(0.3))
    }

    #[test]
    fn transmittance_uv_round_trips() {
        let model = clear();
        for &(altitude, mu) in &[
            (0.01, 1.0),
            (0.01, 0.2),
            // Downward rays must clear the ground to reach the top boundary.
            (0.01, -0.001),
            (2.0, 0.6),
            (30.0, -0.09),
            (99.0, 0.0),
        ] {
            let r = model.bottom_radius + altitude;
            let uv = transmittance_uv(&model, r, mu);
            assert!(uv.iter().all(|value| (0.0..=1.0).contains(value)), "{uv:?}");
            let (r2, mu2) = transmittance_r_mu(&model, uv);
            assert!((r - r2).abs() < 0.05, "r {r} vs {r2}");
            assert!((mu - mu2).abs() < 2e-3, "mu {mu} vs {mu2}");
        }
    }

    #[test]
    fn zenith_transmittance_matches_the_analytic_optical_depth() {
        let model = clear();
        let numeric = model.transmittance_to_top(model.bottom_radius, 1.0);
        // Vertical optical depth of an exponential layer is coefficient × scale height,
        // and the ozone tent integrates to coefficient × half width.
        let depth = model.rayleigh_scattering * model.rayleigh_scale_height
            + Vec3::splat((model.mie_scattering + model.mie_absorption) * model.mie_scale_height)
            + model.ozone_absorption * model.ozone_half_width;
        let analytic = (-depth).exp();
        assert!(
            (numeric - analytic).abs().max_element() < 0.005,
            "{numeric} vs {analytic}"
        );
        // Blue is scattered more than red: the zenith sun is slightly warm.
        assert!(numeric.x > numeric.z && numeric.z > 0.7 && numeric.x > 0.9);
    }

    #[test]
    fn low_sun_is_dimmer_and_redder() {
        let model = clear();
        let high = model.light_transmittance(0.2, Vec3::new(0.0, 1.0, 1.0), 0.0047);
        let low = model.light_transmittance(0.2, Vec3::new(0.0, 0.03, 1.0), 0.0047);
        assert!(luminance(low) < 0.5 * luminance(high));
        assert!(low.x / low.z > 2.0 * high.x / high.z, "{low} {high}");
        let set = model.light_transmittance(0.2, Vec3::new(0.0, -0.2, 1.0), 0.0047);
        assert_eq!(set, Vec3::ZERO, "the planet blocks a sun below the horizon");
        let hazy = Model::earth(4.0, Vec3::splat(0.3));
        assert!(
            luminance(hazy.light_transmittance(0.2, Vec3::new(0.0, 0.2, 1.0), 0.0047))
                < luminance(model.light_transmittance(0.2, Vec3::new(0.0, 0.2, 1.0), 0.0047))
        );
    }

    #[test]
    fn sky_view_uv_round_trips_and_packs_the_horizon() {
        let model = clear();
        let r = model.bottom_radius + 0.2;
        for &direction in &[
            Vec3::new(0.3, 0.9, -0.2),
            Vec3::new(-0.7, 0.02, 0.5),
            Vec3::new(0.1, -0.4, -0.9),
            Vec3::new(-0.2, -0.95, 0.1),
        ] {
            let direction = direction.normalize();
            let uv = sky_view_uv(&model, r, direction);
            let back = sky_view_direction(&model, r, uv);
            assert!(back.dot(direction) > 0.99999, "{direction} vs {back}");
        }
        // Half the texture covers the sky above the (slightly depressed) horizon.
        let horizon = horizon_zenith_angle(&model, r);
        assert!(horizon > std::f32::consts::FRAC_PI_2);
        let level = sky_view_uv(&model, r, Vec3::X)[1];
        assert!(level > 0.4 && level < 0.5);
        // The first degree above the horizon takes more texels than the top 10 degrees.
        let above = |degrees: f32| {
            let angle = std::f32::consts::FRAC_PI_2 - horizon + degrees.to_radians();
            sky_view_uv(&model, r, Vec3::new(angle.cos(), angle.sin(), 0.0))[1]
        };
        assert!(above(0.0) - above(1.0) > above(80.0) - above(90.0));
    }
}
