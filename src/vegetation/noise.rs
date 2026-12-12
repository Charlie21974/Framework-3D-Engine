//! Deterministic hashing and value noise shared by wind, terrain and vegetation.
//! `wind.wgsl` mirrors `hash`, `hash2`, `unit` and `value` bit for bit; keep them in sync.

use glam::Vec2;

/// Integer avalanche hash ("lowbias32").
pub fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

pub fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    hash(
        (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ seed.wrapping_mul(0xcb1a_b31f),
    )
}

/// Maps hash bits to [0, 1).
pub fn unit(bits: u32) -> f32 {
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Smooth value noise in [0, 1] with unit feature size.
pub fn value(p: Vec2, seed: u32) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let (x, y) = (cell.x as i32, cell.y as i32);
    let corner = |dx: i32, dy: i32| unit(hash2(x.wrapping_add(dx), y.wrapping_add(dy), seed));
    let bottom = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u.x;
    let top = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u.x;
    bottom + (top - bottom) * u.y
}

/// Fractal sum of value noise, normalized to [0, 1].
pub fn fbm(p: Vec2, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let mut sum = 0.0;
    let mut total = 0.0;
    let mut amplitude = 1.0;
    let mut point = p;
    for octave in 0..octaves.max(1) {
        sum += amplitude * value(point, seed.wrapping_add(octave.wrapping_mul(0x9e37_79b9)));
        total += amplitude;
        amplitude *= gain;
        point = point * lacunarity + Vec2::new(17.13, -9.71);
    }
    sum / total
}

/// Ridged multifractal noise in [0, 1]: sharp crests where the base noise crosses its midpoint.
pub fn ridged(p: Vec2, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let mut sum = 0.0;
    let mut total = 0.0;
    let mut amplitude = 1.0;
    let mut weight = 1.0;
    let mut point = p;
    for octave in 0..octaves.max(1) {
        let base = value(point, seed.wrapping_add(octave.wrapping_mul(0x9e37_79b9)));
        let crest = (1.0 - (2.0 * base - 1.0).abs()).powi(2) * weight;
        sum += crest * amplitude;
        total += amplitude;
        weight = (crest * 2.0).clamp(0.0, 1.0);
        amplitude *= gain;
        point = point * lacunarity + Vec2::new(-5.31, 12.07);
    }
    sum / total
}

/// Small seeded generator for placement and shuffling.
pub struct Random(u32);

impl Random {
    pub fn new(seed: u32) -> Self {
        Self(hash(seed ^ 0x2545_f491))
    }

    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9);
        hash(self.0)
    }

    pub fn unit(&mut self) -> f32 {
        unit(self.next())
    }

    #[cfg(test)]
    pub fn below(&mut self, bound: u32) -> u32 {
        ((u64::from(self.next()) * u64::from(bound)) >> 32) as u32
    }
}

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_noise_is_deterministic_bounded_and_continuous() {
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for index in 0..4_000 {
            let p = Vec2::new(index as f32 * 0.173 - 300.0, index as f32 * -0.091 + 40.0);
            let a = value(p, 7);
            assert_eq!(a, value(p, 7));
            assert!((0.0..=1.0).contains(&a));
            assert!((a - value(p + Vec2::splat(1e-3), 7)).abs() < 0.01);
            low = low.min(a);
            high = high.max(a);
        }
        assert!(
            low < 0.1 && high > 0.9,
            "noise covers its range: {low}..{high}"
        );
        assert_ne!(value(Vec2::new(3.3, 1.7), 7), value(Vec2::new(3.3, 1.7), 8));
    }

    #[test]
    fn fractal_variants_stay_normalized() {
        for index in 0..2_000 {
            let p = Vec2::new(index as f32 * 0.37, index as f32 * 0.11 - 50.0);
            assert!((0.0..=1.0).contains(&fbm(p, 3, 5, 2.0, 0.5)));
            assert!((0.0..=1.0).contains(&ridged(p, 3, 5, 2.1, 0.5)));
        }
    }

    #[test]
    fn random_bounded_draws_cover_the_range() {
        let mut random = Random::new(11);
        let mut seen = [false; 7];
        for _ in 0..200 {
            seen[random.below(7) as usize] = true;
            assert!((0.0..1.0).contains(&random.unit()));
        }
        assert!(seen.iter().all(|&hit| hit));
    }
}
