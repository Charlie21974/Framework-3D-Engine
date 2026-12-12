//! Blend space weights. Each returns one weight per sample point, summing to one.

use glam::Vec2;

/// 1D: the two points around `x` share the weight linearly; outside the range the nearest
/// end point gets all of it. Points need not be sorted.
pub fn weights_1d(points: &[f32], x: f32) -> Vec<f32> {
    let mut weights = vec![0.0; points.len()];
    if points.is_empty() {
        return weights;
    }
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|&a, &b| points[a].total_cmp(&points[b]));
    let first = order[0];
    let last = order[order.len() - 1];
    if !x.is_finite() || x <= points[first] {
        weights[first] = 1.0;
        return weights;
    }
    if x >= points[last] {
        weights[last] = 1.0;
        return weights;
    }
    for pair in order.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if x >= points[a] && x <= points[b] {
            let span = points[b] - points[a];
            let t = if span > 0.0 {
                (x - points[a]) / span
            } else {
                0.0
            };
            weights[a] = 1.0 - t;
            weights[b] = t;
            break;
        }
    }
    weights
}

/// 2D freeform cartesian blending by gradient band interpolation (Johansen 2009):
/// each sample's influence falls off linearly towards every other sample, so a sample
/// gets full weight exactly at its own point.
pub fn weights_2d(points: &[Vec2], p: Vec2) -> Vec<f32> {
    let mut weights = vec![0.0; points.len()];
    match points.len() {
        0 => return weights,
        1 => {
            weights[0] = 1.0;
            return weights;
        }
        _ => {}
    }
    if !p.is_finite() {
        weights[0] = 1.0;
        return weights;
    }
    for (i, &pi) in points.iter().enumerate() {
        let mut influence = f32::INFINITY;
        for (j, &pj) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            let edge = pj - pi;
            let length_squared = edge.length_squared();
            if length_squared <= 1e-12 {
                continue;
            }
            let h = 1.0 - (p - pi).dot(edge) / length_squared;
            influence = influence.min(h.max(0.0));
        }
        weights[i] = if influence.is_finite() {
            influence
        } else {
            0.0
        };
    }
    let total: f32 = weights.iter().sum();
    if total > 1e-9 {
        for weight in &mut weights {
            *weight /= total;
        }
    } else {
        // Outside every band: fall back to the nearest sample.
        let nearest = points
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.distance_squared(p).total_cmp(&b.1.distance_squared(p)))
            .map_or(0, |(index, _)| index);
        weights[nearest] = 1.0;
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_dimensional_weights_interpolate_between_neighbours() {
        let points = [3.0, 0.0, 1.0];
        assert_eq!(weights_1d(&points, -1.0), [0.0, 1.0, 0.0]);
        assert_eq!(weights_1d(&points, 9.0), [1.0, 0.0, 0.0]);
        let w = weights_1d(&points, 2.0);
        assert!((w[0] - 0.5).abs() < 1e-6 && (w[2] - 0.5).abs() < 1e-6 && w[1] == 0.0);
        assert_eq!(weights_1d(&points, 1.0), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn two_dimensional_weights_are_exact_at_samples_and_sum_to_one() {
        let points = [
            Vec2::ZERO,
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.0, -1.0),
        ];
        for (index, &point) in points.iter().enumerate() {
            let w = weights_2d(&points, point);
            assert!((w[index] - 1.0).abs() < 1e-6, "{w:?}");
        }
        for p in [
            Vec2::new(0.3, 0.6),
            Vec2::new(-0.8, -0.1),
            Vec2::new(2.0, 2.0),
        ] {
            let w = weights_2d(&points, p);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(w.iter().all(|&w| w >= 0.0));
        }
        // Halfway between forward and centre, those two share the weight.
        let w = weights_2d(&points, Vec2::new(0.0, 0.5));
        assert!(
            (w[0] - 0.5).abs() < 1e-5 && (w[1] - 0.5).abs() < 1e-5,
            "{w:?}"
        );
    }
}
