use std::time::{Duration, Instant};

const MIN_SCALE: f32 = 0.5;
const SCALE_STEP: f32 = 0.05;
const DROP_DELAY: Duration = Duration::from_millis(250);
const RAISE_DELAY: Duration = Duration::from_millis(750);
const SETTLE: Duration = Duration::from_millis(300);
const STALL: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Lower,
    Raise,
}

pub struct Resolution {
    scale: f32,
    measured_seconds: Option<f32>,
    pressure: Option<(Direction, Instant)>,
    last_change: Option<Instant>,
}

impl Default for Resolution {
    fn default() -> Self {
        Self {
            scale: 1.0,
            measured_seconds: None,
            pressure: None,
            last_change: None,
        }
    }
}

impl Resolution {
    /// Picks a render scale from measured render time (or a frame interval as fallback).
    /// Debounce uses wall time so it behaves independently of render time or refresh rate.
    pub fn update(
        &mut self,
        frame: Option<Duration>,
        adaptive: bool,
        target_fps: f32,
        max_scale: f32,
    ) -> f32 {
        self.update_at(Instant::now(), frame, adaptive, target_fps, max_scale)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn update_at(
        &mut self,
        now: Instant,
        frame: Option<Duration>,
        adaptive: bool,
        target_fps: f32,
        max_scale: f32,
    ) -> f32 {
        let cap = sanitize_scale(max_scale);
        if !adaptive {
            self.reset();
            self.scale = cap;
            return self.scale;
        }
        if self.scale > cap {
            self.scale = cap;
            self.settle(now);
        }
        if self
            .last_change
            .is_some_and(|last| now.duration_since(last) < SETTLE)
        {
            return self.scale;
        }
        let Some(sample) = frame.filter(|sample| !sample.is_zero() && *sample < STALL) else {
            self.measured_seconds = None;
            self.pressure = None;
            return self.scale;
        };
        let sample = sample.as_secs_f32();
        let measured = self
            .measured_seconds
            .map_or(sample, |prior| prior + (sample - prior) * 0.15);
        self.measured_seconds = Some(measured);
        let budget = if target_fps.is_finite() {
            target_fps.clamp(30.0, 360.0).recip()
        } else {
            1.0 / 60.0
        };
        let (direction, delay) = if measured > budget * 1.10 && self.scale > MIN_SCALE {
            (Direction::Lower, DROP_DELAY)
        } else if measured < budget * 0.90 && self.scale < cap {
            (Direction::Raise, RAISE_DELAY)
        } else {
            self.pressure = None;
            return self.scale;
        };

        match self.pressure {
            Some((prior, start)) if prior == direction => {
                if now.duration_since(start) >= delay {
                    self.scale = next_scale(self.scale, cap, direction);
                    self.settle(now);
                }
            }
            _ => self.pressure = Some((direction, now)),
        }
        self.scale
    }

    fn settle(&mut self, now: Instant) {
        self.measured_seconds = None;
        self.pressure = None;
        self.last_change = Some(now);
    }
}

fn sanitize_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(MIN_SCALE, 1.0)
    } else {
        1.0
    }
}

fn next_scale(current: f32, cap: f32, direction: Direction) -> f32 {
    // Keep adaptive steps on a fixed grid. The user cap itself can sit between grid points.
    let level = current / SCALE_STEP;
    let next = match direction {
        Direction::Lower => (level - 0.001).ceil() - 1.0,
        Direction::Raise => (level + 0.001).floor() + 1.0,
    };
    (next * SCALE_STEP).clamp(MIN_SCALE, cap)
}

pub fn render_size(native: [u32; 2], scale: f32) -> [u32; 2] {
    let scale = f64::from(sanitize_scale(scale));
    native.map(|dimension| ((f64::from(dimension) * scale).round() as u32).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simulate(
        resolution: &mut Resolution,
        elapsed: Instant,
        samples: usize,
        work_ms: u64,
    ) -> f32 {
        let mut scale = 1.0;
        for sample in 0..samples {
            let now = elapsed + Duration::from_millis(sample as u64 * 16);
            scale =
                resolution.update_at(now, Some(Duration::from_millis(work_ms)), true, 60.0, 1.0);
        }
        scale
    }

    #[test]
    fn over_budget_drops_in_steps_and_recovers_more_slowly() {
        let start = Instant::now();
        let mut resolution = Resolution::default();
        assert_eq!(simulate(&mut resolution, start, 10, 25), 1.0);
        assert_eq!(
            simulate(&mut resolution, start + Duration::from_millis(160), 12, 25),
            0.95
        );
        assert_eq!(
            simulate(&mut resolution, start + Duration::from_millis(400), 37, 10),
            0.95
        );
        assert_eq!(
            simulate(&mut resolution, start + Duration::from_secs(1), 50, 10),
            1.0
        );
    }

    #[test]
    fn long_stalls_and_timings_inside_the_deadband_cannot_change_scale() {
        let start = Instant::now();
        let mut resolution = Resolution::default();
        assert_eq!(simulate(&mut resolution, start, 100, 17), 1.0);
        assert_eq!(
            simulate(&mut resolution, start + Duration::from_secs(2), 100, 400),
            1.0
        );
    }

    #[test]
    fn sustained_pressure_obeys_floor_cap_and_manual_changes() {
        let start = Instant::now();
        let mut resolution = Resolution::default();
        assert_eq!(simulate(&mut resolution, start, 430, 30), MIN_SCALE);
        assert_eq!(
            resolution.update_at(start + Duration::from_secs(7), None, false, 60.0, 0.77),
            0.77
        );
        assert_eq!(next_scale(0.77, 0.77, Direction::Lower), 0.75);
        assert_eq!(next_scale(0.75, 0.77, Direction::Raise), 0.77);
        resolution.reset();
        assert_eq!(resolution.update(None, true, 60.0, 1.0), 1.0);
    }

    #[test]
    fn scales_physical_pixels_and_never_uses_empty_targets() {
        assert_eq!(render_size([946, 808], 0.75), [710, 606]);
        assert_eq!(render_size([946, 808], 1.0), [946, 808]);
        assert_eq!(render_size([0, 1], 0.50), [1, 1]);
    }
}
