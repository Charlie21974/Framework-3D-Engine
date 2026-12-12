// Shared easing helpers. Import with: import "easing" as easing;

/// 0..1 -> 0..1 with gentle start and stop.
fn smooth(t) {
    let t = clamp(t, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
