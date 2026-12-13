// Framework wind library. Mirrors `noise.rs` and `Wind::sample` in `wind.rs` exactly, so CPU
// physics and GPU animation see the same gusts. Prepend this source to any shader that sways.
//
// wind_sample(position, time, wind, wind_ext) -> WindSample
//   position : world-space XZ position in meters.
//   time     : scene time in seconds (the same clock the CPU passes to `Wind::sample`).
//   wind     : `Wind::gpu()[0]` = (direction x, direction z, mean speed m/s, gustiness 0..1).
//   wind_ext : (turbulence 0..1, scene time in seconds, 0, 0) after vegetation sets y.
//   Returns the local air velocity (XZ, m/s), the traveling gust envelope (0..1) and a signed
//   small-scale flutter value (-1..1) for leaf and blade jitter.
//
// wind_sway(sample, height, stiffness) -> vec2<f32>
//   Horizontal displacement in meters for a point `height` meters above an anchored base, for
//   trees, ferns and shrubs. Quadratic along the stem, saturating with wind speed. Use stiffness
//   near 1 for soft foliage and 4..10 for trunks. Example for a mesh vertex:
//     let w = wind_sample(world.xz, time, frame.wind, frame.wind_ext);
//     world += vec3<f32>(wind_sway(w, local_height, 1.0), 0.0).xzy;

struct WindSample {
    velocity: vec2<f32>,
    gust: f32,
    flutter: f32,
};

const WIND_GUST_LENGTH: f32 = 14.0;
const WIND_GUST_WIDTH: f32 = 22.0;
const WIND_GUST_WARP: f32 = 0.55;
const WIND_EDDY_SIZE: f32 = 3.5;
const WIND_GUST_SEED: u32 = 0x51f15e1du;
const WIND_EDDY_SEED: u32 = 0x2c1b3c6du;
const WIND_FLUTTER_SEED: u32 = 0x297a2d39u;

fn noise_hash(value: u32) -> u32 {
    var x = value;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn noise_hash2(cell: vec2<i32>, seed: u32) -> u32 {
    return noise_hash(
        (bitcast<u32>(cell.x) * 0x8da6b343u)
            ^ (bitcast<u32>(cell.y) * 0xd8163841u)
            ^ (seed * 0xcb1ab31fu),
    );
}

fn noise_unit(bits: u32) -> f32 {
    return f32(bits >> 8u) * (1.0 / 16777216.0);
}

fn value_noise(p: vec2<f32>, seed: u32) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(cell);
    let a = noise_unit(noise_hash2(c, seed));
    let b = noise_unit(noise_hash2(c + vec2<i32>(1, 0), seed));
    let d = noise_unit(noise_hash2(c + vec2<i32>(0, 1), seed));
    let e = noise_unit(noise_hash2(c + vec2<i32>(1, 1), seed));
    let bottom = a + (b - a) * u.x;
    let top = d + (e - d) * u.x;
    return bottom + (top - bottom) * u.y;
}

fn wind_sample(position: vec2<f32>, time: f32, wind: vec4<f32>, wind_ext: vec4<f32>) -> WindSample {
    let direction = wind.xy;
    let across_axis = vec2<f32>(-direction.y, direction.x);
    let along = dot(position, direction);
    let across = dot(position, across_axis);
    let speed = max(wind.z, 0.0);
    let travel = speed * 0.85 + 0.6;
    let gust_point = vec2<f32>((along - travel * time) / WIND_GUST_LENGTH, across / WIND_GUST_WIDTH);
    // Warp the fronts in the moving frame so nearby rows crest together.
    let warp = WIND_GUST_WARP * (value_noise(gust_point, WIND_GUST_SEED) - 0.5);
    let gust = smoothstep(-0.75, 0.75, sin(6.28318531 * (gust_point.x + warp)));
    let strength = speed * max(1.0 + wind.w * (1.5 * gust - 0.75), 0.0);
    let eddy_point = vec2<f32>(
        (along - speed * time) / WIND_EDDY_SIZE,
        across / WIND_EDDY_SIZE + time * 0.27,
    );
    let wobble = value_noise(eddy_point, WIND_EDDY_SEED) - 0.5;
    let angle = wind_ext.x * wobble * 1.1;
    let turned = vec2<f32>(
        direction.x * cos(angle) - direction.y * sin(angle),
        direction.x * sin(angle) + direction.y * cos(angle),
    );
    let flutter = value_noise(eddy_point * 2.7 + vec2<f32>(13.1, 5.7), WIND_FLUTTER_SEED) * 2.0 - 1.0;
    return WindSample(turned * strength, gust, flutter);
}

fn wind_sway(sample: WindSample, height: f32, stiffness: f32) -> vec2<f32> {
    let speed = length(sample.velocity);
    let bend = (1.0 - exp(-speed * 0.06 / max(stiffness, 0.05))) * (1.0 + 0.15 * sample.flutter);
    let lever = 0.08 * height * height / (height + 2.0);
    return sample.velocity / max(speed, 0.0001) * bend * lever;
}
