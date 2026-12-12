// Volumetric clouds: tileable Perlin-Worley noise generation (once), a reduced resolution
// raymarch, temporal reprojection and a top-down cloud shadow map.
// Prefixed by frame.wgsl, common.wgsl and transmittance.wgsl.

@group(0) @binding(0) var<uniform> atmosphere: AtmosphereFrame;
@group(0) @binding(1) var<storage, read> sky_lighting: AtmosphereLighting;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(4) var base_noise: texture_3d<f32>;
@group(0) @binding(5) var detail_noise: texture_3d<f32>;
@group(0) @binding(6) var weather_map: texture_2d<f32>;
@group(0) @binding(7) var noise_sampler: sampler;
@group(0) @binding(8) var clamp_sampler: sampler;
@group(0) @binding(9) var wrap_sampler: sampler;
@group(0) @binding(10) var cloud_current: texture_2d<f32>;
@group(0) @binding(11) var cloud_depth: texture_2d<f32>;
@group(0) @binding(12) var cloud_history: texture_2d<f32>;
@group(0) @binding(13) var base_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(14) var detail_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(15) var weather_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(16) var current_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(18) var resolved_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var shadow_out: texture_storage_2d<rgba8unorm, write>;

// World size of one noise tile, in metres.
const BASE_TILE: f32 = 14000.0;
const DETAIL_TILE: f32 = 1750.0;
const WEATHER_TILE: f32 = 70000.0;
// Extinction per metre at density 1.
const CLOUD_EXTINCTION: f32 = 0.022;
const MAX_DISTANCE: f32 = 70000.0;

// ---------------------------------------------------------------- noise generation

fn pcg3d(input: vec3<u32>) -> vec3<u32> {
    var v = input * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

fn hash3(cell: vec3<i32>, seed: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(bitcast<vec3<u32>>(cell) + vec3<u32>(seed))) / 4294967295.0;
}

fn wrap_cell(cell: vec3<i32>, period: i32) -> vec3<i32> {
    return ((cell % period) + period) % period;
}

// Inverted Worley (cellular) noise, 1 at feature points, tiling with `period` cells.
fn worley(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let cell = vec3<i32>(floor(p));
    let local = fract(p);
    var nearest = 1.0e9;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let offset = vec3<i32>(x, y, z);
                let feature = vec3<f32>(offset) + hash3(wrap_cell(cell + offset, period), seed) - local;
                nearest = min(nearest, dot(feature, feature));
            }
        }
    }
    return 1.0 - clamp(sqrt(nearest), 0.0, 1.0);
}

fn worley_fbm(uvw: vec3<f32>, frequency: i32, seed: u32) -> f32 {
    let f = f32(frequency);
    return worley(uvw * f, frequency, seed) * 0.625
        + worley(uvw * f * 2.0, frequency * 2, seed + 1u) * 0.25
        + worley(uvw * f * 4.0, frequency * 4, seed + 2u) * 0.125;
}

// Tileable gradient (Perlin) noise in [-1, 1].
fn gradient_noise(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let cell = vec3<i32>(floor(p));
    let f = fract(p);
    let fade = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var index = 0; index < 8; index++) {
        let offset = vec3<i32>(index & 1, (index >> 1) & 1, (index >> 2) & 1);
        let gradient = normalize(hash3(wrap_cell(cell + offset, period), seed) * 2.0 - 1.0 + vec3<f32>(1.0e-4));
        corners[index] = dot(gradient, f - vec3<f32>(offset));
    }
    let x0 = mix(mix(corners[0], corners[1], fade.x), mix(corners[2], corners[3], fade.x), fade.y);
    let x1 = mix(mix(corners[4], corners[5], fade.x), mix(corners[6], corners[7], fade.x), fade.y);
    return mix(x0, x1, fade.z) * 1.6;
}

fn perlin_fbm(uvw: vec3<f32>, frequency: i32, octaves: i32, seed: u32) -> f32 {
    var sum = 0.0;
    var amplitude = 1.0;
    var total = 0.0;
    var period = frequency;
    for (var octave = 0; octave < octaves; octave++) {
        sum += gradient_noise(uvw * f32(period), period, seed + u32(octave)) * amplitude;
        total += amplitude;
        amplitude *= 0.5;
        period *= 2;
    }
    return clamp(sum / total * 0.5 + 0.5, 0.0, 1.0);
}

fn remap(value: f32, low: f32, high: f32, new_low: f32, new_high: f32) -> f32 {
    return new_low + (value - low) / max(high - low, 1.0e-5) * (new_high - new_low);
}

@compute @workgroup_size(4, 4, 4)
fn base_noise_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(base_out);
    if any(id >= size) {
        return;
    }
    let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    let perlin = perlin_fbm(uvw, 4, 4, 11u);
    let cells = worley_fbm(uvw, 4, 23u);
    // Perlin-Worley: billowy Worley cells with Perlin connectivity.
    let perlin_worley = clamp(remap(perlin, 0.0, 1.0, cells, 1.0), 0.0, 1.0);
    let value = vec4<f32>(
        perlin_worley,
        worley_fbm(uvw, 4, 37u),
        worley_fbm(uvw, 8, 41u),
        worley_fbm(uvw, 16, 53u),
    );
    textureStore(base_out, id, value);
}

@compute @workgroup_size(4, 4, 4)
fn detail_noise_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(detail_out);
    if any(id >= size) {
        return;
    }
    let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    textureStore(detail_out, id, vec4<f32>(worley_fbm(uvw, 2, 61u), worley_fbm(uvw, 4, 67u), worley_fbm(uvw, 8, 71u), 1.0));
}

@compute @workgroup_size(8, 8)
fn weather_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(weather_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let coverage = smoothstep(0.25, 0.75, perlin_fbm(vec3<f32>(uv, 0.5), 4, 5, 83u));
    let kind = perlin_fbm(vec3<f32>(uv, 0.25), 2, 3, 97u);
    textureStore(weather_out, id.xy, vec4<f32>(coverage, kind, 0.0, 1.0));
}

// ---------------------------------------------------------------- cloud density

// `coords`: world x, altitude above the ground, world z (metres) with wind applied.
fn cloud_density(coords: vec3<f32>, height: f32, detail: bool) -> f32 {
    if height <= 0.0 || height >= 1.0 {
        return 0.0;
    }
    let weather = textureSampleLevel(weather_map, noise_sampler, coords.xz / WEATHER_TILE, 0.0);
    let coverage = clamp(atmosphere.clouds.x * (0.45 + 1.1 * weather.r), 0.0, 1.0);
    if coverage <= 0.0 {
        return 0.0;
    }
    // Rounded bases, tops that taper with the local cloud type.
    let gradient = smoothstep(0.0, 0.1, height) * (1.0 - smoothstep(mix(0.3, 0.75, weather.g), 1.0, height));
    let base = textureSampleLevel(base_noise, noise_sampler, coords.xzy / BASE_TILE, 0.0);
    let low = base.g * 0.625 + base.b * 0.25 + base.a * 0.125;
    var shape = remap(base.r, low - 1.0, 1.0, 0.0, 1.0) * gradient;
    shape = clamp(remap(shape, 1.0 - coverage, 1.0, 0.0, 1.0), 0.0, 1.0) * coverage;
    if shape <= 0.0 {
        return 0.0;
    }
    if detail {
        let fine = textureSampleLevel(detail_noise, noise_sampler, coords.xzy / DETAIL_TILE, 0.0).rgb;
        let high = fine.r * 0.625 + fine.g * 0.25 + fine.b * 0.125;
        let erosion = mix(high, 1.0 - high, clamp(height * 4.0, 0.0, 1.0));
        shape = clamp(remap(shape, erosion * 0.4, 1.0, 0.0, 1.0), 0.0, 1.0);
    }
    return shape * atmosphere.clouds.y;
}

fn interleaved_gradient(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

struct CloudSample {
    color: vec4<f32>,
    distance: f32,
};

fn march_clouds(pixel: vec2<u32>, direction: vec3<f32>) -> CloudSample {
    var empty = CloudSample(vec4<f32>(0.0, 0.0, 0.0, 1.0), -1.0);
    let radius = atmosphere.planet.x * 1000.0;
    let altitude = max(atmosphere.eye.w * 1000.0, 1.0);
    let origin = vec3<f32>(0.0, radius + altitude, 0.0);
    let bottom = radius + atmosphere.clouds.z;
    let top = bottom + atmosphere.clouds.w;
    var t0 = 0.0;
    var t1 = 0.0;
    if radius + altitude < bottom {
        if ray_sphere(origin, direction, radius) > 0.0 {
            return empty;
        }
        t0 = ray_sphere(origin, direction, bottom);
        t1 = ray_sphere(origin, direction, top);
    } else {
        t1 = ray_sphere(origin, direction, top);
        let below = ray_sphere(origin, direction, bottom);
        if below > 0.0 {
            t1 = below;
        }
    }
    if t0 < 0.0 || t1 <= t0 || t0 > MAX_DISTANCE {
        return empty;
    }
    t1 = min(t1, t0 + 30000.0);
    let path = t1 - t0;
    let steps = u32(clamp(path / (atmosphere.clouds.w / 28.0), 28.0, 72.0));
    let dt = path / f32(steps);
    let frame = atmosphere.fog.w;
    let jitter = fract(interleaved_gradient(vec2<f32>(pixel)) + frame * 0.618034);

    let light = atmosphere.light.xyz;
    let cloud_position_km = origin * 0.001 + vec3<f32>(0.0, (atmosphere.clouds.z + atmosphere.clouds.w * 0.5 - altitude) * 0.001, 0.0);
    let light_color = atmosphere.light_top.rgb * light_transmittance(cloud_position_km, light) * atmosphere.light.w;
    let ambient_top = eval_sh(sky_lighting.sh, vec3<f32>(0.0, 1.0, 0.0));
    let ambient_bottom = eval_sh(sky_lighting.sh, vec3<f32>(0.0, -1.0, 0.0)) * 0.5 + ambient_top * 0.25;
    let cosine = dot(direction, light);
    let phase = mix(henyey_greenstein(cosine, 0.8), henyey_greenstein(cosine, -0.25), 0.35);
    let powder_weight = clamp(0.5 - 0.5 * cosine, 0.0, 1.0);
    let light_reach = min(atmosphere.clouds.w / max(light.y, 0.15), 4000.0);

    var transmittance = 1.0;
    var luminance = vec3<f32>(0.0);
    var hit = -1.0;
    var t = t0 + dt * jitter;
    for (var index = 0u; index < steps; index++) {
        let position = origin + direction * t;
        let r = length(position);
        let height = (r - bottom) / (top - bottom);
        let coords = vec3<f32>(
            position.x + atmosphere.eye.x + atmosphere.cloud_motion.x,
            r - radius,
            position.z + atmosphere.eye.z + atmosphere.cloud_motion.y,
        );
        let density = cloud_density(coords, height, true);
        if density > 0.002 {
            if hit < 0.0 {
                hit = t;
            }
            // Optical depth toward the light with quadratically growing steps.
            var depth = 0.0;
            var previous = 0.0;
            for (var j = 0u; j < 6u; j++) {
                let along = light_reach * pow((f32(j) + 1.0) / 6.0, 2.0);
                let mid = 0.5 * (previous + along);
                let probe = coords + light * mid;
                let probe_height = (probe.y - atmosphere.clouds.z) / atmosphere.clouds.w;
                depth += cloud_density(probe, probe_height, false) * (along - previous);
                previous = along;
            }
            let optical = depth * CLOUD_EXTINCTION;
            // Beer-Powder: Beer's law with a softened second lobe for multiple scattering,
            // darkened at thin edges facing away from the light (the powder effect).
            let beer = max(exp(-optical), 0.7 * exp(-optical * 0.25));
            let powder = 1.0 - exp(-2.0 * optical);
            let beer_powder = beer * mix(1.0, powder, powder_weight);
            let ambient = mix(ambient_bottom, ambient_top, height);
            let sigma = density * CLOUD_EXTINCTION;
            let source = (light_color * phase * beer_powder * 2.0 + ambient) * sigma;
            let sample_t = exp(-sigma * dt);
            luminance += transmittance * (source - source * sample_t) / sigma;
            transmittance *= sample_t;
            if transmittance < 0.01 {
                break;
            }
        }
        t += dt;
    }
    if hit < 0.0 {
        return CloudSample(vec4<f32>(0.0, 0.0, 0.0, 1.0), t0);
    }
    // Aerial perspective: distant clouds fade into the sky behind them.
    let sky = textureSampleLevel(sky_view_lut, wrap_sampler, sky_view_uv(camera_radius(), direction), 0.0).rgb;
    let fade = exp(-hit / 28000.0);
    luminance = mix(sky * (1.0 - transmittance), luminance, fade);
    let horizon = smoothstep(MAX_DISTANCE * 0.6, MAX_DISTANCE, t0);
    luminance *= 1.0 - horizon;
    transmittance = mix(transmittance, 1.0, horizon);
    return CloudSample(vec4<f32>(luminance, transmittance), hit);
}

fn pixel_direction(pixel: vec2<u32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / atmosphere.size.xy;
    return screen_direction(vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0));
}

@compute @workgroup_size(8, 8)
fn march_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(vec2<f32>(id.xy) >= atmosphere.size.xy) {
        return;
    }
    let result = march_clouds(id.xy, pixel_direction(id.xy));
    textureStore(current_out, id.xy, result.color);
    textureStore(depth_out, id.xy, vec4<f32>(result.distance, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn resolve_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(vec2<f32>(id.xy) >= atmosphere.size.xy) {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    let limit = vec2<i32>(atmosphere.size.xy) - 1;
    let current = textureLoad(cloud_current, pixel, 0);
    var low = current;
    var high = current;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let neighbour = textureLoad(cloud_current, clamp(pixel + vec2<i32>(x, y), vec2<i32>(0), limit), 0);
            low = min(low, neighbour);
            high = max(high, neighbour);
        }
    }
    var distance = textureLoad(cloud_depth, pixel, 0).r;
    if distance <= 0.0 {
        distance = 50000.0;
    }
    // Where was this cloud last frame? It moved with the wind since then.
    let world = atmosphere.eye.xyz + pixel_direction(id.xy) * distance
        - vec3<f32>(atmosphere.cloud_motion.z, 0.0, atmosphere.cloud_motion.w);
    let clip = atmosphere.previous_view_projection * vec4<f32>(world, 1.0);
    var result = current;
    if clip.w > 0.0 && atmosphere.fog.z > 0.0 {
        let uv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
        if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
            let history = clamp(textureSampleLevel(cloud_history, clamp_sampler, uv, 0.0), low, high);
            result = mix(current, history, atmosphere.fog.z);
        }
    }
    textureStore(resolved_out, id.xy, result);
}

@compute @workgroup_size(8, 8)
fn shadow_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(shadow_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let ground = atmosphere.cloud_shadow_map.xy + (uv - 0.5) * atmosphere.cloud_shadow_map.z;
    let light = atmosphere.light.xyz;
    let slope = light.xz / max(light.y, 0.12);
    let steps = 12u;
    let layer = atmosphere.clouds.w / f32(steps);
    var depth = 0.0;
    for (var index = 0u; index < steps; index++) {
        let height = (f32(index) + 0.5) / f32(steps);
        let altitude = atmosphere.clouds.z + atmosphere.clouds.w * height;
        let position = ground + slope * altitude + atmosphere.cloud_motion.xy;
        depth += cloud_density(vec3<f32>(position.x, altitude, position.y), height, false) * layer;
    }
    let visibility = exp(-depth * CLOUD_EXTINCTION / max(light.y, 0.12));
    textureStore(shadow_out, id.xy, vec4<f32>(mix(0.12, 1.0, visibility), 0.0, 0.0, 1.0));
}
