// Procedural grass blades and scattered ferns, flowers and bushes. Every instance hashes its
// own placement from (tile, index), samples the terrain height and masks, and sways with
// `wind_sample`. Prepended with `wind.wgsl` and `common.wgsl`.
//
// Draw encoding (see `vegetation/gpu.rs`):
//   grass:   first_vertex = segments << 8,  first_instance = tile << 16
//   scatter: first_vertex = layer << 12,    first_instance = tile << 16

struct Frame {
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    // Cascade 0, kept for older consumers.
    light_view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    // xyz: direction toward the sun, w: intensity.
    sun: vec4<f32>,
    // x: cascade count, y: softness, z: reserved, w: shadows enabled.
    shadow_options: vec4<f32>,
    // x: fog density, y: haze, z: HDR panorama enabled, w: panorama rotation (radians).
    // Physical sky (z = -1) uses y for fog falloff and w for horizon zenith angle.
    atmosphere: vec4<f32>,
    view: mat4x4<f32>,
    cascades: array<mat4x4<f32>, 4>,
    // World-space texel size per cascade.
    cascade_texels: vec4<f32>,
    // World-space distance covered by each cascade's depth range.
    cascade_depths: vec4<f32>,
    // x: PCF taps, y: PCSS blocker taps (0 = PCF only), z: light size (tan), w: PCF radius (m).
    shadow_filter: vec4<f32>,
    // x: fade start depth, y: fade end depth, z: cascade blend band (uv), w: reserved.
    shadow_range: vec4<f32>,
    // xy: render size, zw: reciprocal size.
    screen: vec4<f32>,
    // x: screen-space lighting texture valid, y: HDRI intensity relative to the sun, z: material time in seconds.
    effects: vec4<f32>,
    // rgb: sun color before intensity, w: ambient source (0 procedural, 1 HDRI, 2 sky module).
    sun_color: vec4<f32>,
    // Ambient irradiance / pi as order-2 spherical harmonics (rgb per coefficient).
    ambient_sh: array<vec4<f32>, 9>,
    cloud_shadow_map: vec4<f32>,
};

struct Plant {
    @builtin(position) clip: vec4<f32>,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    // Ambient occlusion, translucency, up-normal blend.
    @location(4) shade: vec3<f32>,
    // 0 grass, 1 fern, 2 flower, 3 bush.
    @location(5) @interpolate(flat) kind: u32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var shadow_map: texture_depth_2d_array;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(2) @binding(0) var photo_sky: texture_2d<f32>;
@group(2) @binding(1) var photo_sampler: sampler;
@group(2) @binding(2) var specular_map: texture_2d<f32>;
@group(3) @binding(0) var<uniform> veg: Vegetation;
@group(3) @binding(1) var heightmap: texture_2d<f32>;
@group(3) @binding(2) var mask_map: texture_2d<f32>;
@group(3) @binding(3) var field_map: texture_2d<f32>;
@group(3) @binding(4) var veg_sampler: sampler;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;

fn hidden_plant() -> Plant {
    return Plant(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0), vec2<f32>(0.0), vec3<f32>(0.0), 0u);
}

fn terrain_mask(p: vec2<f32>) -> vec4<f32> {
    let uv = ((p - veg.terrain.xy) / veg.terrain.zw + 0.5) / veg.terrain_size.xy;
    return textureSampleLevel(mask_map, veg_sampler, uv, 0.0);
}

fn inside_terrain(p: vec2<f32>) -> bool {
    let local = p - veg.terrain.xy;
    return all(local >= vec2<f32>(0.0)) && all(local <= veg.terrain_size.zw);
}

// Tip offset from the interaction field, as a fraction of plant height.
fn field_offset(p: vec2<f32>) -> vec2<f32> {
    if veg.field.w < 0.5 {
        return vec2<f32>(0.0);
    }
    let uv = (p - veg.field.xy) / (veg.field.z * veg.counts.y);
    if any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return vec2<f32>(0.0);
    }
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return textureSampleLevel(field_map, veg_sampler, uv, 0.0).xy * smoothstep(0.0, 0.05, edge);
}

// Mirrors `keep` and `widen` in `vegetation/mod.rs`.
fn keep_fraction(distance: f32, near: f32, far: f32) -> f32 {
    let n = max(near, 0.1);
    let falloff = pow(n / max(distance, n), 1.5);
    return falloff * (1.0 - smoothstep(far * 0.75, far, distance));
}

fn widen(distance: f32, near: f32) -> f32 {
    let n = max(near, 0.1);
    return min(pow(max(distance, n) / n, 0.75), 3.0);
}

struct Random {
    state: u32,
};

fn next_unit(random: ptr<function, Random>) -> f32 {
    (*random).state = noise_hash((*random).state + 0x9e3779b9u);
    return noise_unit((*random).state);
}

// Instance presence after distance thinning and the density mask; 0 means hidden.
fn presence(index: u32, per_tile: f32, distance: f32, near: f32, far: f32, mask: f32, threshold: f32) -> f32 {
    let kept = keep_fraction(distance, near, far);
    if kept <= 0.0 {
        return 0.0;
    }
    let fraction = (f32(index) + 0.5) / per_tile;
    let thinning = 1.0 - smoothstep(kept * 0.8, kept, fraction);
    let masked = smoothstep(threshold, threshold + 0.12, mask);
    return thinning * masked;
}

fn bezier(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, t: f32) -> vec3<f32> {
    let s = 1.0 - t;
    return s * s * p0 + 2.0 * s * t * p1 + t * t * p2;
}

fn bezier_tangent(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, t: f32) -> vec3<f32> {
    return 2.0 * (1.0 - t) * (p1 - p0) + 2.0 * t * (p2 - p1);
}

@vertex
fn grass_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Plant {
    let segments = max(vertex >> 8u, 1u);
    let local = vertex & 255u;
    let tile = instance >> 16u;
    let blade = instance & 0xffffu;
    let tiles_x = max(u32(veg.grass_tile.w), 1u);
    let cell = vec2<f32>(f32(tile % tiles_x), f32(tile / tiles_x));
    var random = Random(noise_hash(tile * 0x9e3779b1u ^ noise_hash(blade ^ u32(veg.grass_tip.w))));
    let root_xz = veg.grass_tile.xy + (cell + vec2<f32>(next_unit(&random), next_unit(&random))) * veg.grass_tile.z;
    if !inside_terrain(root_xz) {
        return hidden_plant();
    }
    let root = vec3<f32>(root_xz.x, terrain_height(root_xz), root_xz.y);
    let eye_distance = length(frame.eye.xyz - root);
    let mask = terrain_mask(root_xz).r;
    let threshold = next_unit(&random) * 0.88;
    let near = veg.grass_lod.y;
    let alive = presence(blade, veg.grass_lod.x, eye_distance, near, veg.grass_lod.z, mask, threshold);
    if alive <= 0.02 {
        return hidden_plant();
    }

    let size_random = next_unit(&random);
    let height = mix(veg.grass_shape.x, veg.grass_shape.y, size_random * size_random)
        * mix(0.55, 1.0, mask) * mix(0.35, 1.0, alive);
    let width = veg.grass_shape.z * mix(0.7, 1.3, next_unit(&random)) * widen(eye_distance, near)
        * mix(0.4, 1.0, alive);
    let angle = next_unit(&random) * TAU;
    let facing = vec2<f32>(cos(angle), sin(angle));
    let variation = next_unit(&random);
    let phase = next_unit(&random);

    // Wind: steady bend that grows with gusts, plus a traveling sway and flutter.
    let time = veg.wind_ext.y;
    let air = wind_sample(root_xz, time, veg.wind, veg.wind_ext);
    let speed = length(air.velocity);
    let downwind = air.velocity / max(speed, 0.0001);
    let stiffness = veg.grass_shape.w * mix(0.8, 1.25, variation);
    let calm = min(speed / 3.0, 1.0);
    let steady = (1.0 - exp(-speed * 0.11 / stiffness)) * (0.5 + 0.5 * air.gust);
    let sway = sin(time * (2.1 + 1.3 * phase) + phase * TAU + dot(root_xz, downwind) * 0.8)
        * (0.08 + 0.22 * air.gust) * calm / stiffness;
    var bend = downwind * (0.8 * steady + sway)
        + vec2<f32>(-downwind.y, downwind.x) * air.flutter * 0.1 * calm;
    bend += facing * veg.grass_lod.w * (0.25 + 0.75 * phase);
    bend += field_offset(root_xz) * 1.25;
    let lateral_fraction = length(bend);
    if lateral_fraction > 0.97 {
        bend *= 0.97 / lateral_fraction;
    }

    // Quadratic Bezier with preserved length (Jahrmann and Wimmer 2017).
    let p0 = root;
    var p2 = root + vec3<f32>(bend.x * height, height * sqrt(max(1.0 - dot(bend, bend), 0.0)), bend.y * height);
    let lateral = length(p2.xz - p0.xz) / height;
    var p1 = p0 + vec3<f32>(0.0, height * max(1.0 - lateral, 0.05 * max(lateral, 1.0)), 0.0);
    let chord = distance(p0, p2);
    let polygon = distance(p0, p1) + distance(p1, p2);
    let ratio = height / max((2.0 * chord + polygon) / 3.0, 0.0001);
    p1 = p0 + (p1 - p0) * ratio;
    p2 = p1 + (p2 - p1) * ratio;

    let pair = local / 2u;
    let side_sign = f32(local & 1u) * 2.0 - 1.0;
    let t = min(f32(pair) / f32(segments), 1.0);
    let center = bezier(p0, p1, p2, t);
    let tangent = normalize(bezier_tangent(p0, p1, p2, t) + vec3<f32>(0.0, 1.0e-4, 0.0));
    // Turn blades partly toward the eye so thin grass keeps its coverage when seen edge-on.
    let blade_side = vec3<f32>(-facing.y, 0.0, facing.x);
    let to_eye = frame.eye.xyz - center;
    let eye_side = normalize(vec3<f32>(-to_eye.z, 0.0, to_eye.x) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let side = normalize(mix(blade_side, eye_side * sign(dot(eye_side, blade_side) + 1.0e-4), 0.4));
    let half_width = 0.5 * width * (1.0 - pow(t, 1.35));
    let world = center + side * half_width * side_sign;
    let normal = normalize(cross(side, tangent) + side * side_sign * 0.35);

    let dry_patch = smoothstep(0.55, 0.78, value_noise(root_xz / 7.0, 0x6d2b79f5u));
    let dryness = clamp((dry_patch + max(phase - 0.85, 0.0) * 3.0) * veg.grass_base.w, 0.0, 1.0);
    var color = mix(veg.grass_base.rgb, veg.grass_tip.rgb, pow(t, 0.8)) * mix(0.75, 1.2, variation);
    color = mix(color, veg.grass_dry.rgb * mix(0.55, 1.0, t), dryness);
    let occlusion = mix(0.22, 1.0, pow(t, 0.7));
    return Plant(frame.view_projection * vec4<f32>(world, 1.0), world, normal, color,
        vec2<f32>(side_sign, t), vec3<f32>(occlusion, t, 0.55 - 0.3 * t), 0u);
}

struct Shape {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    // How strongly this vertex follows the wind, 0 at the root.
    lever: f32,
    occlusion: f32,
    color: vec3<f32>,
};

// Quad corners as (step along, side) for two triangles: 0 1 2, 0 2 3.
fn quad_corner(corner: u32) -> vec2<f32> {
    var along = array<f32, 6>(0.0, 0.0, 1.0, 0.0, 1.0, 1.0);
    var side = array<f32, 6>(-1.0, 1.0, 1.0, -1.0, 1.0, -1.0);
    return vec2<f32>(along[corner], side[corner]);
}

fn fern_shape(local: u32, seed: u32) -> Shape {
    let segments = 8u;
    let frond = local / (segments * 6u);
    let segment = (local / 6u) % segments;
    let corner = quad_corner(local % 6u);
    var random = Random(noise_hash(seed ^ (frond * 0x632be5abu)));
    let angle = (f32(frond) + 0.6 * next_unit(&random)) * TAU / 7.0;
    let forward = vec3<f32>(cos(angle), 0.0, sin(angle));
    let across = vec3<f32>(-forward.z, 0.0, forward.x);
    let length_m = 0.42 + 0.26 * next_unit(&random);
    let reach = 0.22 + 0.22 * next_unit(&random);
    let t = (f32(segment) + corner.x) / f32(segments);
    let spine = forward * (length_m * t * sqrt(t)) + vec3<f32>(0.0, reach * (2.1 * t - 1.22 * t * t), 0.0);
    let slope = forward * (length_m * 1.5 * sqrt(t)) + vec3<f32>(0.0, reach * (2.1 - 2.44 * t), 0.0);
    let half_width = 0.19 * length_m * max(sin(PI * min(t * 1.04, 1.0)), 0.12);
    // Leaflets droop away from the rachis.
    let droop = vec3<f32>(0.0, -0.25 * half_width, 0.0);
    let position = spine + across * half_width * corner.y + droop;
    let normal = normalize(cross(across, normalize(slope)) + vec3<f32>(0.0, 0.2, 0.0));
    var shape: Shape;
    shape.position = position;
    shape.normal = normal;
    shape.uv = vec2<f32>(t, corner.y);
    shape.lever = t;
    shape.occlusion = mix(0.45, 1.0, t);
    shape.color = vec3<f32>(1.0);
    return shape;
}

fn flower_shape(local: u32, seed: u32) -> Shape {
    var random = Random(seed);
    let stem_height = 0.22 + 0.2 * next_unit(&random);
    let lean = vec2<f32>(next_unit(&random) - 0.5, next_unit(&random) - 0.5) * 0.12;
    var shape: Shape;
    if local < 24u {
        let segment = local / 6u;
        let corner = quad_corner(local % 6u);
        let t = (f32(segment) + corner.x) / 4.0;
        let spine = vec3<f32>(lean.x * t * t, stem_height * t, lean.y * t * t);
        shape.position = spine + vec3<f32>(0.0035 * corner.y, 0.0, 0.0);
        shape.normal = vec3<f32>(0.0, 0.0, 1.0);
        shape.uv = vec2<f32>(9.0, t);
        shape.lever = t;
        shape.occlusion = mix(0.5, 1.0, t);
        shape.color = vec3<f32>(0.05, 0.10, 0.025);
        return shape;
    }
    let head = (local - 24u) / 6u;
    let corner = quad_corner((local - 24u) % 6u);
    let uv = vec2<f32>(corner.x * 2.0 - 1.0, corner.y);
    let radius = 0.03 + 0.015 * next_unit(&random);
    let top = vec3<f32>(lean.x, stem_height, lean.y);
    // A flat disc facing up and slightly outward, plus a second tilted disc for side views.
    let tilt = select(0.25, 1.1, head == 1u);
    let u_axis = vec3<f32>(1.0, 0.0, 0.0);
    let v_axis = normalize(vec3<f32>(0.0, sin(tilt), cos(tilt)));
    shape.position = top + (u_axis * uv.x + v_axis * uv.y) * radius;
    shape.normal = normalize(cross(u_axis, v_axis) * -1.0 + vec3<f32>(0.0, 0.4, 0.0));
    shape.uv = uv;
    shape.lever = 1.0;
    shape.occlusion = 1.0;
    shape.color = vec3<f32>(1.0);
    return shape;
}

fn bush_shape(local: u32, seed: u32) -> Shape {
    let card = local / 6u;
    let corner = quad_corner(local % 6u);
    var random = Random(noise_hash(seed ^ (card * 0x85ebca77u)));
    // Golden-ratio spiral over the dome, so any prefix of cards covers it evenly.
    let height = fract(f32(card) * 0.618034 + 0.13);
    let theta = f32(card) * 2.39996 + next_unit(&random);
    let ring = sqrt(max(1.0 - height * height, 0.0));
    let direction = vec3<f32>(cos(theta) * ring, height, sin(theta) * ring);
    let center = direction * vec3<f32>(0.5, 0.42, 0.5) * mix(0.75, 1.0, next_unit(&random))
        + vec3<f32>(0.0, 0.12, 0.0);
    let facing = normalize(direction + vec3<f32>(next_unit(&random) - 0.5, 0.6, next_unit(&random) - 0.5));
    let u_axis = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), facing) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let v_axis = cross(facing, u_axis);
    let uv = vec2<f32>(corner.x * 2.0 - 1.0, corner.y);
    let size = 0.17 + 0.06 * next_unit(&random);
    var shape: Shape;
    shape.position = center + (u_axis * uv.y + v_axis * uv.x) * size;
    shape.normal = normalize(mix(direction, facing, 0.35));
    shape.uv = uv;
    shape.lever = clamp(center.y / 0.6, 0.0, 1.0);
    shape.occlusion = mix(0.35, 1.0, clamp(height * 1.2, 0.0, 1.0));
    shape.color = vec3<f32>(mix(0.75, 1.2, next_unit(&random)));
    return shape;
}

@vertex
fn scatter_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Plant {
    let layer = min(vertex >> 12u, 2u);
    let local = vertex & 4095u;
    let tile = instance >> 16u;
    let index = instance & 0xffffu;
    let settings = veg.scatter[layer];
    let tiles_x = max(u32(settings.tile.w), 1u);
    let cell = vec2<f32>(f32(tile % tiles_x), f32(tile / tiles_x));
    let seed = u32(settings.color.w);
    let instance_seed = noise_hash(tile * 0x9e3779b1u ^ noise_hash(index ^ seed));
    var random = Random(instance_seed);
    let root_xz = settings.tile.xy + (cell + vec2<f32>(next_unit(&random), next_unit(&random))) * settings.tile.z;
    if !inside_terrain(root_xz) {
        return hidden_plant();
    }
    let root = vec3<f32>(root_xz.x, terrain_height(root_xz) - 0.02, root_xz.y);
    let eye_distance = length(frame.eye.xyz - root);
    let mask = terrain_mask(root_xz)[layer + 1u];
    let threshold = next_unit(&random) * 0.88;
    let alive = presence(index, settings.shape.z, eye_distance, settings.lod.y, settings.lod.z, mask, threshold);
    if alive <= 0.02 {
        return hidden_plant();
    }
    let scale = mix(settings.shape.x, settings.shape.y, next_unit(&random)) * mix(0.6, 1.0, mask)
        * mix(0.3, 1.0, alive);
    let yaw = next_unit(&random) * TAU;
    let tint = mix(0.8, 1.15, next_unit(&random));
    let kind = u32(settings.shape.w);

    var shape: Shape;
    switch kind {
        case 0u: {
            shape = fern_shape(local, instance_seed);
        }
        case 1u: {
            shape = flower_shape(local, instance_seed);
        }
        default: {
            shape = bush_shape(local, instance_seed);
        }
    }
    let rotation = mat2x2<f32>(cos(yaw), sin(yaw), -sin(yaw), cos(yaw));
    let turned = rotation * shape.position.xz;
    let turned_normal = rotation * shape.normal.xz;
    var world = root + vec3<f32>(turned.x, shape.position.y, turned.y) * scale;
    let normal = normalize(vec3<f32>(turned_normal.x, shape.normal.y, turned_normal.y));

    let time = veg.wind_ext.y;
    let air = wind_sample(root_xz, time, veg.wind, veg.wind_ext);
    let lever_height = shape.lever * max(shape.position.y * scale, 0.05);
    var offset = wind_sway(air, lever_height + 0.15 * shape.lever, settings.lod.x);
    let speed = length(air.velocity);
    let flutter_phase = time * (3.3 + f32(local / 48u) * 0.37) + f32(instance_seed & 255u) * 0.1;
    offset += air.velocity / max(speed, 0.0001) * sin(flutter_phase) * 0.035 * shape.lever
        * min(speed / 3.0, 1.0) * (0.4 + air.gust) * scale;
    offset += field_offset(root_xz) * shape.lever * max(shape.position.y * scale, 0.1) * 0.9;
    world += vec3<f32>(offset.x, -0.5 * dot(offset, offset) / max(lever_height + 0.1, 0.1), offset.y);

    var color = settings.color.rgb * shape.color * tint;
    if kind == 1u && shape.uv.x > 4.0 {
        color = shape.color;
    }
    return Plant(frame.view_projection * vec4<f32>(world, 1.0), world, normal, color, shape.uv,
        vec3<f32>(shape.occlusion, 0.7 * shape.lever, 0.25), kind + 1u);
}

// The following mirror `scene.wgsl` so vegetation matches the lit meshes around it.
fn sun_color() -> vec3<f32> {
    return frame.sun_color.rgb;
}

fn panorama(direction: vec3<f32>, mip: f32) -> vec3<f32> {
    let theta = atan2(direction.z, direction.x) + frame.atmosphere.w;
    let uv = vec2<f32>(theta / (2.0 * PI) + 0.5, acos(clamp(direction.y, -1.0, 1.0)) / PI);
    return textureSampleLevel(photo_sky, photo_sampler, uv, mip).rgb;
}

fn sky_radiance(direction: vec3<f32>, blur: f32) -> vec3<f32> {
    let haze = clamp((frame.atmosphere.y - 1.0) / 7.0, 0.0, 1.0);
    let elevation = clamp(direction.y, -1.0, 1.0);
    let horizon = exp(-abs(elevation + 0.04) * mix(8.0, 3.1, haze) / (1.0 + 1.8 * blur));
    let cosine = clamp(dot(direction, frame.sun.xyz), -1.0, 1.0);
    let rayleigh = 0.75 * (1.0 + cosine * cosine);
    let g = mix(0.74, 0.33, blur);
    let mie_base = 1.0 + g * g - 2.0 * g * cosine;
    let mie = (1.0 - g * g) / (mie_base * sqrt(mie_base));
    let solar_gain = clamp(frame.sun.w / 3.2, 0.0, 2.5);
    let forward = sun_color() * mie * (0.002 + 0.007 * haze) * solar_gain;
    let ground = vec3<f32>(0.010, 0.019, 0.024);
    let zenith = vec3<f32>(0.022, 0.045, 0.083);
    let tint = mix(ground, zenith, smoothstep(-0.2, 0.65, elevation));
    let airlight = mix(vec3<f32>(0.027, 0.044, 0.050), vec3<f32>(0.072, 0.086, 0.080), haze);
    return tint * (0.65 + 0.35 * rayleigh) + horizon * airlight + forward;
}

fn ambient_sh(direction: vec3<f32>) -> vec3<f32> {
    // Coefficients are already convolved with the clamped cosine and divided by pi.
    var d = direction;
    if frame.sun_color.w > 0.5 && frame.sun_color.w < 1.5 {
        let angle = frame.atmosphere.w;
        d = vec3<f32>(
            direction.x * cos(angle) - direction.z * sin(angle),
            direction.y,
            direction.x * sin(angle) + direction.z * cos(angle),
        );
    }
    let sh = frame.ambient_sh;
    let result = sh[0].rgb * 0.282095
        + sh[1].rgb * (0.488603 * d.y) + sh[2].rgb * (0.488603 * d.z) + sh[3].rgb * (0.488603 * d.x)
        + sh[4].rgb * (1.092548 * d.x * d.y) + sh[5].rgb * (1.092548 * d.y * d.z)
        + sh[6].rgb * (0.315392 * (3.0 * d.z * d.z - 1.0))
        + sh[7].rgb * (1.092548 * d.x * d.z) + sh[8].rgb * (0.546274 * (d.x * d.x - d.y * d.y));
    return max(result, vec3<f32>(0.0));
}

// Group 2 switches from the panorama to sky-view and cloud-shadow LUTs.
fn physical_haze(direction: vec3<f32>) -> vec3<f32> {
    let ray = normalize(vec3<f32>(direction.x, max(direction.y, 0.04), direction.z));
    let theta = acos(clamp(ray.y, 0.0, 1.0));
    let uv = vec2<f32>(fract(atan2(ray.z, ray.x) / 6.2831853 + 1.0),
        (1.0 - sqrt(max(1.0 - theta / frame.atmosphere.w, 0.0))) * 0.5);
    return mix(textureSampleLevel(photo_sky, photo_sampler, uv, 0.0).rgb, ambient_sh(ray), 0.35);
}

fn cloud_visibility(position: vec3<f32>) -> f32 {
    let map = frame.cloud_shadow_map;
    if map.w < 0.5 {
        return 1.0;
    }
    let uv = (position.xz - map.xy) / map.z + 0.5;
    return textureSampleLevel(specular_map, photo_sampler, clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).r;
}

fn transmittance(distance: f32, eye_y: f32, surface_y: f32) -> f32 {
    // Integral of exponential height density along the eye-to-surface segment.
    let falloff = select(0.21, frame.atmosphere.y, frame.atmosphere.z < 0.0);
    let eye_log_density = clamp(-falloff * (eye_y + 0.8), -9.0, 1.5);
    let surface_log_density = clamp(-falloff * (surface_y + 0.8), -9.0, 1.5);
    let eye_density = exp(eye_log_density);
    let gradient = surface_log_density - eye_log_density;
    var average_density = eye_density;
    if abs(gradient) >= 0.0005 {
        average_density = (exp(surface_log_density) - eye_density) / gradient;
    }
    return exp(-max(frame.atmosphere.x, 0.0) * distance * average_density);
}

// A single filtered comparison per fragment keeps the cost bounded even for
// overlapping blades. Meshes and clouds supply the shadow maps.
fn plant_visibility(position: vec3<f32>) -> f32 {
    let clouds = cloud_visibility(position);
    if frame.shadow_options.w < 0.5 {
        return clouds;
    }
    let depth = -(frame.view * vec4<f32>(position, 1.0)).z;
    let fade = smoothstep(frame.shadow_range.x, frame.shadow_range.y, depth);
    for (var layer = 0u; layer < u32(frame.shadow_options.x); layer++) {
        let clip = frame.cascades[layer] * vec4<f32>(position, 1.0);
        let uv = clip.xy * vec2<f32>(0.5, -0.5) + 0.5;
        if all(abs(uv - 0.5) < vec2<f32>(0.48)) && clip.z < 1.0 {
            let bias = frame.cascade_texels[layer] / frame.cascade_depths[layer];
            let visibility = textureSampleCompareLevel(shadow_map, shadow_sampler, uv, i32(layer), clip.z - bias);
            return clouds * mix(visibility, 1.0, fade);
        }
    }
    return clouds;
}

fn diffuse_sky(normal: vec3<f32>) -> vec3<f32> {
    if frame.sun_color.w > 0.5 {
        return ambient_sh(normal);
    }
    return mix(vec3<f32>(0.12, 0.13, 0.15), vec3<f32>(0.48, 0.59, 0.65), normal.y * 0.5 + 0.5);
}

// Leaf, petal and frond silhouettes, cut from the instance quads.
fn cutout(kind: u32, uv: vec2<f32>) -> bool {
    switch kind {
        case 1u: {
            let across = abs(uv.y);
            if across < 0.07 {
                return false;
            }
            if uv.x < 0.1 {
                return true;
            }
            let slant = fract(uv.x * 17.0 - across * 0.85);
            return abs(slant - 0.5) > 0.42 * (1.0 - across * across);
        }
        case 2u: {
            if uv.x > 4.0 {
                return false;
            }
            let radius = length(uv);
            let angle = atan2(uv.y, uv.x);
            return radius > 0.5 + 0.45 * abs(cos(angle * 3.0));
        }
        case 3u: {
            let half_width = 0.55 * sqrt(max(1.0 - uv.y * uv.y, 0.0)) * (1.0 - 0.25 * uv.y);
            return abs(uv.x) > half_width;
        }
        default: {
            return false;
        }
    }
}

@fragment
fn plant_fs(input: Plant, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if cutout(input.kind, input.uv) {
        discard;
    }
    var color = input.color;
    if input.kind == 2u && input.uv.x < 4.0 {
        // Flower centers.
        color = mix(vec3<f32>(0.62, 0.42, 0.04), color, smoothstep(0.18, 0.3, length(input.uv)));
    }
    var blade = normalize(input.normal);
    if !front {
        blade = -blade;
    }
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let normal = normalize(mix(blade, up, input.shade.z));
    let to_eye = frame.eye.xyz - input.position;
    let distance = max(length(to_eye), 0.0001);
    let view = to_eye / distance;
    let light = frame.sun.xyz;
    let occlusion = input.shade.x;
    let translucency = input.shade.y;

    var direct = vec3<f32>(0.0);
    if frame.sun.w > 0.0 {
        let cos_light = dot(normal, light);
        let wrapped = max((cos_light + 0.3) / 1.3, 0.0);
        let behind = pow(clamp(dot(-view, light), 0.0, 1.0), 4.0) * 0.8 + max(-dot(blade, light), 0.0) * 0.35;
        let halfway = normalize(view + light);
        let gloss = pow(max(dot(normal, halfway), 0.0), 28.0) * 0.05 * max(cos_light, 0.0);
        direct = (color * (wrapped + behind * translucency) / PI + vec3<f32>(gloss))
            * sun_color() * frame.sun.w * mix(0.4, 1.0, occlusion);
        direct *= plant_visibility(input.position);
    }
    let ambient = color * diffuse_sky(normal) * occlusion;
    let transmission = transmittance(distance, frame.eye.y, input.position.y);
    var haze = sky_radiance(-view, 0.45);
    if frame.atmosphere.z > 0.5 {
        haze = min(panorama(-view, 7.0) * 0.50 + vec3<f32>(0.025, 0.03, 0.035), vec3<f32>(0.35));
    }
    if frame.atmosphere.z < 0.0 {
        haze = physical_haze(-view);
    }
    let shaded = mix(haze, direct + ambient, transmission);
    return vec4<f32>(clamp(shaded, vec3<f32>(0.0), vec3<f32>(256.0)), 1.0);
}
