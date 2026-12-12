// Screen-space ambient occlusion (GTAO horizon integral, Jimenez et al. 2016) and sun contact
// shadows, both from the depth prepass. DEPTH_TEXTURE is substituted for the sample count.
struct Screen {
    @builtin(position) clip: vec4<f32>,
};

struct Params {
    // View to clip space, without jitter.
    projection: mat4x4<f32>,
    // xy: full render size, zw: AO target size.
    target_size: vec4<f32>,
    // x: radius (m), y: intensity, z: directions, w: steps per side.
    ao: vec4<f32>,
    // xyz: view-space direction toward the sun, w: contact steps (0 disables).
    contact: vec4<f32>,
    // x, y: linear depth = x / (ndc_z + y), z: AO downscale, w: AO enabled.
    depth: vec4<f32>,
};

@group(0) @binding(0) var depth_texture: DEPTH_TEXTURE;
@group(0) @binding(1) var ao_texture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Params;

const PI: f32 = 3.14159265;
const HALF_PI: f32 = 1.57079633;

@vertex
fn fullscreen_vs(@builtin(vertex_index) vertex: u32) -> Screen {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return Screen(vec4<f32>(corners[vertex], 0.0, 1.0));
}

fn load_depth(pixel: vec2<i32>) -> f32 {
    let size = vec2<i32>(params.target_size.xy) - 1;
    return textureLoad(depth_texture, clamp(pixel, vec2<i32>(0), size), 0);
}

fn linear_depth(ndc_z: f32) -> f32 {
    return params.depth.x / (ndc_z + params.depth.y);
}

// View-space position of a full-resolution pixel position (pixel centers at +0.5).
fn view_position(pixel: vec2<f32>, ndc_z: f32) -> vec3<f32> {
    let uv = pixel / params.target_size.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let depth = linear_depth(ndc_z);
    return vec3<f32>(
        ndc.x * depth / params.projection[0][0],
        ndc.y * depth / params.projection[1][1],
        -depth,
    );
}

fn bayer(pixel: vec2<i32>) -> f32 {
    let p = vec2<u32>(pixel) & vec2<u32>(3u);
    let matrix = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
    return (f32(matrix[p.y * 4u + p.x]) + 0.5) / 16.0;
}

fn reconstruct_normal(pixel: vec2<i32>, center: vec3<f32>) -> vec3<f32> {
    let base = vec2<f32>(pixel) + 0.5;
    let left = view_position(base - vec2<f32>(1.0, 0.0), load_depth(pixel - vec2<i32>(1, 0)));
    let right = view_position(base + vec2<f32>(1.0, 0.0), load_depth(pixel + vec2<i32>(1, 0)));
    let up = view_position(base - vec2<f32>(0.0, 1.0), load_depth(pixel - vec2<i32>(0, 1)));
    let down = view_position(base + vec2<f32>(0.0, 1.0), load_depth(pixel + vec2<i32>(0, 1)));
    // Use the neighbour on the same surface: the one with the smaller depth step.
    let dx = select(right - center, center - left, abs(left.z - center.z) < abs(right.z - center.z));
    let dy = select(down - center, center - up, abs(up.z - center.z) < abs(down.z - center.z));
    var normal = normalize(cross(dy, dx));
    if dot(normal, -center) < 0.0 {
        normal = -normal;
    }
    return normal;
}

@fragment
fn ao_fs(input: Screen) -> @location(0) vec4<f32> {
    let ao_pixel = vec2<i32>(input.clip.xy);
    let scale = i32(params.depth.z);
    let pixel = ao_pixel * scale;
    let ndc_z = load_depth(pixel);
    if ndc_z >= 1.0 {
        return vec4<f32>(1.0, 1.0e6, 0.0, 0.0);
    }
    let base = vec2<f32>(pixel) + 0.5;
    let center = view_position(base, ndc_z);
    let depth = -center.z;
    let normal = reconstruct_normal(pixel, center);
    let view = normalize(-center);

    let radius = params.ao.x;
    let radius_pixels = min(radius * params.projection[1][1] * 0.5 * params.target_size.y / depth, 160.0);
    if radius_pixels < 1.5 {
        return vec4<f32>(1.0, depth, 0.0, 0.0);
    }
    let directions = max(u32(params.ao.z), 1u);
    let steps = max(u32(params.ao.w), 1u);
    let rotation = bayer(ao_pixel);
    let jitter = fract(rotation * 7.0 + 0.37);
    var visibility = 0.0;
    for (var slice = 0u; slice < directions; slice++) {
        let angle = (f32(slice) + rotation) * PI / f32(directions);
        let direction = vec2<f32>(cos(angle), sin(angle));
        // Screen y grows downward while view y grows upward.
        let direction3 = vec3<f32>(direction.x, -direction.y, 0.0);
        let ortho = direction3 - dot(direction3, view) * view;
        let axis = normalize(cross(direction3, view));
        let projected = normal - axis * dot(normal, axis);
        let projected_length = length(projected);
        let cos_n = clamp(dot(projected, view) / max(projected_length, 1.0e-4), -1.0, 1.0);
        let n = sign(dot(ortho, projected)) * acos(cos_n);
        var horizon = vec2<f32>(-1.0);
        for (var step = 0u; step < steps; step++) {
            let t = (f32(step) + jitter) / f32(steps);
            let offset = max(t * t * radius_pixels, 1.0);
            for (var side = 0; side < 2; side++) {
                let sign_side = f32(side) * 2.0 - 1.0;
                let sample_pixel = floor(base + direction * offset * sign_side) + 0.5;
                let sample = view_position(sample_pixel, load_depth(vec2<i32>(sample_pixel)));
                let delta = sample - center;
                let distance = length(delta);
                var cos_h = dot(delta, view) / max(distance, 1.0e-4);
                // Fade distant occluders so thin foreground objects do not darken the background.
                let falloff = clamp((distance - radius * 0.6) / (radius * 0.4), 0.0, 1.0);
                cos_h = mix(cos_h, -1.0, falloff);
                if side == 0 {
                    horizon.x = max(horizon.x, cos_h);
                } else {
                    horizon.y = max(horizon.y, cos_h);
                }
            }
        }
        let h0 = n + max(-acos(clamp(horizon.x, -1.0, 1.0)) - n, -HALF_PI);
        let h1 = n + min(acos(clamp(horizon.y, -1.0, 1.0)) - n, HALF_PI);
        let arc0 = cos_n + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n);
        let arc1 = cos_n + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n);
        visibility += projected_length * 0.25 * (arc0 + arc1);
    }
    return vec4<f32>(clamp(visibility / f32(directions), 0.0, 1.0), depth, 0.0, 0.0);
}

fn contact_shadow(pixel: vec2<i32>, ndc_z: f32) -> f32 {
    let steps = u32(params.contact.w);
    let base = vec2<f32>(pixel) + 0.5;
    let origin = view_position(base, ndc_z);
    let depth = -origin.z;
    if steps == 0u || depth > 60.0 {
        return 1.0;
    }
    let ray_length = 0.22 + depth * 0.012;
    let jitter = bayer(pixel);
    let thickness = 0.06 + depth * 0.01;
    for (var step = 0u; step < steps; step++) {
        let t = (f32(step) + jitter) / f32(steps) * ray_length;
        let point = origin + params.contact.xyz * t;
        let clip = params.projection * vec4<f32>(point, 1.0);
        if clip.w <= 0.0 {
            break;
        }
        let uv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
        if any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
            break;
        }
        let scene_depth = linear_depth(load_depth(vec2<i32>(uv * params.target_size.xy)));
        let behind = -point.z - scene_depth;
        if behind > 0.004 + depth * 0.0015 && behind < thickness {
            let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
            let fade = smoothstep(0.0, 0.05, edge) * (1.0 - smoothstep(40.0, 60.0, depth));
            return 1.0 - fade;
        }
    }
    return 1.0;
}

// Full-resolution resolve: depth-aware 4x4 reconstruction of the AO (which also removes the
// 4x4 rotation pattern), plus contact shadows. r: AO, g: contact shadow.
@fragment
fn resolve_fs(input: Screen) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(input.clip.xy);
    let ndc_z = load_depth(pixel);
    if ndc_z >= 1.0 {
        return vec4<f32>(1.0, 1.0, 0.0, 0.0);
    }
    let depth = linear_depth(ndc_z);
    var ao = 1.0;
    if params.depth.w > 0.5 {
        let scale = params.depth.z;
        let position = (vec2<f32>(pixel) + 0.5) / scale - 0.5;
        let origin = vec2<i32>(floor(position)) - vec2<i32>(1);
        let limit = vec2<i32>(params.target_size.zw) - 1;
        var sum = 0.0;
        var weight = 0.0;
        for (var y = 0; y < 4; y++) {
            for (var x = 0; x < 4; x++) {
                let texel = clamp(origin + vec2<i32>(x, y), vec2<i32>(0), limit);
                let sample = textureLoad(ao_texture, texel, 0).rg;
                let w = exp(-abs(sample.y - depth) / (depth * 0.03 + 0.01));
                sum += sample.x * w;
                weight += w;
            }
        }
        if weight > 1.0e-3 {
            ao = pow(sum / weight, params.ao.y);
        }
    }
    return vec4<f32>(ao, contact_shadow(pixel, ndc_z), 0.0, 0.0);
}
