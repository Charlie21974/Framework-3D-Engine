struct Camera {
    reprojection: mat4x4f,
    inverse_w: vec4f,
    previous_eye_clip: vec4f,
    jitter: vec2f,
    valid: u32,
    pad: u32,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var velocity: texture_2d<f32>;
@group(0) @binding(3) var hdr: texture_2d<f32>;
@group(0) @binding(4) var history: texture_2d<f32>;

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 2u) * 2.0 - 1.0, f32(i & 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Unjittered sample coordinates. History lives on a stable pixel grid.
fn clip_at(pixel: vec2f) -> vec4f {
    let uv = (pixel - camera.jitter) / vec2f(textureDimensions(depth));
    return vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), textureLoad(depth, vec2i(pixel), 0), 1);
}

// Camera reprojection, blended additively onto the object motion the forward pass wrote
// (scene.wgsl `object_motion`). Their sum is the full per-pixel velocity.
@fragment
fn motion(@builtin(position) p: vec4f) -> @location(0) vec2f {
    if camera.valid == 0u { return vec2f(0); }
    let clip = clip_at(p.xy);
    var old = camera.reprojection * clip;
    if clip.z >= 1.0 {
        // The sky is infinitely distant. Remove the camera translation.
        old -= camera.previous_eye_clip * dot(camera.inverse_w, clip);
    }
    // Previous minus current in render pixels, excluding subpixel jitter.
    let delta = (old.xy / max(old.w, 1e-6) - clip.xy) * vec2f(0.5, -0.5);
    return clamp(delta * vec2f(textureDimensions(depth)), vec2f(-32000), vec2f(32000));
}

@fragment
fn visualize(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let v = textureLoad(velocity, vec2i(p.xy), 0).xy;
    return vec4f(vec2f(0.5) + v * 0.0625, 0.5, 1);
}

fn ycocg(c: vec3f) -> vec3f {
    return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), (c.r - c.b) * 0.5, dot(c, vec3f(-0.25, 0.5, -0.25)));
}

fn rgb(c: vec3f) -> vec3f {
    return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

struct Result {
    @location(0) output: vec4f,
    @location(1) next: vec4f,
}

// Alpha stores positive view depth, with zero reserved for sky.
// Reject each bilinear tap separately at foreground/background boundaries.
fn gather_history(pos: vec2f, expected: f32) -> vec4f {
    let origin = vec2i(floor(pos));
    let f = fract(pos);
    var sum = vec4f(0);
    for (var i = 0; i < 4; i++) {
        let offset = vec2i(i & 1, i >> 1);
        let coord = origin + offset;
        if all(coord >= vec2i(0)) && all(coord < vec2i(textureDimensions(history))) {
            let tap = textureLoad(history, coord, 0);
            let weights = select(1.0 - f, f, offset == vec2i(1));
            if abs(tap.a - expected) <= expected * 0.025 {
                sum += vec4f(tap.rgb, 1) * weights.x * weights.y;
            }
        }
    }
    return sum;
}

@fragment
fn resolve(@builtin(position) p: vec4f) -> Result {
    let pixel = vec2i(p.xy);
    let clip = clip_at(p.xy);
    let z = select(1.0 / max(dot(camera.inverse_w, clip), 1e-7), 0.0, clip.z >= 1.0);
    // Reconstruct at the stable pixel center even where disocclusion prevents
    // accumulation. Reuse the variance taps for this narrow Gaussian filter.
    var reconstruction = vec4f(0);
    var mean = vec3f(0);
    var second = vec3f(0);
    let limit = vec2i(textureDimensions(hdr)) - 1;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let coord = clamp(pixel + vec2i(x, y), vec2i(0), limit);
            let sample_rgb = textureLoad(hdr, coord, 0).rgb;
            let d = vec2f(f32(x), f32(y)) - camera.jitter;
            reconstruction += vec4f(sample_rgb, 1) * exp2(-3.5 * dot(d, d));
            let c = ycocg(sample_rgb);
            mean += c;
            second += c * c;
        }
    }
    let center = reconstruction.rgb / reconstruction.a;
    let fresh = Result(vec4f(center, 1), vec4f(center, min(z, 65504.0)));
    if camera.valid == 0u { return fresh; }

    let v = textureLoad(velocity, pixel, 0).xy;
    let expected = (camera.reprojection * clip).w * z;
    let old = gather_history(vec2f(pixel) + v, expected);
    if old.a < 0.25 { return fresh; }

    mean /= 9.0;
    let sigma = sqrt(max(second / 9.0 - mean * mean, vec3f(0)));
    let prior = ycocg(old.rgb / old.a);
    let radius = 1.25 * sigma + vec3f(1e-5);
    let delta = prior - mean;
    let extent = abs(delta) / radius;
    let clipped = mean + delta / max(1.0, max(extent.x, max(extent.y, extent.z)));
    // React quickly to lighting and moving surfaces that lack object velocities.
    let change = abs(prior.x - ycocg(center).x) / (0.02 + sigma.x + mean.x);
    let weight = mix(0.91, 0.35, smoothstep(0.25, 1.0, change)) * old.a;
    let filtered = max(mix(center, rgb(clipped), weight), vec3f(0));
    // Keep sharpening out of the feedback loop.
    let sharp = filtered + 0.08 * (filtered - rgb(mean));
    return Result(vec4f(clamp(sharp, vec3f(0), vec3f(65504)), 1), vec4f(filtered, fresh.next.a));
}
