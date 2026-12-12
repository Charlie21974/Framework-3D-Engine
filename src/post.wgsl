struct Screen {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct Exposure {
    ev100: f32,
    exposure: f32,
    target_ev100: f32,
    valid: f32,
};

struct Grade {
    white_balance: mat3x3<f32>,
    // xyz: lift, w: vignette strength.
    lift: vec4<f32>,
    // xyz: reciprocal gamma, w: contrast.
    gamma: vec4<f32>,
    // xyz: gain, w: saturation.
    gain: vec4<f32>,
    // x: tone mapper, y: bloom mix, z: dither amplitude, w: aspect ratio.
    options: vec4<f32>,
};

// Bloom passes bind only the first two resources.
@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var bloom_image: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> exposure: Exposure;
@group(0) @binding(4) var<uniform> grade: Grade;

@vertex
fn fullscreen_vs(@builtin(vertex_index) vertex: u32) -> Screen {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let point = corners[vertex];
    return Screen(vec4<f32>(point, 0.0, 1.0), point * vec2<f32>(0.5, -0.5) + 0.5);
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn tap(uv: vec2<f32>, offset: vec2<f32>, texel: vec2<f32>) -> vec3<f32> {
    return max(textureSampleLevel(source_image, linear_sampler, uv + offset * texel, 0.0).rgb, vec3<f32>(0.0));
}

fn box_weight(color: vec3<f32>, weight: f32, karis: bool) -> f32 {
    if karis {
        return weight / (1.0 + luminance(color));
    }
    return weight;
}

// 13-tap downsample from Jimenez, "Next Generation Post Processing in Call of Duty: AW" (2014).
// Five overlapping 2x2 boxes; the first level weights each box by inverse luminance (Karis
// average) so single bright pixels cannot flicker into large blooms.
fn downsample(uv: vec2<f32>, karis: bool) -> vec3<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(source_image));
    let a = tap(uv, vec2<f32>(-2.0, -2.0), texel);
    let b = tap(uv, vec2<f32>( 0.0, -2.0), texel);
    let c = tap(uv, vec2<f32>( 2.0, -2.0), texel);
    let d = tap(uv, vec2<f32>(-2.0,  0.0), texel);
    let e = tap(uv, vec2<f32>( 0.0,  0.0), texel);
    let f = tap(uv, vec2<f32>( 2.0,  0.0), texel);
    let g = tap(uv, vec2<f32>(-2.0,  2.0), texel);
    let h = tap(uv, vec2<f32>( 0.0,  2.0), texel);
    let i = tap(uv, vec2<f32>( 2.0,  2.0), texel);
    let j = tap(uv, vec2<f32>(-1.0, -1.0), texel);
    let k = tap(uv, vec2<f32>( 1.0, -1.0), texel);
    let l = tap(uv, vec2<f32>(-1.0,  1.0), texel);
    let m = tap(uv, vec2<f32>( 1.0,  1.0), texel);
    let center = (j + k + l + m) * 0.25;
    let top_left = (a + b + d + e) * 0.25;
    let top_right = (b + c + e + f) * 0.25;
    let bottom_left = (d + e + g + h) * 0.25;
    let bottom_right = (e + f + h + i) * 0.25;
    let w0 = box_weight(center, 0.5, karis);
    let w1 = box_weight(top_left, 0.125, karis);
    let w2 = box_weight(top_right, 0.125, karis);
    let w3 = box_weight(bottom_left, 0.125, karis);
    let w4 = box_weight(bottom_right, 0.125, karis);
    let sum = center * w0 + top_left * w1 + top_right * w2 + bottom_left * w3 + bottom_right * w4;
    return sum / (w0 + w1 + w2 + w3 + w4);
}

@fragment
fn bloom_first_fs(input: Screen) -> @location(0) vec4<f32> {
    return vec4<f32>(downsample(input.uv, true), 1.0);
}

@fragment
fn bloom_down_fs(input: Screen) -> @location(0) vec4<f32> {
    return vec4<f32>(downsample(input.uv, false), 1.0);
}

// 3x3 tent upsample. The pipeline blends it over the next larger level with a constant
// factor, so every level keeps unit total weight and bloom conserves energy.
@fragment
fn bloom_up_fs(input: Screen) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(source_image));
    let uv = input.uv;
    var sum = tap(uv, vec2<f32>(0.0, 0.0), texel) * 4.0;
    sum += (tap(uv, vec2<f32>(-1.0, 0.0), texel) + tap(uv, vec2<f32>(1.0, 0.0), texel)
        + tap(uv, vec2<f32>(0.0, -1.0), texel) + tap(uv, vec2<f32>(0.0, 1.0), texel)) * 2.0;
    sum += tap(uv, vec2<f32>(-1.0, -1.0), texel) + tap(uv, vec2<f32>(1.0, -1.0), texel)
        + tap(uv, vec2<f32>(-1.0, 1.0), texel) + tap(uv, vec2<f32>(1.0, 1.0), texel);
    return vec4<f32>(sum / 16.0, 1.0);
}

fn aces_fit(color: vec3<f32>) -> vec3<f32> {
    // Narkowicz 2015, applied to unscaled input as the renderer always has.
    return clamp(
        color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn agx(color: vec3<f32>) -> vec3<f32> {
    // Sobotka's AgX base look with the sixth-order sigmoid fit by Wrensch (2023).
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var x = inset * color;
    x = clamp(log2(max(x, vec3<f32>(1.0e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    x = (x - min_ev) / (max_ev - min_ev);
    let x2 = x * x;
    let x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
    x = outset * x;
    return pow(clamp(x, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn pbr_neutral(input: vec3<f32>) -> vec3<f32> {
    // Khronos PBR Neutral tone mapper (2024 reference implementation).
    let start = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(input.r, min(input.g, input.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = input - offset;
    let peak = max(color.r, max(color.g, color.b));
    if peak < start {
        return color;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    color *= new_peak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

fn srgb_encode(linear: vec3<f32>) -> vec3<f32> {
    return select(
        12.92 * linear,
        1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055,
        linear > vec3<f32>(0.0031308),
    );
}

fn noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn tonemap_fs(input: Screen) -> @location(0) vec4<f32> {
    var color = max(textureLoad(source_image, vec2<i32>(input.clip.xy), 0).rgb, vec3<f32>(0.0));
    if grade.options.y > 0.0 {
        let bloom = textureSampleLevel(bloom_image, linear_sampler, input.uv, 0.0).rgb;
        color = mix(color, bloom, grade.options.y);
    }

    // A cos^4-shaped lens falloff that reaches 1 - strength in the corners.
    let aspect = grade.options.w;
    let centered = (input.uv - 0.5) * vec2<f32>(aspect, 1.0);
    let radius2 = dot(centered, centered) / (0.25 * (aspect * aspect + 1.0));
    let spread = inverseSqrt(max(1.0 - grade.lift.w, 0.05)) - 1.0;
    let falloff = 1.0 / ((1.0 + spread * radius2) * (1.0 + spread * radius2));

    color *= exposure.exposure * falloff;
    color = max(grade.white_balance * color, vec3<f32>(0.0));
    // Contrast pivots around middle grey in log space.
    color = 0.18 * pow(max(color, vec3<f32>(1.0e-7)) / 0.18, vec3<f32>(grade.gamma.w));
    let luma = luminance(color);
    color = max(vec3<f32>(luma) + (color - vec3<f32>(luma)) * grade.gain.w, vec3<f32>(0.0));

    var mapped: vec3<f32>;
    switch u32(grade.options.x) {
        case 1u: {
            mapped = agx(color);
        }
        case 2u: {
            mapped = pbr_neutral(color);
        }
        default: {
            mapped = aces_fit(color);
        }
    }
    var encoded = srgb_encode(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)));
    // Lift, gamma and gain operate on display-encoded values, as in grading tools.
    encoded = grade.gain.xyz * (encoded + grade.lift.xyz * (1.0 - encoded));
    encoded = pow(max(encoded, vec3<f32>(0.0)), grade.gamma.xyz);
    // Triangular dither hides 8-bit banding in smooth sky gradients.
    let dither = noise(input.clip.xy) + noise(input.clip.xy + vec2<f32>(37.0, 17.0)) - 1.0;
    encoded += dither * grade.options.z / 255.0;
    return vec4<f32>(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
