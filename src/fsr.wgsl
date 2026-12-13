// WGSL port of AMD FidelityFX Super Resolution 1, ffx_fsr1.h (EASU and RCAS).
// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
// MIT license and source link in licenses/FidelityFX-FSR.txt.

@group(0) @binding(0) var source: texture_2d<f32>;
// xy = render/output, z = linear RCAS strength.
@group(0) @binding(1) var<uniform> params: vec4f;

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 2u) * 2.0 - 1.0, f32(i & 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// FSR expects bounded perceptual values. Use a reversible curve around each
// filter so the half-float attachments retain linear HDR highlight precision.
fn read(p: vec2i) -> vec3f {
    let q = clamp(p, vec2i(0), vec2i(textureDimensions(source)) - 1);
    let rgb = max(textureLoad(source, q, 0).rgb, vec3f(0));
    return sqrt(rgb / (1.0 + rgb));
}

fn linear_hdr(c: vec3f) -> vec4f {
    let x = saturate(c);
    return vec4f(x*x / max(1.0 - x*x, vec3f(1.0/65504.0)), 1.0);
}

fn luma(c: vec3f) -> f32 {
    return c.g + 0.5 * (c.r + c.b);
}

// Direction and edge confidence at the centre of a five-pixel cross.
fn edge(top: f32, left: f32, mid: f32, right: f32, bottom: f32) -> vec3f {
    let lo = vec2f(left, top);
    let hi = vec2f(right, bottom);
    let contrast = max(abs(hi - mid), abs(mid - lo));
    let ratio = saturate(abs(hi - lo) / max(contrast, vec2f(1e-8)));
    return vec3f(hi - lo, dot(ratio, ratio));
}

@fragment
fn easu(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let sample_pos = pos.xy * params.xy - 0.5;
    let base = vec2i(floor(sample_pos));
    let f = fract(sample_pos);
    // Twelve taps around the central quad (3,4,7,8).
    let offsets = array(
        vec2i(0,-1), vec2i(1,-1),
        vec2i(-1,0), vec2i(0,0), vec2i(1,0), vec2i(2,0),
        vec2i(-1,1), vec2i(0,1), vec2i(1,1), vec2i(2,1),
        vec2i(0,2), vec2i(1,2));
    var c: array<vec3f,12>;
    var y: array<f32,12>;
    for (var i = 0; i < 12; i++) {
        c[i] = read(base + offsets[i]);
        y[i] = luma(c[i]);
    }
    let g = mix(
        mix(edge(y[0],y[2],y[3],y[4],y[7]), edge(y[1],y[3],y[4],y[5],y[8]), f.x),
        mix(edge(y[3],y[6],y[7],y[8],y[10]), edge(y[4],y[7],y[8],y[9],y[11]), f.x), f.y);
    var dir = vec2f(1,0);
    if dot(g.xy,g.xy) >= 1.0/32768.0 {
        dir = normalize(g.xy);
    }
    let strength = 0.25 * g.z * g.z;
    let stretch = 1.0 / max(abs(dir.x),abs(dir.y));
    let axes = mix(vec2f(1), vec2f(stretch, 0.5), strength);
    let lobe = mix(0.5, 0.21, strength);
    var sum = vec4f(0);
    for (var i = 0; i < 12; i++) {
        let d = vec2f(offsets[i]) - f;
        let v = axes * vec2f(dot(d,dir), dot(d,vec2f(-dir.y,dir.x)));
        let r2 = min(dot(v,v), 1.0/lobe);
        let a = lobe*r2 - 1.0;
        let b = 0.4*r2 - 1.0;
        sum += vec4f(c[i],1) * (a*a*(1.5625*b*b - 0.5625));
    }
    let lo = min(min(c[3],c[4]), min(c[7],c[8]));
    let hi = max(max(c[3],c[4]), max(c[7],c[8]));
    return linear_hdr(clamp(sum.rgb / sum.w, lo, hi));
}

@fragment
fn rcas(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = vec2i(pos.xy);
    let n = read(p + vec2i(0,-1));
    let s = read(p + vec2i(0,1));
    let w = read(p + vec2i(-1,0));
    let e = read(p + vec2i(1,0));
    let c = read(p);
    let lo = min(min(n,s),min(w,e));
    let hi = max(max(n,s),max(w,e));
    let black = min(lo,c) / max(4.0*hi, vec3f(1e-8));
    let white = (1.0-max(hi,c)) / max(4.0*(1.0-lo), vec3f(1e-8));
    let limit = min(black,white);
    let lobe = -min(0.1875, min(limit.r,min(limit.g,limit.b))) * params.z;
    return linear_hdr((c + lobe*(n+s+w+e)) / (1.0 + 4.0*lobe));
}
