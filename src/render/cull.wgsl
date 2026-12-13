struct Params {
    vp: mat4x4f,
    light: mat4x4f,
    planes: array<vec4f, 6>,
    lower: array<vec4f, 4>,
    upper: array<vec4f, 4>,
    eye_scale: vec4f,
    // input count, batch stride, cascade count, flags
    info: vec4u,
    screen: vec4u,
}
// Mirrors `Instance` in render.rs; word 30 is the selection flag (f32), word 31 motion.
struct Instance { words: array<u32, 32> }
struct Input {
    center: vec3f, batch: u32,
    extent: vec3f, id: u32,
    thresholds: vec3f, levels: u32,
    data: Instance,
}
struct Draw {
    indices: u32, count: atomic<u32>, first: u32, base: i32, offset: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> objects: array<Input>;
@group(0) @binding(2) var<storage, read_write> history: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> draws: array<Draw>;
@group(0) @binding(4) var<storage, read_write> output: array<Instance>;
@group(0) @binding(5) var<storage, read> pyramid: array<f32>;

fn emit(batch: u32, i: u32) {
    let dst = draws[batch].offset + atomicAdd(&draws[batch].count, 1u);
    output[dst] = objects[i].data;
}

// Standard depth. Project all eight corners, conservatively round outward,
// and require every overlapping cell to be strictly nearer. Near-plane
// crossings and uncovered samples (depth 1) can never occlude.
fn hidden(center: vec3f, extent: vec3f) -> bool {
    var lo = vec3f(1);
    var hi = vec2f(0);
    for (var k = 0u; k < 8u; k++) {
        let sign = select(vec3f(-1), vec3f(1), (vec3u(k) & vec3u(1, 2, 4)) != vec3u(0));
        let clip = p.vp * vec4f(center + extent * sign, 1);
        if clip.w <= 0 || clip.z <= 0 { return false; }
        let uv = clip.xyz / clip.w * vec3f(0.5, -0.5, 1) + vec3f(0.5, 0.5, 0);
        lo = min(lo, uv);
        hi = max(hi, uv.xy);
    }
    let size = p.screen.xy;
    var a = vec2u(max(lo.xy * vec2f(size) - 1, vec2f(0))) / 4u;
    var b = min(vec2u(hi * vec2f(size) + 1), size - 1u) / 4u;
    var dims = (size + 3u) / 4u;
    var base = 0u;
    while any(b > a + 3u) {
        base += dims.x * dims.y;
        dims = (dims + 1u) / 2u;
        a /= 2u;
        b /= 2u;
    }
    for (var y = a.y; y <= b.y; y++) {
        for (var x = a.x; x <= b.x; x++) {
            if pyramid[base + y * dims.x + x] + 0.000002 >= lo.z { return false; }
        }
    }
    return all(a <= b);
}

// A caster can affect the camera only if some point in its box,
// swept away from the sun, reaches the frustum. Using the independent
// support point of each plane overestimates this interval. In particular,
// a camera-hidden caster is retained if its shadow might still be visible.
fn can_shadow(c: vec3f, e: vec3f, margin: f32) -> bool {
    let sun = vec3f(p.light[0].z, p.light[1].z, p.light[2].z);
    var near = 0.0;
    var far = 1e30;
    for (var k = 0u; k < 6u; k++) {
        let n = p.planes[k].xyz;
        let support = dot(n, c) + dot(abs(n), e) + p.planes[k].w + margin;
        let rate = dot(n, sun);
        if rate > 0.00001 {
            far = min(far, support / rate);
        } else if rate < -0.00001 {
            near = max(near, support / rate);
        }
    }
    return near <= far;
}

const VISIBLE: u32 = 0x80000000u;

fn classify(i: u32, late: bool) {
    if i >= p.info.x { return; }
    let c = objects[i].center;
    let e = objects[i].extent;
    let radius = length(e);
    let nearest = distance(c, p.eye_scale.xyz) - radius;
    let pixels = select(1e30, radius * p.eye_scale.w / max(nearest, 0.00001), nearest > 0 && p.eye_scale.w > 0);
    let selected = bitcast<f32>(objects[i].data.words[30]) != 0.0;
    let culling = (p.info.w & 1u) != 0u;
    var level = 0u;
    let id = objects[i].id;
    let old = history[i];
    // New slots bootstrap the first depth pass. A recycled ID is safe:
    // only the choice of pass depends on history.
    let predicted = old.x != id || (old.y & VISIBLE) != 0u;
    let previous_level = old.y & ~VISIBLE;
    // Reuse the prepass level exactly, including hysteresis on a threshold.
    if late {
        level = previous_level;
    } else if (p.info.w & 2u) != 0u && !selected {
        for (var l = 0u; l + 1u < objects[i].levels; l++) {
            let factor = select(1.0, 4.0 / 3.0, old.x == id && previous_level > l);
            if pixels >= objects[i].thresholds[l] * factor { break; }
            level++;
        }
    }
    // Default to hidden, including frustum and subpixel rejects.
    history[i] = vec2u(id, level);
    let batch = objects[i].batch + level;
    if !late && p.info.z > 0u {
        let lc = (p.light * vec4f(c, 1)).xyz;
        let le = abs(p.light[0].xyz) * e.x + abs(p.light[1].xyz) * e.y + abs(p.light[2].xyz) * e.z;
        var margin = 0.0;
        for (var j = 0u; j < p.info.z; j++) {
            margin = max(margin, p.upper[j].w);
        }
        let reaches_view = !culling || can_shadow(c, e, margin);
        for (var j = 0u; j < p.info.z; j++) {
            let overlap = all(lc + le >= p.lower[j].xyz) && all(lc.xy - le.xy <= p.upper[j].xy);
            if reaches_view && 2 * max(le.x, le.y) >= p.lower[j].w && (!culling || overlap) {
                emit(batch + (j + 1u) * p.info.y, i);
            }
        }
    }
    if culling {
        for (var j = 0u; j < 6u; j++) {
            let plane = p.planes[j];
            if dot(plane.xyz, c) + dot(abs(plane.xyz), e) + plane.w < -0.0001 { return; }
        }
        if !selected && (pixels < 1.25 || (late && hidden(c, e))) { return; }
    }
    if !late && !predicted { return; }
    history[i] = vec2u(id, level | VISIBLE);
    if late && !predicted {
        emit(batch + (p.info.z + 1u) * p.info.y, i);
    }
    emit(batch, i);
}
@compute @workgroup_size(64)
fn early(@builtin(global_invocation_id) gid: vec3u) { classify(gid.x, false); }
@compute @workgroup_size(64)
fn late_pass(@builtin(global_invocation_id) gid: vec3u) { classify(gid.x, true); }

// On backends without INDIRECT_FIRST_INSTANCE, consume the offset during
// compaction, then zero it for the draw. Rust binds the matching vertex slice.
@compute @workgroup_size(64)
fn local_instances(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x < arrayLength(&draws) {
        draws[gid.x].offset = 0u;
    }
}
