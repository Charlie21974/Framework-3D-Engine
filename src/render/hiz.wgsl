// The first level reduces 4x4 pixels including ALL MSAA samples.
// Later dispatches append ceil-halved levels to the same storage buffer.
@group(0) @binding(0) var<uniform> src: vec4u;
@group(0) @binding(1) var<storage, read_write> z: array<f32>;
@group(0) @binding(2) var depth: texture_depth_multisampled_2d;
@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) gid: vec3u) {
    let size = (src.xy + 3u) / 4u;
    if any(gid.xy >= size) { return; }
    var far = 0.0;
    for (var y = 0u; y < 4u; y++) {
        for (var x = 0u; x < 4u; x++) {
            let pixel = min(gid.xy * 4u + vec2u(x, y), src.xy - 1u);
            for (var s = 0u; s < src.w; s++) {
                far = max(far, textureLoad(depth, vec2i(pixel), i32(s)));
            }
        }
    }
    z[gid.y * size.x + gid.x] = far;
}
@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) gid: vec3u) {
    let size = (src.xy + 1u) / 2u;
    if any(gid.xy >= size) { return; }
    let a = gid.xy * 2u;
    let b = min(a + 1u, src.xy - 1u);
    let r = src.z + a.y * src.x;
    let t = src.z + b.y * src.x;
    z[src.z + src.x * src.y + gid.y * size.x + gid.x] = max(max(z[r + a.x], z[r + b.x]), max(z[t + a.x], z[t + b.x]));
}
