@group(0) @binding(0) var<uniform> cascade: mat4x4<f32>;
struct Cast {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn shadow_vs(v: ModelVertex) -> Cast {
    return Cast(cascade * vec4<f32>(model_position(v), 1.0), v.uv);
}
@fragment
fn shadow_fs(v: Cast) {
    if textureSample(albedo_map, leaf_sampler, v.uv).a < cutoff { discard; }
}
