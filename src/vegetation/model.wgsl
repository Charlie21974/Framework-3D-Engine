// Shared between the forward and cascade passes.
struct ModelVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) root_scale: vec4<f32>,
    @location(4) rotation_bend: vec4<f32>,
    @location(5) tint_height: vec4<f32>,
};

@group(3) @binding(5) var albedo_map: texture_2d<f32>;
@group(3) @binding(6) var normal_map: texture_2d<f32>;
@group(3) @binding(7) var arm_map: texture_2d<f32>;
@group(3) @binding(8) var leaf_sampler: sampler;
@group(3) @binding(9) var<uniform> cutoff: f32;

fn rotate_plant(p: vec3<f32>, cs: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(p.x * cs.x - p.z * cs.y, p.y, p.x * cs.y + p.z * cs.x);
}

fn model_position(v: ModelVertex) -> vec3<f32> {
    let lever = clamp(v.position.y / v.tint_height.w, 0.0, 1.0);
    let offset = v.rotation_bend.zw * lever * lever;
    let drop = 0.5 * dot(offset, offset) / max(v.position.y * v.root_scale.w, 0.1);
    return v.root_scale.xyz + rotate_plant(v.position, v.rotation_bend.xy) * v.root_scale.w
        + vec3<f32>(offset.x, -drop, offset.y);
}
