// Shared between the forward and cascade passes.
struct ModelVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) root_scale: vec4<f32>,
    @location(4) rotation_bend: vec4<f32>,
    @location(5) tint_height: vec4<f32>,
    @location(6) leaf_motion: vec4<f32>, // downwind XZ, amplitude in metres, phase
    @location(7) previous_motion: vec4<f32>, // previous frame's bend XZ, amplitude, phase
};

@group(3) @binding(5) var albedo_map: texture_2d<f32>;
@group(3) @binding(6) var normal_map: texture_2d<f32>;
@group(3) @binding(7) var arm_map: texture_2d<f32>;
@group(3) @binding(8) var leaf_sampler: sampler;
@group(3) @binding(9) var<uniform> cutoff: f32;

fn rotate_plant(p: vec3<f32>, cs: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(p.x * cs.x - p.z * cs.y, p.y, p.x * cs.y + p.z * cs.x);
}

// `motion` is (bend XZ, flutter amplitude, flutter phase) of one frame.
fn model_position_with(v: ModelVertex, motion: vec4<f32>) -> vec3<f32> {
    let local = v.position / max(v.tint_height.w, 0.0001);
    let lever = clamp(local.y, 0.0, 1.0);
    // Nearby vertices move coherently, including duplicates at UV seams.
    let weight = smoothstep(0.0, 0.5, lever) * smoothstep(0.02, 0.35, length(local.xz));
    let phase = motion.w + dot(local, vec3<f32>(9.0, 6.0, -7.0));
    let flutter = motion.z * weight * sin(phase);
    let offset = motion.xy * lever * lever + v.leaf_motion.xy * flutter;
    let drop = 0.5 * dot(offset, offset) / max(v.position.y * v.root_scale.w, 0.1);
    return v.root_scale.xyz + rotate_plant(v.position, v.rotation_bend.xy) * v.root_scale.w
        + vec3<f32>(offset.x, 0.6 * flutter - drop, offset.y);
}

fn model_position(v: ModelVertex) -> vec3<f32> {
    return model_position_with(v, vec4<f32>(v.rotation_bend.zw, v.leaf_motion.zw));
}
