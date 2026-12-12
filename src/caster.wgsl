// Shadow casters for one cascade. The cascade matrix arrives through a dynamic offset.
struct Caster {
    view_projection: mat4x4<f32>,
};

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(2) model_x: vec4<f32>,
    @location(3) model_y: vec4<f32>,
    @location(4) model_z: vec4<f32>,
    @location(5) model_w: vec4<f32>,
    @location(11) uv: vec2<f32>,
};

struct Cast {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> caster: Caster;
@group(1) @binding(0) var material_sampler: sampler;
@group(1) @binding(1) var base_map: texture_2d<f32>;
@group(1) @binding(5) var<uniform> material: vec4<f32>;

@vertex
fn caster_vs(input: Vertex) -> Cast {
    let model = mat4x4<f32>(input.model_x, input.model_y, input.model_z, input.model_w);
    return Cast(caster.view_projection * (model * vec4<f32>(input.position, 1.0)), input.uv);
}

// Alpha-tested surfaces cast shadows only where their cutout is opaque.
@fragment
fn caster_alpha_fs(input: Cast) {
    let alpha = textureSampleLevel(base_map, material_sampler, input.uv, 0.0).a;
    if material.x > 0.5 && material.w >= 0.0 && alpha < material.w {
        discard;
    }
}
