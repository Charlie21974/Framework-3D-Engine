// The atmosphere bind group used by the sky draw and by scene shading.
// ATMOSPHERE_GROUP is replaced with the group index when the shader is built.

@group(ATMOSPHERE_GROUP) @binding(0) var<uniform> atmosphere: AtmosphereFrame;
@group(ATMOSPHERE_GROUP) @binding(1) var<storage, read> sky_lighting: AtmosphereLighting;
@group(ATMOSPHERE_GROUP) @binding(2) var sky_view_lut: texture_2d<f32>;
@group(ATMOSPHERE_GROUP) @binding(3) var transmittance_lut: texture_2d<f32>;
@group(ATMOSPHERE_GROUP) @binding(4) var cloud_layer: texture_2d<f32>;
@group(ATMOSPHERE_GROUP) @binding(5) var cloud_shadow_texture: texture_2d<f32>;
@group(ATMOSPHERE_GROUP) @binding(6) var sky_panorama: texture_2d<f32>;
@group(ATMOSPHERE_GROUP) @binding(7) var wrap_sampler: sampler;
@group(ATMOSPHERE_GROUP) @binding(8) var clamp_sampler: sampler;
