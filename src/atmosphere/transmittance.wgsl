// Transmittance LUT lookups. Needs `transmittance_lut` and `clamp_sampler` bindings.

fn sample_transmittance(r: f32, mu: f32) -> vec3<f32> {
    return textureSampleLevel(transmittance_lut, clamp_sampler, transmittance_uv(r, mu), 0.0).rgb;
}

// Soft planet shadow for a light seen from `position` (km, planet centred).
fn planet_shadow(position: vec3<f32>, direction: vec3<f32>) -> f32 {
    let r = length(position);
    let mu = dot(position / r, direction);
    let ratio = atmosphere.planet.x / r;
    let horizon = -sqrt(max(1.0 - ratio * ratio, 0.0));
    return smoothstep(horizon - 0.006, horizon + 0.006, mu);
}

// Light from a body reaching a point: atmosphere transmittance and planet shadow.
fn light_transmittance(position: vec3<f32>, direction: vec3<f32>) -> vec3<f32> {
    let r = length(position);
    let mu = dot(position / r, direction);
    return sample_transmittance(r, mu) * planet_shadow(position, direction);
}
