// Uniform and storage layouts shared by the atmosphere shaders and scene shading.
// Every name is prefixed so this can be concatenated into other shaders.

struct AtmosphereFrame {
    inverse_view_projection: mat4x4<f32>,
    previous_view_projection: mat4x4<f32>,
    // World to celestial (equatorial) rotation for the star field, in the upper 3x3.
    celestial: mat4x4<f32>,
    // World-space camera position in metres. w: camera altitude in km for the sky.
    eye: vec4<f32>,
    // Direction toward the sun. w: cosine of its angular radius.
    sun: vec4<f32>,
    // Illuminance at the top of the atmosphere (1 = the sun). w: 1 when the sky is procedural.
    sun_illuminance: vec4<f32>,
    // Direction toward the moon. w: lit fraction.
    moon: vec4<f32>,
    // Moon illuminance at the top of the atmosphere. w: cosine of its angular radius.
    moon_illuminance: vec4<f32>,
    // Main (shadow casting) light direction. w: 1 when it is above the horizon.
    light: vec4<f32>,
    // Main light illuminance at the camera, before exposure. w: unused.
    light_radiance: vec4<f32>,
    // Main light illuminance at the top of the atmosphere. w: unused.
    light_top: vec4<f32>,
    // Rayleigh scattering per km (rgb) and scale height (km).
    rayleigh: vec4<f32>,
    // Mie scattering, Mie absorption, scale height (km), asymmetry g.
    mie: vec4<f32>,
    // Ozone absorption per km (rgb) and the tent's center altitude (km).
    ozone: vec4<f32>,
    // Bottom radius, top radius, ozone half width (km), night sky brightness.
    planet: vec4<f32>,
    // Ground albedo (rgb). w: exposure scale.
    ground_albedo: vec4<f32>,
    // Coverage 0..1, density, cloud base altitude (m), layer thickness (m).
    clouds: vec4<f32>,
    // Accumulated wind offset xz (m), wind displacement this frame xz (m).
    cloud_motion: vec4<f32>,
    // Cloud shadow map centre xz (m), its extent (m), 1 when clouds are enabled.
    cloud_shadow_map: vec4<f32>,
    // Fog density per metre, fog height falloff per metre, history weight, frame index.
    fog: vec4<f32>,
    // Mode (0 procedural, 1 HDRI), panorama rotation (rad), panorama intensity, panorama ready.
    hdri: vec4<f32>,
    // Cloud target width and height, 1 when clouds are drawn, unused.
    size: vec4<f32>,
};

struct AtmosphereLighting {
    // Diffuse sky light as order-2 spherical harmonics, already convolved with the cosine
    // lobe and divided by pi: a white Lambertian surface reflects eval_sh(normal).
    sh: array<vec4<f32>, 9>,
    // x: exposure, y: horizontal sky illuminance (luminance), z: unused, w: unused.
    exposure: vec4<f32>,
};
