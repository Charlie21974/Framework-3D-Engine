// Full-screen sky: sky-view LUT, sun and moon discs, stars, clouds, or an HDRI sky_panorama.
// Prefixed by frame.wgsl, common.wgsl, scene_bindings.wgsl (group 0), transmittance.wgsl.

// Radiance of the solar disc per unit top-of-atmosphere illuminance. Lower than physical
// (about 15000) so a low sun keeps its color through tone mapping.
const SUN_DISC: f32 = 40.0;
const MOON_DISC: f32 = 2.5;

struct SkyVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vertex: u32) -> SkyVertex {
    let corners = array(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return SkyVertex(vec4<f32>(corners[vertex], 1.0, 1.0), corners[vertex]);
}

fn hash_cell(cell: vec3<f32>) -> vec4<f32> {
    var p = vec4<u32>(bitcast<vec3<u32>>(vec3<i32>(cell)), 0x9e3779b9u);
    p = p * 1664525u + 1013904223u;
    p.x += p.y * p.w;
    p.y += p.z * p.x;
    p.z += p.x * p.y;
    p.w += p.y * p.z;
    p ^= p >> vec4<u32>(16u);
    p.x += p.y * p.w;
    p.y += p.z * p.x;
    p.z += p.x * p.y;
    p.w += p.y * p.z;
    return vec4<f32>(p) / 4294967295.0;
}

fn stars(direction: vec3<f32>) -> vec3<f32> {
    let celestial = (atmosphere.celestial * vec4<f32>(direction, 0.0)).xyz;
    let scale = 180.0;
    let p = celestial * scale;
    let cell = floor(p);
    let h = hash_cell(cell);
    if h.w < 0.93 {
        return vec3<f32>(0.0);
    }
    let center = cell + 0.25 + 0.5 * h.xyz;
    let offset = p - center;
    let distance = length(offset - celestial * dot(offset, celestial));
    let brightness = pow((h.w - 0.93) / 0.07, 6.0) * 0.05 + 0.002;
    let tint = mix(vec3<f32>(0.75, 0.85, 1.0), vec3<f32>(1.0, 0.85, 0.65), h.x);
    return tint * brightness * exp(-distance * distance * 60.0);
}

@fragment
fn sky_fs(input: SkyVertex) -> @location(0) vec4<f32> {
    let direction = screen_direction(input.ndc);
    let exposure = sky_lighting.exposure.x;
    if atmosphere.hdri.x > 0.5 {
        var color = vec3<f32>(0.0);
        if atmosphere.hdri.w > 0.5 {
            color = textureSampleLevel(sky_panorama, wrap_sampler, panorama_uv(direction), 0.0).rgb;
        }
        return vec4<f32>(min(color * exposure, vec3<f32>(256.0)), 1.0);
    }
    let r = camera_radius();
    var color = textureSampleLevel(sky_view_lut, wrap_sampler, sky_view_uv(r, direction), 0.0).rgb;
    let origin = vec3<f32>(0.0, r, 0.0);
    let ground = ray_sphere(origin, direction, atmosphere.planet.x) > 0.0;
    if !ground {
        let view = sample_transmittance(r, direction.y);
        let sun_cos = dot(direction, atmosphere.sun.xyz);
        if sun_cos > atmosphere.sun.w {
            let x = sqrt(max(1.0 - sun_cos * sun_cos, 0.0) / max(1.0 - atmosphere.sun.w * atmosphere.sun.w, 1.0e-9));
            let limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - x * x, 0.0)));
            color += view * atmosphere.sun_illuminance.rgb * SUN_DISC * limb;
        }
        let moon_cos = dot(direction, atmosphere.moon.xyz);
        if moon_cos > atmosphere.moon_illuminance.w {
            // Shade the visible hemisphere of the moon by the sun's direction.
            let radius = sqrt(max(1.0 - atmosphere.moon_illuminance.w * atmosphere.moon_illuminance.w, 1.0e-9));
            let disc = (direction - atmosphere.moon.xyz * moon_cos) / radius;
            let normal = disc - atmosphere.moon.xyz * sqrt(max(1.0 - dot(disc, disc), 0.0));
            let lit = max(dot(normal, atmosphere.sun.xyz), 0.0);
            let maria = 0.8 + 0.2 * hash_cell(floor(disc * 6.0)).x;
            color += view * vec3<f32>(1.0, 0.97, 0.92) * lit * maria * MOON_DISC;
        }
        // Stars and airglow are drowned by daylight.
        let night = 1.0 - smoothstep(-0.18, 0.02, atmosphere.sun.y);
        let glow = atmosphere.planet.w * vec3<f32>(0.25, 0.4, 1.0) * 1.0e-4 * (1.0 + 2.0 * pow(1.0 - max(direction.y, 0.0), 4.0));
        color += view * night * (stars(direction) * atmosphere.planet.w + glow);
        if atmosphere.size.z > 0.5 {
            let uv = input.ndc * vec2<f32>(0.5, -0.5) + 0.5;
            let clouds = textureSampleLevel(cloud_layer, clamp_sampler, uv, 0.0);
            color = color * clouds.a + clouds.rgb;
        }
    }
    return vec4<f32>(min(color * exposure, vec3<f32>(256.0)), 1.0);
}
