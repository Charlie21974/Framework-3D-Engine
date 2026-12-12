// Scene shading helpers. Prefixed by frame.wgsl and scene_bindings.wgsl; every name here
// starts with `atmosphere_` so it can be concatenated into scene.wgsl.
// All returned light is already multiplied by the sky's exposure.

const ATMOSPHERE_PI: f32 = 3.14159265;

fn atmosphere_exposure() -> f32 {
    return sky_lighting.exposure.x;
}

// Direction toward the main (shadow casting) light: the sun, or the moon at night.
fn atmosphere_light_direction() -> vec3<f32> {
    return atmosphere.light.xyz;
}

// 1 in open sky, lower under clouds.
fn atmosphere_cloud_shadow(position: vec3<f32>) -> f32 {
    if atmosphere.cloud_shadow_map.w < 0.5 {
        return 1.0;
    }
    let uv = (position.xz - atmosphere.cloud_shadow_map.xy) / atmosphere.cloud_shadow_map.z + 0.5;
    return textureSampleLevel(cloud_shadow_texture, clamp_sampler, uv, 0.0).r;
}

// Illuminance of the main light at a surface point, including cloud shadows.
fn atmosphere_light(position: vec3<f32>) -> vec3<f32> {
    return atmosphere.light_radiance.rgb * atmosphere.light.w * atmosphere_exposure()
        * atmosphere_cloud_shadow(position);
}

fn atmosphere_overcast(color: vec3<f32>) -> vec3<f32> {
    let amount = 0.6 * atmosphere.clouds.x * atmosphere.size.z;
    let grey = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(color, vec3<f32>(grey), amount);
}

fn atmosphere_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    let c = sky_lighting.sh;
    let result = c[0].rgb * 0.282095
        + c[1].rgb * (0.488603 * y)
        + c[2].rgb * (0.488603 * z)
        + c[3].rgb * (0.488603 * x)
        + c[4].rgb * (1.092548 * x * y)
        + c[5].rgb * (1.092548 * y * z)
        + c[6].rgb * (0.315392 * (3.0 * z * z - 1.0))
        + c[7].rgb * (1.092548 * x * z)
        + c[8].rgb * (0.546274 * (x * x - y * y));
    return max(result, vec3<f32>(0.0));
}

// Light a white Lambertian surface with this normal reflects from the sky.
fn atmosphere_diffuse(normal: vec3<f32>) -> vec3<f32> {
    return atmosphere_overcast(atmosphere_sh(normal)) * atmosphere_exposure();
}

fn atmosphere_sky_view_uv(direction: vec3<f32>) -> vec2<f32> {
    let bottom = atmosphere.planet.x;
    let r = bottom + max(atmosphere.eye.w, 0.001);
    let horizon = ATMOSPHERE_PI - asin(clamp(bottom / r, -1.0, 1.0));
    let theta = acos(clamp(direction.y, -1.0, 1.0));
    var v: f32;
    if theta < horizon {
        v = (1.0 - sqrt(max(1.0 - theta / horizon, 0.0))) * 0.5;
    } else {
        v = sqrt(max((theta - horizon) / (ATMOSPHERE_PI - horizon), 0.0)) * 0.5 + 0.5;
    }
    return vec2<f32>(fract(atan2(direction.z, direction.x) / (2.0 * ATMOSPHERE_PI) + 1.0), v);
}

// Unexposed sky radiance in a direction, blurred by `blur` (0 sharp to 1 very soft).
fn atmosphere_sky(direction: vec3<f32>, blur: f32) -> vec3<f32> {
    if atmosphere.hdri.x > 0.5 {
        if atmosphere.hdri.w < 0.5 {
            return vec3<f32>(0.0);
        }
        let theta = atan2(direction.z, direction.x) + atmosphere.hdri.y;
        let uv = vec2<f32>(theta / (2.0 * ATMOSPHERE_PI) + 0.5, acos(clamp(direction.y, -1.0, 1.0)) / ATMOSPHERE_PI);
        return min(textureSampleLevel(sky_panorama, wrap_sampler, uv, blur * 8.0).rgb, vec3<f32>(8.0));
    }
    let sharp = textureSampleLevel(sky_view_lut, wrap_sampler, atmosphere_sky_view_uv(direction), 0.0).rgb;
    return mix(sharp, atmosphere_sh(direction), clamp(blur, 0.0, 1.0));
}

// Sky radiance seen in a mirror direction by a surface of this (perceptual) roughness.
fn atmosphere_specular(direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    return atmosphere_overcast(atmosphere_sky(direction, roughness * roughness)) * atmosphere_exposure();
}

// Height fog toward the sky color along the view ray, from `eye` to `position` (metres).
fn atmosphere_fog(color: vec3<f32>, position: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    let density = atmosphere.fog.x;
    if density <= 0.0 {
        return color;
    }
    let offset = position - eye;
    let distance = length(offset);
    let view = offset / max(distance, 1.0e-4);
    let falloff = max(atmosphere.fog.y, 0.0);
    let eye_density = exp(-falloff * max(eye.y, -50.0));
    let rise = falloff * offset.y;
    var average = eye_density;
    if abs(rise) > 1.0e-3 {
        average = eye_density * (1.0 - exp(-rise)) / rise;
    }
    let transmittance = exp(-density * distance * average);
    let horizon = normalize(vec3<f32>(view.x, max(view.y, 0.04), view.z));
    let fog_color = atmosphere_overcast(atmosphere_sky(horizon, 0.35)) * atmosphere_exposure();
    return mix(fog_color, color, transmittance);
}
