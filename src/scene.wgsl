// Frame uniforms. The first seven fields keep their original order and meaning so other
// pipelines may declare only that prefix. New fields are appended.
struct Frame {
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    // Cascade 0, kept for older consumers.
    light_view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    // xyz: direction toward the sun, w: intensity.
    sun: vec4<f32>,
    // x: cascade count, y: softness, z: reserved, w: shadows enabled.
    shadow_options: vec4<f32>,
    // x: fog density, y: haze, z: HDR panorama enabled, w: panorama rotation (radians).
    // Physical sky (z = -1) uses y for fog falloff and w for horizon zenith angle.
    atmosphere: vec4<f32>,
    view: mat4x4<f32>,
    cascades: array<mat4x4<f32>, 4>,
    // World-space texel size per cascade.
    cascade_texels: vec4<f32>,
    // World-space distance covered by each cascade's depth range.
    cascade_depths: vec4<f32>,
    // x: PCF taps, y: PCSS blocker taps (0 = PCF only), z: light size (tan), w: PCF radius (m).
    shadow_filter: vec4<f32>,
    // x: fade start depth, y: fade end depth, z: cascade blend band (uv), w: reserved.
    shadow_range: vec4<f32>,
    // xy: render size, zw: reciprocal size.
    screen: vec4<f32>,
    // x: screen-space lighting texture valid, y: HDRI intensity relative to the sun, z: material time in seconds,
    // w: object motion enabled (valid temporal history).
    effects: vec4<f32>,
    // rgb: sun color before intensity, w: ambient source (0 procedural, 1 HDRI, 2 sky module).
    sun_color: vec4<f32>,
    // Ambient irradiance / pi as order-2 spherical harmonics (rgb per coefficient).
    ambient_sh: array<vec4<f32>, 9>,
    cloud_shadow_map: vec4<f32>,
    // Unjittered view projection of the previous frame.
    previous_view_projection: mat4x4<f32>,
};

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) model_x: vec4<f32>,
    @location(3) model_y: vec4<f32>,
    @location(4) model_z: vec4<f32>,
    @location(5) model_w: vec4<f32>,
    @location(6) normal_x: vec3<f32>,
    @location(7) normal_y: vec3<f32>,
    @location(8) normal_z: vec3<f32>,
    @location(9) color_metallic: vec4<f32>,
    @location(10) roughness_selected: vec2<f32>,
    @location(11) uv: vec2<f32>,
    // 1 + first vec4 of the instance's record in `motion`, or 0 for a static instance.
    @location(12) motion: u32,
    @builtin(vertex_index) index: u32,
};

struct Surface {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) @interpolate(flat) roughness_selected: vec2<f32>,
    @location(4) uv: vec2<f32>,
    // Previous-frame clip position, w = 0 without object motion.
    @location(7) previous: vec4<f32>,
    // Graph local varyings
};

struct Depth {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct Sky {
    @builtin(position) clip: vec4<f32>,
    @location(0) screen: vec2<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
// Previous transforms of moving instances (render/motion.rs): per record three model rows,
// then x = bits of 1 + the first vec4 of the previous skinned vertices (two vec4 each), or 0.
@group(0) @binding(1) var<storage, read> motion: array<vec4<f32>>;
@group(1) @binding(0) var shadow_map: texture_depth_2d_array;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var shadow_points: sampler;
// r: ambient occlusion, g: sun contact shadow. Valid when frame.effects.x is set.
@group(1) @binding(3) var screen_lighting: texture_2d<f32>;
@group(2) @binding(0) var photo_sky: texture_2d<f32>;
@group(2) @binding(1) var photo_sampler: sampler;
// GGX-prefiltered panorama: mip m holds roughness m / (mips - 1).
@group(2) @binding(2) var specular_map: texture_2d<f32>;
@group(3) @binding(0) var material_sampler: sampler;
@group(3) @binding(1) var base_map: texture_2d<f32>;
@group(3) @binding(2) var normal_map: texture_2d<f32>;
@group(3) @binding(3) var metal_rough_map: texture_2d<f32>;
@group(3) @binding(4) var occlusion_map: texture_2d<f32>;
@group(3) @binding(5) var<uniform> material: vec4<f32>;

const PI: f32 = 3.14159265;

fn world_position(input: Vertex) -> vec4<f32> {
    let model = mat4x4<f32>(input.model_x, input.model_y, input.model_z, input.model_w);
    return model * vec4<f32>(input.position, 1.0);
}

// Where this vertex was last frame, in the previous camera's clip space.
fn previous_clip(input: Vertex) -> vec4<f32> {
    if input.motion == 0u || frame.effects.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let record = input.motion - 1u;
    let skin = bitcast<u32>(motion[record + 3u].x);
    var local = vec4<f32>(input.position, 1.0);
    if skin != 0u {
        local = vec4<f32>(motion[skin - 1u + 2u * input.index].xyz, 1.0);
    }
    let world = vec3<f32>(dot(motion[record], local), dot(motion[record + 1u], local),
        dot(motion[record + 2u], local));
    return frame.previous_view_projection * vec4<f32>(world, 1.0);
}

// Object motion in render pixels (previous minus current, +Y down) for the velocity target.
// Both points use the previous camera, so the TAA motion pass can add camera motion.
fn object_motion(previous: vec4<f32>, position: vec3<f32>) -> vec2<f32> {
    if previous.w <= 1.0e-6 {
        return vec2<f32>(0.0);
    }
    let current = frame.previous_view_projection * vec4<f32>(position, 1.0);
    if current.w <= 1.0e-6 {
        return vec2<f32>(0.0);
    }
    let delta = (previous.xy / previous.w - current.xy / current.w) * vec2<f32>(0.5, -0.5);
    return clamp(delta * frame.screen.xy, vec2<f32>(-16000.0), vec2<f32>(16000.0));
}

@vertex
fn mesh_vs(input: Vertex) -> Surface {
    let world = world_position(input);
    let normal_matrix = mat3x3<f32>(input.normal_x, input.normal_y, input.normal_z);
    return Surface(
        frame.view_projection * world,
        world.xyz,
        normal_matrix * input.normal,
        input.color_metallic,
        input.roughness_selected,
        input.uv,
        previous_clip(input),
        // Graph local values
    );
}

// Depth prepass. Position math matches mesh_vs exactly so the forward pass can test equal.
@vertex
fn depth_vs(input: Vertex) -> Depth {
    return Depth(frame.view_projection * world_position(input), input.uv);
}

@fragment
fn depth_alpha_fs(input: Depth) {
    let alpha = textureSampleLevel(base_map, material_sampler, input.uv, 0.0).a;
    if material.x > 0.5 && material.w >= 0.0 && alpha < material.w {
        discard;
    }
}

fn interleaved_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn vogel(index: u32, count: u32, rotation: f32) -> vec2<f32> {
    let radius = sqrt((f32(index) + 0.5) / f32(count));
    let angle = f32(index) * 2.39996323 + rotation;
    return radius * vec2<f32>(cos(angle), sin(angle));
}

fn cascade_visibility(
    layer: u32,
    position: vec3<f32>,
    normal: vec3<f32>,
    sin_light: f32,
    tan_light: f32,
    rotation: f32,
) -> f32 {
    let texel = frame.cascade_texels[layer];
    let depth_range = frame.cascade_depths[layer];
    let uv_per_metre = 1.0 / (texel * f32(textureDimensions(shadow_map).x));
    // Normal offset grows with the texel footprint and the grazing angle.
    let receiver = position + normal * texel * (0.6 + 1.6 * sin_light);
    let clip = frame.cascades[layer] * vec4<f32>(receiver, 1.0);
    let uv = clip.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let slope = min(tan_light, 4.0);
    let layer_index = i32(layer);

    var radius = max(frame.shadow_filter.w, texel);
    let blocker_taps = u32(frame.shadow_filter.y);
    if blocker_taps > 0u {
        // PCSS: average the occluders, then widen the filter with their distance.
        let search = max(frame.shadow_filter.z * 8.0, texel * 3.0);
        let search_bias = texel * (0.5 + slope) / depth_range;
        var sum = 0.0;
        var count = 0.0;
        for (var i = 0u; i < blocker_taps; i++) {
            let tap = uv + vogel(i, blocker_taps, rotation + 1.7) * search * uv_per_metre;
            let depths = textureGather(shadow_map, shadow_points, tap, layer_index);
            let blockers = vec4<f32>(depths < vec4<f32>(clip.z - search_bias));
            sum += dot(depths, blockers);
            count += dot(blockers, vec4<f32>(1.0));
        }
        if count < 0.5 {
            return 1.0;
        }
        let distance = max(clip.z - sum / count, 0.0) * depth_range;
        radius = clamp(distance * frame.shadow_filter.z, texel, search);
    }

    let bias = (texel * (0.35 + 0.8 * slope) + radius * slope * 0.45) / depth_range;
    let taps = max(u32(frame.shadow_filter.x), 1u);
    var visibility = 0.0;
    for (var i = 0u; i < taps; i++) {
        let tap = uv + vogel(i, taps, rotation) * radius * uv_per_metre;
        visibility += textureSampleCompareLevel(shadow_map, shadow_sampler, tap, layer_index, clip.z - bias);
    }
    return visibility / f32(taps);
}

fn sun_shadow(position: vec3<f32>, normal: vec3<f32>, cos_light: f32, pixel: vec2<f32>) -> f32 {
    if frame.shadow_options.w < 0.5 {
        return 1.0;
    }
    let depth = -(frame.view * vec4<f32>(position, 1.0)).z;
    let fade = 1.0 - smoothstep(frame.shadow_range.x, frame.shadow_range.y, depth);
    if fade <= 0.0 {
        return 1.0;
    }
    let sin_light = sqrt(max(1.0 - cos_light * cos_light, 0.0));
    let tan_light = sin_light / max(cos_light, 0.05);
    let rotation = interleaved_noise(pixel) * 2.0 * PI;
    let count = u32(frame.shadow_options.x);
    let margin = 0.02;
    let band = frame.shadow_range.z;
    for (var layer = 0u; layer < count; layer++) {
        let clip = frame.cascades[layer] * vec4<f32>(position, 1.0);
        let uv = clip.xy * vec2<f32>(0.5, -0.5) + 0.5;
        let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
        if edge > margin && clip.z < 1.0 {
            var visibility = cascade_visibility(layer, position, normal, sin_light, tan_light, rotation);
            if edge < margin + band && layer + 1u < count {
                let next = cascade_visibility(layer + 1u, position, normal, sin_light, tan_light, rotation);
                visibility = mix(next, visibility, smoothstep(margin, margin + band, edge));
            }
            return mix(1.0, visibility, fade);
        }
    }
    return 1.0;
}

fn srgb_to_linear(srgb: vec3<f32>) -> vec3<f32> {
    return select(
        srgb / 12.92,
        pow((srgb + 0.055) / 1.055, vec3<f32>(2.4)),
        srgb > vec3<f32>(0.04045),
    );
}

fn fifth_power(x: f32) -> f32 {
    let square = x * x;
    return square * square * x;
}

fn fresnel(cos_angle: f32, base_reflectance: vec3<f32>) -> vec3<f32> {
    return base_reflectance + (1.0 - base_reflectance) * fifth_power(1.0 - cos_angle);
}

fn sun_color() -> vec3<f32> {
    return frame.sun_color.rgb;
}

// Panorama lookups rotate the direction into the image's frame.
fn panorama_uv(direction: vec3<f32>) -> vec2<f32> {
    let theta = atan2(direction.z, direction.x) + frame.atmosphere.w;
    return vec2<f32>(theta / (2.0 * PI) + 0.5, acos(clamp(direction.y, -1.0, 1.0)) / PI);
}

fn panorama(direction: vec3<f32>, mip: f32) -> vec3<f32> {
    return textureSampleLevel(photo_sky, photo_sampler, panorama_uv(direction), mip).rgb;
}

fn prefiltered_specular(direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    let levels = f32(textureNumLevels(specular_map) - 1u);
    return textureSampleLevel(specular_map, photo_sampler, panorama_uv(direction), roughness * levels).rgb;
}

fn ambient_sh(direction: vec3<f32>) -> vec3<f32> {
    // Coefficients are already convolved with the clamped cosine and divided by pi.
    var d = direction;
    if frame.sun_color.w > 0.5 && frame.sun_color.w < 1.5 {
        let angle = frame.atmosphere.w;
        d = vec3<f32>(
            direction.x * cos(angle) - direction.z * sin(angle),
            direction.y,
            direction.x * sin(angle) + direction.z * cos(angle),
        );
    }
    let sh = frame.ambient_sh;
    let result = sh[0].rgb * 0.282095
        + sh[1].rgb * (0.488603 * d.y) + sh[2].rgb * (0.488603 * d.z) + sh[3].rgb * (0.488603 * d.x)
        + sh[4].rgb * (1.092548 * d.x * d.y) + sh[5].rgb * (1.092548 * d.y * d.z)
        + sh[6].rgb * (0.315392 * (3.0 * d.z * d.z - 1.0))
        + sh[7].rgb * (1.092548 * d.x * d.z) + sh[8].rgb * (0.546274 * (d.x * d.x - d.y * d.y));
    return max(result, vec3<f32>(0.0));
}

fn surface_normal(input: Surface, geometry_normal: vec3<f32>) -> vec4<f32> {
    if material.y <= 0.0 {
        return vec4<f32>(geometry_normal, 0.0);
    }
    let dx = dpdx(input.position);
    let dy = dpdy(input.position);
    let uvx = dpdx(input.uv);
    let uvy = dpdy(input.uv);
    let perpendicular_x = cross(dy, geometry_normal);
    let perpendicular_y = cross(geometry_normal, dx);
    let tangent = perpendicular_x * uvx.x + perpendicular_y * uvy.x;
    let bitangent = perpendicular_x * uvx.y + perpendicular_y * uvy.y;
    let scale = inverseSqrt(max(max(dot(tangent, tangent), dot(bitangent, bitangent)), 1.0e-12));
    let sample = textureSample(normal_map, material_sampler, input.uv).xyz * 2.0 - 1.0;
    let normal = normalize(geometry_normal * max(0.10, sample.z)
        + (tangent * sample.x + bitangent * sample.y) * scale * material.y);
    // Length lost when averaging normals in a mip represents unresolved surface variation.
    let variance = max(1.0 - dot(sample, sample), 0.0) * min(material.y, 1.0) * 0.20;
    return vec4<f32>(normal, variance);
}

struct ShadingSurface {
    normal_sample: vec4<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    occlusion: f32,
    emissive: vec3<f32>,
    alpha: f32,
    cutoff: f32,
};

fn fetch_surface(input: Surface, geometry_normal: vec3<f32>) -> ShadingSurface {
    let normal_sample = surface_normal(input, geometry_normal);
    var texel = vec4<f32>(1.0);
    var packed = vec4<f32>(1.0);
    var occlusion = 1.0;
    if material.x > 0.5 {
        texel = textureSample(base_map, material_sampler, input.uv);
        packed = textureSample(metal_rough_map, material_sampler, input.uv);
        occlusion = mix(1.0, textureSample(occlusion_map, material_sampler, input.uv).r, clamp(material.z, 0.0, 1.0));
    }
    let base = srgb_to_linear(input.color_metallic.rgb) * texel.rgb;
    let metallic = clamp(input.color_metallic.a * packed.b, 0.0, 1.0);
    let roughness = clamp(input.roughness_selected.x * packed.g, 0.052, 1.0);
    return ShadingSurface(normal_sample, base, metallic, roughness, occlusion,
        vec3<f32>(0.0), texel.a, material.w);
}
// End material fetch

fn sky_radiance(direction: vec3<f32>, blur: f32) -> vec3<f32> {
    let haze = clamp((frame.atmosphere.y - 1.0) / 7.0, 0.0, 1.0);
    let elevation = clamp(direction.y, -1.0, 1.0);
    let horizon = exp(-abs(elevation + 0.04) * mix(8.0, 3.1, haze) / (1.0 + 1.8 * blur));
    let cosine = clamp(dot(direction, frame.sun.xyz), -1.0, 1.0);
    let rayleigh = 0.75 * (1.0 + cosine * cosine);
    let g = mix(0.74, 0.33, blur);
    let mie_base = 1.0 + g * g - 2.0 * g * cosine;
    let mie = (1.0 - g * g) / (mie_base * sqrt(mie_base));
    let solar_gain = clamp(frame.sun.w / 3.2, 0.0, 2.5);
    let forward = sun_color() * mie * (0.002 + 0.007 * haze) * solar_gain;
    let ground = vec3<f32>(0.010, 0.019, 0.024);
    let zenith = vec3<f32>(0.022, 0.045, 0.083);
    let tint = mix(ground, zenith, smoothstep(-0.2, 0.65, elevation));
    let airlight = mix(vec3<f32>(0.027, 0.044, 0.050), vec3<f32>(0.072, 0.086, 0.080), haze);
    return tint * (0.65 + 0.35 * rayleigh) + horizon * airlight + forward;
}

// Group 2 switches from the panorama to sky-view and cloud-shadow LUTs.
fn physical_haze(direction: vec3<f32>) -> vec3<f32> {
    let ray = normalize(vec3<f32>(direction.x, max(direction.y, 0.04), direction.z));
    let theta = acos(clamp(ray.y, 0.0, 1.0));
    let uv = vec2<f32>(fract(atan2(ray.z, ray.x) / 6.2831853 + 1.0),
        (1.0 - sqrt(max(1.0 - theta / frame.atmosphere.w, 0.0))) * 0.5);
    return mix(textureSampleLevel(photo_sky, photo_sampler, uv, 0.0).rgb, ambient_sh(ray), 0.35);
}

fn cloud_visibility(position: vec3<f32>) -> f32 {
    let map = frame.cloud_shadow_map;
    if map.w < 0.5 {
        return 1.0;
    }
    let uv = (position.xz - map.xy) / map.z + 0.5;
    return textureSampleLevel(specular_map, photo_sampler, clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).r;
}

fn transmittance(distance: f32, eye_y: f32, surface_y: f32) -> f32 {
    // Integral of exponential height density along the eye-to-surface segment.
    let falloff = select(0.21, frame.atmosphere.y, frame.atmosphere.z < 0.0);
    let eye_log_density = clamp(-falloff * (eye_y + 0.8), -9.0, 1.5);
    let surface_log_density = clamp(-falloff * (surface_y + 0.8), -9.0, 1.5);
    let eye_density = exp(eye_log_density);
    let gradient = surface_log_density - eye_log_density;
    var average_density = eye_density;
    if abs(gradient) >= 0.0005 {
        average_density = (exp(surface_log_density) - eye_density) / gradient;
    }
    return exp(-max(frame.atmosphere.x, 0.0) * distance * average_density);
}

fn indirect_light(
    direction: vec3<f32>,
    normal: vec3<f32>,
    diffuse: vec3<f32>,
    reflectance: vec3<f32>,
    cos_view: f32,
    roughness: f32,
    up: f32,
    diffuse_occlusion: f32,
    specular_occlusion: f32,
) -> vec3<f32> {
    // The Lazarov/Karis split-sum fit approximates the integrated GGX lobe.
    let lobe = vec4<f32>(1.0, 0.0425, 1.04, -0.04)
        + roughness * vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let grazing = min(lobe.x * lobe.x, exp2(-9.28 * cos_view)) * lobe.x + lobe.y;
    let brdf = clamp(vec2<f32>(-1.04, 1.04) * grazing + lobe.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let single = reflectance * brdf.x + brdf.y;
    let missing = max(1.0 - brdf.x - brdf.y, 0.0);
    let average_fresnel = reflectance + (1.0 - reflectance) / 21.0;
    let multiple = single * average_fresnel * missing / max(1.0 - average_fresnel * missing, vec3<f32>(0.07));
    let specular = clamp(single + multiple, vec3<f32>(0.0), vec3<f32>(1.0));

    let sky_blur = roughness * roughness;
    var diffuse_sky = mix(vec3<f32>(0.12, 0.13, 0.15), vec3<f32>(0.48, 0.59, 0.65), up);
    let broad_sky = vec3<f32>(0.18, 0.24, 0.29);
    var specular_sky = mix(2.4 * sky_radiance(direction, sky_blur) + 0.045, broad_sky, sky_blur);
    let source = frame.sun_color.w;
    if source > 0.5 && source < 1.5 {
        diffuse_sky = ambient_sh(normal);
        specular_sky = min(prefiltered_specular(direction, roughness), vec3<f32>(16.0)) * frame.effects.y;
    } else if source >= 1.5 {
        diffuse_sky = ambient_sh(normal);
        specular_sky = mix(ambient_sh(direction) * 1.6, diffuse_sky, sky_blur);
    }
    // Scale built-in lighting relative to the default daylight sun. Keep a small
    // skylight floor at night. A sky module supplies its own absolute irradiance.
    if source < 1.5 {
        let daylight = max(frame.sun.y, 0.0) / 0.766;
        let tint = sun_color() / vec3<f32>(1.0, 0.88, 0.73);
        let gain = 0.08 + 0.92 * daylight * (frame.sun.w / 3.2) * tint;
        diffuse_sky *= gain;
        specular_sky *= gain;
    }
    return diffuse * (1.0 - specular) * diffuse_sky * diffuse_occlusion
        + specular * specular_sky * specular_occlusion;
}

fn shade_mesh(input: Surface) -> vec4<f32> {
    let geometry_normal = normalize(input.normal);
    let surface = fetch_surface(input, geometry_normal);
    let normal_sample = surface.normal_sample;
    let normal = normal_sample.xyz;
    let base = surface.base;
    let metallic = surface.metallic;
    let roughness = surface.roughness;
    let occlusion = surface.occlusion;
    let to_eye = frame.eye.xyz - input.position;
    let distance = max(length(to_eye), 0.0001);
    let view = to_eye / distance;
    let light = frame.sun.xyz;
    let half_vector = view + light;
    let halfway = half_vector * inverseSqrt(max(dot(half_vector, half_vector), 0.0000001));
    let cos_light = clamp(dot(normal, light), 0.0, 1.0);
    let cos_view = clamp(dot(normal, view), 0.0001, 1.0);
    let cos_half = clamp(dot(normal, halfway), 0.0, 1.0);
    let view_half = clamp(dot(view, halfway), 0.0, 1.0);

    let base_reflectance = mix(vec3<f32>(0.04), base, metallic);
    let diffuse_color = (1.0 - metallic) * base;

    // Broaden sub-pixel highlights in areas where the interpolated normal changes quickly.
    let dx = dpdx(normal);
    let dy = dpdy(normal);
    let variance = min(0.20 * (dot(dx, dx) + dot(dy, dy)) + normal_sample.w, 0.16);
    let linear_roughness = roughness * roughness;
    let alpha_squared = min(linear_roughness * linear_roughness + variance, 1.0);
    let filtered_roughness = sqrt(sqrt(alpha_squared));
    if surface.cutoff >= 0.0 && surface.alpha < surface.cutoff {
        discard;
    }

    var screen_ao = 1.0;
    var contact = 1.0;
    if frame.effects.x > 0.5 {
        let screen = textureLoad(screen_lighting, vec2<i32>(input.clip.xy), 0).rg;
        screen_ao = screen.r;
        contact = screen.g;
    }

    var direct = vec3<f32>(0.0);
    if cos_light > 0.0 && frame.sun.w > 0.0 {
        let reflectance = fresnel(view_half, base_reflectance);
        let half_squared = cos_half * cos_half;
        let ggx = (1.0 - half_squared) + half_squared * alpha_squared;
        let distribution = alpha_squared / max(PI * ggx * ggx, 0.00000000001);
        let vis_view = cos_light * sqrt(mix(cos_view * cos_view, 1.0, alpha_squared));
        let vis_light = cos_view * sqrt(mix(cos_light * cos_light, 1.0, alpha_squared));
        let visibility = 0.5 / max(vis_view + vis_light, 0.0001);

        // Burley diffuse models rough surfaces' retroreflection at grazing angles.
        let edge_scatter = 0.5 + 2.0 * filtered_roughness * view_half * view_half;
        let incoming = 1.0 + (edge_scatter - 1.0) * fifth_power(1.0 - cos_light);
        let outgoing = 1.0 + (edge_scatter - 1.0) * fifth_power(1.0 - cos_view);
        let diffuse = (1.0 - reflectance) * diffuse_color * (incoming * outgoing / PI);
        let shadowed = sun_shadow(
            input.position, geometry_normal, max(dot(geometry_normal, light), 0.0), input.clip.xy,
        );
        direct = (diffuse + reflectance * distribution * visibility) * cos_light
            * sun_color() * frame.sun.w * shadowed * contact * cloud_visibility(input.position);
    }

    // Lagarde & de Rousiers 2014 specular occlusion derived from ambient occlusion.
    let diffuse_occlusion = occlusion * screen_ao;
    let specular_occlusion = clamp(
        pow(cos_view + diffuse_occlusion, exp2(-16.0 * filtered_roughness - 1.0)) - 1.0 + diffuse_occlusion,
        0.0,
        1.0,
    );
    let reflected = reflect(-view, normal);
    let indirect = indirect_light(
        reflected, normal, diffuse_color, base_reflectance, cos_view, filtered_roughness,
        normal.y * 0.5 + 0.5, diffuse_occlusion, specular_occlusion,
    );
    let edge = (1.0 - cos_view) * (1.0 - cos_view) * (1.0 - cos_view);
    let selection = input.roughness_selected.y * (0.018 + 0.17 * edge)
        * vec3<f32>(0.27, 0.96, 0.49);

    let transmission = transmittance(distance, frame.eye.y, input.position.y);
    var haze = sky_radiance(-view, 0.45);
    if frame.atmosphere.z > 0.5 {
        haze = min(panorama(-view, 7.0) * 0.50 + vec3<f32>(0.025, 0.03, 0.035), vec3<f32>(0.35));
    }
    if frame.atmosphere.z < 0.0 {
        haze = physical_haze(-view);
    }
    let shaded = mix(haze, direct + indirect + surface.emissive, transmission) + selection;
    return vec4<f32>(clamp(shaded, vec3<f32>(0.0), vec3<f32>(256.0)), 1.0);
}

// Multisampled forward passes have no velocity target.
@fragment
fn mesh_fs(input: Surface) -> @location(0) vec4<f32> {
    return shade_mesh(input);
}

struct Shaded {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec2<f32>,
};

@fragment
fn mesh_motion_fs(input: Surface) -> Shaded {
    return Shaded(shade_mesh(input), object_motion(input.previous, input.position));
}

@vertex
fn sky_vs(@builtin(vertex_index) vertex: u32) -> Sky {
    let screen = array(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return Sky(vec4<f32>(screen[vertex], 1.0, 1.0), screen[vertex]);
}

@fragment
fn sky_fs(input: Sky) -> @location(0) vec4<f32> {
    let world = frame.inverse_view_projection * vec4<f32>(input.screen, 1.0, 1.0);
    let direction = normalize(world.xyz / world.w - frame.eye.xyz);
    if frame.atmosphere.z > 0.5 {
        return vec4<f32>(panorama(direction, 0.45), 1.0);
    }
    let alignment = dot(direction, frame.sun.xyz);
    let disc = smoothstep(0.99977, 0.9999, alignment);
    let sun = sun_color() * (disc * frame.sun.w * 1.65);
    return vec4<f32>(sky_radiance(direction, 0.0) + sun, 1.0);
}
