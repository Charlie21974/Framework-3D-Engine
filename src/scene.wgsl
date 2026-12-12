struct Frame {
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    light_view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    sun: vec4<f32>,
    shadow_options: vec4<f32>,
    atmosphere: vec4<f32>,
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
};

struct Surface {
    @builtin(position) clip: vec4<f32>,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) @interpolate(flat) roughness_selected: vec2<f32>,
    @location(4) uv: vec2<f32>,
};

struct Sky {
    @builtin(position) clip: vec4<f32>,
    @location(0) screen: vec2<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(2) @binding(0) var photo_sky: texture_2d<f32>;
@group(2) @binding(1) var photo_sampler: sampler;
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
    );
}

@vertex
fn shadow_vs(input: Vertex) -> @builtin(position) vec4<f32> {
    return frame.light_view_projection * world_position(input);
}

fn shadow(position: vec3<f32>, normal: vec3<f32>, cos_light: f32) -> f32 {
    if frame.shadow_options.w < 0.5 {
        return 1.0;
    }

    // Scale receiver offsets with the fitted shadow projection, including during zoom.
    let slope = sqrt(max(1.0 - cos_light * cos_light, 0.0));
    let world_texel = frame.shadow_options.x;
    let normal_offset = world_texel * mix(0.25, 1.15, slope);
    let clip = frame.light_view_projection * vec4<f32>(position + normal * normal_offset, 1.0);
    let uv = clip.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let edge = min(uv, 1.0 - uv);
    if any(edge <= vec2<f32>(0.0)) || clip.z <= 0.0 || clip.z >= 1.0 {
        return 1.0;
    }

    let dimensions = vec2<f32>(textureDimensions(shadow_map));
    let radius = max(frame.shadow_options.y, 0.0);
    let step = radius / dimensions;
    let depth_bias = world_texel * frame.shadow_options.z * mix(0.18, 0.65, slope);
    let reference = clip.z - depth_bias;
    // A separable tent gives more weight to the contact shadow under the center tap.
    var visibility = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let tap = uv + vec2<f32>(f32(x), f32(y)) * step;
            let weight = f32((2 - abs(x)) * (2 - abs(y)));
            visibility += weight * textureSampleCompareLevel(shadow_map, shadow_sampler, tap, reference);
        }
    }
    let edge_texels = edge * dimensions;
    let edge_fade = smoothstep(radius + 0.5, radius + 5.0, min(edge_texels.x, edge_texels.y));
    return mix(1.0, visibility / 16.0, edge_fade);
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
    let daylight = smoothstep(0.05, 0.8, frame.sun.y);
    return mix(vec3<f32>(1.0, 0.58, 0.29), vec3<f32>(1.0, 0.88, 0.73), daylight);
}

fn panorama(direction: vec3<f32>, mip: f32) -> vec3<f32> {
    let theta = atan2(direction.z, direction.x) + frame.atmosphere.w;
    let uv = vec2<f32>(theta / (2.0 * PI) + 0.5, acos(clamp(direction.y, -1.0, 1.0)) / PI);
    return textureSampleLevel(photo_sky, photo_sampler, uv, mip).rgb;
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

fn transmittance(distance: f32, eye_y: f32, surface_y: f32) -> f32 {
    // Integral of exponential height density along the eye-to-surface segment.
    let eye_log_density = clamp(-0.21 * (eye_y + 0.8), -9.0, 1.5);
    let surface_log_density = clamp(-0.21 * (surface_y + 0.8), -9.0, 1.5);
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
    if frame.atmosphere.z > 0.5 {
        let upper = panorama(vec3<f32>(0.0, 1.0, 0.0), 8.5);
        diffuse_sky = 0.13 + 0.55 * clamp(mix(panorama(normal, 8.0), upper, 0.55), vec3<f32>(0.0), vec3<f32>(2.0));
        specular_sky = 0.82 * clamp(panorama(direction, sky_blur * 8.0), vec3<f32>(0.0), vec3<f32>(3.0));
    }
    return diffuse * (1.0 - specular) * diffuse_sky + specular * specular_sky;
}

@fragment
fn mesh_fs(input: Surface) -> @location(0) vec4<f32> {
    let geometry_normal = normalize(input.normal);
    let normal_sample = surface_normal(input, geometry_normal);
    let normal = normal_sample.xyz;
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
    let base_reflectance = mix(vec3<f32>(0.04), base, metallic);
    let diffuse_color = (1.0 - metallic) * base;

    // Broaden sub-pixel highlights in areas where the interpolated normal changes quickly.
    let dx = dpdx(normal);
    let dy = dpdy(normal);
    let variance = min(0.20 * (dot(dx, dx) + dot(dy, dy)) + normal_sample.w, 0.16);
    let linear_roughness = roughness * roughness;
    let alpha_squared = min(linear_roughness * linear_roughness + variance, 1.0);
    let filtered_roughness = sqrt(sqrt(alpha_squared));
    if material.w >= 0.0 && texel.a < material.w {
        discard;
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
        direct = (diffuse + reflectance * distribution * visibility) * cos_light
            * sun_color() * frame.sun.w * shadow(input.position, geometry_normal, max(dot(geometry_normal, light), 0.0));
    }

    let reflected = reflect(-view, normal);
    let indirect = indirect_light(
        reflected, normal, diffuse_color, base_reflectance, cos_view, filtered_roughness,
        normal.y * 0.5 + 0.5,
    ) * occlusion;
    let edge = (1.0 - cos_view) * (1.0 - cos_view) * (1.0 - cos_view);
    let selection = input.roughness_selected.y * (0.018 + 0.17 * edge)
        * vec3<f32>(0.27, 0.96, 0.49);

    let transmission = transmittance(distance, frame.eye.y, input.position.y);
    var haze = sky_radiance(-view, 0.45);
    if frame.atmosphere.z > 0.5 {
        haze = min(panorama(-view, 7.0) * 0.50 + vec3<f32>(0.025, 0.03, 0.035), vec3<f32>(0.35));
    }
    let shaded = mix(haze, direct + indirect, transmission) + selection;
    return vec4<f32>(clamp(shaded, vec3<f32>(0.0), vec3<f32>(256.0)), 1.0);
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
