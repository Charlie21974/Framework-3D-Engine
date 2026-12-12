// Hillaire 2020 sky LUTs: transmittance, multiple scattering, sky view, and the
// diffuse sky light (spherical harmonics) plus exposure. Prefixed by frame.wgsl,
// common.wgsl and transmittance.wgsl.

@group(0) @binding(0) var<uniform> atmosphere: AtmosphereFrame;
@group(0) @binding(1) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(2) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(3) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(4) var panorama: texture_2d<f32>;
@group(0) @binding(5) var clamp_sampler: sampler;
@group(0) @binding(6) var wrap_sampler: sampler;
@group(0) @binding(7) var transmittance_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var multiscatter_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var sky_view_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var<storage, read_write> lighting: AtmosphereLighting;

struct Scattering {
    luminance: vec3<f32>,
    transmittance: vec3<f32>,
    multi: vec3<f32>,
};

fn sample_multiscatter(r: f32, mu: f32) -> vec3<f32> {
    let bottom = atmosphere.planet.x;
    let top = atmosphere.planet.y;
    let uv = vec2<f32>(mu * 0.5 + 0.5, (r - bottom) / (top - bottom));
    return textureSampleLevel(multiscatter_lut, clamp_sampler, uv, 0.0).rgb;
}

// Raymarch single scattering (plus the multiple-scattering LUT unless `isotropic`, which
// computes the multiple-scattering LUT itself with a uniform phase function).
fn integrate(origin: vec3<f32>, direction: vec3<f32>, light: vec3<f32>, steps: u32, isotropic: bool) -> Scattering {
    var result = Scattering(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(0.0));
    let bottom = atmosphere.planet.x;
    let t_bottom = ray_sphere(origin, direction, bottom);
    let t_top = ray_sphere(origin, direction, atmosphere.planet.y);
    var t_max = t_top;
    if t_bottom > 0.0 {
        t_max = t_bottom;
    }
    if t_max <= 0.0 {
        return result;
    }
    t_max = min(t_max, 9000.0);
    let cosine = dot(direction, light);
    let rayleigh_p = rayleigh_phase(cosine);
    let mie_p = mie_phase(cosine, atmosphere.mie.w);
    var t = 0.0;
    for (var index = 0u; index < steps; index++) {
        // Quadratic spacing puts more samples near the viewer.
        let fraction = (f32(index) + 1.0) / f32(steps);
        let t_next = t_max * fraction * fraction;
        let dt = t_next - t;
        let position = origin + direction * (t + 0.3 * dt);
        t = t_next;
        let r = length(position);
        let mu_light = dot(position / r, light);
        let medium = sample_medium(r - bottom);
        let sample_t = exp(-medium.extinction * dt);
        let light_t = sample_transmittance(r, mu_light) * planet_shadow(position, light);
        var source: vec3<f32>;
        if isotropic {
            source = light_t * medium.scattering / (4.0 * PI);
        } else {
            source = light_t * (medium.rayleigh * rayleigh_p + medium.mie * mie_p)
                + sample_multiscatter(r, mu_light) * medium.scattering;
        }
        let extinction = max(medium.extinction, vec3<f32>(1.0e-7));
        result.luminance += result.transmittance * (source - source * sample_t) / extinction;
        result.multi += result.transmittance * (medium.scattering - medium.scattering * sample_t) / extinction;
        result.transmittance *= sample_t;
    }
    if t_bottom > 0.0 && t_bottom <= t_max {
        let position = origin + direction * t_bottom;
        let up = normalize(position);
        let mu = dot(up, light);
        let light_t = sample_transmittance(length(position), mu) * planet_shadow(position * 1.0001, light);
        result.luminance += result.transmittance * light_t * max(mu, 0.0) * atmosphere.ground_albedo.rgb / PI;
    }
    return result;
}

@compute @workgroup_size(8, 8)
fn transmittance_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(transmittance_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let bottom = atmosphere.planet.x;
    let top = atmosphere.planet.y;
    let h = sqrt(top * top - bottom * bottom);
    let rho = h * uv.y;
    let r = sqrt(rho * rho + bottom * bottom);
    let d_min = top - r;
    let d_max = rho + h;
    let d = d_min + uv.x * (d_max - d_min);
    var mu = 1.0;
    if d > 0.0 {
        mu = clamp((h * h - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
    }
    let direction = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
    let origin = vec3<f32>(0.0, r, 0.0);
    let distance = max(ray_sphere(origin, direction, top), 0.0);
    let steps = 40u;
    let dt = distance / f32(steps);
    var depth = vec3<f32>(0.0);
    for (var index = 0u; index < steps; index++) {
        let position = origin + direction * ((f32(index) + 0.5) * dt);
        depth += sample_medium(length(position) - bottom).extinction * dt;
    }
    textureStore(transmittance_out, id.xy, vec4<f32>(exp(-depth), 1.0));
}

@compute @workgroup_size(8, 8)
fn multiscatter_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(multiscatter_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let mu = uv.x * 2.0 - 1.0;
    let bottom = atmosphere.planet.x;
    let r = clamp(bottom + uv.y * (atmosphere.planet.y - bottom), bottom + 0.01, atmosphere.planet.y - 0.01);
    let origin = vec3<f32>(0.0, r, 0.0);
    let light = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
    let count = 64u;
    var luminance = vec3<f32>(0.0);
    var multi = vec3<f32>(0.0);
    for (var index = 0u; index < count; index++) {
        let scattering = integrate(origin, fibonacci_sphere(index, count), light, 20u, true);
        luminance += scattering.luminance;
        multi += scattering.multi;
    }
    luminance /= f32(count);
    multi /= f32(count);
    // Infinite series of isotropic bounces: 1 + f + f² + ... = 1 / (1 - f).
    let psi = luminance / max(vec3<f32>(1.0) - multi, vec3<f32>(1.0e-3));
    textureStore(multiscatter_out, id.xy, vec4<f32>(psi, 1.0));
}

@compute @workgroup_size(8, 8)
fn sky_view_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(sky_view_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let r = camera_radius();
    let direction = sky_view_direction(r, uv);
    let origin = vec3<f32>(0.0, r, 0.0);
    var luminance = vec3<f32>(0.0);
    if any(atmosphere.sun_illuminance.rgb > vec3<f32>(0.0)) && atmosphere.sun.y > -0.35 {
        luminance += integrate(origin, direction, atmosphere.sun.xyz, 32u, false).luminance
            * atmosphere.sun_illuminance.rgb;
    }
    if any(atmosphere.moon_illuminance.rgb > vec3<f32>(0.0)) && atmosphere.moon.y > -0.35 {
        luminance += integrate(origin, direction, atmosphere.moon.xyz, 32u, false).luminance
            * atmosphere.moon_illuminance.rgb;
    }
    textureStore(sky_view_out, id.xy, vec4<f32>(luminance, 1.0));
}

var<workgroup> partial: array<array<vec3<f32>, 9>, 64>;

fn sky_radiance(direction: vec3<f32>) -> vec3<f32> {
    if atmosphere.hdri.x > 0.5 {
        if atmosphere.hdri.w < 0.5 {
            return vec3<f32>(0.0);
        }
        return textureSampleLevel(panorama, wrap_sampler, panorama_uv(direction), 4.0).rgb;
    }
    let uv = sky_view_uv(camera_radius(), direction);
    return textureSampleLevel(sky_view_lut, wrap_sampler, uv, 0.0).rgb;
}

// Projects the sky onto order-2 SH (cosine convolved, divided by pi) and sets exposure.
@compute @workgroup_size(64)
fn lighting_main(@builtin(local_invocation_index) thread: u32) {
    let per_thread = 16u;
    let count = 64u * per_thread;
    var sum: array<vec3<f32>, 9>;
    for (var k = 0u; k < 9u; k++) {
        sum[k] = vec3<f32>(0.0);
    }
    for (var s = 0u; s < per_thread; s++) {
        let direction = fibonacci_sphere(thread * per_thread + s, count);
        let radiance = sky_radiance(direction);
        var basis = sh_basis(direction);
        for (var k = 0u; k < 9u; k++) {
            sum[k] += radiance * basis[k];
        }
    }
    partial[thread] = sum;
    workgroupBarrier();
    if thread != 0u {
        return;
    }
    var total: array<vec3<f32>, 9>;
    for (var k = 0u; k < 9u; k++) {
        total[k] = vec3<f32>(0.0);
    }
    for (var t = 0u; t < 64u; t++) {
        for (var k = 0u; k < 9u; k++) {
            total[k] += partial[t][k];
        }
    }
    // Monte Carlo weight 4π/N, then the cosine lobe (π, 2π/3, π/4) divided by π.
    let weight = 4.0 * PI / f32(count);
    var band = array<f32, 9>(1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25);
    for (var k = 0u; k < 9u; k++) {
        lighting.sh[k] = vec4<f32>(total[k] * weight * band[k], 0.0);
    }
    var up_basis = sh_basis(vec3<f32>(0.0, 1.0, 0.0));
    var up = vec3<f32>(0.0);
    for (var k = 0u; k < 9u; k++) {
        up += total[k] * weight * band[k] * up_basis[k];
    }
    let sky = PI * luminance(max(up, vec3<f32>(0.0)));
    let direct = luminance(atmosphere.light_radiance.rgb) * max(atmosphere.light.y, 0.0);
    var exposure = atmosphere.hdri.z;
    if atmosphere.hdri.x < 0.5 {
        // Partial adaptation: noon sits at the exposure scale, dusk and night are lifted
        // but stay darker than day.
        let adapted = min(pow(max(sky + direct, 1.0e-6), -0.8), 60.0);
        exposure = atmosphere.ground_albedo.w * adapted;
    }
    lighting.exposure = vec4<f32>(exposure, sky, direct, 0.0);
}
