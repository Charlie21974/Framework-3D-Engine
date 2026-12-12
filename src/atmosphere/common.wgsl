// Shared atmosphere declarations. Every atmosphere shader is this file followed by its own
// bindings; the bindings must declare `atmosphere: AtmosphereFrame`.
// Distances in the physical atmosphere are kilometres; the world and clouds use metres.

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;

struct Medium {
    scattering: vec3<f32>,
    extinction: vec3<f32>,
    rayleigh: vec3<f32>,
    mie: vec3<f32>,
};

fn sample_medium(altitude: f32) -> Medium {
    let h = max(altitude, 0.0);
    let rayleigh = atmosphere.rayleigh.rgb * exp(-h / atmosphere.rayleigh.w);
    let mie_density = exp(-h / atmosphere.mie.z);
    let mie_scattering = atmosphere.mie.x * mie_density;
    let mie_extinction = (atmosphere.mie.x + atmosphere.mie.y) * mie_density;
    let ozone = atmosphere.ozone.rgb * max(0.0, 1.0 - abs(h - atmosphere.ozone.w) / atmosphere.planet.z);
    return Medium(
        rayleigh + vec3<f32>(mie_scattering),
        rayleigh + vec3<f32>(mie_extinction) + ozone,
        rayleigh,
        vec3<f32>(mie_scattering),
    );
}

// Nearest non-negative distance along a ray to a sphere at the origin, or -1.
fn ray_sphere(origin: vec3<f32>, direction: vec3<f32>, radius: f32) -> f32 {
    let b = dot(origin, direction);
    let c = dot(origin, origin) - radius * radius;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return -1.0;
    }
    let root = sqrt(discriminant);
    let near = -b - root;
    let far = -b + root;
    if near >= 0.0 {
        return near;
    }
    if far >= 0.0 {
        return far;
    }
    return -1.0;
}

fn rayleigh_phase(cosine: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + cosine * cosine);
}

fn henyey_greenstein(cosine: f32, g: f32) -> f32 {
    let denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * PI * denominator * sqrt(max(denominator, 1.0e-6)));
}

// Cornette-Shanks, a better fit to Mie aerosols than plain Henyey-Greenstein.
fn mie_phase(cosine: f32, g: f32) -> f32 {
    let k = 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g);
    let denominator = 1.0 + g * g - 2.0 * g * cosine;
    return k * (1.0 + cosine * cosine) / (denominator * sqrt(max(denominator, 1.0e-6)));
}

fn transmittance_uv(r: f32, mu: f32) -> vec2<f32> {
    let bottom = atmosphere.planet.x;
    let top = atmosphere.planet.y;
    let h = sqrt(top * top - bottom * bottom);
    let rho = sqrt(max(r * r - bottom * bottom, 0.0));
    let discriminant = r * r * (mu * mu - 1.0) + top * top;
    let d = max(0.0, -r * mu + sqrt(max(discriminant, 0.0)));
    let d_min = top - r;
    let d_max = rho + h;
    return vec2<f32>((d - d_min) / (d_max - d_min), rho / h);
}

fn horizon_zenith_angle(r: f32) -> f32 {
    let bottom = atmosphere.planet.x;
    return PI - asin(clamp(bottom / max(r, bottom + 1.0e-4), -1.0, 1.0));
}

fn sky_view_uv(r: f32, direction: vec3<f32>) -> vec2<f32> {
    let horizon = horizon_zenith_angle(r);
    let theta = acos(clamp(direction.y, -1.0, 1.0));
    var v: f32;
    if theta < horizon {
        v = (1.0 - sqrt(max(1.0 - theta / horizon, 0.0))) * 0.5;
    } else {
        v = sqrt(max((theta - horizon) / (PI - horizon), 0.0)) * 0.5 + 0.5;
    }
    let u = fract(atan2(direction.z, direction.x) / TAU + 1.0);
    return vec2<f32>(u, v);
}

fn sky_view_direction(r: f32, uv: vec2<f32>) -> vec3<f32> {
    let horizon = horizon_zenith_angle(r);
    var theta: f32;
    if uv.y < 0.5 {
        let coord = 1.0 - 2.0 * uv.y;
        theta = horizon * (1.0 - coord * coord);
    } else {
        let coord = 2.0 * uv.y - 1.0;
        theta = horizon + (PI - horizon) * coord * coord;
    }
    let azimuth = uv.x * TAU;
    return vec3<f32>(sin(theta) * cos(azimuth), cos(theta), sin(theta) * sin(azimuth));
}

fn camera_radius() -> f32 {
    return atmosphere.planet.x + max(atmosphere.eye.w, 0.001);
}

// Order-2 real spherical harmonics basis.
fn sh_basis(n: vec3<f32>) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * n.y,
        0.488603 * n.z,
        0.488603 * n.x,
        1.092548 * n.x * n.y,
        1.092548 * n.y * n.z,
        0.315392 * (3.0 * n.z * n.z - 1.0),
        1.092548 * n.x * n.z,
        0.546274 * (n.x * n.x - n.y * n.y),
    );
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn screen_direction(ndc: vec2<f32>) -> vec3<f32> {
    let far = atmosphere.inverse_view_projection * vec4<f32>(ndc, 1.0, 1.0);
    let near = atmosphere.inverse_view_projection * vec4<f32>(ndc, 0.0, 1.0);
    return normalize(far.xyz / far.w - near.xyz / near.w);
}

fn fibonacci_sphere(index: u32, count: u32) -> vec3<f32> {
    let y = 1.0 - (f32(index) + 0.5) * 2.0 / f32(count);
    let radius = sqrt(max(1.0 - y * y, 0.0));
    let phi = f32(index) * 2.39996323;
    return vec3<f32>(cos(phi) * radius, y, sin(phi) * radius);
}

fn eval_sh(sh: array<vec4<f32>, 9>, n: vec3<f32>) -> vec3<f32> {
    var basis = sh_basis(n);
    var coefficients = sh;
    var result = vec3<f32>(0.0);
    for (var index = 0u; index < 9u; index++) {
        result += coefficients[index].rgb * basis[index];
    }
    return max(result, vec3<f32>(0.0));
}

fn panorama_uv(direction: vec3<f32>) -> vec2<f32> {
    let theta = atan2(direction.z, direction.x) + atmosphere.hdri.y;
    return vec2<f32>(theta / TAU + 0.5, acos(clamp(direction.y, -1.0, 1.0)) / PI);
}
