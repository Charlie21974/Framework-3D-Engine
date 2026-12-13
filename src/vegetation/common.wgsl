fn terrain_mask(p: vec2<f32>) -> vec4<f32> {
    let uv = ((p - veg.terrain.xy) / veg.terrain.zw + 0.5) / veg.terrain_size.xy;
    return textureSampleLevel(mask_map, veg_sampler, uv, 0.0);
}

fn inside_terrain(p: vec2<f32>) -> bool {
    let local = p - veg.terrain.xy;
    return all(local >= vec2<f32>(0.0)) && all(local <= veg.terrain_size.zw);
}

// Tip offset from the interaction field, as a fraction of plant height.
fn field_offset(p: vec2<f32>) -> vec2<f32> {
    if veg.field.w < 0.5 {
        return vec2<f32>(0.0);
    }
    let uv = (p - veg.field.xy) / (veg.field.z * veg.counts.y);
    if any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return vec2<f32>(0.0);
    }
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return textureSampleLevel(field_map, veg_sampler, uv, 0.0).xy * smoothstep(0.0, 0.05, edge);
}

// Mirrors `keep` and `widen` in `vegetation/mod.rs`.
fn keep_fraction(distance: f32, near: f32, far: f32) -> f32 {
    let n = max(near, 0.1);
    let falloff = pow(n / max(distance, n), 1.5);
    return falloff * (1.0 - smoothstep(far * 0.75, far, distance));
}

fn widen(distance: f32, near: f32) -> f32 {
    let n = max(near, 0.1);
    return min(pow(max(distance, n) / n, 0.75), 3.0);
}

struct Random {
    state: u32,
};

fn next_unit(random: ptr<function, Random>) -> f32 {
    (*random).state = noise_hash((*random).state + 0x9e3779b9u);
    return noise_unit((*random).state);
}

// Instance presence after distance thinning and the density mask; 0 means hidden.
fn presence(index: u32, per_tile: f32, distance: f32, near: f32, far: f32, mask: f32, threshold: f32) -> f32 {
    let kept = keep_fraction(distance, near, far);
    if kept <= 0.0 {
        return 0.0;
    }
    let fraction = (f32(index) + 0.5) / per_tile;
    let thinning = 1.0 - smoothstep(kept * 0.8, kept, fraction);
    let masked = smoothstep(threshold, threshold + 0.12, mask);
    return thinning * masked;
}


struct Placement {
    root: vec3<f32>,
    scale: f32,
    yaw: f32,
    tint: f32,
    seed: u32,
};

fn scatter_placement(instance: u32, layer: u32) -> Placement {
    let tile = instance >> 16u;
    let index = instance & 0xffffu;
    let settings = veg.scatter[layer];
    let tiles_x = max(u32(settings.tile.w), 1u);
    let cell = vec2<f32>(f32(tile % tiles_x), f32(tile / tiles_x));
    let seed = u32(settings.color.w);
    let instance_seed = noise_hash(tile * 0x9e3779b1u ^ noise_hash(index ^ seed));
    var random = Random(instance_seed);
    let root_xz = settings.tile.xy + (cell + vec2<f32>(next_unit(&random), next_unit(&random))) * settings.tile.z;
    if !inside_terrain(root_xz) {
        return Placement();
    }
    let root = vec3<f32>(root_xz.x, terrain_height(root_xz) - 0.02, root_xz.y);
    let eye_distance = length(veg.eye.xyz - root);
    let mask = terrain_mask(root_xz)[layer + 1u];
    let threshold = next_unit(&random) * 0.88;
    let alive = presence(index, settings.shape.z, eye_distance, settings.lod.y, settings.lod.z, mask, threshold);
    if alive <= 0.02 {
        return Placement();
    }
    let scale = mix(settings.shape.x, settings.shape.y, next_unit(&random)) * mix(0.6, 1.0, mask)
        * mix(0.3, 1.0, alive);
    let yaw = next_unit(&random) * TAU;
    let tint = mix(0.8, 1.15, next_unit(&random));
    return Placement(root, scale, yaw, tint, instance_seed);
}

struct Blade {
    root:vec3f,
    alive:f32,
    mask:f32,
    eye_distance:f32,
    seed:u32,
    padding:u32,
}

// Resume the exact random sequence in the vertex shader after thinning.
fn grass_placement(instance:u32) -> Blade {
    let tile = instance >> 16u;
    let blade = instance & 0xffffu;
    let tiles_x = max(u32(veg.grass_tile.w), 1u);
    let cell = vec2<f32>(f32(tile % tiles_x), f32(tile / tiles_x));
    var random = Random(noise_hash(tile * 0x9e3779b1u ^ noise_hash(blade ^ u32(veg.grass_tip.w))));
    let root_xz = veg.grass_tile.xy + (cell + vec2<f32>(next_unit(&random), next_unit(&random))) * veg.grass_tile.z;
    if !inside_terrain(root_xz) {
        return Blade();
    }
    let root = vec3<f32>(root_xz.x, terrain_height(root_xz), root_xz.y);
    let eye_distance = length(veg.eye.xyz - root);
    let mask = terrain_mask(root_xz).r;
    let threshold = next_unit(&random) * 0.88;
    let near = veg.grass_lod.y;
    let alive = presence(blade, veg.grass_lod.x, eye_distance, near, veg.grass_lod.z, mask, threshold);
    if alive <= 0.02 {
        return Blade();
    }

    return Blade(root, alive, mask, eye_distance, random.state, 0u);
}

// Everything about a blade that is constant along it, computed once per blade (in the
// compaction pass, or per vertex on the direct path) so vertices only evaluate the curve.
struct BladeShape {
    // Root and final width (m).
    p0: vec4f,
    // Bezier middle control point and colour variation 0..1.
    p1: vec4f,
    // Tip and dryness 0..1.
    p2: vec4f,
    // Blade facing side direction in xz, then two unused lanes.
    side: vec4f,
    // Previous frame's tip and middle control point height, for motion vectors. The middle
    // point always sits above the root.
    previous: vec4f,
}

// Lateral tip offset as a fraction of height: wind at `time`, lean and the interaction field.
fn blade_bend(root_xz: vec2<f32>, time: f32, variation: f32, phase: f32, facing: vec2<f32>,
    field: vec2<f32>) -> vec2<f32> {
    // Wind: steady bend that grows with gusts, plus a traveling sway and flutter.
    let air = wind_sample(root_xz, time, veg.wind, veg.wind_ext);
    let speed = length(air.velocity);
    let downwind = air.velocity / max(speed, 0.0001);
    let stiffness = veg.grass_shape.w * mix(0.8, 1.25, variation);
    let calm = min(speed / 3.0, 1.0);
    let steady = (1.0 - exp(-speed * 0.11 / stiffness)) * (0.5 + 0.5 * air.gust);
    let sway = sin(time * (2.1 + 1.3 * phase) + phase * 6.28318531 + dot(root_xz, downwind) * 0.8)
        * (0.08 + 0.22 * air.gust) * calm / stiffness;
    var bend = downwind * (0.8 * steady + sway)
        + vec2<f32>(-downwind.y, downwind.x) * air.flutter * 0.1 * calm;
    bend += facing * veg.grass_lod.w * (0.25 + 0.75 * phase);
    bend += field * 1.25;
    let lateral_fraction = length(bend);
    if lateral_fraction > 0.97 {
        bend *= 0.97 / lateral_fraction;
    }
    return bend;
}

// Quadratic Bezier with preserved length (Jahrmann and Wimmer 2017). Returns the tip and the
// middle control point height.
fn blade_curve(p0: vec3<f32>, bend: vec2<f32>, height: f32) -> vec4<f32> {
    var p2 = p0 + vec3<f32>(bend.x * height, height * sqrt(max(1.0 - dot(bend, bend), 0.0)), bend.y * height);
    let lateral = length(p2.xz - p0.xz) / height;
    var p1 = p0 + vec3<f32>(0.0, height * max(1.0 - lateral, 0.05 * max(lateral, 1.0)), 0.0);
    let chord = distance(p0, p2);
    let polygon = distance(p0, p1) + distance(p1, p2);
    let ratio = height / max((2.0 * chord + polygon) / 3.0, 0.0001);
    p1 = p0 + (p1 - p0) * ratio;
    p2 = p1 + (p2 - p1) * ratio;
    return vec4<f32>(p2, p1.y);
}

fn blade_shape(placement: Blade) -> BladeShape {
    let root = placement.root;
    let root_xz = root.xz;
    let mask = placement.mask;
    let alive = placement.alive;
    var random = Random(placement.seed);
    let size_random = next_unit(&random);
    let height = mix(veg.grass_shape.x, veg.grass_shape.y, size_random * size_random)
        * mix(0.55, 1.0, mask) * mix(0.35, 1.0, alive);
    let width = veg.grass_shape.z * mix(0.7, 1.3, next_unit(&random))
        * widen(placement.eye_distance, veg.grass_lod.y) * mix(0.4, 1.0, alive);
    let angle = next_unit(&random) * 6.28318531;
    let facing = vec2<f32>(cos(angle), sin(angle));
    let variation = next_unit(&random);
    let phase = next_unit(&random);

    let field = field_offset(root_xz);
    let p0 = root;
    let curve = blade_curve(p0, blade_bend(root_xz, veg.wind_ext.y, variation, phase, facing, field), height);
    // The interaction field has no history here, so only wind contributes blade motion.
    var previous = curve;
    if veg.wind_ext.z != veg.wind_ext.y {
        previous = blade_curve(p0, blade_bend(root_xz, veg.wind_ext.z, variation, phase, facing, field), height);
    }
    let p1 = vec3<f32>(p0.x, curve.w, p0.z);
    let p2 = curve.xyz;

    let dry_patch = smoothstep(0.55, 0.78, value_noise(root_xz / 7.0, 0x6d2b79f5u));
    let dryness = clamp((dry_patch + max(phase - 0.85, 0.0) * 3.0) * veg.grass_base.w, 0.0, 1.0);
    return BladeShape(vec4f(p0, width), vec4f(p1, variation), vec4f(p2, dryness),
        vec4f(-facing.y, facing.x, 0.0, 0.0), previous);
}
