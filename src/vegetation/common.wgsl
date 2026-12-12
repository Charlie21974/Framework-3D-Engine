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
