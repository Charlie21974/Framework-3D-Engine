// Shared vegetation uniforms and terrain lookups. Mirrors `Uniform` in `vegetation/gpu.rs`.
// The including shader declares `veg` and `heightmap`.

struct Interactor {
    // xyz start, w radius.
    start: vec4<f32>,
    // xyz end, w strength.
    end: vec4<f32>,
};

struct ScatterLayer {
    // Tile grid origin xz, tile size, tiles along x.
    tile: vec4<f32>,
    // Scale min, scale max, instances per full tile, kind.
    shape: vec4<f32>,
    // Linear rgb, seed.
    color: vec4<f32>,
    // Stiffness, near, far, unused.
    lod: vec4<f32>,
};

struct Vegetation {
    // Heightfield origin xz and sample spacing xz.
    terrain: vec4<f32>,
    // Sample counts xz and world size xz.
    terrain_size: vec4<f32>,
    wind: vec4<f32>,
    // Turbulence, time, time of the previous frame (motion vectors), unused.
    wind_ext: vec4<f32>,
    // Tile grid origin xz, tile size, tiles along x.
    grass_tile: vec4<f32>,
    // Height min, height max, width, stiffness.
    grass_shape: vec4<f32>,
    // Blades per full tile, near, far, lean.
    grass_lod: vec4<f32>,
    // Linear rgb root color, dry amount.
    grass_base: vec4<f32>,
    // Linear rgb tip color, seed.
    grass_tip: vec4<f32>,
    // Linear rgb dry color, unused.
    grass_dry: vec4<f32>,
    // Interaction window origin xz, texel size, enabled.
    field: vec4<f32>,
    // Scroll offset xy in texels, spring omega, delta seconds.
    field_ext: vec4<f32>,
    // Interactor count, field resolution, unused, unused.
    counts: vec4<f32>,
    // Camera position and model shadow distance.
    eye: vec4<f32>,
    interactors: array<Interactor, 16>,
    scatter: array<ScatterLayer, 3>,
};

// Bilinear heightfield lookup clamped to the edges; matches `Heightfield::height`.
fn terrain_height(p: vec2<f32>) -> f32 {
    let size = vec2<i32>(veg.terrain_size.xy);
    let g = clamp((p - veg.terrain.xy) / veg.terrain.zw, vec2<f32>(0.0), vec2<f32>(size - 1));
    let cell = min(vec2<i32>(floor(g)), size - 2);
    let f = g - vec2<f32>(cell);
    let a = textureLoad(heightmap, cell, 0).r;
    let b = textureLoad(heightmap, cell + vec2<i32>(1, 0), 0).r;
    let c = textureLoad(heightmap, cell + vec2<i32>(0, 1), 0).r;
    let d = textureLoad(heightmap, cell + vec2<i32>(1, 1), 0).r;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Mirrors `Interactor::push` in `vegetation/mod.rs`.
fn interactor_push(interactor: Interactor, point: vec3<f32>) -> vec2<f32> {
    let reach = 0.3;
    let axis = interactor.end.xyz - interactor.start.xyz;
    let length_squared = dot(axis, axis);
    var t = 0.0;
    if length_squared > 1.0e-8 {
        t = clamp(dot(point - interactor.start.xyz, axis) / length_squared, 0.0, 1.0);
    }
    let offset = point - (interactor.start.xyz + axis * t);
    let amount = clamp((interactor.start.w + reach - length(offset)) / reach, 0.0, 1.0)
        * clamp(interactor.end.w, 0.0, 1.0);
    var direction = vec2<f32>(1.0, 0.0);
    if dot(offset.xz, offset.xz) > 1.0e-8 {
        direction = normalize(offset.xz);
    }
    return direction * amount;
}
