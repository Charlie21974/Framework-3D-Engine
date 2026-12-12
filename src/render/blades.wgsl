const TAU: f32 = 6.28318531;
@group(0) @binding(0) var<uniform> veg: Vegetation;
@group(0) @binding(1) var heightmap: texture_2d<f32>;
@group(0) @binding(2) var mask_map: texture_2d<f32>;
@group(0) @binding(3) var field_map: texture_2d<f32>;
@group(0) @binding(4) var veg_sampler: sampler;

struct Strip { vertices: u32, count: atomic<u32>, first: u32, instance: u32 }
@group(1) @binding(0) var<uniform> planes: array<vec4f, 6>;
@group(1) @binding(1) var<storage, read> chunks: array<vec4u>;
@group(1) @binding(2) var<storage, read_write> strips: array<Strip>;
@group(1) @binding(3) var<storage, read_write> blades: array<BladeShape>;

@compute @workgroup_size(64)
fn compact_grass(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let chunk = chunks[group.x];
    if lane >= chunk.y { return; }
    let blade = grass_placement(chunk.x + lane);
    if blade.alive <= 0.02 { return; }
    // The Bezier control polygon stays within the height plus widened half-width.
    let radius = veg.grass_shape.y * 1.1 + veg.grass_shape.z * 2.0 + 0.001;
    for (var i = 0u; i < 6u; i++) {
        if dot(planes[i], vec4f(blade.root, 1)) < -radius { return; }
    }
    let slot = chunk.w + atomicAdd(&strips[chunk.z].count, 1u);
    blades[slot] = blade_shape(blade);
}
