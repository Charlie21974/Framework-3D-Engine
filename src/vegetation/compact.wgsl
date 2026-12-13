// One invocation per candidate. CPU buckets have disjoint output ranges sized
// for the worst case, so indirect first_instance stays zero on all backends.
const TAU: f32 = 6.28318531;
@group(0) @binding(0) var<uniform> veg: Vegetation;
@group(0) @binding(1) var heightmap: texture_2d<f32>;
@group(0) @binding(2) var mask_map: texture_2d<f32>;
@group(0) @binding(3) var field_map: texture_2d<f32>;
@group(0) @binding(4) var veg_sampler: sampler;

struct Draw {
    indices: u32,
    count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    offset: u32,
    height: f32,
    shadow: u32,
};
struct Instance {
    root_scale: vec4<f32>,
    rotation_bend: vec4<f32>,
    tint_height: vec4<f32>,
    leaf_motion: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> candidates: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> draws: array<Draw>;
@group(1) @binding(2) var<storage, read_write> plants: array<Instance>;

@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&candidates) { return; }
    let item = candidates[id.x];
    let layer = item.y;
    let plant = scatter_placement(item.x, layer);
    if plant.scale == 0.0 { return; }

    let settings = veg.scatter[layer];
    let height = draws[min(item.z, item.w)].height;
    let air = wind_sample(plant.root.xz, veg.wind_ext.y, veg.wind, veg.wind_ext);
    let size = height * plant.scale;
    let offset = wind_sway(air, size + 0.15, settings.lod.x) * (1.0 + veg.wind.w * air.gust)
        + field_offset(plant.root.xz) * size * 0.9;
    // Resolve wind once per plant. The two draws reuse the same phase and amplitude.
    let speed = length(air.velocity);
    let response = speed / (speed + 3.0 * max(settings.lod.x, 0.1));
    let amplitude = min(0.035 * size, 0.045) * response * veg.wind_ext.x
        * (1.0 + veg.wind.w * air.gust);
    let phase = veg.wind_ext.y * 19.0 + plant.yaw + air.flutter * 2.0;
    let transform = Instance(vec4<f32>(plant.root, plant.scale),
        vec4<f32>(cos(plant.yaw), sin(plant.yaw), offset),
        vec4<f32>(settings.color.rgb * plant.tint, height),
        vec4<f32>(air.velocity / max(speed, 0.0001), amplitude, phase));
    // z = forward, w = shadow. A tile outside the camera can still cast.
    for (var i = 2u; i < 4u; i++) {
        let bucket = item[i];
        if bucket == 0xffffffffu { continue; }
        if i == 3u && distance(veg.eye.xyz, plant.root) > veg.eye.w { continue; }
        let slot = draws[bucket].offset + atomicAdd(&draws[bucket].count, 1u);
        plants[slot] = transform;
    }
}
