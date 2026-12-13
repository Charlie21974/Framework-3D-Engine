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
    // Previous frame: bend XZ, amplitude, phase (motion vectors).
    previous: vec4<f32>,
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
    let size = height * plant.scale;
    // Resolve wind once per plant. The two draws reuse the same phase and amplitude.
    let air = wind_sample(plant.root.xz, veg.wind_ext.y, veg.wind, veg.wind_ext);
    let speed = length(air.velocity);
    let field = field_offset(plant.root.xz) * size * 0.9;
    let motion = plant_motion(air, veg.wind_ext.y, plant, size, settings.lod.x, field);
    // Last frame's bend and flutter for motion vectors (the interaction field has no history).
    var previous = motion;
    if veg.wind_ext.z != veg.wind_ext.y {
        let before = wind_sample(plant.root.xz, veg.wind_ext.z, veg.wind, veg.wind_ext);
        previous = plant_motion(before, veg.wind_ext.z, plant, size, settings.lod.x, field);
    }
    let transform = Instance(vec4<f32>(plant.root, plant.scale),
        vec4<f32>(cos(plant.yaw), sin(plant.yaw), motion.xy),
        vec4<f32>(settings.color.rgb * plant.tint, height),
        vec4<f32>(air.velocity / max(speed, 0.0001), motion.zw),
        previous);
    // z = forward, w = shadow. A tile outside the camera can still cast.
    for (var i = 2u; i < 4u; i++) {
        let bucket = item[i];
        if bucket == 0xffffffffu { continue; }
        if i == 3u && distance(veg.eye.xyz, plant.root) > veg.eye.w { continue; }
        let slot = draws[bucket].offset + atomicAdd(&draws[bucket].count, 1u);
        plants[slot] = transform;
    }
}

// Bend XZ, leaf flutter amplitude and phase of a plant at `time`, with `air` sampled then.
fn plant_motion(air: WindSample, time: f32, plant: Placement, size: f32, stiffness: f32,
    field: vec2<f32>) -> vec4<f32> {
    let offset = wind_sway(air, size + 0.15, stiffness) * (1.0 + veg.wind.w * air.gust) + field;
    let speed = length(air.velocity);
    let response = speed / (speed + 3.0 * max(stiffness, 0.1));
    let amplitude = min(0.035 * size, 0.045) * response * veg.wind_ext.x
        * (1.0 + veg.wind.w * air.gust);
    let phase = time * 19.0 + plant.yaw + air.flutter * 2.0;
    return vec4<f32>(offset, amplitude, phase);
}
