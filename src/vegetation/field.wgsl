// Grass interaction field: rgba16float texels hold the tip offset (xy, as a fraction of blade
// height) and its velocity (zw). Each frame scrolls with the window, relaxes with an exact
// critically damped spring and stamps the interactors. Mirrors `spring_step` and `stamp`.

@group(0) @binding(0) var<uniform> veg: Vegetation;
@group(0) @binding(1) var heightmap: texture_2d<f32>;
@group(0) @binding(2) var previous: texture_2d<f32>;
@group(0) @binding(3) var next: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn field_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = u32(veg.counts.y);
    if id.x >= size || id.y >= size {
        return;
    }
    let source = vec2<i32>(id.xy) + vec2<i32>(veg.field_ext.xy);
    var state = vec4<f32>(0.0);
    if all(source >= vec2<i32>(0)) && all(source < vec2<i32>(i32(size))) {
        state = textureLoad(previous, source, 0);
    }

    let omega = veg.field_ext.z;
    let dt = veg.field_ext.w;
    let decay = exp(-omega * dt);
    let j = state.zw + state.xy * omega;
    var offset = (state.xy + j * dt) * decay;
    var velocity = (state.zw - j * omega * dt) * decay;

    let ground = veg.field.xy + (vec2<f32>(id.xy) + 0.5) * veg.field.z;
    let point = vec3<f32>(ground.x, terrain_height(ground) + 0.1, ground.y);
    let count = min(u32(veg.counts.x), 16u);
    for (var index = 0u; index < count; index++) {
        let push = interactor_push(veg.interactors[index], point);
        let amount = length(push);
        if amount > 1.0e-4 {
            let direction = push / amount;
            let along = dot(offset, direction);
            if along < amount {
                offset += direction * (amount - along);
                velocity = vec2<f32>(0.0);
            }
        }
    }
    textureStore(next, id.xy, vec4<f32>(offset, velocity));
}
