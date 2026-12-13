@vertex
fn model_vs(v: ModelVertex) -> Plant {
    let world = model_position(v);
    var previous = vec4<f32>(0.0);
    if any(v.previous_motion != vec4<f32>(v.rotation_bend.zw, v.leaf_motion.zw)) {
        previous = previous_clip(model_position_with(v, v.previous_motion));
    }
    return Plant(frame.view_projection * vec4<f32>(world, 1.0), world,
        rotate_plant(v.normal, v.rotation_bend.xy), v.tint_height.rgb,
        v.uv, vec3<f32>(1.0, 0.55, 0.08), 4u, previous);
}

// Single-sample forward passes also write object motion.
@fragment
fn model_motion_fs(input: Plant, @builtin(front_facing) front: bool) -> Shaded {
    return Shaded(shade_model(input, front), object_motion(input.previous, input.position));
}

@fragment
fn model_fs(input: Plant, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return shade_model(input, front);
}

fn shade_model(input: Plant, front: bool) -> vec4<f32> {
    let base = textureSample(albedo_map, leaf_sampler, input.uv);
    let tangent_normal = textureSample(normal_map, leaf_sampler, input.uv).xyz * 2.0 - 1.0;
    let arm = textureSample(arm_map, leaf_sampler, input.uv);
    // Cotangent frame from world and UV derivatives, including mirrored islands.
    let n = normalize(input.normal);
    let a = cross(dpdy(input.position), n);
    let b = cross(n, dpdx(input.position));
    let dx = dpdx(input.uv);
    let dy = dpdy(input.uv);
    if base.a < cutoff { discard; }
    let t = a * dx.x + b * dy.x;
    let s = a * dx.y + b * dy.y;
    let inv = inverseSqrt(max(max(dot(t,t), dot(s,s)), 1e-20));
    var leaf = input;
    leaf.normal = n * tangent_normal.z + (t * tangent_normal.x + s * tangent_normal.y) * inv;
    leaf.shade.x = arm.r;
    return shade_plant(leaf, front, base.rgb * input.color, arm.g);
}
