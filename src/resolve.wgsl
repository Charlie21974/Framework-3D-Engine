struct Screen {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var hdr_image: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
// x enables FXAA, y controls sharpening. z and w are reserved.
@group(0) @binding(2) var<uniform> options: vec4<f32>;

@vertex
fn resolve_vs(@builtin(vertex_index) vertex: u32) -> Screen {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let point = corners[vertex];
    return Screen(vec4<f32>(point, 0.0, 1.0), point * vec2<f32>(0.5, -0.5) + 0.5);
}

fn display_color(uv: vec2<f32>) -> vec3<f32> {
    let linear = max(textureSampleLevel(hdr_image, hdr_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    // Tone-map after resolving MSAA in scene-linear light. Egui composites the encoded output.
    let mapped = clamp(
        linear * (2.51 * linear + 0.03) / (linear * (2.43 * linear + 0.59) + 0.14),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return select(
        12.92 * mapped,
        1.055 * pow(mapped, vec3<f32>(1.0 / 2.4)) - 0.055,
        mapped > vec3<f32>(0.0031308),
    );
}

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn resolve_fs(input: Screen) -> @location(0) vec4<f32> {
    let center = display_color(input.uv);
    if options.x < 0.5 && options.y <= 0.0 {
        return vec4<f32>(center, 1.0);
    }

    let texel = 1.0 / vec2<f32>(textureDimensions(hdr_image));
    let nw = display_color(input.uv + texel * vec2<f32>(-1.0, -1.0));
    let ne = display_color(input.uv + texel * vec2<f32>( 1.0, -1.0));
    let sw = display_color(input.uv + texel * vec2<f32>(-1.0,  1.0));
    let se = display_color(input.uv + texel * vec2<f32>( 1.0,  1.0));
    let corners = vec4<f32>(luma(nw), luma(ne), luma(sw), luma(se));
    let darkest = min(luma(center), min(min(corners.x, corners.y), min(corners.z, corners.w)));
    let brightest = max(luma(center), max(max(corners.x, corners.y), max(corners.z, corners.w)));
    let contrast = brightest - darkest;

    var color = center;
    if options.x >= 0.5 && contrast >= max(0.036, brightest * 0.125) {
        // The 2x2 luma gradient defines the tangent of an edge. Search along that tangent.
        let direction = vec2<f32>(
            (corners.z + corners.w) - (corners.x + corners.y),
            (corners.x + corners.z) - (corners.y + corners.w),
        );
        let reduce = max(dot(corners, vec4<f32>(0.03125)), 1.0 / 128.0);
        let span = clamp(
            direction / (min(abs(direction.x), abs(direction.y)) + reduce),
            vec2<f32>(-8.0),
            vec2<f32>(8.0),
        ) * texel;
        let inner = (
            display_color(input.uv - span / 6.0) + display_color(input.uv + span / 6.0)
        ) * 0.5;
        let outer = (
            display_color(input.uv - span * 0.5) + display_color(input.uv + span * 0.5)
        ) * 0.25 + inner * 0.5;
        let filtered_luma = luma(outer);
        color = select(inner, outer, filtered_luma >= darkest && filtered_luma <= brightest);
    }

    if options.y > 0.0 {
        // Sharpen broad texture detail while leaving high-contrast silhouettes to the AA filter.
        let neighborhood = (nw + ne + sw + se) * 0.25;
        let strength = min(options.y, 0.2) * (1.0 - smoothstep(0.05, 0.24, contrast));
        color = clamp(color + (center - neighborhood) * strength, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec4<f32>(color, 1.0);
}
