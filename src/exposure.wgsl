struct Params {
    // x: log2 luminance of bin 1, y: bins per stop, z: low percentile, w: high percentile.
    histogram: vec4<f32>,
    // x: frame seconds, y: rate toward brighter views, z: rate toward darker views, w: manual.
    adaptation: vec4<f32>,
    // x: min EV100, y: max EV100, z: compensation in stops, w: manual EV100.
    limits: vec4<f32>,
    // x: reset, y: EV100 offset of log2 luminance, z: log2(nits per unit / 1.2), w: centre weight.
    control: vec4<f32>,
};

struct Exposure {
    ev100: f32,
    exposure: f32,
    target_ev100: f32,
    valid: f32,
};

@group(0) @binding(0) var hdr_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> state: Exposure;

var<workgroup> local_bins: array<atomic<u32>, 256>;
var<workgroup> counts: array<u32, 256>;

fn bin_of(luminance: f32) -> u32 {
    let position = (log2(max(luminance, 1.0e-12)) - params.histogram.x) * params.histogram.y;
    if position < 0.0 {
        return 0u;
    }
    return min(u32(position), 254u) + 1u;
}

fn bin_log_luminance(bin: u32) -> f32 {
    if bin == 0u {
        return params.histogram.x - 1.0;
    }
    return params.histogram.x + (f32(bin - 1u) + 0.5) / params.histogram.y;
}

// Meters every second pixel in each direction, weighting the centre of the view more.
@compute @workgroup_size(16, 16)
fn histogram_cs(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    atomicStore(&local_bins[index], 0u);
    workgroupBarrier();
    let size = textureDimensions(hdr_image);
    let pixel = id.xy * 2u;
    if all(pixel < size) {
        let color = max(textureLoad(hdr_image, vec2<i32>(pixel), 0).rgb, vec3<f32>(0.0));
        let luminance = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
        let offset = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size) - 0.5;
        let centre = exp(-dot(offset, offset) * 9.0);
        let weight = u32(4.0 * (1.0 + params.control.w * centre) + 0.5);
        atomicAdd(&local_bins[bin_of(luminance)], weight);
    }
    workgroupBarrier();
    let count = atomicLoad(&local_bins[index]);
    if count > 0u {
        atomicAdd(&histogram[index], count);
    }
}

// Averages log luminance between two percentiles, then adapts exponentially with separate
// rates for brightening and darkening. Clears the histogram for the next frame.
@compute @workgroup_size(256)
fn adapt_cs(@builtin(local_invocation_index) index: u32) {
    counts[index] = atomicLoad(&histogram[index]);
    atomicStore(&histogram[index], 0u);
    workgroupBarrier();
    if index != 0u {
        return;
    }

    let manual = params.adaptation.w > 0.5;
    let fresh = state.valid < 0.5 || params.control.x > 0.5;
    var target_ev = params.limits.w;
    if !manual {
        var total = 0.0;
        for (var bin = 0u; bin < 256u; bin++) {
            total += f32(counts[bin]);
        }
        if total > 0.0 {
            let low = total * params.histogram.z;
            let high = total * params.histogram.w;
            var cumulative = 0.0;
            var sum = 0.0;
            var weight = 0.0;
            for (var bin = 0u; bin < 256u; bin++) {
                let count = f32(counts[bin]);
                let inside = max(min(cumulative + count, high) - max(cumulative, low), 0.0);
                sum += inside * bin_log_luminance(bin);
                weight += inside;
                cumulative += count;
            }
            let metered = sum / max(weight, 1.0e-4) + params.control.y;
            target_ev = clamp(metered, params.limits.x, params.limits.y) - params.limits.z;
        } else if !fresh {
            target_ev = state.target_ev100;
        }
    }

    var ev = target_ev;
    if !manual && !fresh {
        let rate = select(params.adaptation.z, params.adaptation.y, target_ev > state.ev100);
        ev = state.ev100 + (target_ev - state.ev100) * (1.0 - exp(-params.adaptation.x * rate));
    }
    state.ev100 = ev;
    state.exposure = exp2(params.control.z - ev);
    state.target_ev100 = target_ev;
    state.valid = 1.0;
}
