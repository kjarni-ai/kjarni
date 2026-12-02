//! One query attending over the first `count` rows of a layer's window, one
//! workgroup per head. The rows hold rotated keys, so their order in the
//! ring does not matter.

struct Info {
    count: u32,
    heads: u32,
    head_dim: u32,
    scale: f32,
}

const THREADS: u32 = 128u;
const MAX_KEYS: u32 = 1024u;

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> q: array<f32>;      // [d]
@group(0) @binding(2) var<storage, read> keys: array<f32>;   // [context, d]
@group(0) @binding(3) var<storage, read> values: array<f32>; // [context, d]
@group(0) @binding(4) var<storage, read_write> out: array<f32>; // [d]

var<workgroup> scores: array<f32, MAX_KEYS>;
var<workgroup> partial: array<f32, THREADS>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = lid.x;
    let d = info.heads * info.head_dim;
    let base = h * info.head_dim;

    var local_max = -3.4e38;
    for (var j = t; j < info.count; j += THREADS) {
        var dot = 0.0;
        for (var k = 0u; k < info.head_dim; k++) {
            dot += q[base + k] * keys[j * d + base + k];
        }
        let s = dot * info.scale;
        scores[j] = s;
        local_max = max(local_max, s);
    }
    partial[t] = local_max;
    workgroupBarrier();
    for (var stride = THREADS / 2u; stride > 0u; stride /= 2u) {
        if (t < stride) { partial[t] = max(partial[t], partial[t + stride]); }
        workgroupBarrier();
    }
    let m = partial[0];
    workgroupBarrier();

    var local_sum = 0.0;
    for (var j = t; j < info.count; j += THREADS) {
        let e = exp(scores[j] - m);
        scores[j] = e;
        local_sum += e;
    }
    partial[t] = local_sum;
    workgroupBarrier();
    for (var stride = THREADS / 2u; stride > 0u; stride /= 2u) {
        if (t < stride) { partial[t] += partial[t + stride]; }
        workgroupBarrier();
    }
    let total = partial[0];

    for (var k = t; k < info.head_dim; k += THREADS) {
        var acc = 0.0;
        for (var j = 0u; j < info.count; j++) {
            acc += scores[j] * values[j * d + base + k];
        }
        out[base + k] = acc / total;
    }
}
