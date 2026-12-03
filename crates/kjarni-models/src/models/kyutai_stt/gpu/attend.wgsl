//! Each row's query attending over its own slot of a layer's windows: the
//! first `min(position + 1, context)` rows of it. One workgroup per row and
//! head. The rows hold rotated keys, so their order in the ring does not
//! matter. Keys are `[slot, head, dim, ring row]`: thread `j` scoring key `j`
//! reads next to thread `j + 1`.

struct Info {
    rows: u32,
    heads: u32,
    head_dim: u32,
    scale: f32,
    context: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const THREADS: u32 = 128u;
const MAX_KEYS: u32 = 1024u;

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> q: array<f32>;       // [rows, d]
@group(0) @binding(2) var<storage, read> keys: array<f32>;    // [slots, heads, head_dim, context]
@group(0) @binding(3) var<storage, read> values: array<f32>;  // [slots * context, d]
@group(0) @binding(4) var<storage, read_write> out: array<f32>; // [rows, d]
@group(0) @binding(5) var<storage, read> streams: array<u32>; // [rows, 2]: slot, position

var<workgroup> scores: array<f32, MAX_KEYS>;
var<workgroup> partial: array<f32, THREADS>;
var<workgroup> query: array<f32, 256>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let id = wg.y * grid.x + wg.x;
    // Uniform per workgroup, so the barriers below stay in uniform control flow.
    if (id >= info.rows * info.heads) { return; }
    let r = id / info.heads;
    let h = id % info.heads;
    let t = lid.x;
    let d = info.heads * info.head_dim;
    let base = h * info.head_dim;
    let qrow = r * d;
    let slot = streams[2u * r];
    let window = slot * info.context * d;
    let head_keys = (slot * d + base) * info.context;
    let count = min(streams[2u * r + 1u] + 1u, info.context);
    for (var k = t; k < info.head_dim; k += THREADS) {
        query[k] = q[qrow + base + k];
    }
    workgroupBarrier();

    var local_max = -3.4e38;
    for (var j = t; j < count; j += THREADS) {
        var dot = 0.0;
        for (var k = 0u; k < info.head_dim; k++) {
            dot += query[k] * keys[head_keys + k * info.context + j];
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
    for (var j = t; j < count; j += THREADS) {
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
        for (var j = 0u; j < count; j++) {
            acc += scores[j] * values[window + j * d + base + k];
        }
        out[qrow + base + k] = acc / total;
    }
}
