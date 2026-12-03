//! Each row's q, k and v from the fused projection: q and k rotated by
//! interleaved RoPE at the row's position (pairs `2i, 2i + 1` of each head),
//! q written out, and k and v written into the row's slot of the layer's
//! windows, at ring row `position % context`. Keys are stored transposed,
//! `[slot, head, dim, ring row]`, so attention reads them coalesced.

struct Info {
    rows: u32,
    heads: u32,
    head_dim: u32,
    log_max_period: f32,
    context: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;          // [rows, 3 * d]
@group(0) @binding(2) var<storage, read_write> q: array<f32>;      // [rows, d]
@group(0) @binding(3) var<storage, read_write> keys: array<f32>;   // [slots, heads, head_dim, context]
@group(0) @binding(4) var<storage, read_write> values: array<f32>; // [slots * context, d]
@group(0) @binding(5) var<storage, read> streams: array<u32>;      // [rows, 2]: slot, position

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let d = info.heads * info.head_dim;
    let pairs = d / 2u;
    let id = (wg.y * grid.x + wg.x) * 64u + lid.x; // one rotation pair per thread
    if (id >= info.rows * pairs) { return; }
    let r = id / pairs;
    let pair = id % pairs;
    let slot = streams[2u * r];
    let pos = streams[2u * r + 1u];
    let i = pair % (info.head_dim / 2u);
    let at = pair * 2u;
    let freq = exp(f32(i) * (-info.log_max_period * 2.0 / f32(info.head_dim)));
    let angle = f32(pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let src = r * 3u * d;
    let qa = qkv[src + at];
    let qb = qkv[src + at + 1u];
    q[r * d + at] = qa * c - qb * s;
    q[r * d + at + 1u] = qa * s + qb * c;
    let ka = qkv[src + d + at];
    let kb = qkv[src + d + at + 1u];
    let ring = pos % info.context;
    // `at` is `head * head_dim + dim`, so the slot's keys start at
    // `slot * d * context` and dimension `at` at `at * context` after that.
    let key = (slot * d + at) * info.context + ring;
    keys[key] = ka * c - kb * s;
    keys[key + info.context] = ka * s + kb * c;
    let row = (slot * info.context + ring) * d;
    values[row + at] = qkv[src + 2u * d + at];
    values[row + at + 1u] = qkv[src + 2u * d + at + 1u];
}
