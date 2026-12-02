//! One step's q, k and v from the fused projection: q and k rotated by
//! interleaved RoPE at `pos` (pairs `2i, 2i + 1` of each head), q written out
//! and k, v written to row `ring_row` of the layer's window.

struct Info {
    pos: u32,
    ring_row: u32,
    heads: u32,
    head_dim: u32,
    log_max_period: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;          // [3 * d]
@group(0) @binding(2) var<storage, read_write> q: array<f32>;      // [d]
@group(0) @binding(3) var<storage, read_write> keys: array<f32>;   // [context, d]
@group(0) @binding(4) var<storage, read_write> values: array<f32>; // [context, d]

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let d = info.heads * info.head_dim;
    let pair = (wg.y * grid.x + wg.x) * 64u + lid.x; // one rotation pair per thread
    if (pair >= d / 2u) { return; }
    let i = pair % (info.head_dim / 2u);
    let at = pair * 2u;
    let freq = exp(f32(i) * (-info.log_max_period * 2.0 / f32(info.head_dim)));
    let angle = f32(info.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let qa = qkv[at];
    let qb = qkv[at + 1u];
    q[at] = qa * c - qb * s;
    q[at + 1u] = qa * s + qb * c;
    let ka = qkv[d + at];
    let kb = qkv[d + at + 1u];
    let row = info.ring_row * d;
    keys[row + at] = ka * c - kb * s;
    keys[row + at + 1u] = ka * s + kb * c;
    values[row + at] = qkv[2u * d + at];
    values[row + at + 1u] = qkv[2u * d + at + 1u];
}
