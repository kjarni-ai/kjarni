//! `out[r, n] = x[r, :] . w[n, :]` for up to `ROWS` rows from `row0` on, with
//! `w` in bf16, two to a `u32`. Each workgroup computes 16 outputs; each
//! 32-lane warp reads two weight rows once, coalesced, and applies them to
//! every input row, held in shared memory. A row's sums run in the same
//! order whatever `ROWS` and the number of rows are, so a row's result does
//! not depend on the batch it is in.
//!
//! The lines marked `ROWS:` are templates that the loader repeats once per
//! row, with `R` replaced by the row number, so every accumulator is a
//! register of its own.

const ROWS: u32 = 32u;
const OUTS: u32 = 16u;
const LANES: u32 = 32u;
/// Pairs of inputs per tile, as many as fit in shared memory: lane `l`
/// takes pairs `l, l + 32, ...` of each tile, so every lane adds its pairs
/// in the same order whatever the tile size.
const TILE: u32 = 1024u / ROWS;

struct Info {
    rows: u32,
    k: u32,
    n: u32,
    row0: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> x: array<f32>;        // [rows, k]
@group(0) @binding(2) var<storage, read> w: array<u32>;        // [n, k / 2]
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [rows, n]

var<workgroup> tile: array<vec2<f32>, 1024>; // [ROWS, TILE]
var<workgroup> partial: array<f32, 512>;     // [OUTS, LANES]

fn unpack_bf16(packed: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(packed << 16u), bitcast<f32>(packed & 0xFFFF0000u));
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let t = lid.x;
    let warp = t / LANES;
    let lane = t % LANES;
    let first = (wg.y * grid.x + wg.x) * OUTS;
    let n0 = first + 2u * warp;
    let n1 = n0 + 1u;
    let pairs = info.k / 2u;
    let rows = min(ROWS, info.rows - info.row0);

    var a0_R = 0.0; var a1_R = 0.0; // ROWS:
    let tiles = (pairs + TILE - 1u) / TILE;
    for (var c = 0u; c < tiles; c++) {
        for (var i = t; i < ROWS * TILE; i += 256u) {
            let r = i / TILE;
            let p = c * TILE + i % TILE;
            var v = vec2<f32>(0.0, 0.0);
            if (r < rows && p < pairs) {
                let at = (info.row0 + r) * info.k + 2u * p;
                v = vec2<f32>(x[at], x[at + 1u]);
            }
            tile[i] = v;
        }
        workgroupBarrier();
        for (var i = lane; i < TILE; i += LANES) {
            let p = c * TILE + i;
            if (p < pairs) {
                var w0 = vec2<f32>(0.0, 0.0);
                var w1 = vec2<f32>(0.0, 0.0);
                if (n0 < info.n) { w0 = unpack_bf16(w[n0 * pairs + p]); }
                if (n1 < info.n) { w1 = unpack_bf16(w[n1 * pairs + p]); }
                { let v = tile[R * TILE + i]; a0_R += v.x * w0.x + v.y * w0.y; a1_R += v.x * w1.x + v.y * w1.y; } // ROWS:
            }
        }
        workgroupBarrier();
    }

    // A row at a time: every lane's partial sums to shared memory, then one
    // thread per output adds its 32 lanes in order.
    { store_row(R, warp, lane, first, rows, a0_R, a1_R); } // ROWS:
}

fn store_row(r: u32, warp: u32, lane: u32, first: u32, rows: u32, a0: f32, a1: f32) {
    let t = warp * LANES + lane;
    partial[(2u * warp) * LANES + lane] = a0;
    partial[(2u * warp + 1u) * LANES + lane] = a1;
    workgroupBarrier();
    if (t < OUTS) {
        var sum = 0.0;
        for (var l = 0u; l < LANES; l++) {
            sum += partial[t * LANES + l];
        }
        let n = first + t;
        if (r < rows && n < info.n) {
            out[(info.row0 + r) * info.n + n] = sum;
        }
    }
    workgroupBarrier();
}
