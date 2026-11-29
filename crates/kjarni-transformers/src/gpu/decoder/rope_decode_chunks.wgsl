//! Attention for one query per sequence, as in decoding, first half: the keys
//! are split into chunks of `chunk_keys`, and each workgroup takes one chunk of
//! one KV head for every query head that shares it. It walks its chunk in tiles
//! of TILE keys with a running softmax: for each head it keeps the largest
//! score so far, the sum of exponentials and the exponential-weighted sum of
//! values, rescaling them when a tile raises the largest score. It writes the
//! chunk's largest score, sum of exponentials and weighted values;
//! rope_decode_combine.wgsl merges the chunks.
//!
//! Four neighbouring threads share a key, each reading every fourth piece of
//! its row, so neighbouring threads read neighbouring memory; each scores its
//! pieces against every query head of the group, held in workgroup memory, and
//! the four parts are added up. The values are then summed four dimensions per
//! thread, in registers across the tiles.

// The KV store's element type: f32, or f16 in the variant that
// `crate::gpu::kv_shader` builds for a half-precision cache.
alias KV = f32;

struct Info {
    batch: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    /// Absolute position of the query: the last key it may see.
    position_offset: u32,
    /// Keys per head the store has room for.
    key_stride: u32,
    /// Keys in the store.
    keys: u32,
    mask_stride: u32,
    /// Rows of the padding mask: 1 is shared by every batch row.
    mask_rows: u32,
    chunks: u32,
    scale: f32,
    /// Keys per chunk: a whole number of tiles.
    chunk_keys: u32,
}

/// Keys per tile.
const TILE: u32 = 32u;
const THREADS: u32 = 128u;
/// Threads sharing one key's dot products.
const PARTS: u32 = 4u; // THREADS / TILE
const MAX_GROUP: u32 = 8u;
/// Threads per query head when reducing over a tile.
const LANES: u32 = 16u; // THREADS / MAX_GROUP
/// Weighted-value vec4s per thread: MAX_GROUP heads of 256 dimensions.
const ACC: u32 = 4u; // MAX_GROUP * 64 / THREADS
const MASKED: f32 = -1e30;

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;       // [B, H, 1, D]
@group(0) @binding(2) var<storage, read> k_store: array<vec4<KV>>; // [B, KV, capacity, D]
@group(0) @binding(3) var<storage, read> v_store: array<vec4<KV>>; // [B, KV, capacity, D]
@group(0) @binding(4) var<storage, read> mask: array<f32>;          // [mask_rows, mask_stride]
@group(0) @binding(5) var<storage, read_write> stats: array<f32>;        // [B, H, chunks, 2]: max, sum
@group(0) @binding(6) var<storage, read_write> partial: array<vec4<f32>>; // [B, H, chunks, D]

/// The group's queries, at most MAX_GROUP heads of 256 dimensions.
var<workgroup> q_s: array<vec4<f32>, 512>;
var<workgroup> parts: array<f32, 1024>; // [PARTS][MAX_GROUP][TILE]
/// A tile's scores, then their exponentials: [MAX_GROUP][TILE].
var<workgroup> scores: array<f32, 256>;
var<workgroup> reduce: array<f32, THREADS>;
/// Each head's largest score so far, sum of exponentials, and what this tile
/// multiplies its running values by.
var<workgroup> row_max: array<f32, MAX_GROUP>;
var<workgroup> row_sum: array<f32, MAX_GROUP>;
var<workgroup> row_scale: array<f32, MAX_GROUP>;

/// Workgroup (chunk, KV head, batch).
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let chunk = wg.x;
    let kv = wg.y;
    let batch = wg.z;
    let t = lid.x;
    let d4 = info.head_dim / 4u;
    let group = info.heads / info.kv_heads;
    let kv_row0 = (batch * info.kv_heads + kv) * info.key_stride;
    let q_row0 = batch * info.heads + kv * group;
    let mask_row = select(batch, 0u, info.mask_rows == 1u);

    for (var i = t; i < group * d4; i += THREADS) {
        q_s[i] = q[q_row0 * d4 + i];
    }
    if (t < MAX_GROUP) {
        row_max[t] = MASKED;
        row_sum[t] = 0.0;
    }
    var acc: array<vec4<f32>, ACC>;
    workgroupBarrier();

    // One past the last key this chunk reads: the query sees keys up to its
    // own position.
    let chunk_start = chunk * info.chunk_keys;
    let chunk_end = min(chunk_start + info.chunk_keys, min(info.keys, info.position_offset + 1u));
    let slot = t % TILE;
    let part = t / TILE;
    let mine = t / LANES;
    let lane = t % LANES;

    for (var first_key = chunk_start; first_key < chunk_end; first_key += TILE) {
        let key = first_key + slot;
        let visible = key < chunk_end
            && mask[mask_row * info.mask_stride + min(key, info.mask_stride - 1u)] != 0.0;
        var dots: array<f32, MAX_GROUP>;
        if (visible) {
            let k_base = (kv_row0 + key) * d4;
            // Four pieces read before any is used, so the reads overlap.
            var i = part;
            for (; i + 3u * PARTS < d4; i += 4u * PARTS) {
                let k0 = vec4<f32>(k_store[k_base + i]);
                let k1 = vec4<f32>(k_store[k_base + i + PARTS]);
                let k2 = vec4<f32>(k_store[k_base + i + 2u * PARTS]);
                let k3 = vec4<f32>(k_store[k_base + i + 3u * PARTS]);
                for (var g = 0u; g < MAX_GROUP; g++) {
                    if (g < group) {
                        let qg = g * d4 + i;
                        dots[g] += dot(q_s[qg], k0) + dot(q_s[qg + PARTS], k1)
                            + dot(q_s[qg + 2u * PARTS], k2) + dot(q_s[qg + 3u * PARTS], k3);
                    }
                }
            }
            for (; i < d4; i += PARTS) {
                let k4 = vec4<f32>(k_store[k_base + i]);
                for (var g = 0u; g < MAX_GROUP; g++) {
                    if (g < group) {
                        dots[g] += dot(q_s[g * d4 + i], k4);
                    }
                }
            }
        }
        for (var g = 0u; g < group; g++) {
            parts[(part * MAX_GROUP + g) * TILE + slot] = select(MASKED, dots[g], visible);
        }
        workgroupBarrier();
        for (var idx = t; idx < group * TILE; idx += THREADS) {
            let g = idx / TILE;
            let k = idx % TILE;
            var score = MASKED;
            if (parts[g * TILE + k] > MASKED) {
                var sum = 0.0;
                for (var p = 0u; p < PARTS; p++) {
                    sum += parts[(p * MAX_GROUP + g) * TILE + k];
                }
                score = sum * info.scale;
            }
            scores[g * TILE + k] = score;
        }
        workgroupBarrier();

        // Each head's largest score in the tile: LANES threads per head.
        var largest = MASKED;
        if (mine < group) {
            for (var k = lane; k < TILE; k += LANES) {
                largest = max(largest, scores[mine * TILE + k]);
            }
        }
        reduce[t] = largest;
        workgroupBarrier();
        if (lane == 0u && mine < group) {
            var m = row_max[mine];
            for (var i = 0u; i < LANES; i++) {
                m = max(m, reduce[t + i]);
            }
            row_scale[mine] = exp(row_max[mine] - m);
            row_max[mine] = m;
        }
        workgroupBarrier();
        var total = 0.0;
        if (mine < group) {
            let m = row_max[mine];
            for (var k = lane; k < TILE; k += LANES) {
                let s = scores[mine * TILE + k];
                let e = select(exp(s - m), 0.0, s <= MASKED);
                scores[mine * TILE + k] = e;
                total += e;
            }
        }
        reduce[t] = total;
        workgroupBarrier();
        if (lane == 0u && mine < group) {
            var sum = 0.0;
            for (var i = 0u; i < LANES; i++) {
                sum += reduce[t + i];
            }
            row_sum[mine] = row_sum[mine] * row_scale[mine] + sum;
        }

        // Weighted values, four dimensions of one query head per output.
        let here = min(TILE, chunk_end - first_key);
        for (var c = 0u; c < ACC; c++) {
            let idx = t + c * THREADS;
            if (idx < group * d4) {
                let g = idx / d4;
                let i = idx % d4;
                var a = acc[c] * row_scale[g];
                let v_base = (kv_row0 + first_key) * d4 + i;
                let s_base = g * TILE;
                var k = 0u;
                for (; k + 4u <= here; k += 4u) {
                    let v0 = vec4<f32>(v_store[v_base + k * d4]);
                    let v1 = vec4<f32>(v_store[v_base + (k + 1u) * d4]);
                    let v2 = vec4<f32>(v_store[v_base + (k + 2u) * d4]);
                    let v3 = vec4<f32>(v_store[v_base + (k + 3u) * d4]);
                    a += scores[s_base + k] * v0 + scores[s_base + k + 1u] * v1
                        + scores[s_base + k + 2u] * v2 + scores[s_base + k + 3u] * v3;
                }
                for (; k < here; k++) {
                    a += scores[s_base + k] * vec4<f32>(v_store[v_base + k * d4]);
                }
                acc[c] = a;
            }
        }
        workgroupBarrier();
    }

    if (t < group) {
        let at = ((q_row0 + t) * info.chunks + chunk) * 2u;
        stats[at] = row_max[t];
        stats[at + 1u] = row_sum[t];
    }
    for (var c = 0u; c < ACC; c++) {
        let idx = t + c * THREADS;
        if (idx < group * d4) {
            let g = idx / d4;
            partial[((q_row0 + g) * info.chunks + chunk) * d4 + idx % d4] = acc[c];
        }
    }
}
