//! Attention for many queries at once, as in prompt processing, without writing
//! the scores out. A workgroup takes a block of queries for every query head that
//! shares one KV head, and walks the keys in tiles of TILE with a running softmax:
//! for each row it keeps the largest score so far, the sum of exponentials and the
//! exponential-weighted sum of values, rescaling them when a tile raises the
//! largest score. Only the keys up to the block's last query are read.
//!
//! A row is one query under one query head: row r is query
//! `first_query + r / group` under head `kv * group + r % group`, so the rows of a
//! block read the same keys and values.

// The KV store's element type: f32, or f16 in the variant that
// `crate::gpu::kv_shader` builds for a half-precision cache.
alias KV = f32;

struct Info {
    batch: u32,
    seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    /// Absolute position of the first query: the last key it may see.
    position_offset: u32,
    /// Keys per head the store has room for.
    key_stride: u32,
    /// Keys in the store.
    keys: u32,
    mask_stride: u32,
    /// Rows of the padding mask: 1 is shared by every batch row.
    mask_rows: u32,
    /// Queries per workgroup.
    block_queries: u32,
    scale: f32,
}

const THREADS: u32 = 128u;
/// Keys per tile.
const TILE: u32 = 32u;
/// Rows per workgroup at most.
const MAX_ROWS: u32 = 32u;
/// The block's queries at most, in vec4s: rows times head_dim / 4.
const MAX_Q4: u32 = 512u;
/// Output vec4s per thread: MAX_Q4 / THREADS.
const ACC: u32 = 4u;
const MASKED: f32 = -1e30;

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;       // [B, H, S, D]
@group(0) @binding(2) var<storage, read> k_store: array<vec4<KV>>; // [B, KV, capacity, D]
@group(0) @binding(3) var<storage, read> v_store: array<vec4<KV>>; // [B, KV, capacity, D]
@group(0) @binding(4) var<storage, read> mask: array<f32>;          // [mask_rows, mask_stride]
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f32>>; // [B, S, H * D]

var<workgroup> q_s: array<vec4<f32>, MAX_Q4>;
/// A tile's scores, then their exponentials: [MAX_ROWS][TILE].
var<workgroup> p_s: array<f32, 1024>;
var<workgroup> row_max: array<f32, MAX_ROWS>;
var<workgroup> row_sum: array<f32, MAX_ROWS>;
/// What this tile multiplies a row's running values by.
var<workgroup> row_scale: array<f32, MAX_ROWS>;

/// Workgroup (query block, KV head, batch).
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kv = wg.y;
    let batch = wg.z;
    let t = lid.x;
    let d4 = info.head_dim / 4u;
    let group = info.heads / info.kv_heads;
    let first_query = wg.x * info.block_queries;
    let queries = min(info.block_queries, info.seq - first_query);
    let rows = group * queries;
    let kv_row0 = (batch * info.kv_heads + kv) * info.key_stride;
    let mask_row = select(batch, 0u, info.mask_rows == 1u);

    for (var i = t; i < rows * d4; i += THREADS) {
        let r = i / d4;
        let head = kv * group + r % group;
        let query = first_query + r / group;
        q_s[i] = q[((batch * info.heads + head) * info.seq + query) * d4 + i % d4];
    }
    if (t < MAX_ROWS) {
        row_max[t] = MASKED;
        row_sum[t] = 0.0;
    }
    var acc: array<vec4<f32>, ACC>;
    workgroupBarrier();

    // One past the last key the block's last query may see.
    let end = min(info.keys, info.position_offset + first_query + queries);
    for (var first_key = 0u; first_key < end; first_key += TILE) {
        for (var e = t; e < rows * TILE; e += THREADS) {
            let r = e / TILE;
            let key = first_key + e % TILE;
            let position = info.position_offset + first_query + r / group;
            var score = MASKED;
            if (key <= position && key < info.keys
                && mask[mask_row * info.mask_stride + min(key, info.mask_stride - 1u)] != 0.0) {
                let k_base = (kv_row0 + key) * d4;
                var total = 0.0;
                for (var i = 0u; i < d4; i++) {
                    total += dot(q_s[r * d4 + i], vec4<f32>(k_store[k_base + i]));
                }
                score = total * info.scale;
            }
            p_s[e] = score;
        }
        workgroupBarrier();

        if (t < rows) {
            let before = row_max[t];
            var largest = before;
            for (var j = 0u; j < TILE; j++) {
                largest = max(largest, p_s[t * TILE + j]);
            }
            var sum = 0.0;
            for (var j = 0u; j < TILE; j++) {
                let s = p_s[t * TILE + j];
                let p = select(exp(s - largest), 0.0, s <= MASKED);
                p_s[t * TILE + j] = p;
                sum += p;
            }
            let scale = exp(before - largest);
            row_scale[t] = scale;
            row_sum[t] = row_sum[t] * scale + sum;
            row_max[t] = largest;
        }
        workgroupBarrier();

        let here = min(TILE, end - first_key);
        for (var c = 0u; c < ACC; c++) {
            let idx = t + c * THREADS;
            if (idx < rows * d4) {
                let r = idx / d4;
                let i = idx % d4;
                var a = acc[c] * row_scale[r];
                for (var j = 0u; j < here; j++) {
                    a += p_s[r * TILE + j] * vec4<f32>(v_store[(kv_row0 + first_key + j) * d4 + i]);
                }
                acc[c] = a;
            }
        }
        workgroupBarrier();
    }

    // A row that saw no key at all (a padded position) is written as zeros.
    for (var c = 0u; c < ACC; c++) {
        let idx = t + c * THREADS;
        if (idx < rows * d4) {
            let r = idx / d4;
            let head = kv * group + r % group;
            let query = first_query + r / group;
            let total = row_sum[r];
            output[((batch * info.seq + query) * info.heads + head) * d4 + idx % d4] =
                select(vec4<f32>(0.0), acc[c] / total, total > 0.0);
        }
    }
}
