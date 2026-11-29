// Attention for many queries on tensor cores, over an F16 KV store. Built with
// `enable f16` and `enable wgpu_cooperative_matrix` before it, and only where
// the device runs 16 x 16 x 16 f16 cooperative matrices on 32-wide subgroups.
//
// A workgroup takes BR rows: a block of queries under every query head that
// shares one KV head, row r being query `first_query + r / group` under head
// `kv * group + r % group`. Scores and the weighted values are 16 x 16 x 16
// products of f16 tiles with f32 accumulators, as llama.cpp's tensor-core path
// rounds them; the softmax is f32.
//
// The accumulators cannot be rescaled one element at a time, so the keys are
// walked twice: the first pass finds each row's largest score and its sum of
// exponentials, the second turns the scores into final weights and adds the
// weighted values into accumulators that are never rescaled.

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
/// Rows per workgroup and keys per tile.
const BR: u32 = 32u;
const BK: u32 = 32u;
/// Row strides of the f16 tiles, padded so a cooperative load's rows fall in
/// different banks: head_dim at most 256, plus 8.
const LDT: u32 = 264u;
const LDP: u32 = 40u;
const F16_MAX: f32 = 65504.0;
const MASKED: f32 = -1e30;

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;       // [B, H, S, D]
@group(0) @binding(2) var<storage, read> k_store: array<vec4<f16>>; // [B, KV, capacity, D]
@group(0) @binding(3) var<storage, read> v_store: array<vec4<f16>>; // [B, KV, capacity, D]
@group(0) @binding(4) var<storage, read> mask: array<f32>;          // [mask_rows, mask_stride]
@group(0) @binding(5) var<storage, read_write> output: array<f32>;  // [B, S, H * D]

/// The block's queries, [BR][LDT].
var<workgroup> q_t: array<f16, 8448>;
/// A tile of keys, then of values, [BK][LDT].
var<workgroup> kv_t: array<f16, 8448>;
/// A tile of scores, [BR][BK]; at the end, a 16 x 16 scratch tile per warp.
var<workgroup> s_t: array<f32, 1024>;
/// A tile of final weights, [BR][LDP].
var<workgroup> p_t: array<f16, 1280>;
var<workgroup> row_max: array<f32, BR>;
var<workgroup> row_sum: array<f32, BR>;
var<workgroup> row_scale: array<f32, BR>;
var<workgroup> parts: array<f32, THREADS>;

fn half4(v: vec4<f32>) -> vec4<f16> {
    return vec4<f16>(clamp(v, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX)));
}

// The cooperative stores take their stride as a parameter: naga's SPIR-V writer
// fails on a stride that is a literal or a uniform's field.
fn store_scores(c: coop_mat16x16<f32, C>, at: u32, stride: u32) {
    coopStoreT(c, &s_t[at], stride);
}

/// Copies `count` vec4s per row of `rows` rows of the store, from row `first`,
/// into kv_t as f16; rows past `limit` are zeros.
fn load_tile(from_keys: bool, row0: u32, first: u32, limit: u32, d4: u32, t: u32) {
    for (var i = t; i < BK * d4; i += THREADS) {
        let r = i / d4;
        let c = i % d4;
        var v = vec4<f16>(0.0);
        if (first + r < limit) {
            let at = (row0 + first + r) * d4 + c;
            if (from_keys) { v = k_store[at]; } else { v = v_store[at]; }
        }
        let o = r * LDT + c * 4u;
        kv_t[o] = v.x;
        kv_t[o + 1u] = v.y;
        kv_t[o + 2u] = v.z;
        kv_t[o + 3u] = v.w;
    }
}

/// The scores of the tile in kv_t: warp w computes rows (w / 2) * 16 and keys
/// (w % 2) * 16 of it into s_t.
fn tile_scores(warp: u32, d: u32) {
    let wm = (warp / 2u) * 16u;
    let wn = (warp % 2u) * 16u;
    var acc: coop_mat16x16<f32, C>;
    for (var kk = 0u; kk < d; kk += 16u) {
        let a = coopLoadT<coop_mat16x16<f16, A>>(&q_t[wm * LDT + kk], LDT);
        let b = coopLoad<coop_mat16x16<f16, B>>(&kv_t[wn * LDT + kk], LDT);
        acc = coopMultiplyAdd(a, b, acc);
    }
    store_scores(acc, wm * BK + wn, BK);
}

/// Score `j` of row `r` in s_t, scaled, or MASKED where the row may not see the key.
fn score(r: u32, j: u32, first_key: u32, first_query: u32, rows: u32, group: u32, mask_row: u32) -> f32 {
    let key = first_key + j;
    let position = info.position_offset + first_query + r / group;
    if (r >= rows || key > position || key >= info.keys
        || mask[mask_row * info.mask_stride + min(key, info.mask_stride - 1u)] == 0.0) {
        return MASKED;
    }
    return s_t[r * BK + j] * info.scale;
}

/// Writes accumulator `f` of a warp (16 rows from wm, 16 dimensions from
/// wd + 16 f) to the output through the warp's scratch tile, dropping rows past
/// the block.
fn write_out(
    c: coop_mat16x16<f32, C>,
    f: u32,
    warp: u32,
    lane: u32,
    wm: u32,
    wd: u32,
    rows: u32,
    first_query: u32,
    group: u32,
    kv: u32,
    batch: u32,
) {
    workgroupBarrier();
    store_scores(c, warp * 256u, 16u);
    workgroupBarrier();
    for (var e = 0u; e < 8u; e++) {
        let idx = lane + e * 32u;
        let r = wm + idx / 16u;
        if (r < rows) {
            let head = kv * group + r % group;
            let query = first_query + r / group;
            let dim = wd + f * 16u + idx % 16u;
            output[((batch * info.seq + query) * info.heads + head) * info.head_dim + dim] =
                s_t[warp * 256u + idx];
        }
    }
}

/// Workgroup (query block, KV head, batch); four threads share a row of a tile.
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kv = wg.y;
    let batch = wg.z;
    let t = lid.x;
    let warp = t / 32u;
    let lane = t % 32u;
    let d = info.head_dim;
    let d4 = d / 4u;
    let group = info.heads / info.kv_heads;
    let first_query = wg.x * info.block_queries;
    let queries = min(info.block_queries, info.seq - first_query);
    let rows = group * queries;
    let kv_row0 = (batch * info.kv_heads + kv) * info.key_stride;
    let mask_row = select(batch, 0u, info.mask_rows == 1u);
    let row = t / 4u;
    let part = t % 4u;

    for (var i = t; i < BR * d4; i += THREADS) {
        let r = i / d4;
        let c = i % d4;
        var v = vec4<f16>(0.0);
        if (r < rows) {
            let head = kv * group + r % group;
            let query = first_query + r / group;
            v = half4(q[((batch * info.heads + head) * info.seq + query) * d4 + c]);
        }
        let o = r * LDT + c * 4u;
        q_t[o] = v.x;
        q_t[o + 1u] = v.y;
        q_t[o + 2u] = v.z;
        q_t[o + 3u] = v.w;
    }
    if (t < BR) {
        row_max[t] = MASKED;
        row_sum[t] = 0.0;
    }

    // One past the last key the block's last query may see.
    let end = min(info.keys, info.position_offset + first_query + queries);

    // First pass: each row's largest score and sum of exponentials.
    for (var first_key = 0u; first_key < end; first_key += BK) {
        workgroupBarrier();
        load_tile(true, kv_row0, first_key, end, d4, t);
        workgroupBarrier();
        tile_scores(warp, d);
        workgroupBarrier();

        var largest = MASKED;
        for (var j = part * 8u; j < part * 8u + 8u; j++) {
            largest = max(largest, score(row, j, first_key, first_query, rows, group, mask_row));
        }
        parts[t] = largest;
        workgroupBarrier();
        if (part == 0u) {
            let before = row_max[row];
            let now = max(before, max(max(parts[t], parts[t + 1u]), max(parts[t + 2u], parts[t + 3u])));
            row_scale[row] = exp(before - now);
            row_max[row] = now;
        }
        workgroupBarrier();
        let m = row_max[row];
        var sum = 0.0;
        for (var j = part * 8u; j < part * 8u + 8u; j++) {
            let s = score(row, j, first_key, first_query, rows, group, mask_row);
            sum += select(exp(s - m), 0.0, s <= MASKED);
        }
        parts[t] = sum;
        workgroupBarrier();
        if (part == 0u) {
            row_sum[row] = row_sum[row] * row_scale[row]
                + parts[t] + parts[t + 1u] + parts[t + 2u] + parts[t + 3u];
        }
    }

    // Second pass: final weights times the values. Warp w holds rows
    // (w / 2) * 16 and dimensions (w % 2) * d / 2 onwards, in up to eight
    // 16 x 16 accumulators.
    let wm = (warp / 2u) * 16u;
    let wd = (warp % 2u) * (d / 2u);
    let frags = d / 32u;
    var o0: coop_mat16x16<f32, C>;
    var o1: coop_mat16x16<f32, C>;
    var o2: coop_mat16x16<f32, C>;
    var o3: coop_mat16x16<f32, C>;
    var o4: coop_mat16x16<f32, C>;
    var o5: coop_mat16x16<f32, C>;
    var o6: coop_mat16x16<f32, C>;
    var o7: coop_mat16x16<f32, C>;
    for (var first_key = 0u; first_key < end; first_key += BK) {
        workgroupBarrier();
        load_tile(true, kv_row0, first_key, end, d4, t);
        workgroupBarrier();
        tile_scores(warp, d);
        workgroupBarrier();

        let m = row_max[row];
        let l = row_sum[row];
        for (var j = part * 8u; j < part * 8u + 8u; j++) {
            let s = score(row, j, first_key, first_query, rows, group, mask_row);
            p_t[row * LDP + j] = f16(select(exp(s - m) / l, 0.0, s <= MASKED || l == 0.0));
        }
        load_tile(false, kv_row0, first_key, end, d4, t);
        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk += 16u) {
            let a = coopLoadT<coop_mat16x16<f16, A>>(&p_t[wm * LDP + kk], LDP);
            let v0 = kk * LDT + wd;
            o0 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0], LDT), o0);
            o1 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 16u], LDT), o1);
            if (frags > 2u) {
                o2 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 32u], LDT), o2);
                o3 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 48u], LDT), o3);
            }
            if (frags > 4u) {
                o4 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 64u], LDT), o4);
                o5 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 80u], LDT), o5);
                o6 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 96u], LDT), o6);
                o7 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv_t[v0 + 112u], LDT), o7);
            }
        }
    }

    // Through each warp's scratch tile to the output.
    write_out(o0, 0u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
    write_out(o1, 1u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
    if (frags > 2u) {
        write_out(o2, 2u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
        write_out(o3, 3u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
    }
    if (frags > 4u) {
        write_out(o4, 4u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
        write_out(o5, 5u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
        write_out(o6, 6u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
        write_out(o7, 7u, warp, lane, wm, wd, rows, first_query, group, kv, batch);
    }
}
