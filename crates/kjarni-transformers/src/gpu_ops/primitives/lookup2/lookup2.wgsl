//! Token embedding lookup from an F32, BF16, packed Q4_K or repacked Q8_0 table.

/// Uniform parameters for embedding lookup.
struct LookupUniforms {
    /// Total number of output elements (batch * seq * hidden).
    output_size: u32,
    /// Stride for batch dimension in output.
    output_batch_stride: u32,
    /// Stride for sequence dimension (== hidden_size).
    output_seq_stride: u32,
    /// Input sequence length.
    input_seq_len: u32,
    /// Vocabulary size (number of tokens).
    vocab_size: u32,
    /// Hidden dimension size (needed for BF16 indexing).
    hidden_size: u32,
    /// Data type: 0 = F32, 1 = BF16, 2 = Q4_K, 3 = Q8_0.
    dtype: u32,
    /// Padding for 16-byte alignment.
    _padding: u32,
};

@group(0) @binding(0) var<uniform> uniforms: LookupUniforms;
@group(0) @binding(1) var<storage, read> embedding_table: array<u32>; // F32, packed BF16, Q4_K or Q8_0 blocks
@group(0) @binding(2) var<storage, read> input_ids: array<u32>;      // [batch, seq_len]
@group(0) @binding(3) var<storage, read_write> output: array<f32>;    // [batch, seq_len, hidden_size]

/// Unpacks the low 16 bits of a u32 as BF16 to F32
fn unpack_bf16_low(packed: u32) -> f32 {
    let bits = packed << 16u;
    return bitcast<f32>(bits);
}

/// Unpacks the high 16 bits of a u32 as BF16 to F32
fn unpack_bf16_high(packed: u32) -> f32 {
    let bits = packed & 0xFFFF0000u;
    return bitcast<f32>(bits);
}

// A Q4_K block is 144 bytes, 36 words, covering 256 weights:
//   word  0     : d (f16) in the low half, dmin (f16) in the high half
//   words 1..3  : six-bit scales and mins of the 8 sub-blocks of 32
//   words 4..35 : 128 bytes, two 4-bit weights each
// Each group of 64 weights takes its low nibbles from sub-block 2g and its high
// nibbles from 2g + 1, as `dequantize_q4_k_block` reads them.
const Q4K_WORDS: u32 = 36u;

fn q4k_byte(s0: u32, s1: u32, s2: u32, i: u32) -> u32 {
    var w = s0;
    if (i >= 8u) { w = s2; } else if (i >= 4u) { w = s1; }
    return (w >> ((i & 3u) * 8u)) & 0xFFu;
}

/// Sub-block `j`'s scale and min, as `get_scale_min_k4`.
fn q4k_scale_min(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(
            f32(q4k_byte(s0, s1, s2, j) & 63u),
            f32(q4k_byte(s0, s1, s2, j + 4u) & 63u),
        );
    }
    let sc = (q4k_byte(s0, s1, s2, j + 4u) & 0xFu)
           | ((q4k_byte(s0, s1, s2, j - 4u) >> 6u) << 4u);
    let m  = (q4k_byte(s0, s1, s2, j + 4u) >> 4u)
           | ((q4k_byte(s0, s1, s2, j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(m));
}

/// Weight `col` of row `row` of a Q4_K table.
fn q4k_value(row: u32, col: u32) -> f32 {
    let base = (row * (uniforms.hidden_size / 256u) + col / 256u) * Q4K_WORDS;
    let e = col % 256u;
    let group = e / 64u;
    let high = (e % 64u) >= 32u;
    let dd = unpack2x16float(embedding_table[base]);
    let sm = q4k_scale_min(
        embedding_table[base + 1u],
        embedding_table[base + 2u],
        embedding_table[base + 3u],
        group * 2u + select(0u, 1u, high),
    );
    let byte = group * 32u + e % 32u;
    let q = (embedding_table[base + 4u + byte / 4u] >> ((byte % 4u) * 8u)) & 0xFFu;
    let n = select(q & 0xFu, q >> 4u, high);
    return (dd.x * sm.x) * f32(n) - dd.y * sm.y;
}

// A Q8_0 block covers 32 weights in 9 words, as the GPU upload repacks it: d
// (f16) in the low half of word 0, then the 32 signed bytes, four a word.
const Q8_WORDS: u32 = 9u;

/// Weight `col` of row `row` of a Q8_0 table.
fn q8_value(row: u32, col: u32) -> f32 {
    let base = (row * (uniforms.hidden_size / 32u) + col / 32u) * Q8_WORDS;
    let e = col % 32u;
    let d = unpack2x16float(embedding_table[base]).x;
    let word = embedding_table[base + 1u + e / 4u];
    let q = bitcast<i32>(word << ((3u - e % 4u) * 8u)) >> 24u;
    return d * f32(q);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    // Launched over a 2D grid when one dimension would exceed 65535
    // workgroups; see gpu_ops::utils::grid_1d.
    let output_idx = global_id.y * grid.x * 256u + global_id.x;

    if (output_idx >= uniforms.output_size) {
        return;
    }

    // Decode 1D output index into 3D coordinates
    let batch_idx = output_idx / uniforms.output_batch_stride;
    let temp = output_idx % uniforms.output_batch_stride;
    let seq_idx = temp / uniforms.output_seq_stride;
    let hidden_idx = temp % uniforms.output_seq_stride;

    // Find the source token ID
    let input_id_idx = batch_idx * uniforms.input_seq_len + seq_idx;
    let token_id = input_ids[input_id_idx];

    if (token_id >= uniforms.vocab_size) {
        output[output_idx] = 0.0;
        return;
    }

    // Calculate source index and read value
    if (uniforms.dtype == 3u) {
        output[output_idx] = q8_value(token_id, hidden_idx);
    } else if (uniforms.dtype == 2u) {
        output[output_idx] = q4k_value(token_id, hidden_idx);
    } else if (uniforms.dtype == 1u) {
        // BF16 path: 2 values packed per u32
        let element_idx = token_id * uniforms.hidden_size + hidden_idx;
        let u32_idx = element_idx / 2u;
        let is_high = (element_idx % 2u) == 1u;
        
        let packed = embedding_table[u32_idx];
        
        if (is_high) {
            output[output_idx] = unpack_bf16_high(packed);
        } else {
            output[output_idx] = unpack_bf16_low(packed);
        }
    } else {
        // F32 
        let source_idx = token_id * uniforms.hidden_size + hidden_idx;
        output[output_idx] = bitcast<f32>(embedding_table[source_idx]);
    }
}