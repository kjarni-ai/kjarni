//! Places `count` rows of conv_out's output at `offset` in the windowed
//! hidden state, each plus the sinusoid of its position within its chunk.
//! Rows past `valid`, the tail of a part-second last chunk and the padding of
//! the last window, are zero. Rows past `total` are not written.

struct Info {
    offset: u32,
    count: u32,
    valid: u32,
    total: u32,
    d: u32,
    per_chunk: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> steps: array<f32>;     // [count, d]
@group(0) @binding(2) var<storage, read> positions: array<f32>; // [per_chunk, d]
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>; // [total, d]

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let idx = (wg.y * grid.x + wg.x) * 256u + lid.x;
    if (idx >= info.count * info.d) { return; }
    let local_row = idx / info.d;
    let j = idx % info.d;
    let row = info.offset + local_row;
    if (row >= info.total) { return; }
    var value = 0.0;
    if (row < info.valid) {
        value = steps[idx] + positions[(row % info.per_chunk) * info.d + j];
    }
    hidden[row * info.d + j] = value;
}
