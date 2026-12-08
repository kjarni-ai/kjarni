//! The rows one expert takes: row `r` of `out` is row `ids[offset + r]` of `x`.

struct Info {
    rows: u32,
    width: u32,
    offset: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> x: array<f32>;       // [tokens, width]
@group(0) @binding(2) var<storage, read> ids: array<u32>;     // every expert's tokens
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [rows, width]

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let idx = (wg.y * grid.x + wg.x) * 64u + lid.x;
    if (idx >= info.rows * info.width) { return; }
    let r = idx / info.width;
    let c = idx % info.width;
    out[idx] = x[ids[info.offset + r] * info.width + c];
}
