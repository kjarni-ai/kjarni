//! Adds one expert's outputs into its tokens' rows, each scaled by the
//! token's weight for that expert: row `ids[offset + r]` of `out` gains
//! `weights[offset + r]` times row `r` of `y`. A token appears once per expert,
//! so no two threads of a dispatch write the same element.

struct Info {
    rows: u32,
    width: u32,
    offset: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> y: array<f32>;        // [rows, width]
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>; // [tokens, width]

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
    let i = info.offset + r;
    let at = ids[i] * info.width + c;
    out[at] = out[at] + weights[i] * y[idx];
}
