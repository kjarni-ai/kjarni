//! SiLU gating of the fused projection, per row:
//! `out[r, i] = silu(x[r, i]) * x[r, hidden + i]`.

struct Info {
    hidden: u32,
    rows: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> x: array<f32>;          // [rows, 2 * hidden]
@group(0) @binding(2) var<storage, read_write> out: array<f32>;  // [rows, hidden]

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let id = (wg.y * grid.x + wg.x) * 256u + lid.x;
    if (id >= info.rows * info.hidden) { return; }
    let r = id / info.hidden;
    let i = id % info.hidden;
    let g = x[r * 2u * info.hidden + i];
    out[id] = g / (1.0 + exp(-g)) * x[r * 2u * info.hidden + info.hidden + i];
}
