//! SiLU gating of the fused projection: `out[i] = silu(x[i]) * x[hidden + i]`.

struct Info {
    hidden: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> x: array<f32>;          // [2 * hidden]
@group(0) @binding(2) var<storage, read_write> out: array<f32>;  // [hidden]

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let i = (wg.y * grid.x + wg.x) * 256u + lid.x;
    if (i >= info.hidden) { return; }
    let g = x[i];
    out[i] = g / (1.0 + exp(-g)) * x[info.hidden + i];
}
