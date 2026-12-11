//! The shared expert's contribution: each row of its output times the sigmoid
//! of that token's gate.

struct Info {
    rows: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> s: array<f32>;        // [rows, width]
@group(0) @binding(2) var<storage, read> gate: array<f32>;     // [rows, 1]
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [rows, width]

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let idx = (wg.y * grid.x + wg.x) * 64u + lid.x;
    if (idx >= info.rows * info.width) { return; }
    let g = gate[idx / info.width];
    out[idx] = s[idx] / (1.0 + exp(-g));
}
