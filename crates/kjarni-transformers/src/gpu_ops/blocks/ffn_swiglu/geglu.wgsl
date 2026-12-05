//! GeGLU activation, as T5 v1.1 (flan-t5, ByT5) uses: gelu(gate) * up, with
//! GELU's tanh approximation (transformers' `gelu_new`).

/// Input from gate projection (W_gate @ x).
@group(0) @binding(0) var<storage, read> a_in: array<f32>;
/// Input from up projection (W_up @ x).
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
/// Output: gelu_new(gate) * up.
@group(0) @binding(2) var<storage, read_write> c_out: array<f32>;

/// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))). The tanh argument is
/// clamped where tanh is already 1 to within f32, as some drivers' tanh
/// overflows for large inputs.
fn gelu_new(x: f32) -> f32 {
    let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(clamp(inner, -15.0, 15.0)));
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    // Launched over a 2D grid when one dimension would exceed 65535
    // workgroups; see gpu_ops::utils::grid_1d.
    let idx = global_id.y * grid.x * 256u + global_id.x;
    if (idx >= arrayLength(&c_out)) {
        return;
    }
    c_out[idx] = gelu_new(a_in[idx]) * b_in[idx];
}
