use crate::cpu::kernels::q_common::BlockQ6_K;
use crate::cpu::kernels::{
    self,
    q_common::{BlockQ4_K, BlockQ5_K, BlockQ8_0, BlockQ8_K, QK_K},
    quantize::quantize_row_q8_k,
};

use half::bf16;
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// One [4 x 3] tile, for callers that have already checked the CPU's features.
///
/// # Safety
///
/// On x86 the CPU must have AVX2 and FMA. See `matmul_block_4x3_f32` for the pointers.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
unsafe fn block_4x3_simd(
    out: *mut f32,
    stride: usize,
    a: *const f32,
    b: *const f32,
    k: usize,
    bias: *const f32,
) {
    unsafe {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        kernels::x86::f32::matmul_block_4x3_f32(out, stride, a, b, k, bias);
        #[cfg(target_arch = "aarch64")]
        kernels::aarch64::f32::matmul_block_4x3_f32_neon(out, stride, a, b, k, bias);
    }
}

/// One input row against `out.len()` weight rows, for callers that have already checked
/// the CPU's features.
///
/// # Safety
///
/// On x86 the CPU must have AVX2 and FMA. `a` must point to `k` floats and `b` to
/// `out.len()` rows of `k` floats.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
unsafe fn vec_f32_simd(out: &mut [f32], a: *const f32, b: *const f32, k: usize) {
    unsafe {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        kernels::x86::f32::matmul_vec_f32(out, a, b, k);
        #[cfg(target_arch = "aarch64")]
        kernels::aarch64::f32::matmul_vec_f32_neon(out, a, b, k);
    }
}

/// One [4 x 3] tile on whatever this CPU has.
///
/// # Safety
///
/// `a` must point to 4 rows and `b` to 3 rows of `k` floats, and `out` must be able to
/// take 3 values on each of 4 rows `stride` apart. `bias` is null or points to 3 floats.
unsafe fn block_4x3_f32(
    out: *mut f32,
    stride: usize,
    a: *const f32,
    b: *const f32,
    k: usize,
    bias: *const f32,
) {
    unsafe {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return kernels::x86::f32::matmul_block_4x3_f32(out, stride, a, b, k, bias);
        }
        #[cfg(target_arch = "aarch64")]
        return kernels::aarch64::f32::matmul_block_4x3_f32_neon(out, stride, a, b, k, bias);

        #[cfg(not(target_arch = "aarch64"))]
        for row in 0..4 {
            for col in 0..3 {
                let mut sum = if bias.is_null() { 0.0 } else { *bias.add(col) };
                for i in 0..k {
                    sum += *a.add(row * k + i) * *b.add(col * k + i);
                }
                *out.add(row * stride + col) = sum;
            }
        }
    }
}

/// Floats per cache line, so that bands of output never share one between threads.
/// Apple's arm64 cores use 128-byte lines; 64 is the common size everywhere else.
const FLOATS_PER_LINE: usize = if cfg!(target_arch = "aarch64") {
    32
} else {
    16
};

/// Computes `C = A @ B^T` for F32 input `A` and Q8_0 quantized weight matrix `B`.
pub fn matmul_2d_cpu_q8_0(a: &ArrayView2<f32>, b_weights: &[BlockQ8_0]) -> Array2<f32> {
    let (m, k) = a.dim();

    // Q8_0 stores 32 int8 values per block with one shared scale factor
    let k_per_block = 32;
    let num_blocks = b_weights.len();

    // Calculate output dimension: total quantized elements / input features
    let n = (num_blocks * k_per_block) / k;
    assert_eq!(
        k % k_per_block,
        0,
        "Input features must be a multiple of the block size"
    );

    let mut c = Array2::<f32>::zeros((m, n));

    // Ensure input is in standard row-major layout for contiguous memory access
    let a_s = a.as_standard_layout();

    if m == 1 {
        // Single input vector: parallelize over output features.

        let a_slice = a_s.as_slice().unwrap();
        let out_slice = c.as_slice_mut().unwrap();

        // Divide output evenly among available threads
        let num_threads = rayon::current_num_threads();
        let chunk_size = n.div_ceil(num_threads);

        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let num_blocks_per_row = k / k_per_block;
                let b_block_start_idx = chunk_idx * chunk_size * num_blocks_per_row;
                let num_blocks_for_chunk = out_chunk.len() * num_blocks_per_row;
                let b_blocks_chunk =
                    &b_weights[b_block_start_idx..b_block_start_idx + num_blocks_for_chunk];

                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::q8_0::matmul_vec_q8_0_avx2(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_blocks_chunk,
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::q8_0::matmul_vec_q8_0_neon(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_blocks_chunk,
                            k,
                        );
                    }
                    kernels::scalar::matmul_vec_q8_0_scalar(out_chunk, a_slice, b_blocks_chunk, k);
                }
            });
    } else {
        c.outer_iter_mut()
            .into_par_iter()
            .zip(a.outer_iter())
            .for_each(|(mut c_row, a_row)| {
                let a_row_slice = a_row.as_slice().unwrap();
                let out_slice = c_row.as_slice_mut().unwrap();

                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::q8_0::matmul_vec_q8_0_avx2(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_weights,
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::q8_0::matmul_vec_q8_0_neon(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_weights,
                            k,
                        );
                    }
                    kernels::scalar::matmul_vec_q8_0_scalar(out_slice, a_row_slice, b_weights, k);
                }
            });
    }
    c
}

/// Computes `C = A @ B^T` for F32 input `A` and BF16 weight matrix `B`.
pub fn matmul_2d_cpu_bf16(a: &ArrayView2<f32>, b_weights: &ArrayView2<bf16>) -> Array2<f32> {
    let (m, k) = a.dim(); // m = batch size, k = input features
    let (n, k2) = b_weights.dim(); // n = output features
    assert_eq!(k, k2, "Matmul dimension mismatch: A[k] != B[k]");

    let mut c = Array2::<f32>::zeros((m, n));

    // Ensure both tensors are in contiguous row-major layout
    let a_s = a.as_standard_layout();
    let b_s = b_weights.as_standard_layout();
    let a_slice = a_s.as_slice().expect("Input tensor 'a' must be contiguous");
    let b_slice = b_s
        .as_slice()
        .expect("Weight tensor 'b' must be contiguous");

    if m == 1 {
        let out_slice = c.as_slice_mut().unwrap();
        let num_threads = rayon::current_num_threads();
        let chunk_size = n.div_ceil(num_threads);

        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let b_row_start_idx = chunk_idx * chunk_size;
                let b_chunk_ptr =
                    unsafe { b_slice.as_ptr().add(b_row_start_idx * k) as *const u16 };

                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::bf16::matmul_vec_bf16(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::bf16::matmul_vec_bf16_neon(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );
                    }
                    // Scalar fallback for other architectures
                    let b_rows = &b_slice[b_row_start_idx * k..];
                    kernels::scalar::matmul_vec_bf16_scalar(
                        out_chunk,
                        a_slice,
                        std::mem::transmute::<&[half::bf16], &[u16]>(b_rows),
                        k,
                    );
                }
            });
    } else {
        c.outer_iter_mut()
            .into_par_iter()
            .zip(a.outer_iter())
            .for_each(|(mut c_row, a_row)| {
                let a_row_slice = a_row.as_slice().unwrap();
                let out_slice = c_row.as_slice_mut().unwrap();

                // Each row computes against all weights
                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::bf16::matmul_vec_bf16(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr() as *const u16,
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::bf16::matmul_vec_bf16_neon(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr() as *const u16,
                            k,
                        );
                    }
                    kernels::scalar::matmul_vec_bf16_scalar(
                        out_slice,
                        a_row_slice,
                        std::mem::transmute::<&[half::bf16], &[u16]>(b_slice),
                        k,
                    );
                }
            });
    }
    c
}

pub fn matmul_2d_cpu_f32_faer(a: &ArrayView2<f32>, b_weights: &ArrayView2<f32>) -> Array2<f32> {
    let (m, k) = a.dim();
    let (n, k2) = b_weights.dim();
    assert_eq!(k, k2, "Matmul dimension mismatch");

    let mut c = Array2::<f32>::zeros((m, n));

    let a_slice = a.as_slice().expect("A must be contiguous");
    let b_slice = b_weights.as_slice().expect("B must be contiguous");
    let c_slice = c.as_slice_mut().expect("C must be contiguous");

    // Remove ::<f32>. Rust infers the types automatically.
    let mat_a = faer::MatRef::from_row_major_slice(a_slice, m, k);
    let mat_b = faer::MatRef::from_row_major_slice(b_slice, n, k);
    let mat_c = faer::MatMut::from_row_major_slice_mut(c_slice, m, n);

    crate::utils::faer_matmul(
        mat_c, // This results in Contiguous x Contiguous dot products
        faer::Accum::Replace,
        mat_a,
        mat_b.transpose(),
        1.0,
        crate::utils::faer_par(),
    );

    c
}

/// No-alloc version of matmul_2d_cpu_f32
pub fn matmul_2d_f32_noalloc(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    output: &mut Array2<f32>,
) {
    let (m, k) = a.dim();
    let (n, k2) = b_weights.dim();

    debug_assert_eq!(
        k, k2,
        "Matmul dimension mismatch: A[k]={} != B[k]={}",
        k, k2
    );
    debug_assert_eq!(
        output.dim(),
        (m, n),
        "Output shape mismatch: expected ({}, {}), got {:?}",
        m,
        n,
        output.dim()
    );
    if let Some(b) = bias {
        debug_assert_eq!(b.len(), n, "Bias length {} != out_features {}", b.len(), n);
    }

    // Ensure inputs are contiguous
    let a_s = a.as_standard_layout();
    let b_s = b_weights.as_standard_layout();
    let a_slice = a_s.as_slice().expect("Input tensor 'a' must be contiguous");
    let b_slice = b_s
        .as_slice()
        .expect("Weight tensor 'b' must be contiguous");

    if m == 1 {
        let out_slice = output.as_slice_mut().unwrap();
        let num_threads = rayon::current_num_threads();
        let chunk_size = n.div_ceil(num_threads);

        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let b_row_start_idx = chunk_idx * chunk_size;
                let b_chunk_ptr = unsafe { b_slice.as_ptr().add(b_row_start_idx * k) };

                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        kernels::x86::f32::matmul_vec_f32(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );

                        // Fuse bias addition
                        if let Some(bias) = bias {
                            let bias_start = b_row_start_idx;
                            for (i, val) in out_chunk.iter_mut().enumerate() {
                                *val += bias[bias_start + i];
                            }
                        }
                        return;
                    }

                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        kernels::aarch64::f32::matmul_vec_f32_neon(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );

                        if let Some(bias) = bias {
                            let bias_start = b_row_start_idx;
                            for (i, val) in out_chunk.iter_mut().enumerate() {
                                *val += bias[bias_start + i];
                            }
                        }
                        return;
                    }

                    // Scalar fallback
                    let b_rows = &b_slice[b_row_start_idx * k..];
                    kernels::scalar::matmul_vec_f32_scalar(out_chunk, a_slice, b_rows, k);

                    if let Some(bias) = bias {
                        let bias_start = b_row_start_idx;
                        for (i, val) in out_chunk.iter_mut().enumerate() {
                            *val += bias[bias_start + i];
                        }
                    }
                }
            });
    } else {
        let bias_slice = bias;

        output
            .outer_iter_mut()
            .into_par_iter()
            .zip(a.outer_iter())
            .for_each(|(mut c_row, a_row)| {
                let a_row_slice = a_row.as_slice().unwrap();
                let out_slice = c_row.as_slice_mut().unwrap();

                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        kernels::x86::f32::matmul_vec_f32(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr(),
                            k,
                        );

                        if let Some(bias) = bias_slice {
                            for (val, &b) in out_slice.iter_mut().zip(bias.iter()) {
                                *val += b;
                            }
                        }
                        return;
                    }

                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        kernels::aarch64::f32::matmul_vec_f32_neon(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr(),
                            k,
                        );

                        if let Some(bias) = bias_slice {
                            for (val, &b) in out_slice.iter_mut().zip(bias.iter()) {
                                *val += b;
                            }
                        }
                        return;
                    }

                    kernels::scalar::matmul_vec_f32_scalar(out_slice, a_row_slice, b_slice, k);

                    if let Some(bias) = bias_slice {
                        for (val, &b) in out_slice.iter_mut().zip(bias.iter()) {
                            *val += b;
                        }
                    }
                }
            });
    }
}

/// No-alloc version of matmul_2d_cpu_f32_batched
pub fn matmul_2d_f32_batched_noalloc(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    output: &mut Array2<f32>,
) {
    let (m, k) = a.dim();
    let (n, k2) = b_weights.dim();

    debug_assert_eq!(
        k, k2,
        "Matmul dimension mismatch: A[k]={} != B[k]={}",
        k, k2
    );
    debug_assert_eq!(
        output.dim(),
        (m, n),
        "Output shape mismatch: expected ({}, {}), got {:?}",
        m,
        n,
        output.dim()
    );
    if let Some(b) = bias {
        debug_assert_eq!(b.len(), n, "Bias length {} != out_features {}", b.len(), n);
    }

    // For single token, use the vec-kernel optimized path
    if m == 1 {
        return matmul_2d_f32_noalloc(a, b_weights, bias, output);
    }

    let a_s = a.as_standard_layout();
    let b_s = b_weights.as_standard_layout();
    let a_slice = a_s.as_slice().expect("Input must be contiguous");
    let b_slice = b_s.as_slice().expect("Weights must be contiguous");
    let c_slice = output.as_slice_mut().expect("Output must be contiguous");

    const BLOCK_SIZE: usize = 64;

    c_slice
        .par_chunks_mut(BLOCK_SIZE * n)
        .zip(a_slice.par_chunks(BLOCK_SIZE * k))
        .for_each(|(out_block, in_block)| {
            let weights_ptr = b_slice.as_ptr();
            let bias_ptr = bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());

            let num_tokens = in_block.len() / k;
            let mut t = 0;

            // 4 tokens × 3 outputs at a time
            while t + 4 <= num_tokens {
                let in_ptr = unsafe { in_block.as_ptr().add(t * k) };
                let mut j = 0;

                // 4x3 kernel loop
                while j + 3 <= n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let out_ptr = unsafe { out_block.as_mut_ptr().add(t * n + j) };
                    let b_ptr = if !bias_ptr.is_null() {
                        unsafe { bias_ptr.add(j) }
                    } else {
                        std::ptr::null()
                    };

                    unsafe { block_4x3_f32(out_ptr, n, in_ptr, w_ptr, k, b_ptr) };
                    j += 3;
                }

                // Remaining output features (n % 3 != 0)
                while j < n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let b_val = if !bias_ptr.is_null() {
                        unsafe { *bias_ptr.add(j) }
                    } else {
                        0.0
                    };

                    for row in 0..4 {
                        let a_row = unsafe { in_ptr.add(row * k) };
                        let dst = unsafe { out_block.as_mut_ptr().add((t + row) * n + j) };

                        let mut sum = 0.0f32;
                        for i in 0..k {
                            sum += unsafe { *a_row.add(i) * *w_ptr.add(i) };
                        }
                        unsafe { *dst = sum + b_val };
                    }
                    j += 1;
                }
                t += 4;
            }

            // remaining tokens (num_tokens % 4 != 0)
            while t < num_tokens {
                let in_ptr = unsafe { in_block.as_ptr().add(t * k) };

                for j in 0..n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let b_val = if !bias_ptr.is_null() {
                        unsafe { *bias_ptr.add(j) }
                    } else {
                        0.0
                    };

                    let mut sum = 0.0f32;
                    for i in 0..k {
                        sum += unsafe { *in_ptr.add(i) * *w_ptr.add(i) };
                    }
                    out_block[t * n + j] = sum + b_val;
                }
                t += 1;
            }
        });
}

/// Computes `C = A @ B^T` for F32 input `A` and F32 weight matrix `B`.
pub fn matmul_2d_cpu_f32(a: &ArrayView2<f32>, b_weights: &ArrayView2<f32>) -> Array2<f32> {
    let (m, k) = a.dim(); // m = batch size, k = input features
    let (n, k2) = b_weights.dim(); // n = output features
    assert_eq!(k, k2, "Matmul dimension mismatch: A[k] != B[k]");

    let mut c = Array2::<f32>::zeros((m, n));

    // Ensure both tensors are in contiguous row-major layout
    let a_s = a.as_standard_layout();
    let b_s = b_weights.as_standard_layout();
    let a_slice = a_s.as_slice().expect("Input tensor 'a' must be contiguous");
    let b_slice = b_s
        .as_slice()
        .expect("Weight tensor 'b' must be contiguous");

    if m == 1 {
        let out_slice = c.as_slice_mut().unwrap();
        let num_threads = rayon::current_num_threads();
        let chunk_size = n.div_ceil(num_threads);

        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                // Calculate pointer to this thread's weight rows
                let b_row_start_idx = chunk_idx * chunk_size;
                let b_chunk_ptr = unsafe { b_slice.as_ptr().add(b_row_start_idx * k) };

                // Dispatch to architecture-specific kernel
                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::f32::matmul_vec_f32(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::f32::matmul_vec_f32_neon(
                            out_chunk,
                            a_slice.as_ptr(),
                            b_chunk_ptr,
                            k,
                        );
                    }
                    // Scalar fallback for other architectures
                    let b_rows = &b_slice[b_row_start_idx * k..];
                    kernels::scalar::matmul_vec_f32_scalar(out_chunk, a_slice, b_rows, k);
                }
            });
    } else {
        c.outer_iter_mut()
            .into_par_iter()
            .zip(a.outer_iter())
            .for_each(|(mut c_row, a_row)| {
                let a_row_slice = a_row.as_slice().unwrap();
                let out_slice = c_row.as_slice_mut().unwrap();

                // Each row computes against all weights
                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return kernels::x86::f32::matmul_vec_f32(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr(),
                            k,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        return kernels::aarch64::f32::matmul_vec_f32_neon(
                            out_slice,
                            a_row_slice.as_ptr(),
                            b_slice.as_ptr(),
                            k,
                        );
                    }
                    kernels::scalar::matmul_vec_f32_scalar(out_slice, a_row_slice, b_slice, k);
                }
            });
    }
    c
}

/// Computes `C = A @ B^T` for F32 input `A` and F32 weight matrix `B`.
pub fn matmul_2d_cpu_f32_batched(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
) -> Array2<f32> {
    let (m, k) = a.dim();
    let (n, k2) = b_weights.dim();
    assert_eq!(
        k, k2,
        "Matmul dimension mismatch: A[k]={} != B[k]={}",
        k, k2
    );

    if let Some(b) = bias {
        assert_eq!(b.len(), n, "Bias length {} != out_features {}", b.len(), n);
    }

    if m == 1 {
        let mut result = matmul_2d_cpu_f32(a, b_weights);
        if let Some(b) = bias {
            let out_slice = result.as_slice_mut().unwrap();
            for (i, val) in out_slice.iter_mut().enumerate() {
                *val += b[i];
            }
        }
        return result;
    }

    let mut c = Array2::<f32>::zeros((m, n));

    let a_s = a.as_standard_layout();
    let b_s = b_weights.as_standard_layout();
    let a_slice = a_s.as_slice().expect("Input must be contiguous");
    let b_slice = b_s.as_slice().expect("Weights must be contiguous");
    let c_slice = c.as_slice_mut().expect("Output must be contiguous");

    const BLOCK_SIZE: usize = 64;

    c_slice
        .par_chunks_mut(BLOCK_SIZE * n)
        .zip(a_slice.par_chunks(BLOCK_SIZE * k))
        .for_each(|(out_block, in_block)| {
            let weights_ptr = b_slice.as_ptr();
            let bias_ptr = bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());

            let num_tokens = in_block.len() / k;
            let mut t = 0;

            while t + 4 <= num_tokens {
                let in_ptr = unsafe { in_block.as_ptr().add(t * k) };
                let mut j = 0;

                // 4x3 kernel loop
                while j + 3 <= n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let out_ptr = unsafe { out_block.as_mut_ptr().add(t * n + j) };
                    let b_ptr = if !bias_ptr.is_null() {
                        unsafe { bias_ptr.add(j) }
                    } else {
                        std::ptr::null()
                    };

                    unsafe { block_4x3_f32(out_ptr, n, in_ptr, w_ptr, k, b_ptr) };
                    j += 3;
                }

                // Remaining output features (n % 3 != 0)
                while j < n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let b_val = if !bias_ptr.is_null() {
                        unsafe { *bias_ptr.add(j) }
                    } else {
                        0.0
                    };

                    for row in 0..4 {
                        let a_row = unsafe { in_ptr.add(row * k) };
                        let dst = unsafe { out_block.as_mut_ptr().add((t + row) * n + j) };

                        let mut sum = 0.0f32;
                        for i in 0..k {
                            sum += unsafe { *a_row.add(i) * *w_ptr.add(i) };
                        }
                        unsafe { *dst = sum + b_val };
                    }
                    j += 1;
                }
                t += 4;
            }

            while t < num_tokens {
                let in_ptr = unsafe { in_block.as_ptr().add(t * k) };

                for j in 0..n {
                    let w_ptr = unsafe { weights_ptr.add(j * k) };
                    let b_val = if !bias_ptr.is_null() {
                        unsafe { *bias_ptr.add(j) }
                    } else {
                        0.0
                    };

                    let mut sum = 0.0f32;
                    for i in 0..k {
                        sum += unsafe { *in_ptr.add(i) * *w_ptr.add(i) };
                    }
                    out_block[t * n + j] = sum + b_val;
                }
                t += 1;
            }
        });

    c
}

/// Computes `C = A @ B^T` for F32 input `A` and Q4_K quantized weight matrix `B`.
///
/// The activations are quantised to Q8_K once per input row and the dot products run
/// in the integer domain, which is what llama.cpp does. Measured on a real 8192x3072
/// `ffn_gate` on an i7-13700, both paths across the rayon pool, that is 105 GB/s
/// against 54 for expanding every 4-bit weight to f32 first: 1.95x.
///
/// The cost is that the activations pass through int8. On real weights that is about
/// 0.2% relative error, rising to roughly 2% when one large activation stretches the
/// absmax scale of its 256-wide block. `matmul_2d_cpu_q6_k` has always worked this
/// way, so this makes the two quantised CPU paths consistent rather than introducing
/// a new compromise. `x86::q4_k::matmul_vec_q4_k_avx2` still holds the exact f32 path
/// for anything that needs it.
pub fn matmul_2d_cpu_q4_k(a: &ArrayView2<f32>, b_weights: &[BlockQ4_K]) -> Array2<f32> {
    let (m, k) = a.dim();
    let blocks_per_row = k / QK_K;
    let n = (b_weights.len() * QK_K) / k;

    let mut c = Array2::<f32>::zeros((m, n));
    let a_s = a.as_standard_layout();

    // Feature detection once, not once per output row.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let has_neon = std::arch::is_aarch64_feature_detected!("neon");

    // One output row: the weight row against an already-quantised input row.
    let dot = |w_row: &[BlockQ4_K], a_q8: &[BlockQ8_K]| -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2 {
            return unsafe { kernels::x86::q4k_q8k::vec_dot_q4k_q8k_avx2(k, w_row, a_q8) };
        }
        #[cfg(target_arch = "aarch64")]
        if has_neon {
            return unsafe { kernels::aarch64::q4k_q8k::vec_dot_q4k_q8k_neon(k, w_row, a_q8) };
        }
        kernels::scalar::vec_dot_q4k_q8k_scalar(k, w_row, a_q8)
    };

    let rows_into = |out: &mut [f32], first_row: usize, a_q8: &[BlockQ8_K]| {
        for (j, o) in out.iter_mut().enumerate() {
            let start = (first_row + j) * blocks_per_row;
            *o = dot(&b_weights[start..start + blocks_per_row], a_q8);
        }
    };

    if m == 1 {
        let a_slice = a_s.as_slice().unwrap();
        // Quantised once and shared by every thread: the cost is amortised over all
        // `n` output rows, which is why the integer path wins despite the extra pass.
        let a_q8 = quantize_row_q8_k(a_slice);

        let out_slice = c.as_slice_mut().unwrap();
        let chunk_size = n.div_ceil(rayon::current_num_threads());
        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                rows_into(out_chunk, chunk_idx * chunk_size, &a_q8);
            });
    } else {
        c.outer_iter_mut()
            .into_par_iter()
            .zip(a.outer_iter())
            .for_each(|(mut c_row, a_row)| {
                let a_q8 = quantize_row_q8_k(a_row.as_slice().unwrap());
                rows_into(c_row.as_slice_mut().unwrap(), 0, &a_q8);
            });
    }
    c
}

/// Computes `C = A @ B^T` for F32 input `A` and Q6_K quantized weight matrix `B`.
pub fn matmul_2d_cpu_q6_k2(input: &ArrayView2<f32>, weights: &[BlockQ6_K]) -> Array2<f32> {
    let (m, k) = input.dim();

    // Q6_K uses 256 elements per block
    let num_blocks_per_row = k / 256;
    let out_features = weights.len() / num_blocks_per_row;
    let mut output = Array2::zeros((m, out_features));

    if m == 1 {
        let r = input.row(0);
        let a_slice = r.as_slice().unwrap();
        let out_slice = output.as_slice_mut().unwrap();

        out_slice
            .par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                unsafe {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        // Calculate block range for this chunk
                        let start_row = chunk_idx * 64;
                        let block_start = start_row * num_blocks_per_row;
                        let block_count = out_chunk.len() * num_blocks_per_row;

                        kernels::x86::q6_k::matmul_vec_q6_k_avx2(
                            out_chunk,
                            a_slice.as_ptr(),
                            &weights[block_start..block_start + block_count],
                            k,
                        )
                    }
                    // scalar fallback ?
                }
            });
    } else {
        output
            .outer_iter_mut()
            .into_par_iter()
            .zip(input.outer_iter())
            .for_each(|(mut out_row, in_row)| {
                let a_slice = in_row.as_slice().unwrap();

                // Quantize input row to Q8_K format for dot product
                let a_q8 = quantize_row_q8_k(a_slice);

                let out_slice = out_row.as_slice_mut().unwrap();
                for (i, out_val) in out_slice.iter_mut().enumerate() {
                    let start = i * num_blocks_per_row;
                    let end = start + num_blocks_per_row;
                    let w_row = &weights[start..end];

                    // Compute dot product using scalar kernel
                    *out_val = kernels::scalar::vec_dot_q6k_q8k_scalar(k, w_row, &a_q8);
                }
            });
    }

    output
}

/// Computes `C = A @ B^T` for F32 input `A` and Q5_K quantized weight matrix `B`.
///
/// The activations are quantised to Q8_K and the dot products run on integers, as
/// for Q4_K and Q6_K. Q4_K_M files use Q5_K for some of their larger tensors.
pub fn matmul_2d_cpu_q5_k(input: &ArrayView2<f32>, weights: &[BlockQ5_K]) -> Array2<f32> {
    let (m, k) = input.dim();
    let blocks_per_row = k / QK_K;
    let n = weights.len() / blocks_per_row;
    let mut output = Array2::zeros((m, n));
    let input = input.as_standard_layout();

    let rows_into = |out: &mut [f32], first_row: usize, a_q8: &[BlockQ8_K]| {
        for (j, o) in out.iter_mut().enumerate() {
            let start = (first_row + j) * blocks_per_row;
            *o = dot_q5k_q8k(k, &weights[start..start + blocks_per_row], a_q8);
        }
    };

    if m == 1 {
        let a_q8 = quantize_row_q8_k(input.as_slice().unwrap());
        let chunk_size = n.div_ceil(rayon::current_num_threads()).max(1);
        output
            .as_slice_mut()
            .unwrap()
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk, out)| rows_into(out, chunk * chunk_size, &a_q8));
    } else {
        output
            .outer_iter_mut()
            .into_par_iter()
            .zip(input.outer_iter())
            .for_each(|(mut out_row, in_row)| {
                let a_q8 = quantize_row_q8_k(in_row.as_slice().unwrap());
                rows_into(out_row.as_slice_mut().unwrap(), 0, &a_q8);
            });
    }
    output
}

/// One Q6_K weight row against a quantised activation row.
#[inline]
fn dot_q6k_q8k(k: usize, w_row: &[BlockQ6_K], a_q8: &[BlockQ8_K]) -> f32 {
    // SAFETY: every aarch64 target Kjarni builds for has NEON enabled at compile time.
    #[cfg(target_arch = "aarch64")]
    return unsafe { kernels::aarch64::q6k_q8k::vec_dot_q6k_q8k_neon(k, w_row, a_q8) };
    // SAFETY: AVX2 was detected; the slices hold k / 256 blocks each.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { kernels::x86::k_quants::vec_dot_q6k_q8k_avx2(k, w_row, a_q8) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    kernels::scalar::vec_dot_q6k_q8k_scalar(k, w_row, a_q8)
}

/// One Q5_K weight row against a quantised activation row.
#[inline]
fn dot_q5k_q8k(k: usize, w_row: &[BlockQ5_K], a_q8: &[BlockQ8_K]) -> f32 {
    // SAFETY: AVX2 was detected; the slices hold k / 256 blocks each.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { kernels::x86::k_quants::vec_dot_q5k_q8k_avx2(k, w_row, a_q8) };
    }
    kernels::scalar::vec_dot_q5k_q8k_scalar(k, w_row, a_q8)
}

/// Computes `C = A @ B^T` for F32 input `A` and Q6_K quantized weight matrix `B`.
pub fn matmul_2d_cpu_q6_k(input: &ArrayView2<f32>, weights: &[BlockQ6_K]) -> Array2<f32> {
    let (m, k) = input.dim();

    // Q6_K uses 256 elements per block (QK_K constant)
    let num_blocks_per_row = k / QK_K;
    let out_features = weights.len() / num_blocks_per_row;

    let mut output = Array2::zeros((m, out_features));

    if m == 1 {
        let r = input.row(0);
        let a_slice = r.as_slice().unwrap();
        let out_slice = output.as_slice_mut().unwrap();

        // Quantize input to Q8_K format once (shared across all threads)
        let a_q8 = quantize_row_q8_k(a_slice);

        // Divide output evenly among threads
        let num_threads = rayon::current_num_threads();
        let chunk_size = out_features.div_ceil(num_threads);

        out_slice
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                for (j, out_val) in out_chunk.iter_mut().enumerate() {
                    // Map local index to global output index
                    let i = chunk_idx * chunk_size + j;

                    // Extract weight blocks for this output feature
                    let start = i * num_blocks_per_row;
                    let end = start + num_blocks_per_row;
                    let w_row = &weights[start..end];

                    // Compute Q6_K x Q8_K dot product
                    *out_val = dot_q6k_q8k(k, w_row, &a_q8);
                }
            });
    } else {
        output
            .outer_iter_mut()
            .into_par_iter()
            .zip(input.outer_iter())
            .for_each(|(mut out_row, in_row)| {
                let a_slice = in_row.as_slice().unwrap();
                let a_q8 = quantize_row_q8_k(a_slice);

                let out_slice = out_row.as_slice_mut().unwrap();
                for (i, out_val) in out_slice.iter_mut().enumerate() {
                    let start = i * num_blocks_per_row;
                    let end = start + num_blocks_per_row;
                    let w_row = &weights[start..end];
                    *out_val = dot_q6k_q8k(k, w_row, &a_q8);
                }
            });
    }

    output
}

/// C[..m, ..n] = A[m, k] @ W[n, k]^T + bias, writing into a caller-owned buffer.
///
/// faer has no bias argument and needs exact dimensions, so the output is viewed
/// as its first `m * n` elements. Nothing here allocates: every matrix is a
/// borrowed view over memory the caller already owns.
pub fn matmul_2d_f32_faer_noalloc(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    output: &mut Array2<f32>,
) {
    use rayon::prelude::*;

    let (m, k) = a.dim();
    let (n, _) = b_weights.dim();

    let a_slice = a.to_slice().expect("input must be contiguous");
    let w_slice = b_weights.to_slice().expect("weights must be contiguous");
    let out_slice = &mut output.as_slice_mut().expect("output must be contiguous")[..m * n];

    {
        let a_f = faer::MatRef::from_row_major_slice(a_slice, m, k);
        let b_f = faer::MatRef::from_row_major_slice(w_slice, n, k);
        let c_f = faer::MatMut::from_row_major_slice_mut(out_slice, m, n);
        crate::utils::faer_matmul(
            c_f,
            faer::Accum::Replace,
            a_f,
            b_f.transpose(),
            1.0f32,
            crate::utils::faer_par(),
        );
    }

    if let Some(b) = bias {
        out_slice.par_chunks_mut(n).for_each(|row| {
            for (v, &bv) in row.iter_mut().zip(b.iter()) {
                *v += bv;
            }
        });
    }
}

/// Vector-kernel matmul parallelised over output columns instead of rows.
///
/// The row-parallel path gives every task a whole row of A and streams the entire
/// weight matrix past it, so at m rows the weights are pulled through cache m
/// times, and when m is below the thread count most threads get nothing. A
/// MiniLM encode of 18 tokens runs about 70 MFLOP per layer in a millisecond,
/// which is 2.9 GFLOP/s per thread against a per-core peak near 160, and
/// profiling puts 15% of that encode in crossbeam and rayon bookkeeping.
///
/// Splitting by column instead gives each thread its own band of weights, read
/// once and reused across every row, and all threads get equal work regardless
/// of m. Bands are multiples of a cache line so that two threads never share a
/// line of the output.
///
/// Falls back to the row-parallel path where the AVX2 kernel is unavailable.
pub fn matmul_2d_f32_noalloc_par_n(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    output: &mut Array2<f32>,
) {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    return matmul_2d_f32_noalloc(a, b_weights, bias, output);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return matmul_2d_f32_noalloc(a, b_weights, bias, output);
        }

        let (m, k) = a.dim();
        let (n, k2) = b_weights.dim();
        debug_assert_eq!(k, k2);
        debug_assert_eq!(output.dim(), (m, n));

        let a_s = a.as_standard_layout();
        let b_s = b_weights.as_standard_layout();
        let a_slice = a_s.as_slice().expect("input must be contiguous");
        let b_slice = b_s.as_slice().expect("weights must be contiguous");

        struct OutPtr(*mut f32);
        // SAFETY: each task writes only its own band of columns, and the bands are
        // disjoint, so no two threads touch the same element.
        unsafe impl Send for OutPtr {}
        unsafe impl Sync for OutPtr {}
        let out = OutPtr(output.as_mut_ptr());

        let threads = rayon::current_num_threads();
        let band = n.div_ceil(threads).div_ceil(FLOATS_PER_LINE).max(1) * FLOATS_PER_LINE;

        (0..n.div_ceil(band)).into_par_iter().for_each(|bi| {
            let out = &out;
            let j0 = bi * band;
            let j_end = (j0 + band).min(n);
            let width = j_end - j0;

            unsafe {
                let b_band = b_slice.as_ptr().add(j0 * k);
                for t in 0..m {
                    let dst = std::slice::from_raw_parts_mut(out.0.add(t * n + j0), width);
                    vec_f32_simd(dst, a_slice.as_ptr().add(t * k), b_band, k);
                    if let Some(bs) = bias {
                        for (i, v) in dst.iter_mut().enumerate() {
                            *v += bs[j0 + i];
                        }
                    }
                }
            }
        });
    }
}

/// Column-parallel matmul using the 4x3 register tile.
///
/// Same band structure as [`matmul_2d_f32_noalloc_par_n`], but each band is
/// worked in 4 row by 3 column tiles instead of one output at a time. The tile
/// does 12 FMAs per 7 loads where the vector kernel does one per two, and since
/// the inner loop was restructured to hold three weight vectors and stream the
/// input rows it fits the sixteen AVX2 registers exactly, with no stack traffic.
///
/// Rows past a multiple of four, and columns past a multiple of three inside a
/// band, fall back to the vector kernel.
pub fn matmul_2d_f32_tile43_par_n(
    a: &ArrayView2<f32>,
    b_weights: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    output: &mut Array2<f32>,
) {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    return matmul_2d_f32_noalloc(a, b_weights, bias, output);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return matmul_2d_f32_noalloc(a, b_weights, bias, output);
        }

        let (m, k) = a.dim();
        let (n, k2) = b_weights.dim();
        debug_assert_eq!(k, k2);
        debug_assert_eq!(output.dim(), (m, n));

        let a_s = a.as_standard_layout();
        let b_s = b_weights.as_standard_layout();
        let a_slice = a_s.as_slice().expect("input must be contiguous");
        let b_slice = b_s.as_slice().expect("weights must be contiguous");

        struct OutPtr(*mut f32);
        // SAFETY: each task writes only its own band of columns, and the bands
        // are disjoint, so no two threads touch the same element.
        unsafe impl Send for OutPtr {}
        unsafe impl Sync for OutPtr {}
        let out = OutPtr(output.as_mut_ptr());

        let threads = rayon::current_num_threads();
        let band = n.div_ceil(threads).div_ceil(FLOATS_PER_LINE).max(1) * FLOATS_PER_LINE;

        (0..n.div_ceil(band)).into_par_iter().for_each(|bi| {
            let out = &out;
            let j0 = bi * band;
            let j_end = (j0 + band).min(n);
            let bias_ptr = bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());

            unsafe {
                let base = out.0;
                let mut t = 0;

                while t + 4 <= m {
                    let in_ptr = a_slice.as_ptr().add(t * k);
                    let mut j = j0;

                    while j + 3 <= j_end {
                        block_4x3_simd(
                            base.add(t * n + j),
                            n,
                            in_ptr,
                            b_slice.as_ptr().add(j * k),
                            k,
                            if bias_ptr.is_null() {
                                std::ptr::null()
                            } else {
                                bias_ptr.add(j)
                            },
                        );
                        j += 3;
                    }

                    if j < j_end {
                        for row in 0..4 {
                            let dst = std::slice::from_raw_parts_mut(
                                base.add((t + row) * n + j),
                                j_end - j,
                            );
                            vec_f32_simd(dst, in_ptr.add(row * k), b_slice.as_ptr().add(j * k), k);
                            if !bias_ptr.is_null() {
                                for (i, v) in dst.iter_mut().enumerate() {
                                    *v += *bias_ptr.add(j + i);
                                }
                            }
                        }
                    }
                    t += 4;
                }

                while t < m {
                    let dst = std::slice::from_raw_parts_mut(base.add(t * n + j0), j_end - j0);
                    vec_f32_simd(
                        dst,
                        a_slice.as_ptr().add(t * k),
                        b_slice.as_ptr().add(j0 * k),
                        k,
                    );
                    if !bias_ptr.is_null() {
                        for (i, v) in dst.iter_mut().enumerate() {
                            *v += *bias_ptr.add(j0 + i);
                        }
                    }
                    t += 1;
                }
            }
        });
    }
}

#[cfg(test)]
mod matmul_tests {
    use super::*;
    use ndarray::Array2;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn faer_matmul_clears_upper_state() {
        use std::arch::x86_64::{__cpuid, __cpuid_count, _mm256_zeroupper, _xgetbv};

        // Keep the GEMM and the register check on the same worker.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let a = Array2::from_elem((64, 64), 0.5);
                let w = Array2::from_elem((76, 64), 0.25);
                let mut out = Array2::zeros((64, 76));
                if !is_x86_feature_detected!("avx") || !is_x86_feature_detected!("xsave") {
                    return;
                }
                // SAFETY: AVX is available. XGETBV(1) also needs CPUID.(0xD,1):EAX[2].
                unsafe {
                    if __cpuid(0).eax < 0xD || __cpuid_count(0xD, 1).eax & 4 == 0 {
                        return;
                    }
                    _mm256_zeroupper();
                    // Some hypervisors do not report a clean baseline.
                    if _xgetbv(1) & 4 != 0 {
                        return;
                    }
                }
                matmul_2d_f32_faer_noalloc(&a.view(), &w.view(), None, &mut out);
                // SAFETY: XGETBV(1) was checked on this worker above.
                let in_use = unsafe { _xgetbv(1) };
                assert_eq!(in_use & 4, 0, "YMM upper halves still in use after GEMM");
                assert!(out.iter().all(|&x| x == 8.0));
            });
    }

    fn make_input(rows: usize, cols: usize, seed: usize) -> Array2<f32> {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i + seed) % 1000) as f32 * 0.001 - 0.5)
            .collect();
        Array2::from_shape_vec((rows, cols), data).unwrap()
    }

    fn make_bias(n: usize, base: f32) -> Vec<f32> {
        (0..n).map(|i| base + i as f32 * 0.0001).collect()
    }

    fn max_diff(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn mean_diff(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
        let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
        sum / a.len() as f32
    }

    fn reference_matmul_with_bias(
        a: &ArrayView2<f32>,
        b: &ArrayView2<f32>,
        bias: Option<&[f32]>,
    ) -> Array2<f32> {
        let mut result = matmul_2d_cpu_f32(a, b);
        if let Some(bias) = bias {
            for mut row in result.rows_mut() {
                for (val, &b) in row.iter_mut().zip(bias.iter()) {
                    *val += b;
                }
            }
        }
        result
    }

    #[test]
    fn test_f32_decode_tiny() {
        let (m, k, n) = (1, 4, 4);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let result = matmul_2d_cpu_f32(&a.view(), &b.view());
        assert_eq!(result.dim(), (m, n));
        println!("\n=== F32 Decode Tiny (m={}, k={}, n={}) ===", m, k, n);
        println!("Output shape: {:?}", result.dim());
    }

    #[test]
    fn test_f32_decode_medium() {
        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let result = matmul_2d_cpu_f32(&a.view(), &b.view());
        assert_eq!(result.dim(), (m, n));
        println!("\n=== F32 Decode Medium (m={}, k={}, n={}) ===", m, k, n);
    }

    #[test]
    fn test_f32_prefill_small() {
        let (m, k, n) = (8, 64, 128);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let result = matmul_2d_cpu_f32(&a.view(), &b.view());

        assert_eq!(result.dim(), (m, n));
        println!("\n=== F32 Prefill Small (m={}, k={}, n={}) ===", m, k, n);
    }

    #[test]
    fn test_batched_parity_tiny_no_bias() {
        let (m, k, n) = (4, 4, 3);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Tiny No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_tiny_with_bias() {
        let (m, k, n) = (4, 4, 3);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Tiny With Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_small_no_bias() {
        let (m, k, n) = (8, 32, 12); // n=12 is divisible by 3
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Small No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_small_remainder_outputs() {
        // Tests output remainder loop (n % 3 != 0)
        let (m, k, n) = (8, 32, 14); // n=14 leaves remainder of 2
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Small Remainder Outputs (m={}, k={}, n={}, n%3={}) ===",
            m,
            k,
            n,
            n % 3
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_small_remainder_tokens() {
        // Tests token cleanup loop (m % 4 != 0)
        let (m, k, n) = (10, 32, 12); // m=10 leaves remainder of 2 tokens
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Small Remainder Tokens (m={}, k={}, m%4={}) ===",
            m,
            k,
            m % 4
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_small_both_remainders() {
        // Tests both remainder loops
        let (m, k, n) = (10, 32, 14); // m%4=2, n%3=2
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Both Remainders (m={}, k={}, n={}, m%4={}, n%3={}) ===",
            m,
            k,
            n,
            m % 4,
            n % 3
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_medium_no_bias() {
        let (m, k, n) = (64, 128, 256);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        let mean = mean_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Medium No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_medium_with_bias() {
        let (m, k, n) = (64, 128, 256);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        let diff = max_diff(&expected, &actual);
        let mean = mean_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Medium With Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_large_no_bias() {
        let (m, k, n) = (120 * 24, 384, 384); // batch=120, seq=24
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        let mean = mean_diff(&expected, &actual);
        println!("\n=== Batched Parity Large (m={}, k={}, n={}) ===", m, k, n);
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-3, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_minilm_ffn() {
        let (m, k, n) = (120 * 24, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        let diff = max_diff(&expected, &actual);
        let mean = mean_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity MiniLM FFN (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-3, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_parity_non_aligned_k() {
        let (m, k, n) = (8, 37, 12);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), None);

        let diff = max_diff(&expected, &actual);
        println!(
            "\n=== Batched Parity Non-Aligned K (k={}, k%8={}) ===",
            k,
            k % 8
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_single_token_fallback() {
        // m=1 should fall back to decode path
        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let actual = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        let diff = max_diff(&expected, &actual);
        println!("\n=== Batched Single Token Fallback ===");
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_bf16_decode() {
        use half::bf16;

        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b_f32 = make_input(n, k, 100);
        let b_bf16: Array2<bf16> = b_f32.mapv(bf16::from_f32);

        let result = matmul_2d_cpu_bf16(&a.view(), &b_bf16.view());
        let expected = matmul_2d_cpu_f32(&a.view(), &b_f32.view());
        let diff = max_diff(&expected, &result);

        println!("\n=== BF16 Decode (m={}, k={}, n={}) ===", m, k, n);
        println!("Max diff vs F32: {:.2e}", diff);
        assert!(diff < 1e-2, "BF16 diff {} too large", diff);
    }

    #[test]
    fn test_bf16_prefill() {
        use half::bf16;

        let (m, k, n) = (32, 384, 1536);
        let a = make_input(m, k, 0);
        let b_f32 = make_input(n, k, 100);
        let b_bf16: Array2<bf16> = b_f32.mapv(bf16::from_f32);

        let result = matmul_2d_cpu_bf16(&a.view(), &b_bf16.view());
        let expected = matmul_2d_cpu_f32(&a.view(), &b_f32.view());
        let diff = max_diff(&expected, &result);

        println!("\n=== BF16 Prefill (m={}, k={}, n={}) ===", m, k, n);
        println!("Max diff vs F32: {:.2e}", diff);
        assert!(diff < 1e-2, "BF16 diff {} too large", diff);
    }

    #[test]
    fn test_noalloc_decode_no_bias() {
        let (m, k, n) = (1, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), None, &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Decode No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_decode_with_bias() {
        let (m, k, n) = (1, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Decode With Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_decode_ffn_dims() {
        // FFN up-projection: 384 -> 1536
        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Decode FFN Dims (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_small_batch_no_bias() {
        let (m, k, n) = (16, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), None, &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Small Batch No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_small_batch_with_bias() {
        let (m, k, n) = (16, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Small Batch With Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_medium_batch() {
        let (m, k, n) = (256, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== No-Alloc Medium Batch (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_single_token_fallback() {
        // Should fall back to vec kernel
        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!("\n=== Batched No-Alloc Single Token Fallback ===");
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_tiny_no_bias() {
        let (m, k, n) = (4, 4, 3);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), None, &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Tiny No Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_tiny_with_bias() {
        let (m, k, n) = (4, 4, 3);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Tiny With Bias (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_remainder_outputs() {
        // n % 3 != 0
        let (m, k, n) = (8, 32, 14);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Remainder Outputs (n={}, n%3={}) ===",
            n,
            n % 3
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_remainder_tokens() {
        // m % 4 != 0
        let (m, k, n) = (10, 32, 12);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Remainder Tokens (m={}, m%4={}) ===",
            m,
            m % 4
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_both_remainders() {
        // m % 4 != 0 AND n % 3 != 0
        let (m, k, n) = (10, 32, 14);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Both Remainders (m%4={}, n%3={}) ===",
            m % 4,
            n % 3
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_medium() {
        let (m, k, n) = (64, 128, 256);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        let mean = mean_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Medium (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-4, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_large_minilm() {
        // MiniLM-like dimensions
        let (m, k, n) = (120 * 24, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        let mean = mean_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Large MiniLM (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-3, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_minilm_ffn() {
        // MiniLM FFN dimensions
        let (m, k, n) = (120 * 24, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), Some(&bias));
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        let mean = mean_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc MiniLM FFN (m={}, k={}, n={}) ===",
            m, k, n
        );
        println!("Max diff:  {:.2e}", diff);
        println!("Mean diff: {:.2e}", mean);
        assert!(diff < 1e-3, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_batched_noalloc_non_aligned_k() {
        // k % 8 != 0 (tests SIMD remainder in 4x3 kernel)
        let (m, k, n) = (8, 37, 12);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);

        let expected = reference_matmul_with_bias(&a.view(), &b.view(), None);
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), None, &mut output);

        let diff = max_diff(&expected, &output);
        println!(
            "\n=== Batched No-Alloc Non-Aligned K (k={}, k%8={}) ===",
            k,
            k % 8
        );
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-5, "Max diff {} exceeds tolerance", diff);
    }

    #[test]
    fn test_noalloc_matches_allocating_decode() {
        let (m, k, n) = (1, 384, 1536);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        // Allocating version
        let mut expected = matmul_2d_cpu_f32(&a.view(), &b.view());
        for (val, &b) in expected.as_slice_mut().unwrap().iter_mut().zip(bias.iter()) {
            *val += b;
        }

        // No-alloc version
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!("\n=== No-Alloc Matches Allocating (Decode) ===");
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "No-alloc should match allocating exactly");
    }

    #[test]
    fn test_noalloc_matches_allocating_batched() {
        let (m, k, n) = (256, 384, 384);
        let a = make_input(m, k, 0);
        let b = make_input(n, k, 100);
        let bias = make_bias(n, 0.01);

        // Allocating version
        let expected = matmul_2d_cpu_f32_batched(&a.view(), &b.view(), Some(&bias));

        // No-alloc version
        let mut output = Array2::zeros((m, n));
        matmul_2d_f32_batched_noalloc(&a.view(), &b.view(), Some(&bias), &mut output);

        let diff = max_diff(&expected, &output);
        println!("\n=== No-Alloc Matches Allocating (Batched) ===");
        println!("Max diff: {:.2e}", diff);
        assert!(diff < 1e-6, "No-alloc should match allocating exactly");
    }
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod q6k_path_tests {
    use super::*;
    use crate::weights::ModelWeights;

    /// What the two Q6_K decode paths actually cost, measured on real weights.
    ///
    /// A Q4_K_M file is 42% Q6_K by bytes -- `token_embd`, `output`, and half of
    /// `ffn_down` and `attn_v` -- so whichever path runs here decides a large share of
    /// decode, not a rounding error.
    ///
    /// `matmul_2d_cpu_q6_k` (wired into `LinearLayer::forward`) squeezes the activations
    /// to int8 with `quantize_row_q8_k` and calls `vec_dot_q6k_q8k_scalar`. That name is
    /// misleading: LLVM auto-vectorises it into packed SSE2 integer code (`pmullw`,
    /// `pmaddwd`, `punpcklbw`), which is why it is not the disaster it looks like.
    ///
    /// `matmul_2d_cpu_q6_k2` keeps the activations in f32 and calls the hand-written
    /// AVX2 kernel. It is the more accurate of the two by four orders of magnitude, and
    /// measured interleaved on this machine it is also marginally faster.
    ///
    /// The scalar kernel is not buggy: given the same Q8_K blocks it reproduces exact
    /// arithmetic to ~2e-4. The entire gap is the activation quantisation in front of it,
    /// which is why the error grows with the size of the largest activation.
    #[test]
    fn q6k_int8_activation_cost_against_the_f32_path() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            println!("Skipping: needs AVX2+FMA");
            return;
        }
        let path = crate::test_models::llama32_3b_q4km();
        let w = ModelWeights::new(&path).unwrap();
        assert_eq!(
            w.tensor_dtype("output.weight").unwrap(),
            crate::tensor::DType::Q6_K
        );

        let k = 3072usize;
        let rows = 256usize;
        let blocks_per_row = k / 256;
        let all: Vec<BlockQ6_K> = w
            .with_raw_tensor("output.weight", |v| {
                Ok(
                    bytemuck::cast_slice::<u8, BlockQ6_K>(&v.bytes)[..rows * blocks_per_row]
                        .to_vec(),
                )
            })
            .unwrap();

        let mut base = vec![0.0f32; k];
        let mut state = 0x2545F4914F6CDD1Du64;
        for x in base.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // 24 bits mapped onto [-1, 1], the scale a post-RMSNorm hidden state has.
            *x = ((state >> 40) as f32 / 8_388_608.0) - 1.0;
        }

        // Absmax int8 spends its whole range on the largest element of the block, so a
        // single outlier coarsens every other value sharing it. Sweeping the outlier is
        // sweeping the only axis that matters.
        for outlier in [0.0f32, 3.0, 10.0, 30.0] {
            let mut a = base.clone();
            if outlier > 0.0 {
                a[11] = outlier;
            }
            let input = ndarray::Array2::from_shape_vec((1, k), a.clone()).unwrap();

            let mut exact = vec![0.0f64; rows];
            let mut wf = [0.0f32; 256];
            for (r, e) in exact.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for b in 0..blocks_per_row {
                    crate::cpu::kernels::dequantize::dequantize_q6_k_block(
                        &all[r * blocks_per_row + b],
                        &mut wf,
                    );
                    for j in 0..256 {
                        acc += wf[j] as f64 * a[b * 256 + j] as f64;
                    }
                }
                *e = acc;
            }

            let wired = matmul_2d_cpu_q6_k(&input.view(), &all);
            let avx2 = matmul_2d_cpu_q6_k2(&input.view(), &all);
            let err = |got: &ndarray::Array2<f32>| {
                (0..rows).fold(0.0f64, |worst, r| {
                    worst.max((got[[0, r]] as f64 - exact[r]).abs() / exact[r].abs().max(1.0))
                })
            };
            let (e_wired, e_avx2) = (err(&wired), err(&avx2));
            println!("  outlier {outlier:>5.1}: wired int8 {e_wired:.3e}   avx2 f32 {e_avx2:.3e}");

            // The f32 path carries no activation quantisation, so it must stay near exact.
            assert!(e_avx2 < 1e-4, "AVX2 path drifted from exact: {e_avx2:.3e}");
            // And it must never be the worse of the two; if that flips, it has a bug.
            assert!(
                e_avx2 <= e_wired,
                "AVX2 ({e_avx2:.3e}) worse than int8 ({e_wired:.3e})"
            );
        }
    }
}

#[cfg(test)]
mod par_n_tests {
    use super::*;
    use ndarray::Array2;

    /// Column-parallel must agree with the row-parallel path at every shape,
    /// including n that is not a multiple of the cache-line band.
    #[test]
    fn agrees_with_row_parallel() {
        for (m, k, n) in [
            (2, 384, 1152),
            (5, 384, 384),
            (14, 384, 1536),
            (20, 768, 3072),
            (31, 1024, 4096),
            (64, 384, 384),
            (7, 33, 11),
            (3, 17, 5),
        ] {
            let a = Array2::from_shape_fn((m, k), |(i, j)| {
                ((i * 31 + j * 17) % 97) as f32 / 97.0 - 0.5
            });
            let w =
                Array2::from_shape_fn((n, k), |(i, j)| ((i * 13 + j * 7) % 89) as f32 / 89.0 - 0.5);
            let bias: Vec<f32> = (0..n).map(|i| (i % 11) as f32 / 11.0).collect();

            for b in [None, Some(bias.as_slice())] {
                let mut want = Array2::zeros((m, n));
                let mut got = Array2::zeros((m, n));
                matmul_2d_f32_noalloc(&a.view(), &w.view(), b, &mut want);
                matmul_2d_f32_noalloc_par_n(&a.view(), &w.view(), b, &mut got);
                let d = want
                    .iter()
                    .zip(got.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-5, "m={m} k={k} n={n} bias={} diff {d}", b.is_some());
            }
        }
    }
}

/// [`matmul_2d_bf16_blocked_with`] with blocks that fit L2 on current desktop
/// cores: 64 input rows; all of `k` up to 2048 and 1024 at a time above that;
/// and 96 weight rows, or fewer when that would leave threads idle, as with a
/// few rows into a narrow layer.
///
/// Splitting `k` writes the output once per block, which costs more than it
/// saves for a wide output such as a 128k-token vocabulary, so it is split only
/// where the slices would not fit together.
pub fn matmul_2d_bf16_blocked(
    a: &ArrayView2<f32>,
    w: &ArrayView2<bf16>,
    bias: Option<&[f32]>,
) -> Array2<f32> {
    let (m, n) = (a.nrows(), w.nrows());
    let tasks = 2 * rayon::current_num_threads();
    let m_tiles = m.div_ceil(64);
    let nb = [96, 48, 24]
        .into_iter()
        .find(|&nb| m_tiles * n.div_ceil(nb) >= tasks)
        .unwrap_or(24);
    let kc = if a.ncols() <= 2048 { a.ncols() } else { 1024 };
    matmul_2d_bf16_blocked_with(a, w, bias, 64, nb, kc)
}

/// `A @ W^T` for a BF16 weight, in tiles of `mb` input rows by `nb` weight rows
/// that run in parallel. Used from two input rows up to [`BF16_GEMM_MIN_ROWS`];
/// a single row has its own kernel. Each tile works through `k` in blocks of `kc`, so the
/// slices of `a` and `w` it reads stay in cache while it uses them, whatever
/// the number of rows.
#[doc(hidden)]
pub fn matmul_2d_bf16_blocked_with(
    a: &ArrayView2<f32>,
    w: &ArrayView2<bf16>,
    bias: Option<&[f32]>,
    mb: usize,
    nb: usize,
    kc: usize,
) -> Array2<f32> {
    let (m, k) = a.dim();
    let (n, k2) = w.dim();
    assert_eq!(k, k2, "Matmul dimension mismatch: A[k] != B[k]");
    let (mb, nb, kc) = (mb.max(1), nb.max(1), kc.max(1));
    let a_s = a.as_standard_layout();
    let w_s = w.as_standard_layout();
    let a_slice = a_s.as_slice().expect("standard layout");
    let w_slice = w_s.as_slice().expect("standard layout");
    let mut c = Array2::<f32>::zeros((m, n));

    struct OutPtr(*mut f32);
    // SAFETY: each task writes only its own tile of `c`.
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}
    let out = OutPtr(c.as_mut_ptr());

    let m_tiles = m.div_ceil(mb);
    (0..m_tiles * n.div_ceil(nb))
        .into_par_iter()
        .for_each(|task| {
            let (i0, j0) = ((task % m_tiles) * mb, (task / m_tiles) * nb);
            let (rows, nw) = (mb.min(m - i0), nb.min(n - j0));
            let out = &out;
            let mut k0 = 0;
            while k0 < k {
                let kl = kc.min(k - k0);
                // SAFETY: rows i0..i0 + rows, columns j0..j0 + nw of `c` belong
                // to this task alone; the slices of `a` and `w` read are in
                // bounds.
                unsafe {
                    let cp = out.0.add(i0 * n + j0);
                    let ap = a_slice.as_ptr().add(i0 * k + k0);
                    let wp = (w_slice.as_ptr() as *const u16).add(j0 * k + k0);
                    let accumulate = k0 > 0;
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        kernels::x86::bf16::matmul_rows_bf16(
                            cp, n, ap, k, rows, wp, k, nw, kl, accumulate,
                        );
                        k0 += kl;
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        kernels::aarch64::bf16::matmul_rows_bf16_neon(
                            cp, n, ap, k, rows, wp, k, nw, kl, accumulate,
                        );
                        k0 += kl;
                        continue;
                    }
                    for i in 0..rows {
                        for jj in 0..nw {
                            let sum: f32 = (0..kl)
                                .map(|q| {
                                    *ap.add(i * k + q)
                                        * f32::from_bits((*wp.add(jj * k + q) as u32) << 16)
                                })
                                .sum();
                            let o = cp.add(i * n + jj);
                            *o = if accumulate { *o + sum } else { sum };
                        }
                    }
                }
                k0 += kl;
            }
        });

    if let Some(b) = bias {
        c.as_slice_mut()
            .expect("standard layout")
            .par_chunks_mut(n)
            .for_each(|row| row.iter_mut().zip(b).for_each(|(x, y)| *x += y));
    }
    c
}

/// Rows of input at and above which a BF16 matmul converts its weights into f32
/// tiles for faer ([`matmul_2d_dequant_tiled`]) rather than using
/// [`matmul_2d_bf16_blocked`].
///
/// Measured on Qwen2.5 0.5B and 1.5B and Llama 3.2 1B feed-forward shapes: the
/// blocked kernel is faster or level at every shape up to 2048 rows, and the
/// tiled GEMM up to 10% faster on half of them at 4096.
pub const BF16_GEMM_MIN_ROWS: usize = 4096;

/// Rows of input at and above which a quantized matmul dequantizes the
/// weights into f32 tiles and runs them through faer, instead of one
/// matrix-vector product per row.
///
/// The per-row kernels are right for decoding, where there is one row. For a
/// prompt they read and dequantize every weight once per token: 497 tokens of
/// Qwen 0.5B spent 100ms per layer in the feed-forward alone. A tile is
/// dequantized once and reused by every row, so the work becomes a real matrix
/// multiply.
pub const DEQUANT_GEMM_MIN_ROWS: usize = 16;

/// Rows of input below which a quantized matmul uses
/// [`matmul_2d_dequant_blocked`] rather than [`matmul_2d_dequant_tiled`].
///
/// Measured with the `quant_prefill_bench` example at Qwen2.5 0.5B, Llama 3.2
/// 1B and 3B shapes in Q4_K, Q6_K and Q8_0: the blocked path is 2 to 27 times
/// faster at 16 to 512 rows, faster or level up to 1536 except on the smallest
/// layer, and level to 10% slower at 2048.
pub const DEQUANT_BLOCKED_MAX_ROWS: usize = 2048;

/// Floats per dequantized tile: 8MB, enough output rows for faer to block well
/// while keeping the scratch small even for a 14336 x 4096 weight.
const DEQUANT_TILE_FLOATS: usize = 2 << 20;

/// Computes `C = A @ W^T` for an `n x k` weight stored in some compressed form,
/// by dequantizing `W` a tile of output rows at a time. `dequant_row(r, out)`
/// writes row `r` of `W` as `k` floats into `out`.
pub fn matmul_2d_dequant_tiled<F>(
    a: &ArrayView2<f32>,
    n: usize,
    bias: Option<&[f32]>,
    dequant_row: F,
) -> Array2<f32>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let (m, k) = a.dim();
    let a_s = a.as_standard_layout();
    let a_slice = a_s.as_slice().expect("standard layout");
    let mut c = Array2::<f32>::zeros((m, n));
    let tile_rows = (DEQUANT_TILE_FLOATS / k.max(1)).clamp(64, n.max(64)).min(n);
    let mut tile = vec![0f32; tile_rows * k];

    let mut start = 0;
    while start < n {
        let rows = tile_rows.min(n - start);
        let buf = &mut tile[..rows * k];
        buf.par_chunks_mut(k)
            .enumerate()
            .for_each(|(i, row)| dequant_row(start + i, row));

        let c_slice = c.as_slice_mut().expect("standard layout");
        let dst =
            faer::MatMut::from_row_major_slice_mut(c_slice, m, n).submatrix_mut(0, start, m, rows);
        crate::utils::faer_matmul(
            dst,
            faer::Accum::Replace,
            faer::MatRef::from_row_major_slice(a_slice, m, k),
            faer::MatRef::from_row_major_slice(buf, rows, k).transpose(),
            1.0,
            crate::utils::faer_par(),
        );
        start += rows;
    }

    if let Some(b) = bias {
        c.as_slice_mut()
            .expect("standard layout")
            .par_chunks_mut(n)
            .for_each(|row| row.iter_mut().zip(b).for_each(|(x, y)| *x += y));
    }
    c
}

/// `A @ W^T` for a block-quantized `n x k` weight and a prompt's rows. On x86
/// with AVX2 and FMA and fewer than [`DEQUANT_BLOCKED_MAX_ROWS`] rows,
/// [`matmul_2d_dequant_blocked`]; otherwise [`matmul_2d_dequant_tiled`].
pub fn matmul_2d_dequant_blocks<B: crate::tensor::Dequantizable + Sync>(
    a: &ArrayView2<f32>,
    blocks: &[B],
    n: usize,
    bias: Option<&[f32]>,
) -> Array2<f32> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if a.nrows() < DEQUANT_BLOCKED_MAX_ROWS
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
    {
        return matmul_2d_dequant_blocked(a, blocks, n, bias);
    }
    matmul_2d_dequant_tiled_blocks(a, blocks, n, bias)
}

/// [`matmul_2d_dequant_tiled`] for block-quantized weights: whole tiles of
/// weight rows dequantized, then faer.
#[doc(hidden)]
pub fn matmul_2d_dequant_tiled_blocks<B: crate::tensor::Dequantizable + Sync>(
    a: &ArrayView2<f32>,
    blocks: &[B],
    n: usize,
    bias: Option<&[f32]>,
) -> Array2<f32> {
    let k = a.ncols();
    let per_row = k / B::BLOCK_SIZE;
    matmul_2d_dequant_tiled(a, n, bias, |r, out| {
        for (j, block) in blocks[r * per_row..(r + 1) * per_row].iter().enumerate() {
            B::dequantize_block(block, &mut out[j * B::BLOCK_SIZE..(j + 1) * B::BLOCK_SIZE]);
        }
    })
}

/// `A @ W^T` for a block-quantized weight, the way
/// [`matmul_2d_bf16_blocked`] does BF16: tasks of `nb` weight rows by up to
/// 256 input rows run in parallel, and each works through `k` in slices of
/// `kc`. A task dequantizes its weights' slice into an f32 buffer that stays in
/// cache, then multiplies it by its input rows 64 at a time, so each weight is
/// dequantized once per 256 rows rather than read from a tile in RAM for each
/// row. `kc` is a whole number of quantization blocks.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[doc(hidden)]
pub fn matmul_2d_dequant_blocked<B: crate::tensor::Dequantizable + Sync>(
    a: &ArrayView2<f32>,
    blocks: &[B],
    n: usize,
    bias: Option<&[f32]>,
) -> Array2<f32> {
    let (m, k) = a.dim();
    let bs = B::BLOCK_SIZE;
    assert!(
        k.is_multiple_of(bs),
        "k = {k} is not a whole number of {bs}-value blocks"
    );
    let per_row = k / bs;
    assert_eq!(
        blocks.len(),
        n * per_row,
        "{} blocks for a {n} x {k} weight",
        blocks.len()
    );
    const MC: usize = 256;
    const MB: usize = 64;
    let tasks = 2 * rayon::current_num_threads();
    let m_chunks = m.div_ceil(MC);
    let nb = [96, 48, 24]
        .into_iter()
        .find(|&nb| m_chunks * n.div_ceil(nb) >= tasks)
        .unwrap_or(24);
    let kc = if k <= 2048 {
        k
    } else {
        (1024 / bs).max(1) * bs
    };

    let a_s = a.as_standard_layout();
    let a_slice = a_s.as_slice().expect("standard layout");
    let mut c = Array2::<f32>::zeros((m, n));
    struct OutPtr(*mut f32);
    // SAFETY: each task writes only its own tile of `c`.
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}
    let out = OutPtr(c.as_mut_ptr());

    (0..m_chunks * n.div_ceil(nb))
        .into_par_iter()
        .for_each_init(
            || vec![0f32; nb * kc],
            |w, task| {
                let (i0, j0) = ((task % m_chunks) * MC, (task / m_chunks) * nb);
                let (rows, nw) = (MC.min(m - i0), nb.min(n - j0));
                let out = &out;
                let mut k0 = 0;
                while k0 < k {
                    let kl = kc.min(k - k0);
                    let (b0, bn) = (k0 / bs, kl / bs);
                    for (r, dst) in w.chunks_mut(kl).take(nw).enumerate() {
                        let row = &blocks[(j0 + r) * per_row + b0..][..bn];
                        for (block, d) in row.iter().zip(dst.chunks_mut(bs)) {
                            B::dequantize_block(block, d);
                        }
                    }
                    let mut i = 0;
                    while i < rows {
                        let rn = MB.min(rows - i);
                        // SAFETY: rows i0 + i.. of `c`, columns j0..j0 + nw,
                        // belong to this task alone; `a`'s rows and the
                        // buffer's `nw` rows of `kl` are in bounds; the caller
                        // checked for AVX2 and FMA.
                        unsafe {
                            kernels::x86::f32::matmul_rows_f32(
                                out.0.add((i0 + i) * n + j0),
                                n,
                                a_slice.as_ptr().add((i0 + i) * k + k0),
                                k,
                                rn,
                                w.as_ptr(),
                                kl,
                                nw,
                                kl,
                                k0 > 0,
                            );
                        }
                        i += rn;
                    }
                    k0 += kl;
                }
            },
        );

    if let Some(b) = bias {
        c.as_slice_mut()
            .expect("standard layout")
            .par_chunks_mut(n)
            .for_each(|row| row.iter_mut().zip(b).for_each(|(x, y)| *x += y));
    }
    c
}

/// Weights, `n * k`, from which an f32 layer of 2 to 511 input rows uses
/// [`matmul_2d_f32_blocked_noalloc`] rather than the column-parallel 4x3 tile:
/// 16 MB, past what stays in cache while every task streams all of the input.
///
/// Measured with the `f32_prefill_bench` example: at Llama 3.2 1B's MLP
/// (16.8M) the blocked kernel is 1.8 to 4.7 times faster from 2 to 256 rows;
/// at Qwen2.5 0.5B's and bge-m3's MLPs (4.2M to 4.4M) up to 3.7 times faster
/// at a few rows and level from 128; at MiniLM and BERT-base widths (2.4M and
/// less) the two are level, so those keep the tile.
pub const F32_BLOCKED_MIN_WEIGHTS: usize = 4 << 20;

/// Whether this CPU runs [`matmul_2d_f32_blocked_noalloc`].
pub fn f32_blocked_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// [`matmul_2d_f32_blocked_noalloc`] where it does not exist: the
/// column-parallel tile. [`f32_blocked_available`] is false here.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[doc(hidden)]
pub fn matmul_2d_f32_blocked_noalloc(
    a: &ArrayView2<f32>,
    w: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    out: &mut Array2<f32>,
) {
    matmul_2d_f32_tile43_par_n(a, w, bias, out)
}

/// `A @ W^T` into `out` for f32 weights, blocked the way
/// [`matmul_2d_dequant_blocked`] is: tasks of `nb` weight rows by up to 256
/// input rows run in parallel, each through `k` in slices of `kc`, so a slice
/// of weights stays in cache for all of its task's input rows. `out` has at
/// least `m` rows of `n`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[doc(hidden)]
pub fn matmul_2d_f32_blocked_noalloc(
    a: &ArrayView2<f32>,
    w: &ArrayView2<f32>,
    bias: Option<&[f32]>,
    out: &mut Array2<f32>,
) {
    let (m, k) = a.dim();
    let n = w.nrows();
    assert_eq!(
        w.ncols(),
        k,
        "weight is {:?}, input has {k} columns",
        w.dim()
    );
    assert!(
        out.ncols() == n && out.nrows() >= m,
        "output is {:?}, needs {m} rows of {n}",
        out.dim()
    );
    assert!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        "the blocked f32 kernel needs AVX2 and FMA"
    );
    const MC: usize = 256;
    const MB: usize = 64;
    let tasks = 2 * rayon::current_num_threads();
    let m_chunks = m.div_ceil(MC);
    let nb = [96, 48, 24]
        .into_iter()
        .find(|&nb| m_chunks * n.div_ceil(nb) >= tasks)
        .unwrap_or(24);
    let kc = if k <= 2048 { k } else { 1024 };

    let a_s = a.as_standard_layout();
    let a_slice = a_s.as_slice().expect("standard layout");
    let w_s = w.as_standard_layout();
    let w_slice = w_s.as_slice().expect("standard layout");
    struct OutPtr(*mut f32);
    // SAFETY: each task writes only its own tile of `out`.
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}
    let c = OutPtr(out.as_slice_mut().expect("standard layout").as_mut_ptr());

    (0..m_chunks * n.div_ceil(nb))
        .into_par_iter()
        .for_each(|task| {
            let (i0, j0) = ((task % m_chunks) * MC, (task / m_chunks) * nb);
            let (rows, nw) = (MC.min(m - i0), nb.min(n - j0));
            let c = &c;
            let mut k0 = 0;
            while k0 < k {
                let kl = kc.min(k - k0);
                let mut i = 0;
                while i < rows {
                    let rn = MB.min(rows - i);
                    // SAFETY: rows i0 + i.. of `out`, columns j0..j0 + nw, belong
                    // to this task alone; the rows of `a` and `w` and the k slice
                    // are in bounds; AVX2 and FMA were checked above.
                    unsafe {
                        kernels::x86::f32::matmul_rows_f32(
                            c.0.add((i0 + i) * n + j0),
                            n,
                            a_slice.as_ptr().add((i0 + i) * k + k0),
                            k,
                            rn,
                            w_slice.as_ptr().add(j0 * k + k0),
                            k,
                            nw,
                            kl,
                            k0 > 0,
                        );
                    }
                    i += rn;
                }
                k0 += kl;
            }
        });

    if let Some(b) = bias {
        out.as_slice_mut().expect("standard layout")[..m * n]
            .par_chunks_mut(n)
            .for_each(|row| row.iter_mut().zip(b).for_each(|(x, y)| *x += y));
    }
}

#[cfg(test)]
mod dequant_tiled_tests {
    use super::*;
    use crate::cpu::kernels::q_common::{BlockQ4_K, BlockQ5_K, BlockQ6_K};
    use crate::tensor::QuantizedMatrix;
    use half::f16;

    /// Deterministic bytes, so the blocks are random-looking but reproducible.
    fn byte(i: usize) -> u8 {
        ((i.wrapping_mul(2654435761) >> 7) & 0xFF) as u8
    }

    fn input(m: usize, k: usize) -> Array2<f32> {
        Array2::from_shape_fn((m, k), |(i, j)| {
            ((i * 31 + j * 17) % 101) as f32 / 50.0 - 1.0
        })
    }

    /// The reference: dequantize the whole weight, then a plain f32 product.
    fn reference<B: crate::tensor::Dequantizable + Sync>(
        a: &Array2<f32>,
        blocks: Vec<B>,
        n: usize,
    ) -> Array2<f32> {
        let w = QuantizedMatrix {
            blocks,
            shape: [n, a.ncols()],
        }
        .dequantize()
        .unwrap();
        a.dot(&w.t())
    }

    fn max_rel(x: &Array2<f32>, y: &Array2<f32>) -> f32 {
        let scale = y.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        x.iter().zip(y).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    // n is not a multiple of the tile height, so the last tile is partial.
    const M: usize = 40;
    const N: usize = 300;
    const K: usize = 512;

    #[test]
    fn q8_0_matches_dequantize_then_multiply() {
        let w = Array2::from_shape_fn((N, K), |(i, j)| ((i * 7 + j * 3) % 41) as f32 / 20.0 - 1.0);
        let blocks = crate::cpu::kernels::quantize::quantize_matrix_q8_0(&w).unwrap();
        let a = input(M, K);
        let tiled = matmul_2d_dequant_blocks(&a.view(), &blocks, N, None);
        assert!(max_rel(&tiled, &reference(&a, blocks.clone(), N)) < 1e-4);
        // And with the per-row kernel it replaces for prompts.
        assert!(max_rel(&tiled, &matmul_2d_cpu_q8_0(&a.view(), &blocks)) < 1e-3);
    }

    #[test]
    fn q4_k_matches_dequantize_then_multiply() {
        let blocks: Vec<BlockQ4_K> = (0..N * K / 256)
            .map(|b| BlockQ4_K {
                d: f16::from_f32(0.01 + (b % 7) as f32 * 0.002),
                dmin: f16::from_f32(0.005 + (b % 5) as f32 * 0.001),
                scales: std::array::from_fn(|i| byte(b * 12 + i)),
                qs: std::array::from_fn(|i| byte(b * 1000 + i)),
            })
            .collect();
        let a = input(M, K);
        let tiled = matmul_2d_dequant_blocks(&a.view(), &blocks, N, None);
        assert!(max_rel(&tiled, &reference(&a, blocks.clone(), N)) < 1e-4);
        // The per-row kernel quantizes activations to 8 bits, so it is close
        // rather than equal.
        assert!(max_rel(&tiled, &matmul_2d_cpu_q4_k(&a.view(), &blocks)) < 2e-2);
    }

    /// Covers both the single-row (decode) and per-row (prompt) branches of the
    /// integer kernel, against dequantize-then-multiply.
    #[test]
    fn q5_k_matches_dequantize_then_multiply() {
        let blocks: Vec<BlockQ5_K> = (0..N * K / 256)
            .map(|b| BlockQ5_K {
                d: f16::from_f32(0.01 + (b % 7) as f32 * 0.002),
                dmin: f16::from_f32(0.005 + (b % 5) as f32 * 0.001),
                scales: std::array::from_fn(|i| byte(b * 12 + i)),
                qh: std::array::from_fn(|i| byte(b * 700 + i)),
                qs: std::array::from_fn(|i| byte(b * 1000 + i)),
            })
            .collect();
        let a = input(M, K);
        let want = reference(&a, blocks.clone(), N);
        let tiled = matmul_2d_dequant_blocks(&a.view(), &blocks, N, None);
        assert!(max_rel(&tiled, &want) < 1e-4);
        assert!(max_rel(&matmul_2d_cpu_q5_k(&a.view(), &blocks), &want) < 2e-2);
        let one = a.slice(ndarray::s![..1, ..]).to_owned();
        let want_one = want.slice(ndarray::s![..1, ..]).to_owned();
        assert!(max_rel(&matmul_2d_cpu_q5_k(&one.view(), &blocks), &want_one) < 2e-2);
    }

    #[test]
    fn q6_k_matches_dequantize_then_multiply() {
        let blocks: Vec<BlockQ6_K> = (0..N * K / 256)
            .map(|b| BlockQ6_K {
                ql: std::array::from_fn(|i| byte(b * 300 + i)),
                qh: std::array::from_fn(|i| byte(b * 300 + 128 + i)),
                scales: std::array::from_fn(|i| (byte(b * 16 + i) % 64) as i8 - 32),
                d: f16::from_f32(0.002 + (b % 3) as f32 * 0.001),
            })
            .collect();
        let a = input(M, K);
        let tiled = matmul_2d_dequant_blocks(&a.view(), &blocks, N, None);
        assert!(max_rel(&tiled, &reference(&a, blocks.clone(), N)) < 1e-4);
        assert!(max_rel(&tiled, &matmul_2d_cpu_q6_k(&a.view(), &blocks)) < 2e-2);
    }

    /// The blocked path against the tiled one past every edge it has: two
    /// chunks of input rows and a partial third, weights split into blocks
    /// with a partial last one, and `k` in slices of 1024 with a partial last
    /// slice. Both dequantize the same blocks and sum in f32, so they agree to
    /// rounding.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn the_blocked_path_matches_the_tiled_one_at_every_edge() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let (m, n, k) = (531, 103, 2560);
        let a = input(m, k);
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01 - 0.5).collect();
        fn check<B: crate::tensor::Dequantizable + Sync>(
            a: &Array2<f32>,
            blocks: &[B],
            n: usize,
            bias: &[f32],
            name: &str,
        ) {
            let blocked = matmul_2d_dequant_blocked(&a.view(), blocks, n, Some(bias));
            let tiled = matmul_2d_dequant_tiled_blocks(&a.view(), blocks, n, Some(bias));
            let d = max_rel(&blocked, &tiled);
            assert!(d < 1e-5, "{name}: {d:e}");
        }
        let w = Array2::from_shape_fn((n, k), |(i, j)| ((i * 7 + j * 3) % 41) as f32 / 20.0 - 1.0);
        let q8 = crate::cpu::kernels::quantize::quantize_matrix_q8_0(&w).unwrap();
        check(&a, &q8, n, &bias, "Q8_0");
        let q4: Vec<BlockQ4_K> = (0..n * k / 256)
            .map(|b| BlockQ4_K {
                d: f16::from_f32(0.01 + (b % 7) as f32 * 0.002),
                dmin: f16::from_f32(0.005 + (b % 5) as f32 * 0.001),
                scales: std::array::from_fn(|i| byte(b * 12 + i)),
                qs: std::array::from_fn(|i| byte(b * 1000 + i)),
            })
            .collect();
        check(&a, &q4, n, &bias, "Q4_K");
        let q5: Vec<BlockQ5_K> = (0..n * k / 256)
            .map(|b| BlockQ5_K {
                d: f16::from_f32(0.01 + (b % 7) as f32 * 0.002),
                dmin: f16::from_f32(0.005 + (b % 5) as f32 * 0.001),
                scales: std::array::from_fn(|i| byte(b * 12 + i)),
                qh: std::array::from_fn(|i| byte(b * 700 + i)),
                qs: std::array::from_fn(|i| byte(b * 1000 + i)),
            })
            .collect();
        check(&a, &q5, n, &bias, "Q5_K");
        let q6: Vec<BlockQ6_K> = (0..n * k / 256)
            .map(|b| BlockQ6_K {
                ql: std::array::from_fn(|i| byte(b * 300 + i)),
                qh: std::array::from_fn(|i| byte(b * 300 + 128 + i)),
                scales: std::array::from_fn(|i| (byte(b * 16 + i) % 64) as i8 - 32),
                d: f16::from_f32(0.002 + (b % 3) as f32 * 0.001),
            })
            .collect();
        check(&a, &q6, n, &bias, "Q6_K");
    }

    /// The blocked f32 kernel against a plain product past every edge: two
    /// chunks of input rows and a partial third, a partial block of weight
    /// rows, and `k` in slices of 1024 with a partial last one; into an output
    /// with spare rows, which it leaves alone.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn the_blocked_f32_kernel_matches_a_plain_product_at_every_edge() {
        if !f32_blocked_available() {
            return;
        }
        let (m, n, k) = (531, 103, 2600);
        let a = input(m, k);
        let w = Array2::from_shape_fn((n, k), |(i, j)| ((i * 7 + j * 3) % 41) as f32 / 20.0 - 1.0);
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01 - 0.5).collect();
        let mut want = a.dot(&w.t());
        for mut row in want.rows_mut() {
            row.iter_mut().zip(&bias).for_each(|(x, b)| *x += b);
        }
        let mut out = Array2::from_elem((m + 2, n), 7.0f32);
        matmul_2d_f32_blocked_noalloc(&a.view(), &w.view(), Some(&bias), &mut out);
        let got = out.slice(ndarray::s![..m, ..]).to_owned();
        assert!(max_rel(&got, &want) < 1e-5, "{:e}", max_rel(&got, &want));
        assert!(out.slice(ndarray::s![m.., ..]).iter().all(|&x| x == 7.0));
    }

    #[test]
    fn bias_is_added_to_every_row() {
        let w = Array2::from_shape_fn((N, K), |(i, j)| ((i + j) % 9) as f32 / 9.0);
        let blocks = crate::cpu::kernels::quantize::quantize_matrix_q8_0(&w).unwrap();
        let a = input(M, K);
        let bias: Vec<f32> = (0..N).map(|i| i as f32).collect();
        let with = matmul_2d_dequant_blocks(&a.view(), &blocks, N, Some(&bias));
        let without = matmul_2d_dequant_blocks(&a.view(), &blocks, N, None);
        for r in 0..M {
            for c in 0..N {
                assert!((with[[r, c]] - without[[r, c]] - bias[c]).abs() < 1e-3);
            }
        }
    }
}

#[cfg(test)]
mod quantized_dispatch_tests {
    use super::*;
    use half::f16;
    use ndarray::Array2;

    #[test]
    fn q8_0_matches_hand_computed_values_on_both_paths() {
        // Two rows of weights, 1 and -2, over one block of a = 0..32 (sum 496).
        let weights = [
            BlockQ8_0 {
                d: f16::from_f32(0.5),
                qs: [2; 32],
            },
            BlockQ8_0 {
                d: f16::from_f32(1.0),
                qs: [-2; 32],
            },
        ];
        let row: Vec<f32> = (0..32).map(|i| i as f32).collect();

        // One input row takes the column-parallel path, two take the row-parallel one.
        let one = Array2::from_shape_vec((1, 32), row.clone()).unwrap();
        let two = Array2::from_shape_vec((2, 32), [row.clone(), row].concat()).unwrap();

        let out = matmul_2d_cpu_q8_0(&one.view(), &weights);
        assert_eq!(out.as_slice().unwrap(), [496.0, -992.0]);
        let out = matmul_2d_cpu_q8_0(&two.view(), &weights);
        assert_eq!(out.as_slice().unwrap(), [496.0, -992.0, 496.0, -992.0]);
    }

    #[test]
    fn q4_k_matches_hand_computed_value() {
        // Sub-block scale 1 and min 0 throughout, with low nibbles 3 and high nibbles 5,
        // so half of the 256 weights are 3 and half are 5: 128 * 3 + 128 * 5 = 1024.
        let weights = [BlockQ4_K {
            d: f16::from_f32(1.0),
            dmin: f16::from_f32(1.0),
            scales: [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
            qs: [0x53; 128],
        }];
        let a = Array2::from_elem((1, QK_K), 1.0f32);
        let out = matmul_2d_cpu_q4_k(&a.view(), &weights);
        assert!((out[[0, 0]] - 1024.0).abs() < 0.5, "got {}", out[[0, 0]]);
    }

    #[test]
    fn q6_k_matches_hand_computed_value_on_both_paths() {
        // Raw weight 0 centres to -32. With scale 1, d 1 and every activation 1 (which
        // quantises to 127 at d 1/127), each row is 256 * -32 = -8192.
        let weights = [BlockQ6_K {
            ql: [0; 128],
            qh: [0; 64],
            scales: [1; 16],
            d: f16::from_f32(1.0),
        }];
        for rows in [1, 2] {
            let a = Array2::from_elem((rows, QK_K), 1.0f32);
            let out = matmul_2d_cpu_q6_k(&a.view(), &weights);
            for v in out.iter() {
                assert!((v + 8192.0).abs() < 1.0, "{rows} rows: got {v}");
            }
        }
    }

    /// Every f32 path a linear layer can take, on whatever kernels this CPU has,
    /// against a plain triple loop in f64. `n` of 7 and 64 leave tile remainders in the
    /// bands, `k` of 19 leaves a tail in the kernels, and 1, 3, 5 and 9 rows reach both
    /// the tile and the vector kernel.
    #[test]
    fn f32_paths_match_exact_product() {
        let k = 19;
        for n in [7, 64] {
            for m in [1, 3, 5, 9] {
                let a = Array2::from_shape_fn((m, k), |(i, j)| {
                    ((i * 7 + j * 3) % 11) as f32 * 0.25 - 1.0
                });
                let w = Array2::from_shape_fn((n, k), |(i, j)| {
                    ((i * 5 + j * 13) % 17) as f32 * 0.125 - 1.0
                });
                let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.5 - 1.0).collect();

                let exact = Array2::from_shape_fn((m, n), |(i, j)| {
                    let dot: f64 = (0..k).map(|l| a[[i, l]] as f64 * w[[j, l]] as f64).sum();
                    dot + bias[j] as f64
                });
                let check = |name: &str, out: &Array2<f32>| {
                    for ((i, j), e) in exact.indexed_iter() {
                        let g = out[[i, j]] as f64;
                        assert!(
                            (e - g).abs() < 1e-4,
                            "{name} m={m} n={n} [{i},{j}]: {e} vs {g}"
                        );
                    }
                };

                let (av, wv) = (a.view(), w.view());
                let b = Some(bias.as_slice());
                let mut out = Array2::zeros((m, n));
                matmul_2d_f32_noalloc(&av, &wv, b, &mut out);
                check("noalloc", &out);
                let mut out = Array2::zeros((m, n));
                matmul_2d_f32_batched_noalloc(&av, &wv, b, &mut out);
                check("batched_noalloc", &out);
                let mut out = Array2::zeros((m, n));
                matmul_2d_f32_noalloc_par_n(&av, &wv, b, &mut out);
                check("par_n", &out);
                let mut out = Array2::zeros((m, n));
                matmul_2d_f32_tile43_par_n(&av, &wv, b, &mut out);
                check("tile43", &out);
                check("cpu_batched", &matmul_2d_cpu_f32_batched(&av, &wv, b));
            }
        }
    }
}

#[cfg(test)]
mod bf16_blocked_tests {
    use super::*;

    fn weights(n: usize, k: usize) -> Array2<bf16> {
        Array2::from_shape_fn((n, k), |(i, j)| {
            bf16::from_f32(((i * 7 + j * 13) % 61) as f32 / 61.0 - 0.5)
        })
    }

    fn input(m: usize, k: usize) -> Array2<f32> {
        Array2::from_shape_fn((m, k), |(i, j)| {
            ((i * 31 + j * 17) % 101) as f32 / 50.0 - 1.0
        })
    }

    /// `A @ W^T + bias` in f64 from the same bf16 weights, and the sum of
    /// |terms| per output, which bounds f32 rounding.
    fn reference(a: &Array2<f32>, w: &Array2<bf16>, bias: Option<&[f32]>) -> (Vec<f64>, Vec<f64>) {
        let (m, k) = a.dim();
        let n = w.nrows();
        let (mut want, mut mag) = (vec![0f64; m * n], vec![0f64; m * n]);
        for i in 0..m {
            for j in 0..n {
                let mut s = bias.map_or(0.0, |b| b[j] as f64);
                let mut g = s.abs();
                for p in 0..k {
                    let t = a[[i, p]] as f64 * w[[j, p]].to_f64();
                    s += t;
                    g += t.abs();
                }
                want[i * n + j] = s;
                mag[i * n + j] = g;
            }
        }
        (want, mag)
    }

    fn check(m: usize, n: usize, k: usize, with_bias: bool) {
        let (a, w) = (input(m, k), weights(n, k));
        let bias: Vec<f32> = (0..n).map(|j| (j % 9) as f32 * 0.25 - 1.0).collect();
        let bias = with_bias.then_some(bias.as_slice());
        let got = matmul_2d_bf16_blocked(&a.view(), &w.view(), bias);
        let (want, mag) = reference(&a, &w, bias);
        for (idx, (g, (e, s))) in got.iter().zip(want.iter().zip(&mag)).enumerate() {
            let tol = s * 1e-6 + 1e-6;
            assert!(
                (*g as f64 - e).abs() <= tol,
                "m={m} n={n} k={k} at {idx}: {g} vs {e} (tol {tol})"
            );
        }
    }

    #[test]
    fn matches_f64_reference_across_row_counts() {
        // Row counts around the 4-row tile, the 64-row block and the GEMM
        // switch; 100 weight rows leave a partial three-row tile and a partial
        // weight block; k = 70 leaves a tail after the vector loop.
        for m in [
            2,
            3,
            4,
            5,
            7,
            16,
            17,
            32,
            64,
            65,
            200,
            BF16_GEMM_MIN_ROWS - 1,
        ] {
            check(m, 100, 70, m % 2 == 0);
        }
    }

    #[test]
    fn matches_f64_reference_at_model_widths() {
        check(20, 96, 896, true);
        check(9, 50, 4864, false);
    }

    #[test]
    fn matches_the_tiled_gemm_and_the_per_row_kernel() {
        let (m, n, k) = (17, 130, 256);
        let (a, w) = (input(m, k), weights(n, k));
        let rows = matmul_2d_bf16_blocked(&a.view(), &w.view(), None);
        let per_row = matmul_2d_cpu_bf16(&a.view(), &w.view());
        let ws = w.as_slice().unwrap();
        let tiled = matmul_2d_dequant_tiled(&a.view(), n, None, |r, out| {
            for (o, x) in out.iter_mut().zip(&ws[r * k..(r + 1) * k]) {
                *o = x.to_f32();
            }
        });
        for other in [&per_row, &tiled] {
            let d = rows
                .iter()
                .zip(other.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert!(d < 1e-4, "max difference {d}");
        }
    }

    #[test]
    fn blocks_in_k_add_up_to_the_whole_sum() {
        // k = 2100 is two full 1024-wide blocks and a 52-wide one; 130 rows
        // are two full 64-row blocks and a partial one.
        check(130, 40, 2100, true);
    }

    #[test]
    fn any_block_sizes_give_the_same_result() {
        // Blocks that do not divide the matrix, and k blocks with a tail after
        // the vector loop inside each block.
        let (m, n, k) = (23, 50, 70);
        let (a, w) = (input(m, k), weights(n, k));
        let (want, mag) = reference(&a, &w, None);
        for (mb, nb, kc) in [
            (1, 1, 1),
            (5, 7, 20),
            (4, 3, 8),
            (23, 50, 70),
            (64, 96, 1024),
        ] {
            let got = matmul_2d_bf16_blocked_with(&a.view(), &w.view(), None, mb, nb, kc);
            for (idx, (g, (e, s))) in got.iter().zip(want.iter().zip(&mag)).enumerate() {
                assert!(
                    (*g as f64 - e).abs() <= s * 1e-6 + 1e-6,
                    "blocks {mb}x{nb}x{kc} at {idx}: {g} vs {e}"
                );
            }
        }
    }

    #[test]
    fn hand_computed_value() {
        // 0x4000 is 2.0 in bf16: each output is twice the sum of its input row.
        let a = Array2::from_shape_fn((3, 19), |(i, j)| (i * 19 + j) as f32);
        let w = Array2::from_elem((4, 19), bf16::from_bits(0x4000));
        let got = matmul_2d_bf16_blocked(&a.view(), &w.view(), None);
        for i in 0..3 {
            let want = 2.0 * (0..19).map(|j| (i * 19 + j) as f32).sum::<f32>();
            assert!(
                got.row(i).iter().all(|&g| g == want),
                "row {i}: {:?}",
                got.row(i)
            );
        }
    }
}
