//! AVX2/FMA accelerated kernels for BF16 weights.

#![allow(unsafe_code)]
use super::common::hsum_ps_avx;
use std::arch::x86_64::*;

/// Computes a vector-matrix multiplication (vec @ mat) for BF16 weights
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn matmul_vec_bf16(
    out_chunk: &mut [f32],
    a_ptr: *const f32,
    b_row_start: *const u16,
    k: usize,
) {
    let mut b_row_ptr = b_row_start;
    unsafe {
        for val in out_chunk.iter_mut() {
            let mut a_chunk_ptr = a_ptr;
            let mut b_chunk_ptr = b_row_ptr;

            // Accumulators for the dot product, unrolled by 4 to hide FMA latency.
            let mut sum0 = _mm256_setzero_ps();
            let mut sum1 = _mm256_setzero_ps();
            let mut sum2 = _mm256_setzero_ps();
            let mut sum3 = _mm256_setzero_ps();

            let mut n = k;
            while n >= 32 {
                // Prefetching can sometimes help, especially with large K.
                _mm_prefetch(b_chunk_ptr.add(128) as *const i8, _MM_HINT_T0);

                // Load 32 floats from the input vector 'a'
                let a0 = _mm256_loadu_ps(a_chunk_ptr);
                let a1 = _mm256_loadu_ps(a_chunk_ptr.add(8));
                let a2 = _mm256_loadu_ps(a_chunk_ptr.add(16));
                let a3 = _mm256_loadu_ps(a_chunk_ptr.add(24));

                // Load 32 bf16s (as u16) from the weight matrix 'b'
                let b0_u16 = _mm_loadu_si128(b_chunk_ptr as *const __m128i);
                let b1_u16 = _mm_loadu_si128(b_chunk_ptr.add(8) as *const __m128i);
                let b2_u16 = _mm_loadu_si128(b_chunk_ptr.add(16) as *const __m128i);
                let b3_u16 = _mm_loadu_si128(b_chunk_ptr.add(24) as *const __m128i);

                // Convert bf16 vectors to f32 vectors
                let b0_f =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0_u16), 16));
                let b1_f =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1_u16), 16));
                let b2_f =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b2_u16), 16));
                let b3_f =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b3_u16), 16));

                // Fused multiply-add
                sum0 = _mm256_fmadd_ps(a0, b0_f, sum0);
                sum1 = _mm256_fmadd_ps(a1, b1_f, sum1);
                sum2 = _mm256_fmadd_ps(a2, b2_f, sum2);
                sum3 = _mm256_fmadd_ps(a3, b3_f, sum3);

                a_chunk_ptr = a_chunk_ptr.add(32);
                b_chunk_ptr = b_chunk_ptr.add(32);
                n -= 32;
            }

            // Combine the four accumulators
            sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

            // Horizontally sum the final vector efficiently
            let mut sum = hsum_ps_avx(sum0);

            // Handle the remainder of the dot product
            while n > 0 {
                let val_a = *a_chunk_ptr;
                let val_b = f32::from_bits((*b_chunk_ptr as u32) << 16);
                sum += val_a * val_b;
                a_chunk_ptr = a_chunk_ptr.add(1);
                b_chunk_ptr = b_chunk_ptr.add(1);
                n -= 1;
            }

            *val = sum;
            b_row_ptr = b_row_ptr.add(k); // Move to the start of the next row in the weight matrix
        }
    }
}

/// `c[i * ldc + j] = a[i] · w[j]` for the `m` input rows of `a` and the `nw`
/// weight rows of `w`, over `k` values from each, or `+=` with `accumulate`.
/// Rows of `a` are `lda` apart and rows of `w` are `ldw` apart, so a caller can
/// work through `k` in blocks that stay in cache.
///
/// Each eight-wide block of weights is converted from BF16 once and used for up
/// to four input rows, in a tile of four input rows by three weight rows.
///
/// # Safety
/// `a` holds `m` rows of at least `k` floats at stride `lda`, `w` holds `nw`
/// rows of at least `k` values at stride `ldw`, and `c` has room for row
/// `m - 1`, column `nw - 1` at stride `ldc`. AVX2 and FMA are available.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_rows_bf16(
    c: *mut f32,
    ldc: usize,
    a: *const f32,
    lda: usize,
    m: usize,
    w: *const u16,
    ldw: usize,
    nw: usize,
    k: usize,
    accumulate: bool,
) {
    let mut j = 0;
    while j < nw {
        let wn = (nw - j).min(3);
        let mut i = 0;
        while i < m {
            let rn = (m - i).min(4);
            // SAFETY: rows i..i + rn of `a` and j..j + wn of `w` are in bounds.
            unsafe {
                let (cp, ap, wp) = (c.add(i * ldc + j), a.add(i * lda), w.add(j * ldw));
                match (rn, wn) {
                    (4, 3) => tile::<4, 3>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (4, 2) => tile::<4, 2>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (4, 1) => tile::<4, 1>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (3, 3) => tile::<3, 3>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (3, 2) => tile::<3, 2>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (3, 1) => tile::<3, 1>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (2, 3) => tile::<2, 3>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (2, 2) => tile::<2, 2>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (2, 1) => tile::<2, 1>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (1, 3) => tile::<1, 3>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    (1, 2) => tile::<1, 2>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                    _ => tile::<1, 1>(cp, ldc, ap, lda, wp, ldw, k, accumulate),
                }
            }
            i += rn;
        }
        j += wn;
    }
}

/// One `R` by `W` tile of [`matmul_rows_bf16`].
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize, const W: usize>(
    c: *mut f32,
    ldc: usize,
    a: *const f32,
    lda: usize,
    w: *const u16,
    ldw: usize,
    k: usize,
    accumulate: bool,
) {
    // SAFETY: the caller guarantees R rows of `a`, W rows of `w` and the R by W
    // block of `c`.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); W]; R];
        let mut p = 0;
        while p + 8 <= k {
            let mut wf = [_mm256_setzero_ps(); W];
            for (t, v) in wf.iter_mut().enumerate() {
                let u = _mm_loadu_si128(w.add(t * ldw + p) as *const __m128i);
                *v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16));
            }
            for (r, row) in acc.iter_mut().enumerate() {
                let av = _mm256_loadu_ps(a.add(r * lda + p));
                for (s, wv) in row.iter_mut().zip(&wf) {
                    *s = _mm256_fmadd_ps(av, *wv, *s);
                }
            }
            p += 8;
        }
        for (r, row) in acc.iter().enumerate() {
            for (t, s) in row.iter().enumerate() {
                let mut sum = hsum_ps_avx(*s);
                for q in p..k {
                    sum += *a.add(r * lda + q) * f32::from_bits((*w.add(t * ldw + q) as u32) << 16);
                }
                let out = c.add(r * ldc + t);
                *out = if accumulate { *out + sum } else { sum };
            }
        }
    }
}
