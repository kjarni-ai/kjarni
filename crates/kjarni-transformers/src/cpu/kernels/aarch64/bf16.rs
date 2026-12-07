#![allow(unsafe_code)]
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(crate) unsafe fn matmul_vec_bf16_neon(
    out_chunk: &mut [f32],
    a_ptr: *const f32,
    b_row_start: *const u16,
    k: usize,
) {
    // SAFETY: the caller guarantees `a_ptr` points to `k` floats and the weights to
    // `out_chunk.len()` rows of `k` values.
    unsafe {
        let mut b_row_ptr = b_row_start;
        for val in out_chunk.iter_mut() {
            let mut a_chunk_ptr = a_ptr;
            let mut b_chunk_ptr = b_row_ptr;
            // Four sums so the multiply-adds do not wait on each other's results.
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);
            let mut sum2 = vdupq_n_f32(0.0);
            let mut sum3 = vdupq_n_f32(0.0);
            let mut n = k;

            while n >= 16 {
                let a0 = vld1q_f32(a_chunk_ptr);
                let a1 = vld1q_f32(a_chunk_ptr.add(4));
                let a2 = vld1q_f32(a_chunk_ptr.add(8));
                let a3 = vld1q_f32(a_chunk_ptr.add(12));

                let b_u16_0 = vld1q_u16(b_chunk_ptr);
                let b_u16_1 = vld1q_u16(b_chunk_ptr.add(8));

                let b0_u32 = vmovl_u16(vget_low_u16(b_u16_0));
                let b1_u32 = vmovl_high_u16(b_u16_0);
                let b2_u32 = vmovl_u16(vget_low_u16(b_u16_1));
                let b3_u32 = vmovl_high_u16(b_u16_1);

                let shift = vdupq_n_s32(16);
                let b0_f = vreinterpretq_f32_u32(vshlq_u32(b0_u32, shift));
                let b1_f = vreinterpretq_f32_u32(vshlq_u32(b1_u32, shift));
                let b2_f = vreinterpretq_f32_u32(vshlq_u32(b2_u32, shift));
                let b3_f = vreinterpretq_f32_u32(vshlq_u32(b3_u32, shift));

                sum0 = vfmaq_f32(sum0, a0, b0_f);
                sum1 = vfmaq_f32(sum1, a1, b1_f);
                sum2 = vfmaq_f32(sum2, a2, b2_f);
                sum3 = vfmaq_f32(sum3, a3, b3_f);

                a_chunk_ptr = a_chunk_ptr.add(16);
                b_chunk_ptr = b_chunk_ptr.add(16);
                n -= 16;
            }

            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
            while n > 0 {
                sum += *a_chunk_ptr * f32::from_bits((*b_chunk_ptr as u32) << 16);
                a_chunk_ptr = a_chunk_ptr.add(1);
                b_chunk_ptr = b_chunk_ptr.add(1);
                n -= 1;
            }
            *val = sum;
            b_row_ptr = b_row_ptr.add(k);
        }
    }
}

/// `c[i * ldc + j] = a[i] · w[j]` for the `m` input rows of `a` and the `nw`
/// weight rows of `w`, over `k` values from each, or `+=` with `accumulate`.
/// Rows of `a` are `lda` apart and rows of `w` are `ldw` apart, so a caller can
/// work through `k` in blocks that stay in cache.
///
/// Each four-wide block of weights is converted from BF16 once and used for up
/// to four input rows, in a tile of four input rows by three weight rows.
///
/// # Safety
/// `a` holds `m` rows of at least `k` floats at stride `lda`, `w` holds `nw`
/// rows of at least `k` values at stride `ldw`, and `c` has room for row
/// `m - 1`, column `nw - 1` at stride `ldc`. NEON is available.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_rows_bf16_neon(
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

/// One `R` by `W` tile of [`matmul_rows_bf16_neon`].
#[target_feature(enable = "neon")]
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
        let mut acc = [[vdupq_n_f32(0.0); W]; R];
        let mut p = 0;
        while p + 4 <= k {
            let mut wf = [vdupq_n_f32(0.0); W];
            for (t, v) in wf.iter_mut().enumerate() {
                *v = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(w.add(t * ldw + p))));
            }
            for (r, row) in acc.iter_mut().enumerate() {
                let av = vld1q_f32(a.add(r * lda + p));
                for (s, wv) in row.iter_mut().zip(&wf) {
                    *s = vfmaq_f32(*s, av, *wv);
                }
            }
            p += 4;
        }
        for (r, row) in acc.iter().enumerate() {
            for (t, s) in row.iter().enumerate() {
                let mut sum = vaddvq_f32(*s);
                for q in p..k {
                    sum += *a.add(r * lda + q) * f32::from_bits((*w.add(t * ldw + q) as u32) << 16);
                }
                let out = c.add(r * ldc + t);
                *out = if accumulate { *out + sum } else { sum };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::kernels::scalar::matmul_vec_bf16_scalar;

    #[test]
    fn matches_hand_computed_value() {
        // 0x4000 is 2.0 in bf16. 19 elements covers the wide loop and the tail.
        let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
        let b = vec![0x4000u16; 19];
        let mut out = [0.0f32];
        unsafe { matmul_vec_bf16_neon(&mut out, a.as_ptr(), b.as_ptr(), 19) };
        assert_eq!(out, [342.0]);
    }

    #[test]
    fn matches_scalar_across_rows() {
        let (k, rows) = (70, 5);
        let a: Vec<f32> = (0..k).map(|i| (i as f32 - 30.0) * 0.1).collect();
        let b: Vec<u16> = (0..k * rows)
            .map(|i| half::bf16::from_f32((i % 23) as f32 * 0.2 - 2.0).to_bits())
            .collect();
        let mut expected = vec![0.0f32; rows];
        let mut actual = vec![0.0f32; rows];
        matmul_vec_bf16_scalar(&mut expected, &a, &b, k);
        unsafe { matmul_vec_bf16_neon(&mut actual, a.as_ptr(), b.as_ptr(), k) };
        for (e, g) in expected.iter().zip(&actual) {
            assert!((e - g).abs() <= e.abs().max(1.0) * 1e-5, "{e} vs {g}");
        }
    }
}
