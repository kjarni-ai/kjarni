//! The two token mixers of a Qwen 3.5 layer, written against transformers'
//! `Qwen3_5Attention` and `Qwen3_5GatedDeltaNet`.

use anyhow::Result;
use kjarni_transformers::{
    cpu::decoder::streaming_attention::{decode_attention, streaming_causal_attention},
    linear_layer::LinearLayer,
    normalization::RMSNorm,
    rope::RoPE,
};
use ndarray::{Array1, Array2, Array3, Array4, ArrayViewMut3, Axis, s};
use rayon::prelude::*;

use super::cache::LinearState;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `torch.nn.functional.softplus` with its default threshold of 20, above which
/// it returns `x` unchanged.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Qwen 3.5's RMSNorm scales by `1 + weight`, so the checkpoint stores the
/// offset from one. Adding the one at load time lets the plain norm run it.
pub fn offset_norm(weight: Array1<f32>, eps: f32) -> RMSNorm {
    RMSNorm::new(weight + 1.0, eps)
}

/// Where each token of a pass sits for the rotary embedding.
#[derive(Debug, Clone, Copy)]
pub enum Positions<'a> {
    /// Text: token `i` at `start + i` on every axis.
    From(usize),
    /// Each token's time, height and width position, as M-RoPE gives an
    /// image's tokens.
    Each(&'a [[usize; 3]]),
}

impl Positions<'_> {
    fn at(&self, token: usize) -> [usize; 3] {
        match self {
            Positions::From(start) => [start + token; 3],
            Positions::Each(all) => all[token],
        }
    }
}

/// Attention with per-head RMSNorm on q and k, rotary embedding on the leading
/// `rotary_dim` dimensions of each head, and, when `gated`, a sigmoid gate on
/// the output that `q_proj` computes alongside the query.
pub struct GatedAttention {
    pub q_proj: LinearLayer,
    pub k_proj: LinearLayer,
    pub v_proj: LinearLayer,
    pub o_proj: LinearLayer,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub gated: bool,
    /// See [`Qwen3_5Config::mrope_section`](super::config::Qwen3_5Config::mrope_section).
    pub mrope_section: [usize; 3],
}

impl GatedAttention {
    /// Rotates the first `rotary_dim` values of each `head_dim` row of `x`, a
    /// `[tokens * heads, head_dim]` matrix whose rows run head-fastest.
    ///
    /// Frequency `i` takes the token's height position when `i % 3 == 1` and
    /// `i < 3 * section[1]`, its width position when `i % 3 == 2` and
    /// `i < 3 * section[2]`, and its time position otherwise: transformers'
    /// interleaved M-RoPE.
    fn rotate(&self, x: &mut Array2<f32>, heads: usize, positions: Positions, rope: &RoPE) {
        let half = self.rotary_dim / 2;
        let section = self.mrope_section;
        let axis = |i: usize| match i % 3 {
            1 if i < 3 * section[1] => 1,
            2 if i < 3 * section[2] => 2,
            _ => 0,
        };
        for (row_idx, mut row) in x.axis_iter_mut(Axis(0)).enumerate() {
            let pos = positions.at(row_idx / heads);
            if pos[0] == pos[1] && pos[1] == pos[2] {
                let cos = rope.cos_cache.row(pos[0]);
                let sin = rope.sin_cache.row(pos[0]);
                for i in 0..half {
                    let (x0, x1) = (row[i], row[i + half]);
                    row[i] = x0 * cos[i] - x1 * sin[i];
                    row[i + half] = x0 * sin[i] + x1 * cos[i];
                }
            } else {
                for i in 0..half {
                    let p = pos[axis(i)];
                    let (cos, sin) = (rope.cos_cache[[p, i]], rope.sin_cache[[p, i]]);
                    let (x0, x1) = (row[i], row[i + half]);
                    row[i] = x0 * cos - x1 * sin;
                    row[i + half] = x0 * sin + x1 * cos;
                }
            }
        }
    }

    pub fn forward(
        &self,
        hidden: &Array3<f32>,
        mut k_cache: ArrayViewMut3<f32>,
        mut v_cache: ArrayViewMut3<f32>,
        positions: Positions,
        rope: &RoPE,
    ) -> Result<Array3<f32>> {
        let (batch, seq, width) = hidden.dim();
        let (h, kvh, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let rows = batch * seq;
        let x = hidden.view().into_shape_with_order((rows, width))?;

        // When gated, q_proj gives per head the query followed by its gate.
        let qg = self.q_proj.matmul(&x);
        let (mut q, gate) = if self.gated {
            let qg = qg.into_shape_with_order((rows, h, 2 * hd))?;
            let q = qg
                .slice(s![.., .., ..hd])
                .to_owned()
                .into_shape_with_order((rows * h, hd))?;
            let gate = qg
                .slice(s![.., .., hd..])
                .to_owned()
                .into_shape_with_order((rows, h * hd))?;
            (q, Some(gate))
        } else {
            (qg.into_shape_with_order((rows * h, hd))?, None)
        };
        q = self.q_norm.forward_2d(&q);

        let k = self
            .k_proj
            .matmul(&x)
            .into_shape_with_order((rows * kvh, hd))?;
        let mut k = self.k_norm.forward_2d(&k);
        let v = self.v_proj.matmul(&x);

        self.rotate(&mut q, h, positions, rope);
        self.rotate(&mut k, kvh, positions, rope);

        let total = k_cache.shape()[1];
        let start = total - seq;
        k_cache
            .slice_mut(s![.., start.., ..])
            .assign(&k.into_shape_with_order((batch, seq, kvh * hd))?);
        v_cache
            .slice_mut(s![.., start.., ..])
            .assign(&v.into_shape_with_order((batch, seq, kvh * hd))?);

        let q_heads = q
            .into_shape_with_order((batch, seq, h, hd))?
            .permuted_axes([0, 2, 1, 3])
            .as_standard_layout()
            .to_owned();
        let scale = (hd as f32).powf(-0.5);
        let context: Array4<f32> = if seq == 1 {
            decode_attention(&q_heads, &k_cache.view(), &v_cache.view(), kvh, scale)
        } else {
            streaming_causal_attention(
                &q_heads,
                &k_cache.view(),
                &v_cache.view(),
                kvh,
                scale,
                start,
            )
        };
        let mut context = context
            .permuted_axes([0, 2, 1, 3])
            .as_standard_layout()
            .into_shape_with_order((rows, h * hd))?
            .to_owned();
        if let Some(gate) = &gate {
            context.zip_mut_with(gate, |c, &g| *c *= sigmoid(g));
        }

        let out = self.o_proj.matmul(&context.view());
        Ok(out.into_shape_with_order((batch, seq, width))?)
    }
}

/// Gated DeltaNet: a causal depthwise convolution over q, k and v, then a
/// delta-rule update of one `[key_dim, value_dim]` state per head, read out by
/// the query and normalised with a SiLU gate.
pub struct GatedDeltaNet {
    pub in_proj_qkv: LinearLayer,
    pub in_proj_z: LinearLayer,
    pub in_proj_b: LinearLayer,
    pub in_proj_a: LinearLayer,
    pub out_proj: LinearLayer,
    /// `[channels, kernel]`.
    pub conv_weight: Array2<f32>,
    /// `-exp(A_log)`, one per value head.
    pub neg_a: Array1<f32>,
    pub dt_bias: Array1<f32>,
    /// The gated norm scales by its weight as stored, without the offset.
    pub norm_weight: Array1<f32>,
    pub eps: f32,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Value heads are in llama.cpp's tiled order: head `h` reads key head
    /// `h % num_k_heads`. Otherwise grouped, as Hugging Face stores them: key
    /// head `h / (num_v_heads / num_k_heads)`.
    pub tiled_value_heads: bool,
}

impl GatedDeltaNet {
    /// Runs `hidden` on from `state` and leaves the state at its end. Also
    /// returns the state as it was after each count of tokens in `capture`,
    /// ascending and each between 1 and one less than the tokens, so the cache
    /// can be cut back there.
    pub fn forward(
        &self,
        hidden: &Array3<f32>,
        state: &mut LinearState,
        capture: &[usize],
    ) -> Result<(Array3<f32>, Vec<LinearState>)> {
        let (batch, seq, width) = hidden.dim();
        let rows = batch * seq;
        let x = hidden.view().into_shape_with_order((rows, width))?;
        let (nk, nv, dk, dv) = (
            self.num_k_heads,
            self.num_v_heads,
            self.key_dim,
            self.value_dim,
        );
        let key_width = nk * dk;

        let qkv = self.in_proj_qkv.matmul(&x);
        let z = self.in_proj_z.matmul(&x);
        let b = self.in_proj_b.matmul(&x);
        let a = self.in_proj_a.matmul(&x);

        let channels = qkv.ncols();
        anyhow::ensure!(
            capture.windows(2).all(|w| w[0] < w[1]) && capture.iter().all(|&c| c > 0 && c < seq),
            "capture points must ascend within the pass"
        );
        let qkv = qkv.into_shape_with_order((batch, seq, channels))?;
        let captured_conv: Vec<Array3<f32>> = capture
            .iter()
            .map(|&n| conv_window_after(&state.conv, &qkv, n))
            .collect();
        let qkv = self.convolve(&qkv, state);
        // [batch, heads, points, key_dim, value_dim], so each head's captures
        // are one contiguous block.
        let mut captured_recurrent =
            ndarray::Array5::<f32>::zeros((batch, self.num_v_heads, capture.len(), dk, dv));

        let rep = nv / nk;
        let scale = (dk as f32).powf(-0.5);
        let mut core = Array4::<f32>::zeros((batch, seq, nv, dv));
        for bi in 0..batch {
            let mut rec = state.recurrent.slice_mut(s![bi, .., .., ..]);
            let mut out = core.slice_mut(s![bi, .., .., ..]);
            let mut kept = captured_recurrent.slice_mut(s![bi, .., .., .., ..]);
            // Heads are independent, so each runs its whole sequence on one thread.
            rec.axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(out.axis_iter_mut(Axis(1)).into_par_iter())
                .zip(kept.axis_iter_mut(Axis(0)).into_par_iter())
                .enumerate()
                .for_each(|(head, ((mut st, mut out_h), mut kept_h))| {
                    let kh = if self.tiled_value_heads {
                        head % nk
                    } else {
                        head / rep
                    };
                    let st = st.as_slice_mut().expect("recurrent state is contiguous");
                    let mut q = vec![0f32; dk];
                    let mut k = vec![0f32; dk];
                    let mut delta = vec![0f32; dv];
                    for t in 0..seq {
                        let row = qkv.slice(s![bi, t, ..]);
                        let row = row.as_slice().expect("qkv rows are contiguous");
                        q.copy_from_slice(&row[kh * dk..(kh + 1) * dk]);
                        k.copy_from_slice(&row[key_width + kh * dk..key_width + (kh + 1) * dk]);
                        l2_normalize(&mut q);
                        l2_normalize(&mut k);
                        q.iter_mut().for_each(|v| *v *= scale);
                        let v = &row[2 * key_width + head * dv..2 * key_width + (head + 1) * dv];

                        let r = bi * seq + t;
                        let beta = sigmoid(b[[r, head]]);
                        let g =
                            (self.neg_a[head] * softplus(a[[r, head]] + self.dt_bias[head])).exp();

                        // S <- g S;  delta = beta (v - Sᵀk);  S <- S + k deltaᵀ;  o = Sᵀq
                        st.iter_mut().for_each(|s| *s *= g);
                        delta.iter_mut().for_each(|d| *d = 0.0);
                        for (srow, &ki) in st.chunks_exact(dv).zip(k.iter()) {
                            for (d, &s) in delta.iter_mut().zip(srow) {
                                *d += s * ki;
                            }
                        }
                        for (d, &vj) in delta.iter_mut().zip(v) {
                            *d = (vj - *d) * beta;
                        }
                        let mut o_view = out_h.slice_mut(s![t, ..]);
                        let o = o_view.as_slice_mut().expect("output rows are contiguous");
                        o.fill(0.0);
                        for (srow, (&ki, &qi)) in
                            st.chunks_exact_mut(dv).zip(k.iter().zip(q.iter()))
                        {
                            for ((s, &d), oj) in srow.iter_mut().zip(delta.iter()).zip(o.iter_mut())
                            {
                                *s += ki * d;
                                *oj += *s * qi;
                            }
                        }
                        if let Ok(p) = capture.binary_search(&(t + 1)) {
                            kept_h
                                .slice_mut(s![p, .., ..])
                                .as_slice_mut()
                                .expect("captured state is contiguous")
                                .copy_from_slice(st);
                        }
                    }
                });
        }

        // RMSNorm per head on the output, then the SiLU gate from z.
        let mut core = core.into_shape_with_order((rows * nv, dv))?;
        let z = z.into_shape_with_order((rows * nv, dv))?;
        core.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(z.axis_iter(Axis(0)).into_par_iter())
            .for_each(|(mut row, zrow)| {
                let mean = row.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                let inv = 1.0 / (mean + self.eps).sqrt();
                for j in 0..dv {
                    row[j] = row[j] * inv * self.norm_weight[j] * silu(zrow[j]);
                }
            });
        let core = core.into_shape_with_order((rows, nv * dv))?;
        let out = self.out_proj.matmul(&core.view());
        let captured = captured_conv
            .into_iter()
            .enumerate()
            .map(|(p, conv)| LinearState {
                conv,
                recurrent: captured_recurrent
                    .slice(s![.., .., p, .., ..])
                    .as_standard_layout()
                    .into_owned(),
            })
            .collect();
        Ok((out.into_shape_with_order((batch, seq, width))?, captured))
    }

    /// The causal depthwise convolution with SiLU, continuing from the inputs
    /// left in `state.conv` and leaving the newest ones there.
    fn convolve(&self, x: &Array3<f32>, state: &mut LinearState) -> Array3<f32> {
        let (batch, seq, channels) = x.dim();
        let kernel = self.conv_weight.ncols();
        let window = kernel - 1;
        let mut out = Array3::<f32>::zeros((batch, seq, channels));
        // One token, the decode step: a few multiply-adds per channel, which
        // a task and an allocation per channel cost many times over.
        if seq == 1 {
            for bi in 0..batch {
                let mut conv = state.conv.slice_mut(s![bi, .., ..]);
                for c in 0..channels {
                    let w = self.conv_weight.row(c);
                    let mut held = conv.row_mut(c);
                    let input = x[[bi, 0, c]];
                    // Oldest first, as the general path sums them.
                    let mut acc = 0.0f32;
                    for j in 0..window {
                        acc += w[j] * held[j];
                    }
                    acc += w[window] * input;
                    out[[bi, 0, c]] = silu(acc);
                    for j in 1..window {
                        held[j - 1] = held[j];
                    }
                    if window > 0 {
                        held[window - 1] = input;
                    }
                }
            }
            return out;
        }
        for bi in 0..batch {
            let mut conv = state.conv.slice_mut(s![bi, .., ..]);
            out.slice_mut(s![bi, .., ..])
                .axis_iter_mut(Axis(1))
                .into_par_iter()
                .zip(conv.axis_iter_mut(Axis(0)).into_par_iter())
                .enumerate()
                .for_each(|(c, (mut out_c, mut held))| {
                    let w = self.conv_weight.row(c);
                    // The held inputs, then this call's, oldest first.
                    let mut line: Vec<f32> = held.iter().copied().collect();
                    line.extend((0..seq).map(|t| x[[bi, t, c]]));
                    for t in 0..seq {
                        let acc: f32 = (0..kernel).map(|j| w[j] * line[t + j]).sum();
                        out_c[t] = silu(acc);
                    }
                    for j in 0..window {
                        held[j] = line[seq + j];
                    }
                });
        }
        out
    }
}

/// The convolution window, `[batch, channels, window]`, as it stands after
/// the first `n` of the inputs `x`, `[batch, seq, channels]`, starting from
/// `held`: the held inputs followed by those, and the newest `window` kept.
fn conv_window_after(held: &Array3<f32>, x: &Array3<f32>, n: usize) -> Array3<f32> {
    let (batch, channels, window) = held.dim();
    Array3::from_shape_fn((batch, channels, window), |(b, c, j)| {
        let at = n + j;
        if at < window {
            held[[b, c, at]]
        } else {
            x[[b, at - window, c]]
        }
    })
}

/// `x / sqrt(sum(x²) + 1e-6)`, as the FLA kernels and transformers compute it.
fn l2_normalize(x: &mut [f32]) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}
