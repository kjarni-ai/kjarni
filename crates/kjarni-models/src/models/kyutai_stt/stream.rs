//! Streaming pieces shared by Mimi and the Kyutai language model: causal
//! convolutions that keep their last input, and attention over a sliding
//! window of keys with interleaved rotary positions.
//!
//! Activations are time-major, `[time, channels]`. Feeding a signal in one
//! call or in any split into whole frames gives the same output.

use ndarray::{Array2, ArrayView2, Axis, concatenate, s};
use rayon::prelude::*;

use kjarni_transformers::linear_layer::LinearLayer;

/// A causal 1-D convolution as moshi's `StreamingConv1d` runs it: the input
/// is prefixed with the last `effective kernel - stride` samples of the
/// previous call and convolved without padding. Before the first call those
/// samples are zeros, or with `replicate` copies of the first input sample.
///
/// The weights are shared; each stream keeps its own [`ConvState`].
pub struct StreamingConv {
    /// `[out, in * kernel]`, columns `c * kernel + k`.
    linear: LinearLayer,
    in_channels: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    tail: usize,
    /// Fill the state from the first input it sees.
    replicate: bool,
}

/// One stream's input carried over between calls of a [`StreamingConv`].
pub struct ConvState {
    previous: Array2<f32>,
    replicate: bool,
}

impl StreamingConv {
    /// `weight` is `[out, in, kernel]`.
    pub fn new(
        weight: ndarray::Array3<f32>,
        bias: Option<ndarray::Array1<f32>>,
        stride: usize,
        dilation: usize,
        replicate: bool,
    ) -> Self {
        let (out, in_channels, kernel) = weight.dim();
        let linear = LinearLayer::new_f32(
            weight
                .into_shape_with_order((out, in_channels * kernel))
                .expect("a contiguous kernel"),
            bias,
        );
        let tail = (kernel - 1) * dilation + 1 - stride;
        Self {
            linear,
            in_channels,
            kernel,
            stride,
            dilation,
            tail,
            replicate,
        }
    }

    /// The state of a new stream.
    pub fn state(&self) -> ConvState {
        ConvState {
            previous: Array2::zeros((self.tail, self.in_channels)),
            replicate: self.replicate,
        }
    }

    /// `x` is `[time, in]` with `time` a multiple of the stride; returns
    /// `[time / stride, out]`.
    pub fn forward(&self, state: &mut ConvState, x: ArrayView2<f32>) -> Array2<f32> {
        let (t, c) = x.dim();
        debug_assert_eq!(c, self.in_channels);
        debug_assert_eq!(t % self.stride, 0, "steps must be a multiple of the stride");
        let tail = self.tail;
        if state.replicate && t > 0 {
            for mut row in state.previous.rows_mut() {
                row.assign(&x.row(0));
            }
            state.replicate = false;
        }
        let previous = std::mem::take(&mut state.previous);
        let full = concatenate(Axis(0), &[previous.view(), x.view()]).expect("same channels");
        state.previous = full.slice(s![full.nrows() - tail.., ..]).to_owned();

        let out_t = t / self.stride;
        let (kernel, stride, dilation) = (self.kernel, self.stride, self.dilation);
        if kernel == 1 && stride == 1 {
            return self.linear.matmul(&full.view());
        }
        let mut patches = Array2::<f32>::zeros((out_t, c * kernel));
        patches
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(o, mut row)| {
                let row = row.as_slice_mut().unwrap();
                let start = o * stride;
                for ch in 0..c {
                    for k in 0..kernel {
                        row[ch * kernel + k] = full[[start + k * dilation, ch]];
                    }
                }
            });
        self.linear.matmul(&patches.view())
    }
}

/// Rotates `x`, `[time, heads * head_dim]`, in place: pairs `(2i, 2i + 1)` of
/// each head by `position * max_period^(-2i / head_dim)`, positions starting
/// at `offset`.
pub fn rope_interleaved(x: &mut Array2<f32>, heads: usize, offset: usize, max_period: f32) {
    let head_dim = x.ncols() / heads;
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| (i as f32 * (-(max_period.ln()) * 2.0 / head_dim as f32)).exp())
        .collect();
    x.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(t, mut row)| {
            let pos = (offset + t) as f32;
            let row = row.as_slice_mut().unwrap();
            for h in 0..heads {
                let base = h * head_dim;
                for (i, f) in freqs.iter().enumerate() {
                    let (sin, cos) = (pos * f).sin_cos();
                    let (a, b) = (row[base + 2 * i], row[base + 2 * i + 1]);
                    row[base + 2 * i] = a * cos - b * sin;
                    row[base + 2 * i + 1] = a * sin + b * cos;
                }
            }
        });
}

/// Keys and values of the last `context` positions in a ring, for causal
/// attention where position `q` sees keys `k` with `0 <= q - k < context`.
pub struct SlidingCache {
    keys: Array2<f32>,
    values: Array2<f32>,
    /// Positions written so far; position `p` is in row `p % context`.
    len: usize,
    context: usize,
}

impl SlidingCache {
    pub fn new(context: usize, width: usize) -> Self {
        Self {
            keys: Array2::zeros((context, width)),
            values: Array2::zeros((context, width)),
            len: 0,
            context,
        }
    }

    /// The position the next row takes.
    pub fn next_position(&self) -> usize {
        self.len
    }

    /// Attends `q`, `[time, width]` (rotated, starting at `next_position`),
    /// over the window, writing `k` and `v` into it one position at a time.
    pub fn attend(
        &mut self,
        q: &Array2<f32>,
        k: &Array2<f32>,
        v: &Array2<f32>,
        heads: usize,
    ) -> Array2<f32> {
        let (tq, width) = q.dim();
        let d = width / heads;
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = Array2::<f32>::zeros((tq, width));
        for i in 0..tq {
            let pos = self.len;
            let row = pos % self.context;
            self.keys.row_mut(row).assign(&k.row(i));
            self.values.row_mut(row).assign(&v.row(i));
            self.len += 1;
            // Positions first..=pos, oldest first.
            let first = (pos + 1).saturating_sub(self.context);
            let (keys, values) = (&self.keys, &self.values);
            let context = self.context;
            let heads_out: Vec<Vec<f32>> = (0..heads)
                .into_par_iter()
                .map(|h| {
                    let cols = h * d..(h + 1) * d;
                    let qh = q.slice(s![i, cols.clone()]);
                    let mut scores: Vec<f32> = (first..=pos)
                        .map(|p| qh.dot(&keys.slice(s![p % context, cols.clone()])) * scale)
                        .collect();
                    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for x in scores.iter_mut() {
                        *x = (*x - max).exp();
                        sum += *x;
                    }
                    let mut acc = vec![0f32; d];
                    for (w, p) in scores.iter().zip(first..=pos) {
                        let w = w / sum;
                        let vr = values.slice(s![p % context, cols.clone()]);
                        for (a, x) in acc.iter_mut().zip(vr) {
                            *a += w * x;
                        }
                    }
                    acc
                })
                .collect();
            for (h, acc) in heads_out.into_iter().enumerate() {
                out.slice_mut(s![i, h * d..(h + 1) * d])
                    .assign(&ndarray::ArrayView1::from(&acc));
            }
        }
        out
    }
}

pub fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp_m1() }
}
