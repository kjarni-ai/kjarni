//! The building blocks Stem Fission's encoder and separator share, on
//! row-major token matrices `[tokens, channels]`.

use anyhow::{Context, Result, anyhow, ensure};
use kjarni_transformers::activations::gelu_scalar;
use kjarni_transformers::cpu::ops::matmul::matmul_2d_cpu_f32;
use kjarni_transformers::linear_layer::LinearLayer;
use kjarni_transformers::tensor::CpuTensor;
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

pub(super) fn tensor(w: &ModelWeights, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    match w
        .get_typed_tensor(name)
        .with_context(|| format!("loading {name}"))?
    {
        CpuTensor::F32(a) => Ok((a.shape().to_vec(), a.iter().copied().collect())),
        _ => Err(anyhow!("{name} is not f32")),
    }
}

pub(super) fn vector(w: &ModelWeights, name: &str) -> Result<Vec<f32>> {
    Ok(tensor(w, name)?.1)
}

/// A tensor that must have `shape`.
pub(super) fn shaped(w: &ModelWeights, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let (got, data) = tensor(w, name)?;
    ensure!(got == shape, "{name} is {got:?}; expected {shape:?}");
    Ok(data)
}

/// `nn.Linear`, weight `[out, in]`.
pub(super) fn linear(w: &ModelWeights, name: &str, bias: bool) -> Result<LinearLayer> {
    let weight = w
        .get_array2(&format!("{name}.weight"))
        .with_context(|| format!("loading {name}"))?;
    let bias = if bias {
        Some(w.get_array1(&format!("{name}.bias"))?)
    } else {
        None
    };
    Ok(LinearLayer::new_f32(weight, bias))
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub(super) fn gelu_inplace(x: &mut Array2<f32>) {
    x.par_mapv_inplace(gelu_scalar);
}

/// `nn.RMSNorm(dim, eps)` over each row.
pub(super) struct RmsNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNorm {
    pub(super) fn load(w: &ModelWeights, name: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: vector(w, &format!("{name}.weight"))?,
            eps,
        })
    }

    pub(super) fn forward_inplace(&self, x: &mut Array2<f32>) {
        let eps = self.eps;
        x.axis_iter_mut(Axis(0))
            .into_par_iter()
            .for_each(|mut row| {
                let n = row.len() as f32;
                let mean = row.iter().map(|v| v * v).sum::<f32>() / n;
                let scale = 1.0 / (mean + eps).sqrt();
                for (v, g) in row.iter_mut().zip(&self.weight) {
                    *v = *v * scale * g;
                }
            });
    }

    pub(super) fn forward(&self, x: &ArrayView2<f32>) -> Array2<f32> {
        let mut y = x.to_owned();
        self.forward_inplace(&mut y);
        y
    }
}

/// `F.layer_norm` over each row, with `nn.LayerNorm`'s weight and bias if
/// given.
pub(super) fn layer_norm_inplace(x: &mut Array2<f32>, affine: Option<(&[f32], &[f32])>, eps: f32) {
    x.axis_iter_mut(Axis(0))
        .into_par_iter()
        .for_each(|mut row| {
            let n = row.len() as f32;
            let mean = row.sum() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + eps).sqrt();
            match affine {
                Some((g, b)) => {
                    for ((v, g), b) in row.iter_mut().zip(g).zip(b) {
                        *v = (*v - mean) * inv * g + b;
                    }
                }
                None => row.mapv_inplace(|v| (v - mean) * inv),
            }
        });
}

/// `nn.LayerNorm(dim)`, eps 1e-5.
pub(super) struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    pub(super) fn load(w: &ModelWeights, name: &str) -> Result<Self> {
        Ok(Self {
            weight: vector(w, &format!("{name}.weight"))?,
            bias: vector(w, &format!("{name}.bias"))?,
        })
    }

    pub(super) fn forward(&self, x: &ArrayView2<f32>) -> Array2<f32> {
        let mut y = x.to_owned();
        layer_norm_inplace(&mut y, Some((&self.weight, &self.bias)), 1e-5);
        y
    }
}

/// `cos` and `sin` of each position's angles, `[positions, pairs]`, for
/// rotating adjacent channel pairs `(2i, 2i + 1)`.
pub(super) struct Rotary {
    pub(super) cos: Array2<f32>,
    pub(super) sin: Array2<f32>,
}

impl Rotary {
    pub(super) fn from_angles(angles: &Array2<f32>) -> Self {
        Self {
            cos: angles.mapv(f32::cos),
            sin: angles.mapv(f32::sin),
        }
    }

    /// Rotates each row `p` of `x`, `[positions, 2 * pairs]`.
    pub(super) fn apply(&self, x: &mut Array2<f32>) {
        let pairs = self.cos.ncols();
        for (p, mut row) in x.axis_iter_mut(Axis(0)).enumerate() {
            for i in 0..pairs {
                let (c, s) = (self.cos[[p, i]], self.sin[[p, i]]);
                let (a, b) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = a * c - b * s;
                row[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

/// `softmax(q kᵀ / sqrt(d) + bias) v` for one head: `q` `[n, d]`, `k` and
/// `v` `[m, d]`, `bias` `[n, m]`.
pub(super) fn attend(
    q: &ArrayView2<f32>,
    k: &ArrayView2<f32>,
    v: &ArrayView2<f32>,
    bias: Option<ArrayView2<f32>>,
) -> Array2<f32> {
    let scale = 1.0 / (q.ncols() as f32).sqrt();
    let mut scores = matmul_2d_cpu_f32(q, k);
    scores.mapv_inplace(|x| x * scale);
    if let Some(b) = bias {
        scores += &b;
    }
    for mut row in scores.axis_iter_mut(Axis(0)) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for x in row.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        let inv = 1.0 / sum;
        row.mapv_inplace(|x| x * inv);
    }
    let vt = v.t().as_standard_layout().to_owned();
    matmul_2d_cpu_f32(&scores.view(), &vt.view())
}

/// Rotary self-attention of `sequences` sequences of `len` rows each, from
/// `qkv` `[sequences * len, 3 * heads * head_dim]` laid out as `(3, heads,
/// head_dim)`. `per_head` gets each head's output `[len, head_dim]`, its
/// values, the sequence and the head, before the heads are joined into
/// `[sequences * len, heads * head_dim]`.
pub(super) fn self_attention<F>(
    qkv: &Array2<f32>,
    sequences: usize,
    heads: usize,
    head_dim: usize,
    rotary: &Rotary,
    bias: Option<&[Array2<f32>]>,
    per_head: F,
) -> Array2<f32>
where
    F: Fn(&mut Array2<f32>, &ArrayView2<f32>, usize, usize) + Sync,
{
    let len = qkv.nrows() / sequences;
    let inner = heads * head_dim;
    let outputs: Vec<Array2<f32>> = (0..sequences * heads)
        .into_par_iter()
        .map(|job| {
            let (seq, h) = (job / heads, job % heads);
            let rows = seq * len..(seq + 1) * len;
            let col = h * head_dim;
            let mut q = qkv.slice(s![rows.clone(), col..col + head_dim]).to_owned();
            let mut k = qkv
                .slice(s![rows.clone(), inner + col..inner + col + head_dim])
                .to_owned();
            let v = qkv.slice(s![rows, 2 * inner + col..2 * inner + col + head_dim]);
            rotary.apply(&mut q);
            rotary.apply(&mut k);
            let mut o = attend(&q.view(), &k.view(), &v, bias.map(|b| b[h].view()));
            per_head(&mut o, &v, seq, h);
            o
        })
        .collect();
    let mut joined = Array2::<f32>::zeros((sequences * len, inner));
    joined
        .axis_chunks_iter_mut(Axis(0), len)
        .into_par_iter()
        .enumerate()
        .for_each(|(seq, mut block)| {
            for h in 0..heads {
                block
                    .slice_mut(s![.., h * head_dim..(h + 1) * head_dim])
                    .assign(&outputs[seq * heads + h]);
            }
        });
    joined
}

/// A 3×3 `nn.Conv2d` with padding 1 on channel-last images `[h * w, in]`:
/// the 3×3 neighbourhoods of a block of rows, as one matrix product.
pub(super) struct Conv3x3 {
    /// `[out, 9 * in]`, columns ordered `(dy, dx, in)`.
    weight: LinearLayer,
    inputs: usize,
    outputs: usize,
}

/// Floats in one block of neighbourhoods.
const IM2COL_FLOATS: usize = 1 << 24;

impl Conv3x3 {
    pub(super) fn load(w: &ModelWeights, name: &str) -> Result<Self> {
        let (shape, data) = tensor(w, &format!("{name}.weight"))?;
        ensure!(
            shape.len() == 4 && shape[2] == 3 && shape[3] == 3,
            "{name}.weight is {shape:?}; expected a 3×3 kernel"
        );
        let (outputs, inputs) = (shape[0], shape[1]);
        let mut m = Array2::<f32>::zeros((outputs, 9 * inputs));
        for o in 0..outputs {
            for i in 0..inputs {
                for tap in 0..9 {
                    m[[o, tap * inputs + i]] = data[(o * inputs + i) * 9 + tap];
                }
            }
        }
        let bias = Array1::from(vector(w, &format!("{name}.bias"))?);
        Ok(Self {
            weight: LinearLayer::new_f32(m, bias),
            inputs,
            outputs,
        })
    }

    /// `x` `[h * w, in]` to `[h * w, out]`.
    pub(super) fn forward(&self, x: &ArrayView2<f32>, h: usize, w: usize) -> Array2<f32> {
        debug_assert_eq!(x.dim(), (h * w, self.inputs));
        let cin = self.inputs;
        let block_rows = (IM2COL_FLOATS / (w * 9 * cin)).clamp(1, h);
        let mut out = Array2::<f32>::zeros((h * w, self.outputs));
        for r0 in (0..h).step_by(block_rows) {
            let rows = block_rows.min(h - r0);
            let mut cols = Array2::<f32>::zeros((rows * w, 9 * cin));
            cols.axis_chunks_iter_mut(Axis(0), w)
                .into_par_iter()
                .enumerate()
                .for_each(|(dr, mut block)| {
                    let r = r0 + dr;
                    for c in 0..w {
                        let mut row = block.row_mut(c);
                        for dy in 0..3 {
                            let sr = r as isize + dy as isize - 1;
                            if sr < 0 || sr as usize >= h {
                                continue;
                            }
                            for dx in 0..3 {
                                let sc = c as isize + dx as isize - 1;
                                if sc < 0 || sc as usize >= w {
                                    continue;
                                }
                                let tap = dy * 3 + dx;
                                row.slice_mut(s![tap * cin..(tap + 1) * cin])
                                    .assign(&x.row(sr as usize * w + sc as usize));
                            }
                        }
                    }
                });
            let y = self.weight.matmul(&cols.view());
            out.slice_mut(s![r0 * w..(r0 + rows) * w, ..]).assign(&y);
        }
        out
    }
}

/// A depthwise `nn.Conv1d` (`groups = channels`) along the rows of each of
/// several sequences.
pub(super) struct DepthwiseConv1d {
    /// `[kernel][channels]`.
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl DepthwiseConv1d {
    pub(super) fn load(w: &ModelWeights, name: &str, stride: usize) -> Result<Self> {
        let (shape, data) = tensor(w, &format!("{name}.weight"))?;
        ensure!(
            shape.len() == 3 && shape[1] == 1,
            "{name}.weight is {shape:?}; expected a depthwise kernel"
        );
        let (channels, kernel) = (shape[0], shape[2]);
        let weight = (0..kernel)
            .map(|j| (0..channels).map(|c| data[c * kernel + j]).collect())
            .collect();
        Ok(Self {
            weight,
            bias: vector(w, &format!("{name}.bias"))?,
            kernel,
            stride,
            padding: kernel / 2,
        })
    }

    pub(super) fn output_len(&self, len: usize) -> usize {
        (len + 2 * self.padding - self.kernel) / self.stride + 1
    }

    /// `x` `[sequences * len, channels]` to `[sequences * output_len,
    /// channels]`.
    pub(super) fn forward(&self, x: &ArrayView2<f32>, sequences: usize) -> Array2<f32> {
        let len = x.nrows() / sequences;
        let channels = x.ncols();
        let out_len = self.output_len(len);
        let x = x.as_standard_layout();
        let xs = x.as_slice().expect("standard layout");
        let mut out = Array2::<f32>::zeros((sequences * out_len, channels));
        out.as_slice_mut()
            .expect("standard layout")
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(row, o)| {
                let (seq, t) = (row / out_len, row % out_len);
                o.copy_from_slice(&self.bias);
                for (j, wj) in self.weight.iter().enumerate() {
                    let i = (t * self.stride + j) as isize - self.padding as isize;
                    if i < 0 || i as usize >= len {
                        continue;
                    }
                    let at = (seq * len + i as usize) * channels;
                    let input = &xs[at..at + channels];
                    for ((o, v), w) in o.iter_mut().zip(input).zip(wj) {
                        *o += v * w;
                    }
                }
            });
        out
    }
}

/// `cos` and `sin` of `2π · k · i / n`, `[bins, n]` with `bins = n / 2 + 1`,
/// as weights `[out, in]` for the forward transform (`k` from `i`) and
/// `[n, bins]` for the inverse. Angles are reduced mod `n` in integers and
/// computed in f64; quarter turns are exact.
pub(super) struct Dft {
    pub(super) n: usize,
    pub(super) forward_cos: LinearLayer,
    pub(super) forward_sin: LinearLayer,
    pub(super) inverse_cos: LinearLayer,
    pub(super) inverse_sin: LinearLayer,
}

impl Dft {
    pub(super) fn new(n: usize) -> Self {
        let bins = n / 2 + 1;
        let mut cos = Array2::<f32>::zeros((bins, n));
        let mut sin = Array2::<f32>::zeros((bins, n));
        for k in 0..bins {
            for i in 0..n {
                let turn = (k * i) % n;
                let (c, s) = if (4 * turn).is_multiple_of(n) {
                    match 4 * turn / n {
                        0 => (1.0, 0.0),
                        1 => (0.0, 1.0),
                        2 => (-1.0, 0.0),
                        _ => (0.0, -1.0),
                    }
                } else {
                    let angle = 2.0 * std::f64::consts::PI * turn as f64 / n as f64;
                    (angle.cos(), angle.sin())
                };
                cos[[k, i]] = c as f32;
                sin[[k, i]] = s as f32;
            }
        }
        Self {
            n,
            inverse_cos: LinearLayer::new_f32(cos.t().as_standard_layout().to_owned(), None),
            inverse_sin: LinearLayer::new_f32(sin.t().as_standard_layout().to_owned(), None),
            forward_cos: LinearLayer::new_f32(cos, None),
            forward_sin: LinearLayer::new_f32(sin, None),
        }
    }

    /// The real and imaginary parts of the DFT of each row of `frames`
    /// `[rows, n]`, each `[rows, n/2 + 1]`.
    pub(super) fn forward(&self, frames: &ArrayView2<f32>) -> (Array2<f32>, Array2<f32>) {
        let re = self.forward_cos.matmul(frames);
        let mut im = self.forward_sin.matmul(frames);
        im.par_mapv_inplace(|v| -v);
        (re, im)
    }

    /// `torch.fft.irfft` of each row, `n` samples: the imaginary parts of the
    /// DC and Nyquist bins are ignored.
    pub(super) fn inverse(&self, re: &Array2<f32>, im: &Array2<f32>) -> Array2<f32> {
        let n = self.n;
        let bins = n / 2 + 1;
        let mut r = re.clone();
        let mut i = im.clone();
        let scale = |k: usize| {
            if k == 0 || 2 * k == n {
                1.0 / n as f32
            } else {
                2.0 / n as f32
            }
        };
        for mut row in r.axis_iter_mut(Axis(0)) {
            for k in 0..bins {
                row[k] *= scale(k);
            }
        }
        for mut row in i.axis_iter_mut(Axis(0)) {
            for k in 0..bins {
                row[k] = if k == 0 || 2 * k == n {
                    0.0
                } else {
                    row[k] * scale(k)
                };
            }
        }
        let mut out = self.inverse_cos.matmul(&r.view());
        out -= &self.inverse_sin.matmul(&i.view());
        out
    }
}

/// A periodic Hann window, as `torch.hann_window(n)`.
pub(super) fn hann(n: usize) -> Vec<f32> {
    kjarni_transformers::audio::hann_window(n)
}

/// `torch.linspace(start, end, steps)` in f32: the first half counts up from
/// `start`, the second down from `end`.
pub(super) fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                start + step * i as f32
            } else {
                end - step * (steps - i - 1) as f32
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_torch() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        let v = linspace(-1.0, 1.0, 8);
        assert_eq!(v[0], -1.0);
        assert_eq!(v[7], 1.0);
        assert_eq!(linspace(0.0, 1.0, 1), vec![0.0]);
    }

    /// A DFT round trip gives the frame back.
    #[test]
    fn dft_inverts() {
        let dft = Dft::new(16);
        let x = Array2::from_shape_fn((3, 16), |(r, i)| ((r * 7 + i * 3) % 11) as f32 - 5.0);
        let (re, im) = dft.forward(&x.view());
        assert_eq!(re[[0, 0]], x.row(0).sum());
        assert_eq!(im[[0, 0]], 0.0);
        let back = dft.inverse(&re, &im);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
    }
}
