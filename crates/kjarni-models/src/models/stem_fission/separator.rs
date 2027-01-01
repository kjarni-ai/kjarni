//! The separator: band tokens of the mixture's spectrogram, axial
//! transformer layers over time and bands conditioned on the encoder's
//! features, and complex masks back on the spectrogram.

use anyhow::{Result, ensure};
use kjarni_transformers::linear_layer::LinearLayer;
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array2, Array3, ArrayView3, Axis, s};
use rayon::prelude::*;

use super::layers::{
    Conv3x3, DepthwiseConv1d, Dft, RmsNorm, Rotary, attend, gelu_inplace, hann, linear, shaped,
    sigmoid, silu, tensor,
};
use super::{CHANNELS, N_FFT, N_FREQS, SEPARATOR_HOP, SeparatorConfig};

const HEAD_DIM: usize = 64;
const RMS_EPS: f32 = 1e-24;
const SPECTRAL_EPS: f32 = 1e-6;

struct Attention {
    norm: RmsNorm,
    qkv: LinearLayer,
    gate: LinearLayer,
    out: LinearLayer,
    heads: usize,
    value_gain: Option<Vec<f32>>,
    /// `[heads][len, len]`.
    bias: Option<Vec<Array2<f32>>>,
}

struct GatedConv {
    norm_in: RmsNorm,
    proj_in: LinearLayer,
    conv: DepthwiseConv1d,
    norm_out: RmsNorm,
    proj_out: LinearLayer,
}

struct TransformerBlock {
    attention: Attention,
    conv: Option<GatedConv>,
    ff_norm: RmsNorm,
    ff_in: LinearLayer,
    ff_out: LinearLayer,
    norm: RmsNorm,
}

struct AxialLayer {
    time: TransformerBlock,
    band: TransformerBlock,
}

struct Downsample {
    conv: DepthwiseConv1d,
    proj: LinearLayer,
    norm: RmsNorm,
}

struct SpectralAttention {
    heads: usize,
    /// `[heads][queries, head_dim]`.
    queries: Vec<Array2<f32>>,
    /// `[heads][queries, keys]`.
    bias: Vec<Array2<f32>>,
    norm: RmsNorm,
    key_value: LinearLayer,
    out: LinearLayer,
    ff_norm: RmsNorm,
    ff_in: LinearLayer,
    ff_out: LinearLayer,
}

struct SpectralEncoder {
    conv_in: Conv3x3,
    norm_in: RmsNorm,
    attention: SpectralAttention,
    conv_out: Conv3x3,
    norm_out: RmsNorm,
}

struct SpectralDecoder {
    conv_in: Conv3x3,
    attention: SpectralAttention,
    conv_out: Conv3x3,
}

struct Adapter {
    /// `[layers, feature_dim]`.
    layer_weight: Array2<f32>,
    layer_bias: Array1<f32>,
    proj_in: LinearLayer,
    proj_out: LinearLayer,
    conv: DepthwiseConv1d,
}

/// One separator network: stereo chunks and the encoder's features in,
/// `outputs` stereo estimates out.
pub(super) struct Separator {
    config: SeparatorConfig,
    /// Estimates per pass: the stems, plus the rest of the mixture for an
    /// iterative separator.
    outputs: usize,
    /// Signals masked per pass: 1 (the mixture), or every estimate.
    inputs: usize,
    encoder: SpectralEncoder,
    decoder: SpectralDecoder,
    /// `[passes, dim]`.
    pass_embedding: Option<Array2<f32>>,
    adapters: Vec<Adapter>,
    layers: Vec<AxialLayer>,
    downsample: Vec<Downsample>,
    upsample: Vec<LinearLayer>,
    dft: Dft,
}

fn heads_of(
    w: &ModelWeights,
    name: &str,
    heads: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<Array2<f32>>> {
    let data = shaped(w, name, &[heads, rows, cols])?;
    Ok(data
        .chunks(rows * cols)
        .map(|c| Array2::from_shape_vec((rows, cols), c.to_vec()).expect("head shape"))
        .collect())
}

impl Attention {
    fn load(w: &ModelWeights, p: &str, c: &SeparatorConfig, bias_length: usize) -> Result<Self> {
        let value_gain = if c.value_gain {
            Some(shaped(w, &format!("{p}.value_gain"), &[c.heads, 1, 1])?)
        } else {
            None
        };
        let bias = if bias_length > 0 {
            Some(heads_of(
                w,
                &format!("{p}.bias"),
                c.heads,
                bias_length,
                bias_length,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm: RmsNorm::load(w, &format!("{p}.norm"), RMS_EPS)?,
            qkv: linear(w, &format!("{p}.qkv"), false)?,
            gate: linear(w, &format!("{p}.gate"), true)?,
            out: linear(w, &format!("{p}.out"), false)?,
            heads: c.heads,
            value_gain,
            bias,
        })
    }

    /// Self-attention within each of `sequences` runs of rows of `x`.
    fn forward(&self, x: &Array2<f32>, sequences: usize, rotary: &Rotary) -> Array2<f32> {
        let x = self.norm.forward(&x.view());
        let qkv = self.qkv.matmul(&x.view());
        let gates = self.gate.matmul(&x.view());
        let len = x.nrows() / sequences;
        let joined = super::layers::self_attention(
            &qkv,
            sequences,
            self.heads,
            HEAD_DIM,
            rotary,
            self.bias.as_deref(),
            |o, v, seq, h| {
                if let Some(g) = &self.value_gain {
                    o.scaled_add(g[h], v);
                }
                for (r, mut row) in o.axis_iter_mut(Axis(0)).enumerate() {
                    let g = sigmoid(gates[[seq * len + r, h]]);
                    row.mapv_inplace(|v| v * g);
                }
            },
        );
        self.out.matmul(&joined.view())
    }
}

impl GatedConv {
    fn load(w: &ModelWeights, p: &str) -> Result<Self> {
        Ok(Self {
            norm_in: RmsNorm::load(w, &format!("{p}.norm_in"), RMS_EPS)?,
            proj_in: linear(w, &format!("{p}.proj_in"), true)?,
            conv: DepthwiseConv1d::load(w, &format!("{p}.conv"), 1)?,
            norm_out: RmsNorm::load(w, &format!("{p}.norm_out"), RMS_EPS)?,
            proj_out: linear(w, &format!("{p}.proj_out"), true)?,
        })
    }

    fn forward(&self, x: &Array2<f32>, sequences: usize) -> Array2<f32> {
        let h = self.proj_in.matmul(&self.norm_in.forward(&x.view()).view());
        let dim = h.ncols() / 2;
        let mut glu = Array2::<f32>::zeros((h.nrows(), dim));
        glu.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(h.axis_iter(Axis(0)))
            .for_each(|(mut o, row)| {
                for j in 0..dim {
                    o[j] = row[j] * sigmoid(row[dim + j]);
                }
            });
        let mut y = self.conv.forward(&glu.view(), sequences);
        self.norm_out.forward_inplace(&mut y);
        y.par_mapv_inplace(silu);
        self.proj_out.matmul(&y.view())
    }
}

impl TransformerBlock {
    fn load(
        w: &ModelWeights,
        p: &str,
        c: &SeparatorConfig,
        conv: bool,
        bias_length: usize,
    ) -> Result<Self> {
        Ok(Self {
            attention: Attention::load(w, &format!("{p}.attention"), c, bias_length)?,
            conv: if conv {
                Some(GatedConv::load(w, &format!("{p}.conv"))?)
            } else {
                None
            },
            ff_norm: RmsNorm::load(w, &format!("{p}.feed_forward.0"), RMS_EPS)?,
            ff_in: linear(w, &format!("{p}.feed_forward.1"), true)?,
            ff_out: linear(w, &format!("{p}.feed_forward.3"), true)?,
            norm: RmsNorm::load(w, &format!("{p}.norm"), RMS_EPS)?,
        })
    }

    fn forward(&self, mut x: Array2<f32>, sequences: usize, rotary: &Rotary) -> Array2<f32> {
        x += &self.attention.forward(&x, sequences, rotary);
        if let Some(conv) = &self.conv {
            x += &conv.forward(&x, sequences);
        }
        let mut h = self.ff_in.matmul(&self.ff_norm.forward(&x.view()).view());
        gelu_inplace(&mut h);
        x += &self.ff_out.matmul(&h.view());
        self.norm.forward_inplace(&mut x);
        x
    }
}

/// `[frames * bands, dim]`, frame-major, to band-major, or back with the
/// two counts swapped.
fn transpose_tokens(x: &Array2<f32>, outer: usize, inner: usize) -> Array2<f32> {
    let dim = x.ncols();
    let mut out = Array2::<f32>::zeros(x.raw_dim());
    out.axis_chunks_iter_mut(Axis(0), outer)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut block)| {
            for o in 0..outer {
                block.row_mut(o).assign(&x.row(o * inner + i));
            }
        });
    debug_assert_eq!(out.ncols(), dim);
    out
}

impl AxialLayer {
    /// Updates `x` `[frames * bands, dim]`.
    fn forward(
        &self,
        x: Array2<f32>,
        frames: usize,
        bands: usize,
        time: &Rotary,
        band: &Rotary,
    ) -> Array2<f32> {
        let by_band = transpose_tokens(&x, frames, bands);
        let by_band = self.time.forward(by_band, bands, time);
        let x = transpose_tokens(&by_band, bands, frames);
        self.band.forward(x, frames, band)
    }
}

impl Downsample {
    fn load(w: &ModelWeights, p: &str) -> Result<Self> {
        Ok(Self {
            conv: DepthwiseConv1d::load(w, &format!("{p}.conv"), 2)?,
            proj: linear(w, &format!("{p}.proj"), true)?,
            norm: RmsNorm::load(w, &format!("{p}.norm"), RMS_EPS)?,
        })
    }

    /// Halves the frames of `x` `[frames * bands, dim]`; returns the new
    /// frame count too.
    fn forward(&self, x: &Array2<f32>, frames: usize, bands: usize) -> (Array2<f32>, usize) {
        let by_band = transpose_tokens(x, frames, bands);
        let y = self.conv.forward(&by_band.view(), bands);
        let out_frames = self.conv.output_len(frames);
        let mut y = self.proj.matmul(&y.view());
        self.norm.forward_inplace(&mut y);
        y.par_mapv_inplace(silu);
        (transpose_tokens(&y, bands, out_frames), out_frames)
    }
}

/// Doubles the frames of `x` `[frames * bands, dim]`, each new one halfway
/// to the next (the last repeats), trims to the skip's frames and adds a
/// projection of the skip.
fn upsample(
    proj: &LinearLayer,
    x: &Array2<f32>,
    frames: usize,
    skip: &Array2<f32>,
    skip_frames: usize,
    bands: usize,
) -> Array2<f32> {
    let mut out = proj.matmul(&skip.view());
    out.axis_chunks_iter_mut(Axis(0), bands)
        .into_par_iter()
        .enumerate()
        .for_each(|(f, mut block)| {
            let (t, half) = (f / 2, f % 2 == 1);
            let next = (t + 1).min(frames - 1);
            for b in 0..bands {
                let a = x.row(t * bands + b);
                let mut row = block.row_mut(b);
                if half {
                    let n = x.row(next * bands + b);
                    for ((o, a), n) in row.iter_mut().zip(a).zip(n) {
                        *o += (a + n) / 2.0;
                    }
                } else {
                    row += &a;
                }
            }
        });
    debug_assert_eq!(out.nrows(), skip_frames * bands);
    out
}

impl SpectralAttention {
    fn load(
        w: &ModelWeights,
        p: &str,
        heads: usize,
        dim: usize,
        queries: usize,
        keys: usize,
    ) -> Result<Self> {
        Ok(Self {
            heads,
            queries: heads_of(w, &format!("{p}.queries"), heads, queries, dim / heads)?,
            bias: heads_of(w, &format!("{p}.bias"), heads, queries, keys)?,
            norm: RmsNorm::load(w, &format!("{p}.norm"), SPECTRAL_EPS)?,
            key_value: linear(w, &format!("{p}.key_value"), false)?,
            out: linear(w, &format!("{p}.out"), false)?,
            ff_norm: RmsNorm::load(w, &format!("{p}.feed_forward_norm"), SPECTRAL_EPS)?,
            ff_in: linear(w, &format!("{p}.feed_forward_in"), true)?,
            ff_out: linear(w, &format!("{p}.feed_forward_out"), true)?,
        })
    }

    /// `x` `[frames * keys, dim]` to `[frames * queries, dim]`.
    fn forward(&self, x: &Array2<f32>, frames: usize) -> Array2<f32> {
        let dim = x.ncols();
        let head_dim = dim / self.heads;
        let keys = x.nrows() / frames;
        let queries = self.queries[0].nrows();
        let kv = self.key_value.matmul(&self.norm.forward(&x.view()).view());
        let mut joined = Array2::<f32>::zeros((frames * queries, dim));
        joined
            .axis_chunks_iter_mut(Axis(0), queries)
            .into_par_iter()
            .enumerate()
            .for_each(|(f, mut block)| {
                let rows = f * keys..(f + 1) * keys;
                for h in 0..self.heads {
                    // key_value's channels are (heads, 2, head_dim).
                    let base = h * 2 * head_dim;
                    let k = kv.slice(s![rows.clone(), base..base + head_dim]);
                    let v = kv.slice(s![rows.clone(), base + head_dim..base + 2 * head_dim]);
                    let o = attend(&self.queries[h].view(), &k, &v, Some(self.bias[h].view()));
                    block
                        .slice_mut(s![.., h * head_dim..(h + 1) * head_dim])
                        .assign(&o);
                }
            });
        let mut y = self.out.matmul(&joined.view());
        let h = self.ff_in.matmul(&self.ff_norm.forward(&y.view()).view());
        let inner = h.ncols() / 2;
        let mut gated = Array2::<f32>::zeros((h.nrows(), inner));
        gated
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(h.axis_iter(Axis(0)))
            .for_each(|(mut o, row)| {
                for j in 0..inner {
                    o[j] = row[j] * silu(row[inner + j]);
                }
            });
        y += &self.ff_out.matmul(&gated.view());
        y
    }
}

impl Adapter {
    fn load(w: &ModelWeights, p: &str, c: &SeparatorConfig) -> Result<Self> {
        let lw = shaped(
            w,
            &format!("{p}.layer_weight"),
            &[c.feature_layers, c.feature_dim],
        )?;
        Ok(Self {
            layer_weight: Array2::from_shape_vec((c.feature_layers, c.feature_dim), lw)?,
            layer_bias: Array1::from(shaped(w, &format!("{p}.layer_bias"), &[c.feature_dim])?),
            proj_in: linear(w, &format!("{p}.proj_in"), true)?,
            proj_out: linear(w, &format!("{p}.proj_out"), true)?,
            conv: DepthwiseConv1d::load(w, &format!("{p}.conv"), 1)?,
        })
    }

    /// Every `stride`-th frame of `features` `[frames, layers, feature_dim]`
    /// to a residual `[ceil(frames / stride), dim]`.
    fn forward(&self, features: &ArrayView3<f32>, stride: usize) -> Array2<f32> {
        let (frames, _, fdim) = features.dim();
        let kept = frames.div_ceil(stride);
        let mut mixed = Array2::<f32>::zeros((kept, fdim));
        mixed
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(i, mut row)| {
                let frame = features.slice(s![i * stride, .., ..]);
                row.assign(&self.layer_bias);
                // (features * layer_weight).sum(layers) + bias, summed in
                // layer order.
                let mut acc = Array1::<f32>::zeros(fdim);
                for (l, layer) in frame.axis_iter(Axis(0)).enumerate() {
                    let wl = self.layer_weight.row(l);
                    ndarray::Zip::from(&mut acc)
                        .and(&layer)
                        .and(&wl)
                        .for_each(|a, &x, &w| *a += x * w);
                }
                row += &acc;
            });
        let mut h = self.proj_in.matmul(&mixed.view());
        gelu_inplace(&mut h);
        let h = self.proj_out.matmul(&h.view());
        self.conv.forward(&h.view(), 1)
    }
}

/// `x + residual` on the first frames of `x` `[frames * bands, dim]`, the
/// residual `[residual frames, dim]` added to every band of its frame.
fn add_residual(x: &mut Array2<f32>, residual: &Array2<f32>, bands: usize) {
    let frames = residual.nrows().min(x.nrows() / bands);
    x.axis_chunks_iter_mut(Axis(0), bands)
        .into_par_iter()
        .take(frames)
        .enumerate()
        .for_each(|(f, mut block)| {
            let r = residual.row(f);
            for mut row in block.axis_iter_mut(Axis(0)) {
                row += &r;
            }
        });
}

/// The separator's rotary angles for `len` positions: `10000^(-2i / 64)`
/// per pair.
fn rotary(len: usize) -> Rotary {
    let pairs = HEAD_DIM / 2;
    let frequencies: Vec<f32> = (0..pairs)
        .map(|i| 10000f32.powf(-((2 * i) as f32) / HEAD_DIM as f32))
        .collect();
    let angles = Array2::from_shape_fn((len, pairs), |(p, i)| p as f32 * frequencies[i]);
    Rotary::from_angles(&angles)
}

impl Separator {
    pub(super) fn load(w: &ModelWeights, prefix: &str, config: SeparatorConfig) -> Result<Self> {
        let c = &config;
        let iterative = c.refinement_passes > 0;
        let outputs = if iterative { c.stems + 1 } else { c.stems };
        let inputs = if iterative { outputs } else { 1 };
        let channels = 2 * CHANNELS * inputs;
        let sd = c.spectral_dim;
        let p = |n: &str| format!("{prefix}.{n}");
        let (conv_in_shape, _) = tensor(w, &p("encoder.conv_in.weight"))?;
        ensure!(
            conv_in_shape[1] == channels,
            "the separator reads {} channels; expected {channels}",
            conv_in_shape[1]
        );
        let encoder = SpectralEncoder {
            conv_in: Conv3x3::load(w, &p("encoder.conv_in"))?,
            norm_in: RmsNorm::load(w, &p("encoder.norm_in"), SPECTRAL_EPS)?,
            attention: SpectralAttention::load(
                w,
                &p("encoder.attention"),
                c.spectral_heads,
                sd,
                c.bands,
                N_FREQS,
            )?,
            conv_out: Conv3x3::load(w, &p("encoder.conv_out"))?,
            norm_out: RmsNorm::load(w, &p("encoder.norm_out"), SPECTRAL_EPS)?,
        };
        let decoder = SpectralDecoder {
            conv_in: Conv3x3::load(w, &p("decoder.conv_in"))?,
            attention: SpectralAttention::load(
                w,
                &p("decoder.attention"),
                c.spectral_heads,
                sd,
                N_FREQS,
                c.bands,
            )?,
            conv_out: Conv3x3::load(w, &p("decoder.conv_out"))?,
        };
        let pass_embedding = if iterative {
            let data = shaped(w, &p("pass_embedding"), &[c.refinement_passes, c.dim])?;
            Some(Array2::from_shape_vec((c.refinement_passes, c.dim), data)?)
        } else {
            None
        };
        let adapters = (0..=c.strides.len())
            .map(|i| Adapter::load(w, &p(&format!("adapters.{i}")), c))
            .collect::<Result<_>>()?;
        let bias_length = if c.band_bias { c.bands } else { 0 };
        let layers = (0..c.strides.len())
            .map(|i| {
                Ok(AxialLayer {
                    time: TransformerBlock::load(
                        w,
                        &p(&format!("layers.{i}.time")),
                        c,
                        c.conv_kernel > 0,
                        0,
                    )?,
                    band: TransformerBlock::load(
                        w,
                        &p(&format!("layers.{i}.band")),
                        c,
                        false,
                        bias_length,
                    )?,
                })
            })
            .collect::<Result<_>>()?;
        let max_stride = c.strides.iter().copied().max().unwrap_or(1);
        ensure!(
            max_stride.is_power_of_two(),
            "strides must be powers of two"
        );
        let levels = max_stride.trailing_zeros() as usize;
        let downsample = (0..levels)
            .map(|i| Downsample::load(w, &p(&format!("downsample.{i}"))))
            .collect::<Result<_>>()?;
        let upsample = (0..levels)
            .map(|i| linear(w, &p(&format!("upsample.{i}.proj")), true))
            .collect::<Result<_>>()?;
        Ok(Self {
            outputs,
            inputs,
            encoder,
            decoder,
            pass_embedding,
            adapters,
            layers,
            downsample,
            upsample,
            dft: Dft::new(N_FFT),
            config,
        })
    }

    /// How many stems it returns.
    pub(super) fn stems(&self) -> usize {
        self.config.stems
    }

    /// The adapters' residuals for `features` `[frames, layers, dim]`, one
    /// per stride, computed once per chunk.
    pub(super) fn residuals(&self, features: &Array3<f32>) -> Vec<Array2<f32>> {
        let strides = std::iter::once(1).chain(self.config.strides.iter().copied());
        self.adapters
            .iter()
            .zip(strides)
            .map(|(a, stride)| a.forward(&features.view(), stride))
            .collect()
    }

    /// Separates a stereo chunk, `[channels][samples]`, into
    /// `[stems][channels][samples]`.
    pub(super) fn forward(
        &self,
        mixture: &[Vec<f32>; 2],
        features: &Array3<f32>,
        passes: usize,
    ) -> Vec<[Vec<f32>; 2]> {
        let residuals = self.residuals(features);
        let Some(embeddings) = &self.pass_embedding else {
            let mut out = self.estimate(std::slice::from_ref(mixture), &residuals, None);
            out.truncate(self.config.stems);
            return out;
        };
        let n = self.outputs as f32;
        let mut estimates: Vec<[Vec<f32>; 2]> = (0..self.outputs)
            .map(|_| {
                [
                    mixture[0].iter().map(|v| v / n).collect(),
                    mixture[1].iter().map(|v| v / n).collect(),
                ]
            })
            .collect();
        for step in 0..passes {
            let embedding = embeddings.row(step.min(embeddings.nrows() - 1)).to_owned();
            estimates = self.estimate(&estimates, &residuals, Some(&embedding));
            for c in 0..CHANNELS {
                for i in 0..mixture[c].len() {
                    let sum: f32 = estimates.iter().map(|e| e[c][i]).sum();
                    let fix = (mixture[c][i] - sum) / n;
                    for e in estimates.iter_mut() {
                        e[c][i] += fix;
                    }
                }
            }
        }
        estimates.truncate(self.config.stems);
        estimates
    }

    /// The STFT of `signal`, `torch.stft(center=True, pad_mode="reflect")`
    /// with a Hann window: real and imaginary parts, each `[frames, freqs]`.
    fn stft(&self, signal: &[f32]) -> (Array2<f32>, Array2<f32>) {
        let pad = N_FFT / 2;
        let n = signal.len();
        let reflect = |i: usize| -> f32 {
            let j = i as isize - pad as isize;
            let j = if j < 0 {
                -j
            } else if j as usize >= n {
                2 * (n as isize - 1) - j
            } else {
                j
            };
            signal[j as usize]
        };
        let frames = n / SEPARATOR_HOP + 1;
        let window = hann(N_FFT);
        let mut windowed = Array2::<f32>::zeros((frames, N_FFT));
        windowed
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(t, mut row)| {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = reflect(t * SEPARATOR_HOP + i) * window[i];
                }
            });
        self.dft.forward(&windowed.view())
    }

    /// `torch.istft(center=True, length=samples)` with a Hann window.
    fn istft(&self, re: &Array2<f32>, im: &Array2<f32>, samples: usize) -> Vec<f32> {
        let frames = re.nrows();
        let frame_samples = self.dft.inverse(re, im);
        let window = hann(N_FFT);
        let total = N_FFT + SEPARATOR_HOP * (frames - 1);
        let mut out = vec![0.0f32; total];
        let mut envelope = vec![0.0f32; total];
        for t in 0..frames {
            let row = frame_samples.row(t);
            let at = t * SEPARATOR_HOP;
            for i in 0..N_FFT {
                out[at + i] += row[i] * window[i];
                envelope[at + i] += window[i] * window[i];
            }
        }
        let start = N_FFT / 2;
        (0..samples)
            .map(|i| {
                let j = start + i;
                if j < total { out[j] / envelope[j] } else { 0.0 }
            })
            .collect()
    }

    /// The spectra of `sources` per (input, channel), and the image the
    /// spectral encoder reads, `[frames * freqs, channels]` with channels
    /// (input, channel, real/imaginary).
    #[allow(clippy::type_complexity)]
    fn spectra(&self, sources: &[[Vec<f32>; 2]]) -> (Vec<(Array2<f32>, Array2<f32>)>, Array2<f32>) {
        let spectra: Vec<(Array2<f32>, Array2<f32>)> = sources
            .iter()
            .flat_map(|s| s.iter())
            .map(|signal| self.stft(signal))
            .collect();
        let (frames, freqs) = spectra[0].0.dim();
        let channels = spectra.len() * 2;
        let mut image = Array2::<f32>::zeros((frames * freqs, channels));
        image
            .axis_chunks_iter_mut(Axis(0), freqs)
            .into_par_iter()
            .enumerate()
            .for_each(|(t, mut block)| {
                for (s, (re, im)) in spectra.iter().enumerate() {
                    for f in 0..freqs {
                        block[[f, 2 * s]] = re[[t, f]];
                        block[[f, 2 * s + 1]] = im[[t, f]];
                    }
                }
            });
        (spectra, image)
    }

    /// The first pass's masks for a stereo chunk, `[frames * freqs, 2 *
    /// outputs * inputs * channels]`.
    pub(super) fn first_masks(
        &self,
        mixture: &[Vec<f32>; 2],
        features: &Array3<f32>,
    ) -> Array2<f32> {
        let residuals = self.residuals(features);
        let n = self.outputs as f32;
        let sources: Vec<[Vec<f32>; 2]> = if self.pass_embedding.is_some() {
            (0..self.outputs)
                .map(|_| mixture.clone().map(|c| c.iter().map(|v| v / n).collect()))
                .collect()
        } else {
            vec![mixture.clone()]
        };
        let (spectra, image) = self.spectra(&sources);
        let frames = spectra[0].0.nrows();
        let embedding = self.pass_embedding.as_ref().map(|e| e.row(0).to_owned());
        self.transform(&image, frames, embedding.as_ref(), &residuals)
    }

    /// Masks `sources` (`inputs` stereo signals) into `outputs` estimates.
    fn estimate(
        &self,
        sources: &[[Vec<f32>; 2]],
        residuals: &[Array2<f32>],
        embedding: Option<&Array1<f32>>,
    ) -> Vec<[Vec<f32>; 2]> {
        let samples = sources[0][0].len();
        let (spectra, image) = self.spectra(sources);
        let (frames, freqs) = spectra[0].0.dim();
        let masks = self.transform(&image, frames, embedding, residuals);
        // Mask channels: (real/imaginary, output, input, channel).
        let per_part = self.outputs * self.inputs * CHANNELS;
        (0..self.outputs)
            .into_par_iter()
            .map(|o| {
                let channel = |c: usize| {
                    let mut re = Array2::<f32>::zeros((frames, freqs));
                    let mut im = Array2::<f32>::zeros((frames, freqs));
                    for i in 0..self.inputs {
                        let (sr, si) = &spectra[i * CHANNELS + c];
                        let m = (o * self.inputs + i) * CHANNELS + c;
                        for t in 0..frames {
                            for f in 0..freqs {
                                let row = masks.row(t * freqs + f);
                                let (mr, mi) = (row[m], row[per_part + m]);
                                let (xr, xi) = (sr[[t, f]], si[[t, f]]);
                                re[[t, f]] += mr * xr - mi * xi;
                                im[[t, f]] += mr * xi + mi * xr;
                            }
                        }
                    }
                    self.istft(&re, &im, samples)
                };
                [channel(0), channel(1)]
            })
            .collect()
    }

    /// The masks for a spectrogram image `[frames * freqs, channels]`, as
    /// `[frames * freqs, 2 * outputs * inputs * channels]`.
    pub(super) fn transform(
        &self,
        image: &Array2<f32>,
        frames: usize,
        embedding: Option<&Array1<f32>>,
        residuals: &[Array2<f32>],
    ) -> Array2<f32> {
        let bands = self.config.bands;
        let mut x = self.encode_bands(image, frames);
        if let Some(e) = embedding {
            x += e;
        }
        add_residual(&mut x, &residuals[0], bands);
        let band_rotary = rotary(bands);
        let mut skips: Vec<(Array2<f32>, usize)> = Vec::new();
        let mut stride = 1;
        let mut t = frames;
        for (i, layer) in self.layers.iter().enumerate() {
            let next = self.config.strides[i];
            if next > stride {
                let down = &self.downsample[skips.len()];
                let (y, frames_out) = down.forward(&x, t, bands);
                skips.push((x, t));
                x = y;
                t = frames_out;
            } else if next < stride {
                let (skip, skip_frames) = skips.pop().expect("a skip per upsample");
                x = upsample(
                    &self.upsample[skips.len()],
                    &x,
                    t,
                    &skip,
                    skip_frames,
                    bands,
                );
                t = skip_frames;
            }
            stride = next;
            x = layer.forward(x, t, bands, &rotary(t), &band_rotary);
            add_residual(&mut x, &residuals[i + 1], bands);
        }
        self.decode_bands(&x, frames)
    }

    /// The spectral encoder: `[frames * freqs, channels]` to band tokens
    /// `[frames * bands, dim]`.
    pub(super) fn encode_bands(&self, image: &Array2<f32>, frames: usize) -> Array2<f32> {
        let e = &self.encoder;
        let mut x = e.conv_in.forward(&image.view(), frames, N_FREQS);
        e.norm_in.forward_inplace(&mut x);
        let x = e.attention.forward(&x, frames);
        let mut x = e.conv_out.forward(&x.view(), frames, self.config.bands);
        e.norm_out.forward_inplace(&mut x);
        x
    }

    fn decode_bands(&self, x: &Array2<f32>, frames: usize) -> Array2<f32> {
        let d = &self.decoder;
        let x = d.conv_in.forward(&x.view(), frames, self.config.bands);
        let x = d.attention.forward(&x, frames);
        d.conv_out.forward(&x.view(), frames, N_FREQS)
    }
}
