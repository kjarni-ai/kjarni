//! The audio encoder (PupuM2D): a transformer over patches of a 24 kHz mono
//! log-mel spectrogram, whose every layer, pooled, conditions the separator.

use anyhow::{Result, ensure};
use kjarni_transformers::audio::SincResampler;
use kjarni_transformers::linear_layer::LinearLayer;
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array2, Array3, Axis, s};
use rayon::prelude::*;

use super::layers::{
    Dft, LayerNorm, Rotary, hann, layer_norm_inplace, linear, linspace, self_attention, shaped,
    silu,
};
use super::{EncoderConfig, SAMPLE_RATE as SEPARATOR_RATE, SEPARATOR_HOP};

/// The encoder's sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
const N_FFT: usize = 1024;
const HOP: usize = 240;
const N_MELS: usize = 128;
const MEL_MEAN: f32 = -4.089_994_8;
const MEL_STD: f32 = 2.024_227_7;
/// A token is a patch of 4 frames by 16 mel bins.
const PATCH_FRAMES: usize = 4;
const PATCH_BINS: usize = 16;
const PATCHES_PER_STEP: usize = N_MELS / PATCH_BINS;
const STEP_LENGTH: usize = PATCH_FRAMES * HOP;
const POOLED_DIM: usize = 128;
/// The width of each layer's features.
pub const FEATURE_DIM: usize = PATCHES_PER_STEP * POOLED_DIM;

struct Block {
    attention_norm: LayerNorm,
    qkv: LinearLayer,
    attention_out: LinearLayer,
    feed_forward_norm: LayerNorm,
    feed_forward_in: LinearLayer,
    feed_forward_out: LinearLayer,
}

pub(super) struct AudioEncoder {
    config: EncoderConfig,
    /// `[dim, 4 * 16]`, a patch flattened frame-major.
    patch_embedding: LinearLayer,
    patch_norm: LayerNorm,
    blocks: Vec<Block>,
    norm: LayerNorm,
    /// `[513, 128]`.
    mel_filters: Array2<f32>,
    dft: Dft,
    resampler: SincResampler,
}

impl AudioEncoder {
    pub(super) fn load(w: &ModelWeights, prefix: &str, config: EncoderConfig) -> Result<Self> {
        let dim = config.dim;
        ensure!(
            dim.is_multiple_of(config.heads) && dim.is_multiple_of(POOLED_DIM),
            "an encoder {dim} wide cannot have {} heads",
            config.heads
        );
        let patch = shaped(
            w,
            &format!("{prefix}.patch_embedding.weight"),
            &[dim, 1, PATCH_FRAMES, PATCH_BINS],
        )?;
        let patch_bias = shaped(w, &format!("{prefix}.patch_embedding.bias"), &[dim])?;
        let patch_embedding = LinearLayer::new_f32(
            Array2::from_shape_vec((dim, PATCH_FRAMES * PATCH_BINS), patch)?,
            ndarray::Array1::from(patch_bias),
        );
        let blocks = (0..config.depth)
            .map(|i| {
                let p = format!("{prefix}.blocks.{i}");
                Ok(Block {
                    attention_norm: LayerNorm::load(w, &format!("{p}.attention_norm"))?,
                    qkv: linear(w, &format!("{p}.qkv"), true)?,
                    attention_out: linear(w, &format!("{p}.attention_out"), true)?,
                    feed_forward_norm: LayerNorm::load(w, &format!("{p}.feed_forward_norm"))?,
                    feed_forward_in: linear(w, &format!("{p}.feed_forward_in"), true)?,
                    feed_forward_out: linear(w, &format!("{p}.feed_forward_out"), true)?,
                })
            })
            .collect::<Result<_>>()?;
        let mel = shaped(
            w,
            &format!("{prefix}.mel_filters"),
            &[N_FFT / 2 + 1, N_MELS],
        )?;
        Ok(Self {
            config,
            patch_embedding,
            patch_norm: LayerNorm::load(w, &format!("{prefix}.patch_norm"))?,
            blocks,
            norm: LayerNorm::load(w, &format!("{prefix}.norm"))?,
            mel_filters: Array2::from_shape_vec((N_FFT / 2 + 1, N_MELS), mel)?,
            dft: Dft::new(N_FFT),
            resampler: SincResampler::default_for(SEPARATOR_RATE, SAMPLE_RATE),
        })
    }

    /// The features of stereo `audio` at the separator's rate, `[frames,
    /// layers, FEATURE_DIM]` for the `ceil(samples / 441)` separator frames
    /// that start within it, each layer-normalised.
    pub(super) fn forward(&self, left: &[f32], right: &[f32]) -> Array3<f32> {
        let frames = left.len().div_ceil(SEPARATOR_HOP);
        let mono: Vec<f32> = if self.config.loudest_channel {
            let energy = |c: &[f32]| c.iter().map(|v| v * v).sum::<f32>();
            if energy(right) > energy(left) {
                right.to_vec()
            } else {
                left.to_vec()
            }
        } else {
            left.iter().zip(right).map(|(a, b)| (a + b) / 2.0).collect()
        };
        let steps = self.encode(&self.mel(&mono));
        finish_features(&steps, frames)
    }

    /// The log-mel spectrogram of 44.1 kHz mono audio, resampled to 24 kHz
    /// and at least one step long.
    pub(super) fn mel(&self, mono: &[f32]) -> Array2<f32> {
        let mut mono = self.resampler.process(mono);
        if mono.len() < STEP_LENGTH {
            mono.resize(STEP_LENGTH, 0.0);
        }
        log_mel(&mono, &self.dft, &self.mel_filters)
    }

    /// `[mel frames, 128]` to `[steps, layers, FEATURE_DIM]`.
    pub(super) fn encode(&self, mel: &Array2<f32>) -> Array3<f32> {
        let steps = mel.nrows() / PATCH_FRAMES;
        let tokens = steps * PATCHES_PER_STEP;
        let mut patches = Array2::<f32>::zeros((tokens, PATCH_FRAMES * PATCH_BINS));
        for (t, mut row) in patches.axis_iter_mut(Axis(0)).enumerate() {
            let (step, patch) = (t / PATCHES_PER_STEP, t % PATCHES_PER_STEP);
            for f in 0..PATCH_FRAMES {
                for b in 0..PATCH_BINS {
                    row[f * PATCH_BINS + b] =
                        mel[[step * PATCH_FRAMES + f, patch * PATCH_BINS + b]];
                }
            }
        }
        let x = self.patch_embedding.matmul(&patches.view());
        let mut x = self.patch_norm.forward(&x.view());
        let rotary = self.rotary(steps);
        let layers = self.blocks.len() + 1;
        let mut features = Array3::<f32>::zeros((steps, layers, FEATURE_DIM));
        pool_into(&x, &mut features, 0);
        for (i, block) in self.blocks.iter().enumerate() {
            x = self.block(block, x, &rotary);
            if i + 1 == self.blocks.len() {
                x = self.norm.forward(&x.view());
            }
            pool_into(&x, &mut features, i + 1);
        }
        features
    }

    fn block(&self, b: &Block, mut x: Array2<f32>, rotary: &Rotary) -> Array2<f32> {
        let heads = self.config.heads;
        let head_dim = self.config.dim / heads;
        let qkv = b.qkv.matmul(&b.attention_norm.forward(&x.view()).view());
        let attended = self_attention(&qkv, 1, heads, head_dim, rotary, None, |_, _, _, _| {});
        x += &b.attention_out.matmul(&attended.view());

        let h = b
            .feed_forward_in
            .matmul(&b.feed_forward_norm.forward(&x.view()).view());
        let inner = h.ncols() / 2;
        let mut gated = Array2::<f32>::zeros((h.nrows(), inner));
        gated
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(h.axis_iter(Axis(0)))
            .for_each(|(mut out, row)| {
                for j in 0..inner {
                    out[j] = silu(row[j]) * row[inner + j];
                }
            });
        x += &b.feed_forward_out.matmul(&gated.view());
        x
    }

    /// The rotary angles of the (step, patch) grid: half of each head turns
    /// with the step and half with the patch, at 1 to 112 turns over the grid.
    fn rotary(&self, steps: usize) -> Rotary {
        let head_dim = self.config.dim / self.config.heads;
        let quarter = head_dim / 4;
        let exponents = linspace(0.0, 112f64.log2() as f32, quarter);
        let frequencies: Vec<f32> = exponents
            .iter()
            .map(|e| std::f32::consts::PI * 2f32.powf(*e))
            .collect();
        let step_pos = linspace(-1.0, 1.0, steps);
        let patch_pos = linspace(-1.0, 1.0, PATCHES_PER_STEP);
        let mut angles = Array2::<f32>::zeros((steps * PATCHES_PER_STEP, 2 * quarter));
        for (s, step) in step_pos.iter().enumerate() {
            for (p, patch) in patch_pos.iter().enumerate() {
                let mut row = angles.row_mut(s * PATCHES_PER_STEP + p);
                for (i, f) in frequencies.iter().enumerate() {
                    row[i] = step * f;
                    row[quarter + i] = patch * f;
                }
            }
        }
        Rotary::from_angles(&angles)
    }
}

/// Interpolates encoder steps to `frames` separator frames and
/// layer-normalises each frame's layers.
pub(super) fn finish_features(steps: &Array3<f32>, frames: usize) -> Array3<f32> {
    let features = interpolate(steps, frames);
    let layers = features.dim().1;
    let mut flat = features
        .into_shape_with_order((frames * layers, FEATURE_DIM))
        .expect("contiguous features");
    layer_norm_inplace(&mut flat, None, 1e-5);
    flat.into_shape_with_order((frames, layers, FEATURE_DIM))
        .expect("feature shape")
}

/// Averages each token's channels in groups down to 128 and joins the 8
/// patches of a step into `features[step, layer]`.
fn pool_into(x: &Array2<f32>, features: &mut Array3<f32>, layer: usize) {
    let group = x.ncols() / POOLED_DIM;
    for (t, row) in x.axis_iter(Axis(0)).enumerate() {
        let (step, patch) = (t / PATCHES_PER_STEP, t % PATCHES_PER_STEP);
        let mut out = features.slice_mut(s![
            step,
            layer,
            patch * POOLED_DIM..(patch + 1) * POOLED_DIM
        ]);
        for (c, o) in out.iter_mut().enumerate() {
            let sum: f32 = row.slice(s![c * group..(c + 1) * group]).sum();
            *o = sum / group as f32;
        }
    }
}

/// Linearly interpolates `[steps, layers, dim]` to the separator's frames,
/// each at the centre of its encoder step.
fn interpolate(features: &Array3<f32>, frames: usize) -> Array3<f32> {
    let (steps, layers, dim) = features.dim();
    let last = steps - 1;
    let frame_seconds = (SEPARATOR_HOP as f64 / SEPARATOR_RATE as f64) as f32;
    let mut out = Array3::<f32>::zeros((frames, layers, dim));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(frame, mut o)| {
            let seconds = frame as f32 * frame_seconds;
            let position = ((seconds * SAMPLE_RATE as f32 - (STEP_LENGTH as f32 - 1.0) / 2.0)
                / STEP_LENGTH as f32)
                .clamp(0.0, last as f32);
            let left = position as usize;
            let right = (left + 1).min(last);
            let weight = position - left as f32;
            let a = features.slice(s![left, .., ..]);
            let b = features.slice(s![right, .., ..]);
            ndarray::Zip::from(&mut o)
                .and(&a)
                .and(&b)
                .for_each(|o, &a, &b| *o = lerp(a, b, weight));
        });
    out
}

/// `torch.lerp`: from the nearer end, as torch computes it.
fn lerp(a: f32, b: f32, w: f32) -> f32 {
    if w.abs() < 0.5 {
        a + w * (b - a)
    } else {
        b - (b - a) * (1.0 - w)
    }
}

/// The normalised log-mel spectrogram of 24 kHz mono audio, `[samples /
/// 240, 128]`.
pub(super) fn log_mel(audio: &[f32], dft: &Dft, filters: &Array2<f32>) -> Array2<f32> {
    let pad = (N_FFT - HOP) / 2;
    let n = audio.len();
    let padded: Vec<f32> = (0..n + 2 * pad)
        .map(|i| {
            let j = i as isize - pad as isize;
            let j = if j < 0 {
                -j
            } else if j as usize >= n {
                2 * (n as isize - 1) - j
            } else {
                j
            };
            audio[j as usize]
        })
        .collect();
    let frames = (padded.len() - N_FFT) / HOP + 1;
    let window = hann(N_FFT);
    let mut windowed = Array2::<f32>::zeros((frames, N_FFT));
    windowed
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(t, mut row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v = padded[t * HOP + i] * window[i];
            }
        });
    let (re, im) = dft.forward(&windowed.view());
    let magnitude = ndarray::Zip::from(&re)
        .and(&im)
        .map_collect(|r, i| (r * r + i * i + 1e-9).sqrt());
    let mut mel = magnitude.dot(filters);
    mel.par_mapv_inplace(|v| (v.max(1e-5).ln() - MEL_MEAN) / MEL_STD);
    mel
}
