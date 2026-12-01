//! The Qwen3-ASR audio encoder on the CPU: each second of log-mel frames goes
//! through three strided 2-D convolutions to 13 positions, then a Whisper-shaped
//! transformer attends within windows of a few seconds, and a two-layer
//! projector maps the result to the decoder's width.

use anyhow::{Context, Result, ensure};
use kjarni_transformers::{
    activations::gelu_scalar, linear_layer::LinearLayer, normalization::LayerNorm,
    weights::ModelWeights,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

use super::config::Qwen3AsrAudioConfig;

pub(super) const PREFIX: &str = "model.audio_tower.";
pub(super) const LAYER_NORM_EPS: f32 = 1e-5;

/// A 3×3 convolution's weight as a matrix over channel-last patches,
/// `[out, 3 * 3 * in]`, its bias, and its input channels.
pub(super) fn conv_weight(
    weights: &ModelWeights,
    name: &str,
) -> Result<(Array2<f32>, Array1<f32>, usize)> {
    let w_name = format!("{PREFIX}{name}.weight");
    let shape = weights.tensor_shape(&w_name)?;
    ensure!(
        shape.len() == 4 && shape[2] == 3 && shape[3] == 3,
        "{w_name} is {shape:?}; expected a 3×3 kernel"
    );
    let (out, inp) = (shape[0], shape[1]);
    let w = weights
        .get_typed_tensor(&w_name)?
        .to_array1_f32()?
        .into_shape_with_order((out, inp, 3, 3))?
        .permuted_axes([0, 2, 3, 1])
        .as_standard_layout()
        .into_shape_with_order((out, 9 * inp))?
        .to_owned();
    let bias = weights.get_array1(&format!("{PREFIX}{name}.bias"))?;
    Ok((w, bias, inp))
}

/// `conv_out`'s weight with its columns ordered `f * channels + c`.
///
/// conv_out reads each time step's features ordered channel-major,
/// `c * freq + f`; the activations here are frequency-major.
pub(super) fn conv_out_weight(
    weights: &ModelWeights,
    config: &Qwen3AsrAudioConfig,
) -> Result<Array2<f32>> {
    let channels = config.downsample_hidden_size;
    let freq = Qwen3AsrAudioConfig::positions_for(config.num_mel_bins);
    let w = weights.get_array2(&format!("{PREFIX}conv_out.weight"))?;
    ensure!(
        w.dim() == (config.d_model, channels * freq),
        "conv_out is {:?}; expected [{}, {}]",
        w.dim(),
        config.d_model,
        channels * freq
    );
    Ok(w.into_shape_with_order((config.d_model, channels, freq))?
        .permuted_axes([0, 2, 1])
        .as_standard_layout()
        .into_shape_with_order((config.d_model, freq * channels))?
        .to_owned())
}

/// How many positions attend to each other, as transformers'
/// `get_audio_cu_seqlens` splits them: the longest chunk's positions times
/// the chunks per window. Windows start at 0 and only the last is shorter.
pub(super) fn window_len(config: &Qwen3AsrAudioConfig, frames: usize) -> usize {
    let chunk = config.chunk_frames();
    let longest = Qwen3AsrAudioConfig::positions_for(frames.min(chunk));
    (longest * (config.n_window_infer / chunk)).max(1)
}

/// A 3×3 convolution with stride 2 and padding 1, run as a matrix product
/// over gathered patches. Activations are channel-last, `[height, width,
/// channels]`, and the weight is stored to match: `[out, 3, 3, in]`.
struct Conv {
    linear: LinearLayer,
    in_channels: usize,
}

impl Conv {
    fn load(weights: &ModelWeights, name: &str) -> Result<Self> {
        let (w, bias, inp) = conv_weight(weights, name)?;
        Ok(Self {
            linear: LinearLayer::new_f32(w, bias),
            in_channels: inp,
        })
    }

    /// `x` is `[h, w, in]`, flattened; returns `[(h+1)/2, (w+1)/2, out]` and
    /// its height and width, with GELU applied.
    fn forward(&self, x: &[f32], h: usize, w: usize) -> (Array2<f32>, usize, usize) {
        let c = self.in_channels;
        let (oh, ow) = ((h - 1) / 2 + 1, (w - 1) / 2 + 1);
        let mut patches = Array2::<f32>::zeros((oh * ow, 9 * c));
        patches
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(p, mut row)| {
                let (y, x0) = (p / ow, p % ow);
                let row = row.as_slice_mut().unwrap();
                for ky in 0..3 {
                    let iy = (2 * y + ky) as isize - 1;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = (2 * x0 + kx) as isize - 1;
                        if ix < 0 || ix >= w as isize {
                            continue;
                        }
                        let src = (iy as usize * w + ix as usize) * c;
                        let dst = (ky * 3 + kx) * c;
                        row[dst..dst + c].copy_from_slice(&x[src..src + c]);
                    }
                }
            });
        let mut out = self.linear.matmul(&patches.view());
        out.par_mapv_inplace(gelu_scalar);
        (out, oh, ow)
    }
}

struct EncoderLayer {
    attn_norm: LayerNorm,
    q: LinearLayer,
    k: LinearLayer,
    v: LinearLayer,
    out: LinearLayer,
    ffn_norm: LayerNorm,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

pub struct AudioEncoder {
    config: Qwen3AsrAudioConfig,
    convs: [Conv; 3],
    conv_out: LinearLayer,
    /// `[positions per chunk, d_model]`, added in every chunk.
    positions: Array2<f32>,
    layers: Vec<EncoderLayer>,
    ln_post: LayerNorm,
    proj1: LinearLayer,
    proj2: LinearLayer,
}

fn layer_norm(weights: &ModelWeights, name: &str) -> Result<LayerNorm> {
    LayerNorm::from_weights(
        weights,
        &format!("{name}.weight"),
        &format!("{name}.bias"),
        LAYER_NORM_EPS,
    )
    .with_context(|| format!("loading {name}"))
}

fn linear(weights: &ModelWeights, name: &str, bias: bool) -> Result<LinearLayer> {
    let w = weights
        .get_array2(&format!("{name}.weight"))
        .with_context(|| format!("loading {name}"))?;
    let b = if bias {
        Some(weights.get_array1(&format!("{name}.bias"))?)
    } else {
        None
    };
    Ok(LinearLayer::new_f32(w, b))
}

/// transformers' `SinusoidsPositionEmbedding`: sines over the first half of
/// the channels, cosines over the second.
pub(super) fn sinusoids(length: usize, channels: usize) -> Array2<f32> {
    let half = channels / 2;
    let increment = (10_000f64).ln() / (half - 1) as f64;
    let mut table = Array2::<f32>::zeros((length, channels));
    for t in 0..length {
        for i in 0..half {
            let inv = (-increment * i as f64).exp() as f32;
            let angle = t as f32 * inv;
            table[[t, i]] = angle.sin();
            table[[t, half + i]] = angle.cos();
        }
    }
    table
}

impl AudioEncoder {
    pub fn load(weights: &ModelWeights, config: Qwen3AsrAudioConfig) -> Result<Self> {
        let layers = (0..config.encoder_layers)
            .map(|i| {
                let l = format!("{PREFIX}layers.{i}.");
                Ok(EncoderLayer {
                    attn_norm: layer_norm(weights, &format!("{l}self_attn_layer_norm"))?,
                    q: linear(weights, &format!("{l}self_attn.q_proj"), true)?,
                    k: linear(weights, &format!("{l}self_attn.k_proj"), true)?,
                    v: linear(weights, &format!("{l}self_attn.v_proj"), true)?,
                    out: linear(weights, &format!("{l}self_attn.out_proj"), true)?,
                    ffn_norm: layer_norm(weights, &format!("{l}final_layer_norm"))?,
                    fc1: linear(weights, &format!("{l}fc1"), true)?,
                    fc2: linear(weights, &format!("{l}fc2"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let w = conv_out_weight(weights, &config)?;

        Ok(Self {
            convs: [
                Conv::load(weights, "conv2d1")?,
                Conv::load(weights, "conv2d2")?,
                Conv::load(weights, "conv2d3")?,
            ],
            conv_out: LinearLayer::new_f32(w, None),
            positions: sinusoids(config.max_position_embeddings, config.d_model),
            layers,
            ln_post: layer_norm(weights, &format!("{PREFIX}ln_post"))?,
            proj1: linear(weights, "model.multi_modal_projector.linear_1", true)?,
            proj2: linear(weights, "model.multi_modal_projector.linear_2", true)?,
            config,
        })
    }

    pub fn config(&self) -> &Qwen3AsrAudioConfig {
        &self.config
    }

    /// Encodes `mel`, `[n_mels, frames]`, to `[audio tokens, output_dim]`:
    /// one row per `<|audio_pad|>` the prompt holds for it.
    pub fn forward(&self, mel: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let c = &self.config;
        let (n_mels, frames) = mel.dim();
        ensure!(
            n_mels == c.num_mel_bins,
            "the encoder takes {} mel bins, not {n_mels}",
            c.num_mel_bins
        );
        ensure!(frames > 0, "no audio to encode");
        let chunk = c.chunk_frames();
        let n_chunks = frames.div_ceil(chunk);
        let full = Qwen3AsrAudioConfig::positions_for(chunk);
        ensure!(
            full <= self.positions.nrows(),
            "a chunk yields {full} positions; the sinusoid table has {}",
            self.positions.nrows()
        );

        // Each chunk, zero-padded to a whole second, through the convolutions;
        // only the positions its real frames reach are kept.
        let mut kept: Vec<Array2<f32>> = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            let start = i * chunk;
            let valid = (frames - start).min(chunk);
            // Channel-last `[freq, time, 1]`.
            let mut x = vec![0f32; n_mels * chunk];
            for f in 0..n_mels {
                for t in 0..valid {
                    x[f * chunk + t] = mel[[f, start + t]];
                }
            }
            let (mut y, mut h, mut w) = (
                Array2::from_shape_vec((n_mels * chunk, 1), x)?,
                n_mels,
                chunk,
            );
            for conv in &self.convs {
                let (out, oh, ow) = conv.forward(y.as_slice().unwrap(), h, w);
                (y, h, w) = (out, oh, ow);
            }
            // `[freq, time, channels]` to one row per time step, `[f * channels + c]`.
            let channels = y.ncols();
            let y = y
                .into_shape_with_order((h, w, channels))?
                .permuted_axes([1, 0, 2])
                .as_standard_layout()
                .into_shape_with_order((w, h * channels))?
                .to_owned();
            let mut steps = self.conv_out.matmul(&y.view());
            steps += &self.positions.slice(s![..w, ..]);
            let keep = Qwen3AsrAudioConfig::positions_for(valid);
            kept.push(steps.slice(s![..keep, ..]).to_owned());
        }
        let views: Vec<_> = kept.iter().map(|k| k.view()).collect();
        let mut hidden = ndarray::concatenate(Axis(0), &views)?;

        let windows = self.windows(frames, hidden.nrows());
        for layer in &self.layers {
            hidden = self.layer_forward(layer, hidden, &windows)?;
        }
        let hidden = self
            .ln_post
            .forward_3d(&hidden.insert_axis(Axis(0)))
            .remove_axis(Axis(0));

        let mut projected = self.proj1.matmul(&hidden.view());
        projected.par_mapv_inplace(gelu_scalar);
        Ok(self.proj2.matmul(&projected.view()))
    }

    /// The ranges of positions that attend to each other; see [`window_len`].
    fn windows(&self, frames: usize, positions: usize) -> Vec<(usize, usize)> {
        let window = window_len(&self.config, frames);
        (0..positions)
            .step_by(window)
            .map(|start| (start, (start + window).min(positions)))
            .collect()
    }

    fn layer_forward(
        &self,
        layer: &EncoderLayer,
        hidden: Array2<f32>,
        windows: &[(usize, usize)],
    ) -> Result<Array2<f32>> {
        let c = &self.config;
        let heads = c.encoder_attention_heads;
        let d = c.d_model / heads;
        let scale = (d as f32).powf(-0.5);

        let normed = layer
            .attn_norm
            .forward_3d(&hidden.view().insert_axis(Axis(0)).to_owned())
            .remove_axis(Axis(0));
        let q = layer.q.matmul(&normed.view());
        let k = layer.k.matmul(&normed.view());
        let v = layer.v.matmul(&normed.view());

        let mut context = Array2::<f32>::zeros(hidden.dim());
        // Every (window, head) pair is independent.
        let jobs: Vec<(usize, usize)> = windows
            .iter()
            .enumerate()
            .flat_map(|(wi, _)| (0..heads).map(move |h| (wi, h)))
            .collect();
        let results: Vec<(usize, usize, Array2<f32>)> = jobs
            .into_par_iter()
            .map(|(wi, h)| {
                let (a, b) = windows[wi];
                let cols = s![a..b, h * d..(h + 1) * d];
                let (qh, kh, vh) = (q.slice(cols), k.slice(cols), v.slice(cols));
                let mut scores = qh.dot(&kh.t());
                for mut row in scores.rows_mut() {
                    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for x in row.iter_mut() {
                        *x = ((*x - max) * scale).exp();
                        sum += *x;
                    }
                    row.mapv_inplace(|x| x / sum);
                }
                (wi, h, scores.dot(&vh))
            })
            .collect();
        for (wi, h, out) in results {
            let (a, b) = windows[wi];
            context.slice_mut(s![a..b, h * d..(h + 1) * d]).assign(&out);
        }

        let mut hidden = hidden + layer.out.matmul(&context.view());
        let normed = layer
            .ffn_norm
            .forward_3d(&hidden.view().insert_axis(Axis(0)).to_owned())
            .remove_axis(Axis(0));
        let mut up = layer.fc1.matmul(&normed.view());
        up.par_mapv_inplace(gelu_scalar);
        hidden += &layer.fc2.matmul(&up.view());
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoids_match_transformers() {
        // SinusoidsPositionEmbedding(13, 896).positional_embedding[[1, 12]][:, [0, 1, 447, 448, 449, 895]]
        let t = sinusoids(13, 896);
        let expect = [
            [
                0.841_470_96,
                0.830_277_9,
                0.000_100_000_09,
                0.540_302_3,
                0.557_349_7,
                1.0,
            ],
            [
                -0.536_572_9,
                -0.725_044_3,
                0.001_200_000_8,
                0.843_853_95,
                0.688_702_2,
                0.999_999_3,
            ],
        ];
        for (row, want) in [1usize, 12].iter().zip(expect) {
            for (col, w) in [0usize, 1, 447, 448, 449, 895].iter().zip(want) {
                assert!(
                    (t[[*row, *col]] - w).abs() < 1e-5,
                    "[{row}, {col}] = {} not {w}",
                    t[[*row, *col]]
                );
            }
        }
    }
}
