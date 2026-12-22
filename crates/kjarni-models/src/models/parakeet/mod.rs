//! NVIDIA's Parakeet TDT on the CPU: speech to text with a FastConformer
//! encoder and a token-and-duration transducer, in transformers' format
//! (`ParakeetForTDT`).
//!
//! 16 kHz audio becomes 128 log-mel bins every 10 ms, normalized per bin over
//! the recording. Three strided convolutions turn every 8 frames (80 ms) into
//! one encoder frame, and 24 Conformer blocks follow, each a half-step
//! feed-forward, self-attention with relative positions, a convolution module
//! and another half-step feed-forward. A small LSTM reads the tokens so far,
//! and a joint network scores the next token and how many encoder frames to
//! move on. Greedy decoding takes the best of both at each step.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use kjarni_transformers::{
    audio::nemo_log_mel,
    cpu::normalization::LayerNorm,
    linear_layer::LinearLayer,
    models::registry::{
        ModelArchitecture, ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
    },
    weights::ModelWeights,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;
use serde::Deserialize;
use tokenizers::Tokenizer;

/// The sample rate the model takes.
pub const SAMPLE_RATE: u32 = 16_000;
/// The languages Parakeet TDT 0.6B v3 transcribes, as ISO 639-1 codes. It
/// hears which one is spoken itself.
pub const LANGUAGES: [&str; 25] = [
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
];
/// Seconds per log-mel frame.
const MEL_SECONDS: f32 = 0.01;
const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
/// Added to each bin's standard deviation before dividing by it.
const FEATURE_EPS: f32 = 1e-5;

#[derive(Debug, Clone, Deserialize)]
pub struct ParakeetEncoderConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_mel_bins: usize,
    pub conv_kernel_size: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub subsampling_factor: usize,
    #[serde(default)]
    pub scale_input: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub convolution_bias: bool,
}

/// `config.json` of a `ParakeetForTDT` checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct ParakeetConfig {
    pub encoder_config: ParakeetEncoderConfig,
    pub decoder_hidden_size: usize,
    pub num_decoder_layers: usize,
    /// Tokens, the blank included.
    pub vocab_size: usize,
    pub blank_token_id: usize,
    /// The frames each duration output moves on.
    pub durations: Vec<usize>,
    pub max_symbols_per_step: usize,
}

impl ParakeetConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json).context("reading Parakeet's config.json")?;
        let e = &config.encoder_config;
        ensure!(
            e.subsampling_conv_kernel_size == 3 && e.subsampling_conv_stride == 2,
            "subsampling with kernel {} and stride {} is not supported; Parakeet uses 3 and 2",
            e.subsampling_conv_kernel_size,
            e.subsampling_conv_stride
        );
        ensure!(
            e.subsampling_factor.is_power_of_two() && e.subsampling_factor >= 2,
            "subsampling_factor {} is not a power of two",
            e.subsampling_factor
        );
        ensure!(
            e.hidden_size.is_multiple_of(e.num_attention_heads),
            "hidden_size {} does not split into {} heads",
            e.hidden_size,
            e.num_attention_heads
        );
        ensure!(
            config.blank_token_id < config.vocab_size,
            "blank_token_id {} is past vocab_size {}",
            config.blank_token_id,
            config.vocab_size
        );
        ensure!(!config.durations.is_empty(), "no durations");
        Ok(config)
    }

    /// Seconds per encoder frame.
    pub fn frame_seconds(&self) -> f32 {
        MEL_SECONDS * self.encoder_config.subsampling_factor as f32
    }
}

/// One step of greedy decoding: the token chosen (the blank too) and the
/// frames it moved on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub token: usize,
    pub duration: usize,
}

/// A token of the transcript and the encoder frame it was emitted at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmittedToken {
    pub token: usize,
    /// Encoder frames from the start; times [`ParakeetConfig::frame_seconds`]
    /// for seconds.
    pub frame: usize,
    /// Frames the model moved on after it.
    pub duration: usize,
}

/// What greedy decoding gives for one recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoding {
    pub steps: Vec<Step>,
    pub tokens: Vec<EmittedToken>,
    /// Encoder frames the recording has.
    pub frames: usize,
}

/// A word of the transcript and when it is spoken.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedWord {
    pub text: String,
    /// Seconds from the start of the recording.
    pub start: f32,
    pub end: f32,
}

struct FeedForward {
    up: LinearLayer,
    down: LinearLayer,
}

struct Block {
    norm_ff1: LayerNorm,
    ff1: FeedForward,
    norm_attn: LayerNorm,
    q: LinearLayer,
    k: LinearLayer,
    v: LinearLayer,
    o: LinearLayer,
    rel_k: LinearLayer,
    /// `[heads, head_dim]`, added to the queries for content and for position.
    bias_u: Array2<f32>,
    bias_v: Array2<f32>,
    norm_conv: LayerNorm,
    pointwise1: LinearLayer,
    /// `[channels, kernel]`.
    depthwise: Array2<f32>,
    /// Batch norm folded to a scale and a shift per channel.
    bn_scale: Array1<f32>,
    bn_shift: Array1<f32>,
    pointwise2: LinearLayer,
    norm_ff2: LayerNorm,
    ff2: FeedForward,
    norm_out: LayerNorm,
}

/// A depthwise 3x3 convolution with stride 2 and padding 1, then a pointwise
/// one, in the subsampling stack.
struct SubsampleStage {
    /// `[channels, 9]`.
    depthwise: Array2<f32>,
    depthwise_bias: Array1<f32>,
    pointwise: LinearLayer,
}

struct LstmLayer {
    input: LinearLayer,
    hidden: LinearLayer,
}

pub struct Parakeet {
    config: ParakeetConfig,
    /// The first convolution, one input channel: `[channels, 9]` as a linear
    /// layer over 3x3 patches.
    conv0: LinearLayer,
    stages: Vec<SubsampleStage>,
    subsample_out: LinearLayer,
    blocks: Vec<Block>,
    encoder_projector: LinearLayer,
    embedding: Array2<f32>,
    lstm: Vec<LstmLayer>,
    decoder_projector: LinearLayer,
    joint: LinearLayer,
    tokenizer: Tokenizer,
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

/// A convolution's weight, `[out, in, kernel...]`, as `[out, rest]`.
fn flat(weights: &ModelWeights, name: &str, expected: &[usize]) -> Result<Array2<f32>> {
    let shape = weights.tensor_shape(name)?;
    ensure!(
        shape == expected,
        "{name} is {shape:?}; expected {expected:?}"
    );
    let values = weights.get_typed_tensor(name)?.to_array1_f32()?;
    let rest: usize = expected[1..].iter().product();
    Ok(values.into_shape_with_order((expected[0], rest))?)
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

fn norm(layer: &LayerNorm, x: &Array2<f32>) -> Array2<f32> {
    let mut out = Array2::<f32>::zeros(x.dim());
    layer.forward_2d_noalloc(&x.view(), &mut out.view_mut());
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn argmax(x: ArrayView1<f32>) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

impl Parakeet {
    /// Loads a `ParakeetForTDT` checkpoint in transformers' format from a
    /// folder holding `config.json`, `model.safetensors` and `tokenizer.json`.
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        let weights = ModelWeights::new(path)?;
        let config = ParakeetConfig::from_json(weights.config_json())?;
        let e = &config.encoder_config;
        let ch = e.subsampling_conv_channels;
        let p = "encoder.";

        let conv0 = LinearLayer::new_f32(
            flat(
                &weights,
                &format!("{p}subsampling.layers.0.weight"),
                &[ch, 1, 3, 3],
            )?,
            weights.get_array1(&format!("{p}subsampling.layers.0.bias"))?,
        );
        // The layers after the first ReLU: a depthwise and a pointwise
        // convolution, then a ReLU, for each halving after the first.
        let halvings = e.subsampling_factor.trailing_zeros() as usize;
        let stages = (1..halvings)
            .map(|i| {
                let dw = 3 * i - 1;
                let pw = dw + 1;
                Ok(SubsampleStage {
                    depthwise: flat(
                        &weights,
                        &format!("{p}subsampling.layers.{dw}.weight"),
                        &[ch, 1, 3, 3],
                    )?,
                    depthwise_bias: weights
                        .get_array1(&format!("{p}subsampling.layers.{dw}.bias"))?,
                    pointwise: LinearLayer::new_f32(
                        flat(
                            &weights,
                            &format!("{p}subsampling.layers.{pw}.weight"),
                            &[ch, ch, 1, 1],
                        )?,
                        weights.get_array1(&format!("{p}subsampling.layers.{pw}.bias"))?,
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let subsample_out = linear(&weights, &format!("{p}subsampling.linear"), true)?;
        let bins = e.num_mel_bins >> halvings;
        ensure!(
            subsample_out.in_features() == ch * bins,
            "{p}subsampling.linear takes {} inputs; expected {}",
            subsample_out.in_features(),
            ch * bins
        );

        let heads = e.num_attention_heads;
        let head_dim = e.hidden_size / heads;
        let ab = e.attention_bias;
        let cb = e.convolution_bias;
        ensure!(!cb, "convolution biases are not supported");
        let blocks = (0..e.num_hidden_layers)
            .map(|i| {
                let l = format!("{p}layers.{i}.");
                let bias = |name: &str| -> Result<Array2<f32>> {
                    Ok(weights
                        .get_array1(&format!("{l}self_attn.{name}"))?
                        .into_shape_with_order((heads, head_dim))?)
                };
                let bn = format!("{l}conv.norm.");
                let mean = weights.get_array1(&format!("{bn}running_mean"))?;
                let var = weights.get_array1(&format!("{bn}running_var"))?;
                let gamma = weights.get_array1(&format!("{bn}weight"))?;
                let beta = weights.get_array1(&format!("{bn}bias"))?;
                let bn_scale = &gamma / &var.mapv(|v| (v + BATCH_NORM_EPS).sqrt());
                let bn_shift = &beta - &(&mean * &bn_scale);
                let ff = |name: &str| -> Result<FeedForward> {
                    Ok(FeedForward {
                        up: linear(&weights, &format!("{l}{name}.linear1"), ab)?,
                        down: linear(&weights, &format!("{l}{name}.linear2"), ab)?,
                    })
                };
                Ok(Block {
                    norm_ff1: layer_norm(&weights, &format!("{l}norm_feed_forward1"))?,
                    ff1: ff("feed_forward1")?,
                    norm_attn: layer_norm(&weights, &format!("{l}norm_self_att"))?,
                    q: linear(&weights, &format!("{l}self_attn.q_proj"), ab)?,
                    k: linear(&weights, &format!("{l}self_attn.k_proj"), ab)?,
                    v: linear(&weights, &format!("{l}self_attn.v_proj"), ab)?,
                    o: linear(&weights, &format!("{l}self_attn.o_proj"), ab)?,
                    rel_k: linear(&weights, &format!("{l}self_attn.relative_k_proj"), false)?,
                    bias_u: bias("bias_u")?,
                    bias_v: bias("bias_v")?,
                    norm_conv: layer_norm(&weights, &format!("{l}norm_conv"))?,
                    pointwise1: LinearLayer::new_f32(
                        flat(
                            &weights,
                            &format!("{l}conv.pointwise_conv1.weight"),
                            &[2 * e.hidden_size, e.hidden_size, 1],
                        )?,
                        None,
                    ),
                    depthwise: flat(
                        &weights,
                        &format!("{l}conv.depthwise_conv.weight"),
                        &[e.hidden_size, 1, e.conv_kernel_size],
                    )?,
                    bn_scale,
                    bn_shift,
                    pointwise2: LinearLayer::new_f32(
                        flat(
                            &weights,
                            &format!("{l}conv.pointwise_conv2.weight"),
                            &[e.hidden_size, e.hidden_size, 1],
                        )?,
                        None,
                    ),
                    norm_ff2: layer_norm(&weights, &format!("{l}norm_feed_forward2"))?,
                    ff2: ff("feed_forward2")?,
                    norm_out: layer_norm(&weights, &format!("{l}norm_out"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let lstm = (0..config.num_decoder_layers)
            .map(|i| {
                let w = |name: &str| weights.get_array2(&format!("decoder.lstm.{name}_l{i}"));
                let b = |name: &str| weights.get_array1(&format!("decoder.lstm.{name}_l{i}"));
                Ok(LstmLayer {
                    input: LinearLayer::new_f32(w("weight_ih")?, b("bias_ih")?),
                    hidden: LinearLayer::new_f32(w("weight_hh")?, b("bias_hh")?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embedding = weights.get_array2("decoder.embedding.weight")?;
        ensure!(
            embedding.dim() == (config.vocab_size, config.decoder_hidden_size),
            "decoder.embedding is {:?}; expected [{}, {}]",
            embedding.dim(),
            config.vocab_size,
            config.decoder_hidden_size
        );
        let joint = linear(&weights, "joint.head", true)?;
        ensure!(
            joint.out_features() == config.vocab_size + config.durations.len(),
            "joint.head gives {} outputs; expected {} tokens and {} durations",
            joint.out_features(),
            config.vocab_size,
            config.durations.len()
        );

        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading tokenizer.json: {e}"))?;

        Ok(Self {
            conv0,
            stages,
            subsample_out,
            blocks,
            encoder_projector: linear(&weights, "encoder_projector", true)?,
            embedding,
            lstm,
            decoder_projector: linear(&weights, "decoder.decoder_projector", true)?,
            joint,
            tokenizer,
            config,
        })
    }

    /// Downloads `model_type` into the cache if it is not there yet, then
    /// loads it.
    pub async fn from_registry(
        model_type: ModelType,
        cache_dir: Option<PathBuf>,
        quiet: bool,
    ) -> Result<Self> {
        ensure!(
            model_type.architecture() == ModelArchitecture::ParakeetTdt,
            "{} is not a Parakeet TDT model",
            model_type.cli_name()
        );
        let cache_dir = cache_dir.unwrap_or_else(get_default_cache_dir);
        let model_dir = model_type.cache_dir(&cache_dir);
        download_model_files(
            &model_dir,
            &model_type.info().paths,
            WeightsFormat::SafeTensors,
            quiet,
        )
        .await?;
        Self::from_pretrained(&model_dir)
    }

    pub fn config(&self) -> &ParakeetConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// The encoder's input for 16 kHz mono audio: 128 log-mel bins per 10 ms
    /// for each frame the audio fills, each bin less its mean over the
    /// recording and divided by its standard deviation. `[frames, bins]`.
    pub fn features(&self, audio: &[f32]) -> Result<Array2<f32>> {
        let (mel, valid) = nemo_log_mel(audio, self.config.encoder_config.num_mel_bins)?;
        let mut mel = mel.slice_move(s![..valid, ..]);
        if valid == 0 {
            return Ok(mel);
        }
        let mean = mel.mean_axis(Axis(0)).expect("rows");
        // Unbiased, as the feature extractor divides by frames - 1; one frame
        // has no spread, and divides by zero there as well.
        let denom = valid as f32 - 1.0;
        let var = mel
            .axis_iter(Axis(0))
            .fold(Array1::<f32>::zeros(mel.ncols()), |acc, row| {
                acc + (&row - &mean).mapv(|d| d * d)
            })
            / denom;
        let std = var.mapv(|v| v.sqrt() + FEATURE_EPS);
        mel -= &mean;
        mel /= &std;
        Ok(mel)
    }

    /// The encoder over `features`, `[frames, bins]`: `[encoder frames,
    /// hidden]`, before the projection to the decoder's width.
    pub fn encode(&self, features: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let e = &self.config.encoder_config;
        ensure!(
            features.ncols() == e.num_mel_bins,
            "features have {} bins; the model takes {}",
            features.ncols(),
            e.num_mel_bins
        );
        let mut hidden = self.subsample(features);
        if e.scale_input {
            hidden *= (e.hidden_size as f32).sqrt();
        }
        if hidden.nrows() == 0 {
            return Ok(hidden);
        }
        let positions = relative_positions(hidden.nrows(), e.hidden_size);
        for block in &self.blocks {
            hidden = self.block(block, hidden, &positions);
        }
        Ok(hidden)
    }

    /// The encoder's output in the decoder's width, `[encoder frames,
    /// decoder hidden]`: what the joint network reads.
    pub fn encode_projected(&self, audio: &[f32]) -> Result<Array2<f32>> {
        let features = self.features(audio)?;
        let encoded = self.encode(&features.view())?;
        Ok(self.project(&encoded.view()))
    }

    /// The encoder's output, `[frames, hidden]`, in the decoder's width.
    pub fn project(&self, encoded: &ArrayView2<f32>) -> Array2<f32> {
        self.encoder_projector.matmul(encoded)
    }

    /// Every 8 log-mel frames to one encoder frame: three 3x3 convolutions
    /// with stride 2 over time and frequency, then a linear layer over the
    /// channels and the remaining bins.
    fn subsample(&self, features: &ArrayView2<f32>) -> Array2<f32> {
        let (frames, bins) = features.dim();
        let ch = self.config.encoder_config.subsampling_conv_channels;
        let halve = |n: usize| if n == 0 { 0 } else { (n - 1) / 2 + 1 };

        // The first convolution as a matmul over 3x3 patches, zero beyond
        // the edges. Kept as `[time, freq, channel]`.
        let (t1, f1) = (halve(frames), halve(bins));
        let mut patches = Array2::<f32>::zeros((t1 * f1, 9));
        for t in 0..t1 {
            for f in 0..f1 {
                let mut row = patches.row_mut(t * f1 + f);
                for i in 0..3 {
                    let ti = (2 * t + i) as isize - 1;
                    if ti < 0 || ti as usize >= frames {
                        continue;
                    }
                    for j in 0..3 {
                        let fj = (2 * f + j) as isize - 1;
                        if fj >= 0 && (fj as usize) < bins {
                            row[i * 3 + j] = features[[ti as usize, fj as usize]];
                        }
                    }
                }
            }
        }
        let mut x = self.conv0.matmul(&patches.view());
        x.par_mapv_inplace(|v| v.max(0.0));
        let (mut t, mut f) = (t1, f1);

        for stage in &self.stages {
            let (t2, f2) = (halve(t), halve(f));
            let mut out = Array2::<f32>::zeros((t2 * f2, ch));
            out.axis_chunks_iter_mut(Axis(0), f2)
                .into_par_iter()
                .enumerate()
                .for_each(|(ot, mut rows)| {
                    for of in 0..f2 {
                        let mut acc = stage.depthwise_bias.clone();
                        for i in 0..3 {
                            let ti = (2 * ot + i) as isize - 1;
                            if ti < 0 || ti as usize >= t {
                                continue;
                            }
                            for j in 0..3 {
                                let fj = (2 * of + j) as isize - 1;
                                if fj < 0 || fj as usize >= f {
                                    continue;
                                }
                                let src = x.row(ti as usize * f + fj as usize);
                                let w = stage.depthwise.column(i * 3 + j);
                                acc.zip_mut_with(&(&src * &w), |a, b| *a += b);
                            }
                        }
                        rows.row_mut(of).assign(&acc);
                    }
                });
            x = stage.pointwise.matmul(&out.view());
            x.par_mapv_inplace(|v| v.max(0.0));
            (t, f) = (t2, f2);
        }

        // `[time, freq, channel]` to `[time, channel * freq]`, the order
        // transformers flattens in.
        let x = x
            .into_shape_with_order((t, f, ch))
            .expect("shape")
            .permuted_axes([0, 2, 1])
            .as_standard_layout()
            .into_shape_with_order((t, ch * f))
            .expect("shape")
            .to_owned();
        self.subsample_out.matmul(&x.view())
    }

    fn feed_forward(ff: &FeedForward, x: &Array2<f32>) -> Array2<f32> {
        let mut up = ff.up.matmul(&x.view());
        up.par_mapv_inplace(silu);
        ff.down.matmul(&up.view())
    }

    fn block(&self, b: &Block, mut x: Array2<f32>, positions: &Array2<f32>) -> Array2<f32> {
        let ff = Self::feed_forward(&b.ff1, &norm(&b.norm_ff1, &x));
        x.scaled_add(0.5, &ff);
        let attn = self.attention(b, &norm(&b.norm_attn, &x), positions);
        x += &attn;
        let conv = Self::convolution(b, &norm(&b.norm_conv, &x));
        x += &conv;
        let ff = Self::feed_forward(&b.ff2, &norm(&b.norm_ff2, &x));
        x.scaled_add(0.5, &ff);
        norm(&b.norm_out, &x)
    }

    /// Self-attention with Transformer-XL's relative positions: a query
    /// scores a key by content (with `bias_u`) plus by their distance (with
    /// `bias_v`), both scaled by 1/sqrt(head_dim).
    fn attention(&self, b: &Block, x: &Array2<f32>, positions: &Array2<f32>) -> Array2<f32> {
        let e = &self.config.encoder_config;
        let heads = e.num_attention_heads;
        let d = e.hidden_size / heads;
        let n = x.nrows();
        let scale = (d as f32).powf(-0.5);
        let q = b.q.matmul(&x.view());
        let k = b.k.matmul(&x.view());
        let v = b.v.matmul(&x.view());
        let rel = b.rel_k.matmul(&positions.view());

        let outs: Vec<Array2<f32>> = (0..heads)
            .into_par_iter()
            .map(|h| {
                let cols = s![.., h * d..(h + 1) * d];
                let q = q.slice(cols);
                let qu = &q + &b.bias_u.row(h);
                let qv = &q + &b.bias_v.row(h);
                let mut scores = qu.dot(&k.slice(cols).t());
                // Position p of `rel` is the distance n - 1 - p; query i and
                // key j are i - j apart.
                let by_distance = qv.dot(&rel.slice(cols).t());
                for i in 0..n {
                    let mut row = scores.row_mut(i);
                    let shifted = by_distance.slice(s![i, n - 1 - i..2 * n - 1 - i]);
                    row += &shifted;
                    row *= scale;
                    let max = row.fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    row.mapv_inplace(|v| (v - max).exp());
                    let sum = row.sum();
                    row /= sum;
                }
                scores.dot(&v.slice(cols))
            })
            .collect();
        let mut context = Array2::<f32>::zeros((n, e.hidden_size));
        for (h, out) in outs.iter().enumerate() {
            context.slice_mut(s![.., h * d..(h + 1) * d]).assign(out);
        }
        b.o.matmul(&context.view())
    }

    /// The Conformer convolution module: a pointwise convolution to twice the
    /// width and a GLU, a depthwise convolution over time, batch norm, SiLU
    /// and a pointwise convolution.
    fn convolution(b: &Block, x: &Array2<f32>) -> Array2<f32> {
        let (n, c) = x.dim();
        let wide = b.pointwise1.matmul(&x.view());
        let mut gated = Array2::<f32>::zeros((n, c));
        gated
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(wide.axis_iter(Axis(0)))
            .for_each(|(mut out, row)| {
                for i in 0..c {
                    out[i] = row[i] * sigmoid(row[c + i]);
                }
            });
        let kernel = b.depthwise.ncols();
        let pad = (kernel - 1) / 2;
        let mut conv = Array2::<f32>::zeros((n, c));
        conv.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(t, mut out)| {
                for j in 0..kernel {
                    let src = t as isize + j as isize - pad as isize;
                    if src < 0 || src as usize >= n {
                        continue;
                    }
                    let row = gated.row(src as usize);
                    let w = b.depthwise.column(j);
                    for ch in 0..c {
                        out[ch] += row[ch] * w[ch];
                    }
                }
                for ch in 0..c {
                    out[ch] = silu(out[ch] * b.bn_scale[ch] + b.bn_shift[ch]);
                }
            });
        b.pointwise2.matmul(&conv.view())
    }

    /// The decoder state before any token.
    fn start_state(&self) -> (Vec<Array1<f32>>, Vec<Array1<f32>>) {
        let h = self.config.decoder_hidden_size;
        let layers = self.config.num_decoder_layers;
        (
            vec![Array1::zeros(h); layers],
            vec![Array1::zeros(h); layers],
        )
    }

    /// One LSTM step over `token`, updating `state`; returns the decoder's
    /// output for the joint network.
    fn decoder_step(
        &self,
        token: usize,
        state: &mut (Vec<Array1<f32>>, Vec<Array1<f32>>),
    ) -> Array1<f32> {
        let hd = self.config.decoder_hidden_size;
        let mut input = self.embedding.row(token).to_owned();
        for (l, layer) in self.lstm.iter().enumerate() {
            let x = input.view().insert_axis(Axis(0));
            let h = state.0[l].view().insert_axis(Axis(0));
            let gates = layer.input.matmul(&x) + layer.hidden.matmul(&h);
            let gates = gates.row(0);
            let c = &mut state.1[l];
            let mut hidden = Array1::<f32>::zeros(hd);
            for i in 0..hd {
                let input_gate = sigmoid(gates[i]);
                let forget_gate = sigmoid(gates[hd + i]);
                let cell = gates[2 * hd + i].tanh();
                let output_gate = sigmoid(gates[3 * hd + i]);
                c[i] = forget_gate * c[i] + input_gate * cell;
                hidden[i] = output_gate * c[i].tanh();
            }
            state.0[l] = hidden.clone();
            input = hidden;
        }
        self.decoder_projector
            .matmul(&input.view().insert_axis(Axis(0)))
            .row(0)
            .to_owned()
    }

    /// Greedy TDT decoding over the projected encoder output, as
    /// transformers' `generate` does it: at each step the best token and the
    /// best duration; the frame moves on by the duration (at least one for
    /// the blank), and the decoder reads every token but the blank.
    pub fn decode(&self, encoded: &ArrayView2<f32>) -> Decoding {
        let c = &self.config;
        let frames = encoded.nrows();
        let mut steps = Vec::new();
        let mut tokens = Vec::new();
        if frames == 0 {
            return Decoding {
                steps,
                tokens,
                frames,
            };
        }
        let mut state = self.start_state();
        let mut decoder_out = self.decoder_step(c.blank_token_id, &mut state);
        let mut frame = 0;
        let max_steps = c.max_symbols_per_step * frames;
        while frame < frames && steps.len() < max_steps {
            let joint_in = (&encoded.row(frame) + &decoder_out).mapv(|v| v.max(0.0));
            let logits = self.joint.matmul(&joint_in.view().insert_axis(Axis(0)));
            let logits = logits.row(0);
            let token = argmax(logits.slice(s![..c.vocab_size]));
            let mut duration = c.durations[argmax(logits.slice(s![c.vocab_size..]))];
            if token == c.blank_token_id && duration == 0 {
                duration = 1;
            }
            steps.push(Step { token, duration });
            if token != c.blank_token_id {
                tokens.push(EmittedToken {
                    token,
                    frame,
                    duration,
                });
                decoder_out = self.decoder_step(token, &mut state);
            }
            frame += duration;
        }
        Decoding {
            steps,
            tokens,
            frames,
        }
    }

    /// The text of `tokens`, special tokens left out.
    pub fn text(&self, tokens: &[EmittedToken]) -> Result<String> {
        let ids: Vec<u32> = tokens.iter().map(|t| t.token as u32).collect();
        self.tokenizer
            .decode(&ids, true)
            .map_err(|e| anyhow!("decoding tokens: {e}"))
    }

    /// The words of `tokens`, each from the frame of its first token to the
    /// end of its last. A word starts at a token whose piece starts with
    /// SentencePiece's "▁".
    pub fn words(&self, tokens: &[EmittedToken]) -> Result<Vec<TimedWord>> {
        let seconds = self.config.frame_seconds();
        let mut groups: Vec<Vec<EmittedToken>> = Vec::new();
        for t in tokens {
            let piece = self
                .tokenizer
                .id_to_token(t.token as u32)
                .unwrap_or_default();
            if piece.starts_with('▁') || groups.is_empty() {
                groups.push(vec![*t]);
            } else {
                groups.last_mut().expect("a group").push(*t);
            }
        }
        groups
            .into_iter()
            .map(|g| {
                let text = self.text(&g)?.trim().to_string();
                let first = g[0];
                let last = g[g.len() - 1];
                Ok(TimedWord {
                    text,
                    start: first.frame as f32 * seconds,
                    end: (last.frame + last.duration.max(1)) as f32 * seconds,
                })
            })
            .filter(|w| !matches!(w, Ok(w) if w.text.is_empty()))
            .collect()
    }

    /// Greedy decoding of 16 kHz mono audio.
    pub fn transcribe(&self, audio: &[f32]) -> Result<Decoding> {
        let encoded = self.encode_projected(audio)?;
        Ok(self.decode(&encoded.view()))
    }
}

/// Transformer-XL's sinusoidal embeddings for the distances `n - 1` down to
/// `-(n - 1)`, sine and cosine interleaved: `[2n - 1, dim]`.
fn relative_positions(n: usize, dim: usize) -> Array2<f32> {
    let mut out = Array2::<f32>::zeros((2 * n - 1, dim));
    for (p, mut row) in out.axis_iter_mut(Axis(0)).enumerate() {
        let distance = (n as f32 - 1.0) - p as f32;
        for k in 0..dim / 2 {
            let inv = 1.0 / 10_000f32.powf(2.0 * k as f32 / dim as f32);
            let angle = distance * inv;
            row[2 * k] = angle.sin();
            row[2 * k + 1] = angle.cos();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_positions_count_down_from_the_last_frame() {
        let p = relative_positions(3, 4);
        assert_eq!(p.dim(), (5, 4));
        // Distance 2 at row 0, 0 at row 2, -2 at row 4.
        assert_eq!(p[[2, 0]], 0.0);
        assert_eq!(p[[2, 1]], 1.0);
        assert!((p[[0, 0]] - 2f32.sin()).abs() < 1e-6);
        assert!((p[[4, 0]] + 2f32.sin()).abs() < 1e-6);
        // The second pair turns 100 times slower for a width of 4.
        assert!((p[[0, 2]] - 0.02f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn argmax_takes_the_first_of_equal_values() {
        assert_eq!(argmax(ndarray::arr1(&[1.0, 3.0, 3.0, 2.0]).view()), 1);
    }
}
