//! Beat This! (CPJKU, ISMIR 2024, MIT): where the beats and the bar starts
//! (downbeats) are in a recording of music, 50 times a second.
//!
//! The model reads a log-mel spectrogram of 22,050 Hz mono audio (128 bands,
//! a frame every 441 samples). A convolution stem and three blocks, each a
//! transformer across frequency, one across time and a strided convolution,
//! shrink the bands to 4; a RoFormer then runs over time, and a linear head
//! gives a beat and a downbeat logit per frame. Recordings longer than 30 s
//! run in overlapping 30 s chunks, and peaks of the logits are the beats, as
//! `beat_this.inference.File2Beats` finds them without the DBN.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, ensure};
use kjarni_transformers::activations::gelu_scalar;
use kjarni_transformers::audio::stft_magnitude_phase;
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::models::registry::{
    ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::tensor::CpuTensor;
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, s};
use rayon::prelude::*;

/// The sample rate the model reads.
pub const SAMPLE_RATE: u32 = 22_050;
/// Samples between frames.
pub const HOP: usize = 441;
/// Frames a second.
pub const FPS: f64 = 50.0;
/// Frames the model was trained on, 30 s; longer recordings run in chunks.
pub const CHUNK_FRAMES: usize = 1500;
/// Frames cut from each end of a chunk's predictions, which the training loss
/// never scored.
pub const BORDER_FRAMES: usize = 6;

const N_FFT: usize = 1024;
const N_MELS: usize = 128;
const LOG_MULTIPLIER: f32 = 1000.0;
const BATCH_NORM_EPS: f32 = 1e-5;

/// A beat and a downbeat logit for each frame of a recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeatFrames {
    /// Above 0 where a beat is likelier than not; downbeats count as beats.
    pub beat: Vec<f32>,
    /// Above 0 where the first beat of a bar is likelier than not.
    pub downbeat: Vec<f32>,
}

impl BeatFrames {
    /// How many frames there are.
    pub fn len(&self) -> usize {
        self.beat.len()
    }

    /// Whether there are no frames.
    pub fn is_empty(&self) -> bool {
        self.beat.is_empty()
    }
}

/// Beat and downbeat times in seconds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Beats {
    /// In order.
    pub beats: Vec<f64>,
    /// In order; each is also one of [`beats`](Self::beats).
    pub downbeats: Vec<f64>,
}

/// `y = x * scale + shift` per channel: an eval-mode batch norm.
struct BatchNorm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct Conv2d {
    /// `[out, in * kh * kw]`.
    weight: Array2<f32>,
    inputs: usize,
    kh: usize,
    kw: usize,
    stride_f: usize,
}

struct Linear {
    /// `[in, out]`.
    weight: Array2<f32>,
    bias: Option<Array1<f32>>,
}

/// `F.normalize(x) * sqrt(d) * gamma`.
struct RmsNorm {
    gamma: Array1<f32>,
}

struct Attention {
    norm: RmsNorm,
    qkv: Linear,
    gates: Linear,
    out: Linear,
    heads: usize,
}

struct FeedForward {
    norm: RmsNorm,
    up: Linear,
    down: Linear,
}

struct FrontendBlock {
    partial: Option<[(Attention, FeedForward); 2]>,
    conv: Conv2d,
    norm: BatchNorm,
}

/// The Beat This! network.
pub struct BeatThis {
    spect_norm: BatchNorm,
    stem_conv: Conv2d,
    stem_norm: BatchNorm,
    blocks: Vec<FrontendBlock>,
    project: Linear,
    layers: Vec<(Attention, FeedForward)>,
    final_norm: RmsNorm,
    head: Linear,
    sum_head: bool,
    rotary: Vec<f32>,
    /// `[513, 128]`: torchaudio's Slaney mel bank, unnormalised.
    mel: Array2<f32>,
    head_dim: usize,
}

fn tensor(weights: &ModelWeights, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    match weights.get_typed_tensor(name)? {
        CpuTensor::F32(a) => Ok((a.shape().to_vec(), a.iter().copied().collect())),
        _ => Err(anyhow!("{name} is not f32")),
    }
}

fn vector(weights: &ModelWeights, name: &str) -> Result<Vec<f32>> {
    Ok(tensor(weights, name)?.1)
}

fn matrix(weights: &ModelWeights, name: &str) -> Result<Array2<f32>> {
    let (shape, data) = tensor(weights, name)?;
    ensure!(shape.len() == 2, "{name} is {shape:?}, not a matrix");
    Ok(Array2::from_shape_vec((shape[0], shape[1]), data)?)
}

impl BatchNorm {
    fn load(w: &ModelWeights, prefix: &str) -> Result<Self> {
        let weight = vector(w, &format!("{prefix}.weight"))?;
        let bias = vector(w, &format!("{prefix}.bias"))?;
        let mean = vector(w, &format!("{prefix}.running_mean"))?;
        let var = vector(w, &format!("{prefix}.running_var"))?;
        let scale: Vec<f32> = weight
            .iter()
            .zip(&var)
            .map(|(w, v)| w / (v + BATCH_NORM_EPS).sqrt())
            .collect();
        let shift = bias
            .iter()
            .zip(&mean)
            .zip(&scale)
            .map(|((b, m), s)| b - m * s)
            .collect();
        Ok(Self { scale, shift })
    }
}

impl Conv2d {
    fn load(w: &ModelWeights, name: &str, stride_f: usize) -> Result<Self> {
        let (shape, data) = tensor(w, name)?;
        ensure!(shape.len() == 4, "{name} is {shape:?}");
        let (out, inputs, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
        ensure!(kw == 3, "{name} has a kernel {kw} wide, expected 3");
        Ok(Self {
            weight: Array2::from_shape_vec((out, inputs * kh * kw), data)?,
            inputs,
            kh,
            kw,
            stride_f,
        })
    }

    /// `[in, F, T]` to `[out, (F - kh) / stride + 1, T]`, padded by one frame
    /// of time on each side.
    fn forward(&self, x: &Array3<f32>) -> Array3<f32> {
        let (inputs, f, t) = x.dim();
        debug_assert_eq!(inputs, self.inputs);
        let fo = (f - self.kh) / self.stride_f + 1;
        let mut patches = Array2::<f32>::zeros((inputs * self.kh * self.kw, fo * t));
        patches
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(row, mut out)| {
                let i = row / (self.kh * self.kw);
                let kh = row / self.kw % self.kh;
                let kw = row % self.kw;
                for o in 0..fo {
                    let src = x.slice(s![i, o * self.stride_f + kh, ..]);
                    for ti in 0..t {
                        let tt = ti as isize + kw as isize - 1;
                        if tt >= 0 && (tt as usize) < t {
                            out[o * t + ti] = src[tt as usize];
                        }
                    }
                }
            });
        let y = self.weight.dot(&patches);
        y.into_shape_with_order((self.weight.nrows(), fo, t))
            .expect("conv output shape")
    }
}

impl Linear {
    fn load(w: &ModelWeights, prefix: &str, bias: bool) -> Result<Self> {
        let weight = matrix(w, &format!("{prefix}.weight"))?.reversed_axes();
        let bias = if bias {
            Some(Array1::from(vector(w, &format!("{prefix}.bias"))?))
        } else {
            None
        };
        Ok(Self {
            weight: weight.as_standard_layout().to_owned(),
            bias,
        })
    }

    fn forward(&self, x: &ArrayView2<f32>) -> Array2<f32> {
        let mut y = x.dot(&self.weight);
        if let Some(b) = &self.bias {
            y += b;
        }
        y
    }
}

impl RmsNorm {
    fn load(w: &ModelWeights, name: &str) -> Result<Self> {
        Ok(Self {
            gamma: Array1::from(vector(w, name)?),
        })
    }

    fn forward(&self, x: &ArrayView2<f32>) -> Array2<f32> {
        let scale = (self.gamma.len() as f32).sqrt();
        let mut y = x.to_owned();
        for mut row in y.axis_iter_mut(Axis(0)) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for (v, g) in row.iter_mut().zip(&self.gamma) {
                *v = *v / norm * scale * g;
            }
        }
        y
    }
}

/// Rotates interleaved pairs `(2i, 2i + 1)` of each row by `position · freqs[i]`,
/// as `rotary_embedding_torch` does.
fn rotate(x: &mut Array2<f32>, freqs: &[f32]) {
    for (p, mut row) in x.axis_iter_mut(Axis(0)).enumerate() {
        for (i, f) in freqs.iter().enumerate() {
            let angle = p as f32 * f;
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (row[2 * i], row[2 * i + 1]);
            row[2 * i] = a * cos - b * sin;
            row[2 * i + 1] = b * cos + a * sin;
        }
    }
}

fn softmax_rows(x: &mut Array2<f32>) {
    for mut row in x.axis_iter_mut(Axis(0)) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        row.mapv_inplace(|v| v / sum);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Attention {
    fn load(w: &ModelWeights, prefix: &str, head_dim: usize) -> Result<Self> {
        let norm = RmsNorm::load(w, &format!("{prefix}.norm.gamma"))?;
        let dim = norm.gamma.len();
        Ok(Self {
            norm,
            qkv: Linear::load(w, &format!("{prefix}.to_qkv"), false)?,
            gates: Linear::load(w, &format!("{prefix}.to_gates"), true)?,
            out: Linear::load(w, &format!("{prefix}.to_out.0"), false)?,
            heads: dim / head_dim,
        })
    }

    /// Self-attention over the rows of `x`, `[n, dim]`, without the residual.
    fn forward(&self, x: &ArrayView2<f32>, freqs: &[f32]) -> Array2<f32> {
        let xn = self.norm.forward(x);
        let qkv = self.qkv.forward(&xn.view());
        let gates = self.gates.forward(&xn.view());
        let d = freqs.len() * 2;
        let inner = self.heads * d;
        let scale = (d as f32).powf(-0.5);
        let heads: Vec<Array2<f32>> = (0..self.heads)
            .into_par_iter()
            .map(|h| {
                let mut q = qkv.slice(s![.., h * d..(h + 1) * d]).to_owned();
                let mut k = qkv
                    .slice(s![.., inner + h * d..inner + (h + 1) * d])
                    .to_owned();
                let v = qkv.slice(s![.., 2 * inner + h * d..2 * inner + (h + 1) * d]);
                rotate(&mut q, freqs);
                rotate(&mut k, freqs);
                let mut scores = q.dot(&k.t()) * scale;
                softmax_rows(&mut scores);
                let mut o = scores.dot(&v);
                for (mut row, g) in o.axis_iter_mut(Axis(0)).zip(gates.column(h)) {
                    let g = sigmoid(*g);
                    row.mapv_inplace(|v| v * g);
                }
                o
            })
            .collect();
        let views: Vec<_> = heads.iter().map(|h| h.view()).collect();
        let joined = ndarray::concatenate(Axis(1), &views).expect("heads concatenate");
        self.out.forward(&joined.view())
    }
}

impl FeedForward {
    fn load(w: &ModelWeights, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm: RmsNorm::load(w, &format!("{prefix}.net.0.gamma"))?,
            up: Linear::load(w, &format!("{prefix}.net.1"), true)?,
            down: Linear::load(w, &format!("{prefix}.net.4"), true)?,
        })
    }

    fn forward(&self, x: &ArrayView2<f32>) -> Array2<f32> {
        let mut h = self.up.forward(&self.norm.forward(x).view());
        h.par_mapv_inplace(gelu_scalar);
        self.down.forward(&h.view())
    }
}

/// `x + attn(x)`, then `x + ff(x)`.
fn transformer_layer(layer: &(Attention, FeedForward), x: &mut Array2<f32>, freqs: &[f32]) {
    let a = layer.0.forward(&x.view(), freqs);
    *x += &a;
    let f = layer.1.forward(&x.view());
    *x += &f;
}

fn batch_norm_gelu(x: &mut Array3<f32>, norm: &BatchNorm) {
    x.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(norm.scale.par_iter().zip(&norm.shift))
        .for_each(|(mut c, (scale, shift))| c.mapv_inplace(|v| gelu_scalar(v * scale + shift)));
}

impl BeatThis {
    /// Loads the model from a folder holding `model.safetensors` and
    /// `config.json`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        let sum_head = std::fs::read_to_string(path.join("config.json"))
            .ok()
            .and_then(|c| serde_json::from_str::<serde_json::Value>(&c).ok())
            .and_then(|c| c.get("sum_head").and_then(|v| v.as_bool()))
            .unwrap_or(true);
        Self::from_weights(&ModelWeights::new(path)?, sum_head)
    }

    /// Downloads `model_type` on first use, [`ModelType::BeatThis`] (78 MB) or
    /// [`ModelType::BeatThisSmall`] (8 MB), and loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(
        model_type: ModelType,
        cache_dir: Option<PathBuf>,
        quiet: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(model_type, ModelType::BeatThis | ModelType::BeatThisSmall),
            "{} is not a Beat This! model",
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

    /// Loads the model from `model.safetensors` in memory, with the head of
    /// both published checkpoints.
    pub fn from_bytes(safetensors: &[u8]) -> Result<Self> {
        Self::from_weights(
            &ModelWeights::from_safetensors_bytes(safetensors, "{}")?,
            true,
        )
    }

    /// `sum_head`: the beat logit is the sum of the head's two outputs, so
    /// every downbeat also counts as a beat (true for both published models).
    pub fn from_weights(w: &ModelWeights, sum_head: bool) -> Result<Self> {
        let rotary = vector(w, "rotary.freqs")?;
        let head_dim = rotary.len() * 2;
        let (mel_shape, mel) = tensor(w, "mel.fb")?;
        ensure!(
            mel_shape == [N_FFT / 2 + 1, N_MELS],
            "the mel bank is {mel_shape:?}, expected [513, 128]"
        );
        let partial = |prefix: &str| -> Result<Option<[(Attention, FeedForward); 2]>> {
            if w.get_typed_tensor(&format!("{prefix}.attnF.norm.gamma"))
                .is_err()
            {
                return Ok(None);
            }
            let layer = |d: &str| -> Result<(Attention, FeedForward)> {
                Ok((
                    Attention::load(w, &format!("{prefix}.attn{d}"), head_dim)?,
                    FeedForward::load(w, &format!("{prefix}.ff{d}"))?,
                ))
            };
            Ok(Some([layer("F")?, layer("T")?]))
        };
        let blocks = (0..3)
            .map(|i| {
                let p = format!("frontend.blocks.{i}");
                Ok(FrontendBlock {
                    partial: partial(&format!("{p}.partial"))?,
                    conv: Conv2d::load(w, &format!("{p}.conv2d.weight"), 2)?,
                    norm: BatchNorm::load(w, &format!("{p}.norm"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut layers = Vec::new();
        while w
            .get_typed_tensor(&format!(
                "transformer_blocks.layers.{}.0.norm.gamma",
                layers.len()
            ))
            .is_ok()
        {
            let p = format!("transformer_blocks.layers.{}", layers.len());
            layers.push((
                Attention::load(w, &format!("{p}.0"), head_dim)?,
                FeedForward::load(w, &format!("{p}.1"))?,
            ));
        }
        ensure!(!layers.is_empty(), "no transformer layers");
        Ok(Self {
            spect_norm: BatchNorm::load(w, "frontend.stem.bn1d")?,
            stem_conv: Conv2d::load(w, "frontend.stem.conv2d.weight", 4)?,
            stem_norm: BatchNorm::load(w, "frontend.stem.bn2d")?,
            blocks,
            project: Linear::load(w, "frontend.linear", true)?,
            layers,
            final_norm: RmsNorm::load(w, "transformer_blocks.norm.gamma")?,
            head: Linear::load(w, "task_heads.beat_downbeat_lin", true)?,
            sum_head,
            rotary,
            mel: Array2::from_shape_vec((N_FFT / 2 + 1, N_MELS), mel)?,
            head_dim,
        })
    }

    /// The log-mel spectrogram of 22,050 Hz mono audio, `[frames, 128]` with
    /// `frames = len / 441 + 1`: `beat_this.preprocessing.LogMelSpect`. Audio
    /// of 512 samples or fewer gives no frames.
    pub fn spectrogram(&self, audio: &[f32]) -> Array2<f32> {
        if audio.len() <= N_FFT / 2 {
            return Array2::zeros((0, N_MELS));
        }
        let (magnitude, _) = stft_magnitude_phase(audio, N_FFT, HOP);
        // torch.stft(normalized=True) divides by the square root of the frame.
        let magnitude = magnitude / (N_FFT as f32).sqrt();
        let mut mel = magnitude.dot(&self.mel);
        mel.par_mapv_inplace(|v| (LOG_MULTIPLIER * v).ln_1p());
        mel
    }

    /// The beat and downbeat logits of one chunk of spectrogram, `[frames,
    /// 128]`, at most [`CHUNK_FRAMES`] long.
    pub fn chunk(&self, spect: &ArrayView2<f32>) -> (Vec<f32>, Vec<f32>) {
        let t = spect.nrows();
        if t == 0 {
            return (Vec::new(), Vec::new());
        }
        // Stem: batch norm over the bands, then the first convolution.
        let mut x = Array3::<f32>::zeros((1, N_MELS, t));
        for (f, (scale, shift)) in self
            .spect_norm
            .scale
            .iter()
            .zip(&self.spect_norm.shift)
            .enumerate()
        {
            for ti in 0..t {
                x[[0, f, ti]] = spect[[ti, f]] * scale + shift;
            }
        }
        let mut x = self.stem_conv.forward(&x);
        batch_norm_gelu(&mut x, &self.stem_norm);
        for block in &self.blocks {
            if let Some([freq, time]) = &block.partial {
                self.across(&mut x, freq, Axis(2));
                self.across(&mut x, time, Axis(1));
            }
            x = block.conv.forward(&x);
            batch_norm_gelu(&mut x, &block.norm);
        }
        // "b c f t -> b t (c f)".
        let (c, f, _) = x.dim();
        let mut features = Array2::<f32>::zeros((t, c * f));
        for ci in 0..c {
            for fi in 0..f {
                features
                    .column_mut(ci * f + fi)
                    .assign(&x.slice(s![ci, fi, ..]));
            }
        }
        let mut h = self.project.forward(&features.view());
        for layer in &self.layers {
            transformer_layer(layer, &mut h, &self.rotary);
        }
        let h = self.final_norm.forward(&h.view());
        let logits = self.head.forward(&h.view());
        let downbeat: Vec<f32> = logits.column(1).to_vec();
        let beat = if self.sum_head {
            logits
                .column(0)
                .iter()
                .zip(&downbeat)
                .map(|(b, d)| b + d)
                .collect()
        } else {
            logits.column(0).to_vec()
        };
        (beat, downbeat)
    }

    /// One partial transformer over `x`, `[C, F, T]`: each slice along the
    /// other axis is a sequence of `C`-vectors. `keep` is the axis that is not
    /// the sequence: time for the frequency transformer, frequency for the
    /// time one.
    fn across(&self, x: &mut Array3<f32>, layer: &(Attention, FeedForward), keep: Axis) {
        let n = x.len_of(keep);
        let out: Vec<Array2<f32>> = (0..n)
            .into_par_iter()
            .map(|i| {
                // [C, seq] to [seq, C].
                let mut seq = x.index_axis(keep, i).t().to_owned();
                transformer_layer(layer, &mut seq, &self.rotary);
                seq
            })
            .collect();
        for (i, seq) in out.into_iter().enumerate() {
            x.index_axis_mut(keep, i).assign(&seq.t());
        }
    }

    /// The beat and downbeat logits of every frame of a spectrogram, in
    /// overlapping chunks: `beat_this.inference.split_predict_aggregate` with
    /// 1500-frame chunks, a 6-frame border and the earlier chunk kept where
    /// two overlap.
    pub fn spectrogram_frames(&self, spect: &ArrayView2<f32>) -> BeatFrames {
        let len = spect.nrows();
        let mut frames = BeatFrames {
            beat: vec![-1000.0; len],
            downbeat: vec![-1000.0; len],
        };
        if len == 0 {
            return frames;
        }
        let (chunk, border) = (CHUNK_FRAMES as isize, BORDER_FRAMES as isize);
        let len_i = len as isize;
        let mut starts: Vec<isize> = (0..)
            .map(|i| -border + i * (chunk - 2 * border))
            .take_while(|&s| s < len_i - border)
            .collect();
        if len_i > chunk - 2 * border {
            *starts.last_mut().expect("a start") = len_i - (chunk - border);
        }
        // Later chunks first, so the earlier chunk's values are the ones left.
        for &start in starts.iter().rev() {
            let from = start.max(0) as usize;
            let to = (start + chunk).min(len_i) as usize;
            let left = (-start).max(0) as usize;
            let right = (start + chunk - len_i).clamp(0, border) as usize;
            let mut padded = Array2::<f32>::zeros((left + (to - from) + right, N_MELS));
            padded
                .slice_mut(s![left..left + (to - from), ..])
                .assign(&spect.slice(s![from..to, ..]));
            let (beat, downbeat) = self.chunk(&padded.view());
            let kept = BORDER_FRAMES..beat.len() - BORDER_FRAMES;
            let at = (start + border) as usize;
            for (j, k) in kept.enumerate() {
                if at + j < len {
                    frames.beat[at + j] = beat[k];
                    frames.downbeat[at + j] = downbeat[k];
                }
            }
        }
        frames
    }

    /// The beat and downbeat logits of every frame of 22,050 Hz mono audio.
    pub fn frames(&self, audio: &[f32]) -> BeatFrames {
        self.spectrogram_frames(&self.spectrogram(audio).view())
    }

    /// Beat and downbeat times of 22,050 Hz mono audio.
    pub fn beats(&self, audio: &[f32]) -> Beats {
        beats(&self.frames(audio))
    }

    /// Dimensions of each attention head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

/// Times of the beats and downbeats in `frames`, as `beat_this`'s minimal
/// postprocessing finds them: frames whose logit is above 0 and the largest
/// within 3 frames either side, neighbouring frames merged into their mean,
/// and each downbeat moved to its nearest beat.
pub fn beats(frames: &BeatFrames) -> Beats {
    let beat_times: Vec<f64> = peaks(&frames.beat).into_iter().map(|f| f / FPS).collect();
    let mut downbeats: Vec<f64> = peaks(&frames.downbeat)
        .into_iter()
        .map(|f| f / FPS)
        .collect();
    if !beat_times.is_empty() {
        for d in downbeats.iter_mut() {
            let mut best = 0;
            for (i, b) in beat_times.iter().enumerate() {
                if (b - *d).abs() < (beat_times[best] - *d).abs() {
                    best = i;
                }
            }
            *d = beat_times[best];
        }
    }
    downbeats.sort_by(f64::total_cmp);
    downbeats.dedup();
    Beats {
        beats: beat_times,
        downbeats,
    }
}

/// Frame positions of the peaks of `logits`: above 0 and equal to the
/// maximum within 3 frames either side, with runs of neighbours merged into
/// their running mean (`deduplicate_peaks` with a width of 1).
fn peaks(logits: &[f32]) -> Vec<f64> {
    let n = logits.len();
    let frames = (0..n).filter(|&i| {
        let window = &logits[i.saturating_sub(3)..(i + 4).min(n)];
        let max = window.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        logits[i] == max && logits[i] > 0.0
    });
    let mut out = Vec::new();
    let mut current: Option<(f64, f64)> = None;
    for f in frames {
        let f = f as f64;
        current = match current {
            Some((p, c)) if f - p <= 1.0 => {
                let c = c + 1.0;
                Some((p + (f - p) / c, c))
            }
            Some((p, _)) => {
                out.push(p);
                Some((f, 1.0))
            }
            None => Some((f, 1.0)),
        };
    }
    if let Some((p, _)) = current {
        out.push(p);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_peaks_merge_into_their_running_mean() {
        // Frames 10 and 11 tie, so both are peaks, and merge into 10.5; 30 is
        // alone. The running mean is compared, not the first frame.
        let mut logits = vec![-5.0f32; 40];
        logits[10] = 2.0;
        logits[11] = 2.0;
        logits[30] = 1.0;
        logits[20] = -0.5;
        assert_eq!(peaks(&logits), vec![10.5, 30.0]);
        // A peak at or below 0 is not a beat.
        assert!(peaks(&[-1.0, 0.0, -1.0]).is_empty());
    }

    #[test]
    fn downbeats_move_to_their_nearest_beat_and_merge() {
        let mut frames = BeatFrames {
            beat: vec![-5.0; 120],
            downbeat: vec![-5.0; 120],
        };
        for f in [10, 35, 60, 85, 110] {
            frames.beat[f] = 3.0;
        }
        // 12 and 16 both snap to the beat at 10, and 58 to the one at 60.
        for f in [12, 16, 58] {
            frames.downbeat[f] = 1.0;
        }
        let b = beats(&frames);
        assert_eq!(b.beats, vec![0.2, 0.7, 1.2, 1.7, 2.2]);
        assert_eq!(b.downbeats, vec![0.2, 1.2]);
    }
}
