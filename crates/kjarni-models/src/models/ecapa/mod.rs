//! ECAPA-TDNN speaker embeddings (SpeechBrain's `spkrec-ecapa-voxceleb`,
//! Apache-2.0): a 192-number vector for a stretch of 16 kHz speech that stays
//! close for the same voice across recordings and microphones.
//!
//! The front end is SpeechBrain's `Fbank`: a 25 ms Hamming-windowed power
//! spectrum every 10 ms, 80 triangular mel bands, decibels floored 80 dB
//! below the clip's loudest band, then each band's mean over the clip taken
//! away. The network is ECAPA-TDNN: a convolution, three squeeze-excitation
//! Res2Net blocks, their outputs joined, then attentive statistics pooling
//! and a linear layer.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, ensure};
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::models::registry::{
    ModelArchitecture, ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::tensor::CpuTensor;
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};

/// The sample rate the model reads.
pub const SAMPLE_RATE: u32 = 16_000;
/// Numbers in an embedding.
pub const EMBEDDING_DIM: usize = 192;
/// The shortest clip, in samples (50 ms): six frames, more than the widest
/// convolution reflects at each end.
pub const MIN_SAMPLES: usize = 800;

const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const BINS: usize = N_FFT / 2 + 1;
const TOP_DB: f32 = 80.0;
const BN_EPS: f32 = 1e-5;
const SCALE: usize = 8;

/// A 1-D convolution over `[channels, time]` with SpeechBrain's "same"
/// padding: `dilation * (kernel - 1) / 2` reflected samples each side.
struct Conv {
    /// One `[out, in]` matrix a kernel tap.
    taps: Vec<Array2<f32>>,
    bias: Array1<f32>,
    dilation: usize,
}

impl Conv {
    fn load(w: &ModelWeights, prefix: &str, dilation: usize) -> Result<Self> {
        let (shape, data) = tensor(w, &format!("{prefix}.weight"))?;
        ensure!(shape.len() == 3, "{prefix}.weight is {shape:?}");
        let (out, inp, k) = (shape[0], shape[1], shape[2]);
        let taps = (0..k)
            .map(|j| Array2::from_shape_fn((out, inp), |(o, c)| data[(o * inp + c) * k + j]))
            .collect();
        let (_, bias) = tensor(w, &format!("{prefix}.bias"))?;
        ensure!(bias.len() == out, "{prefix}.bias has {} values", bias.len());
        Ok(Self {
            taps,
            bias: Array1::from(bias),
            dilation,
        })
    }

    fn forward(&self, x: ArrayView2<f32>) -> Array2<f32> {
        let t = x.ncols();
        let pad = self.dilation * (self.taps.len() - 1) / 2;
        let mut out = Array2::from_shape_fn((self.bias.len(), t), |(o, _)| self.bias[o]);
        if pad == 0 {
            ndarray::linalg::general_mat_mul(1.0, &self.taps[0], &x, 1.0, &mut out);
            return out;
        }
        let xp = reflect_pad(x, pad);
        for (j, w) in self.taps.iter().enumerate() {
            let view = xp.slice(s![.., j * self.dilation..j * self.dilation + t]);
            ndarray::linalg::general_mat_mul(1.0, w, &view, 1.0, &mut out);
        }
        out
    }
}

/// Batch normalisation at inference, as a scale and shift a channel.
struct Norm {
    scale: Array1<f32>,
    shift: Array1<f32>,
}

impl Norm {
    fn load(w: &ModelWeights, prefix: &str) -> Result<Self> {
        let get = |n: &str| tensor(w, &format!("{prefix}.{n}")).map(|(_, v)| Array1::from(v));
        let (gamma, beta, mean, var) = (
            get("weight")?,
            get("bias")?,
            get("running_mean")?,
            get("running_var")?,
        );
        let scale = &gamma / &var.mapv(|v| (v + BN_EPS).sqrt());
        let shift = &beta - &(&mean * &scale);
        Ok(Self { scale, shift })
    }

    fn apply(&self, x: &mut Array2<f32>) {
        for (mut row, (&a, &b)) in x
            .rows_mut()
            .into_iter()
            .zip(self.scale.iter().zip(&self.shift))
        {
            row.mapv_inplace(|v| v * a + b);
        }
    }
}

/// Convolution, ReLU, then batch normalisation.
struct Tdnn {
    conv: Conv,
    norm: Norm,
}

impl Tdnn {
    fn load(w: &ModelWeights, prefix: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            conv: Conv::load(w, &format!("{prefix}.conv.conv"), dilation)?,
            norm: Norm::load(w, &format!("{prefix}.norm.norm"))?,
        })
    }

    fn forward(&self, x: ArrayView2<f32>) -> Array2<f32> {
        let mut y = self.conv.forward(x);
        y.mapv_inplace(|v| v.max(0.0));
        self.norm.apply(&mut y);
        y
    }
}

/// A squeeze-excitation Res2Net block with a residual connection.
struct SeRes2 {
    tdnn1: Tdnn,
    res2: Vec<Tdnn>,
    tdnn2: Tdnn,
    se1: Conv,
    se2: Conv,
}

impl SeRes2 {
    fn load(w: &ModelWeights, prefix: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            tdnn1: Tdnn::load(w, &format!("{prefix}.tdnn1"), 1)?,
            res2: (0..SCALE - 1)
                .map(|i| Tdnn::load(w, &format!("{prefix}.res2net_block.blocks.{i}"), dilation))
                .collect::<Result<_>>()?,
            tdnn2: Tdnn::load(w, &format!("{prefix}.tdnn2"), 1)?,
            se1: Conv::load(w, &format!("{prefix}.se_block.conv1.conv"), 1)?,
            se2: Conv::load(w, &format!("{prefix}.se_block.conv2.conv"), 1)?,
        })
    }

    fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let h = self.tdnn1.forward(x.view());
        let width = h.nrows() / SCALE;
        let mut joined = Array2::zeros(h.dim());
        joined
            .slice_mut(s![..width, ..])
            .assign(&h.slice(s![..width, ..]));
        let mut prev: Option<Array2<f32>> = None;
        for i in 1..SCALE {
            let chunk = h.slice(s![i * width..(i + 1) * width, ..]);
            let input = match &prev {
                None => chunk.to_owned(),
                Some(p) => &chunk + p,
            };
            let y = self.res2[i - 1].forward(input.view());
            joined
                .slice_mut(s![i * width..(i + 1) * width, ..])
                .assign(&y);
            prev = Some(y);
        }
        let h = self.tdnn2.forward(joined.view());
        // Squeeze: each channel's mean over time, weighting the channels.
        let mean = h.mean_axis(Axis(1)).expect("frames").insert_axis(Axis(1));
        let mut s1 = self.se1.forward(mean.view());
        s1.mapv_inplace(|v| v.max(0.0));
        let gate = self
            .se2
            .forward(s1.view())
            .mapv(|v| 1.0 / (1.0 + (-v).exp()));
        &h * &gate + x
    }
}

/// ECAPA-TDNN, loaded.
pub struct SpeakerEncoder {
    /// `[201, 80]`: the triangular mel filters.
    mel: Array2<f32>,
    /// `[400, 201]` each: the windowed DFT's real and imaginary parts.
    dft_re: Array2<f32>,
    dft_im: Array2<f32>,
    first: Tdnn,
    blocks: Vec<SeRes2>,
    mfa: Tdnn,
    attention: Tdnn,
    attention_out: Conv,
    pooled_norm: Norm,
    fc: Conv,
}

fn tensor(weights: &ModelWeights, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    match weights.get_typed_tensor(name)? {
        CpuTensor::F32(a) => Ok((a.shape().to_vec(), a.iter().copied().collect())),
        _ => Err(anyhow!("{name} is not f32")),
    }
}

impl SpeakerEncoder {
    /// Loads the model from a folder holding `model.safetensors`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        Self::from_weights(&ModelWeights::new(path)?)
    }

    /// Downloads the model on first use (kjarni-ai/ecapa-voxceleb, 83 MB)
    /// and loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(cache_dir: Option<PathBuf>, quiet: bool) -> Result<Self> {
        let model_type = ModelType::EcapaVoxceleb;
        debug_assert_eq!(model_type.architecture(), ModelArchitecture::EcapaTdnn);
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

    /// Loads the model from `model.safetensors` in memory.
    pub fn from_bytes(safetensors: &[u8]) -> Result<Self> {
        Self::from_weights(&ModelWeights::from_safetensors_bytes(safetensors, "{}")?)
    }

    pub fn from_weights(w: &ModelWeights) -> Result<Self> {
        let first = Tdnn::load(w, "blocks.0", 1)?;
        ensure!(
            first.conv.taps.len() == 5 && first.conv.taps[0].ncols() == N_MELS,
            "blocks.0 is not ECAPA-TDNN's first layer"
        );
        let fc = Conv::load(w, "fc.conv", 1)?;
        ensure!(
            fc.bias.len() == EMBEDDING_DIM,
            "the embedding has {} numbers",
            fc.bias.len()
        );
        Ok(Self {
            mel: mel_filters(),
            dft_re: dft(true),
            dft_im: dft(false),
            first,
            blocks: [(1, 2), (2, 3), (3, 4)]
                .iter()
                .map(|&(i, d)| SeRes2::load(w, &format!("blocks.{i}"), d))
                .collect::<Result<_>>()?,
            mfa: Tdnn::load(w, "mfa", 1)?,
            attention: Tdnn::load(w, "asp.tdnn", 1)?,
            attention_out: Conv::load(w, "asp.conv.conv", 1)?,
            pooled_norm: Norm::load(w, "asp_bn.norm")?,
            fc,
        })
    }

    /// The embedding of a clip of 16 kHz mono speech, at least
    /// [`MIN_SAMPLES`] long. Compare two with [`cosine_similarity`].
    pub fn embed(&self, audio: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            audio.len() >= MIN_SAMPLES,
            "a clip needs at least {MIN_SAMPLES} samples, not {}",
            audio.len()
        );
        let feats = self.features(audio);
        Ok(self.network(feats))
    }

    /// `[80, frames]`: log mel energies with each band's mean taken away.
    fn features(&self, audio: &[f32]) -> Array2<f32> {
        // Centred frames: N_FFT / 2 zeros each side.
        let half = N_FFT / 2;
        let mut padded = vec![0.0f32; audio.len() + N_FFT];
        padded[half..half + audio.len()].copy_from_slice(audio);
        let frames = 1 + (padded.len() - N_FFT) / HOP;
        let framed = Array2::from_shape_fn((frames, N_FFT), |(f, i)| padded[f * HOP + i]);
        let re = framed.dot(&self.dft_re);
        let im = framed.dot(&self.dft_im);
        let power = &re * &re + &im * &im;
        let mut db = power.dot(&self.mel).mapv(|v| 10.0 * v.max(1e-10).log10());
        let floor = db.iter().copied().fold(f32::NEG_INFINITY, f32::max) - TOP_DB;
        db.mapv_inplace(|v| v.max(floor));
        let mean = db.mean_axis(Axis(0)).expect("frames");
        db -= &mean;
        db.reversed_axes().as_standard_layout().into_owned()
    }

    fn network(&self, feats: Array2<f32>) -> Vec<f32> {
        let mut x = self.first.forward(feats.view());
        let mut outs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            x = block.forward(&x);
            outs.push(x.clone());
        }
        let joined =
            ndarray::concatenate(Axis(0), &outs.iter().map(|o| o.view()).collect::<Vec<_>>())
                .expect("same frames");
        let x = self.mfa.forward(joined.view());
        let (channels, t) = x.dim();

        // Attentive statistics pooling, with the clip's mean and spread as
        // context for the attention.
        let (mean, std) = stats(&x, None);
        let mut context = Array2::zeros((3 * channels, t));
        context.slice_mut(s![..channels, ..]).assign(&x);
        context
            .slice_mut(s![channels..2 * channels, ..])
            .assign(&mean.view().insert_axis(Axis(1)));
        context
            .slice_mut(s![2 * channels.., ..])
            .assign(&std.view().insert_axis(Axis(1)));
        let mut a = self.attention.forward(context.view());
        a.mapv_inplace(f32::tanh);
        let mut a = self.attention_out.forward(a.view());
        for mut row in a.rows_mut() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.mapv_inplace(|v| (v - max).exp());
            let sum = row.sum();
            row.mapv_inplace(|v| v / sum);
        }
        let (mean, std) = stats(&x, Some(&a));
        let mut pooled = ndarray::concatenate(Axis(0), &[mean.view(), std.view()])
            .expect("two halves")
            .insert_axis(Axis(1));
        self.pooled_norm.apply(&mut pooled);
        self.fc.forward(pooled.view()).column(0).to_vec()
    }
}

/// Each channel's mean and standard deviation over time, weighted by `w`
/// (rows summing to 1), or evenly.
fn stats(x: &Array2<f32>, w: Option<&Array2<f32>>) -> (Array1<f32>, Array1<f32>) {
    let t = x.ncols() as f32;
    let mut mean = Array1::zeros(x.nrows());
    let mut std = Array1::zeros(x.nrows());
    for (c, row) in x.rows().into_iter().enumerate() {
        let weight = |i: usize| w.map_or(1.0 / t, |w| w[[c, i]]);
        let m: f32 = row.iter().enumerate().map(|(i, &v)| weight(i) * v).sum();
        let var: f32 = row
            .iter()
            .enumerate()
            .map(|(i, &v)| weight(i) * (v - m) * (v - m))
            .sum();
        mean[c] = m;
        std[c] = var.max(1e-12).sqrt();
    }
    (mean, std)
}

/// Cosine similarity of two embeddings: 1 for the same direction.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// The periodic Hamming window folded into a DFT matrix, `[400, 201]`.
fn dft(real: bool) -> Array2<f32> {
    Array2::from_shape_fn((N_FFT, BINS), |(n, k)| {
        let window = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos();
        let angle = 2.0 * std::f64::consts::PI * (n * k % N_FFT) as f64 / N_FFT as f64;
        (window * if real { angle.cos() } else { -angle.sin() }) as f32
    })
}

/// SpeechBrain's triangular mel filters from 0 to 8 kHz, `[201, 80]`.
fn mel_filters() -> Array2<f32> {
    let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let top = to_mel(f64::from(SAMPLE_RATE) / 2.0);
    let hz: Vec<f64> = (0..N_MELS + 2)
        .map(|i| 700.0 * (10f64.powf(top * i as f64 / (N_MELS + 1) as f64 / 2595.0) - 1.0))
        .collect();
    Array2::from_shape_fn((BINS, N_MELS), |(k, m)| {
        let freq = f64::from(SAMPLE_RATE) / 2.0 * k as f64 / (BINS - 1) as f64;
        let slope = (freq - hz[m + 1]) / (hz[m + 1] - hz[m]);
        (slope + 1.0).min(1.0 - slope).max(0.0) as f32
    })
}

/// Pads the time axis by mirroring without repeating the edge.
fn reflect_pad(x: ArrayView2<f32>, pad: usize) -> Array2<f32> {
    let t = x.ncols();
    Array2::from_shape_fn((x.nrows(), t + 2 * pad), |(c, i)| {
        let j = i as isize - pad as isize;
        let j = if j < 0 {
            -j
        } else if j >= t as isize {
            2 * (t as isize - 1) - j
        } else {
            j
        };
        x[[c, j as usize]]
    })
}
