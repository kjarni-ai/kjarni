//! Stem Fission (Meta, MIT): splits a song into vocals, drums, bass and
//! other.
//!
//! An audio encoder (PupuM2D) reads a 24 kHz mono log-mel spectrogram of
//! each 8 s chunk; a separator turns the chunk's 44.1 kHz stereo spectrogram
//! into band tokens, runs axial transformer layers over time and bands, each
//! conditioned on a learned mix of the encoder's layers, and predicts a
//! complex mask per stem, channel and bin. Chunks overlap and are
//! cross-faded back together, and the stems are resampled back to the
//! song's own rate and length.

mod encoder;
mod layers;
mod separator;
#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, ensure};
use kjarni_transformers::audio::{SincResampler, SincWindow};
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::models::registry::{
    ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::weights::ModelWeights;
use ndarray::Array3;
use serde::Deserialize;

use encoder::AudioEncoder;
use separator::Separator;

/// The sample rate the separator works at.
pub const SAMPLE_RATE: u32 = 44_100;
/// Stems are stereo.
pub const CHANNELS: usize = 2;
/// Samples in a chunk: 8 s.
pub const CHUNK_LENGTH: usize = 8 * SAMPLE_RATE as usize;
const N_FFT: usize = 2048;
const N_FREQS: usize = N_FFT / 2 + 1;
const SEPARATOR_HOP: usize = 441;

/// How much work to spend per second of song.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// Every sample in two chunks, one pass.
    Medium,
    /// Two chunks, and three refinement passes on models that refine.
    High,
    /// Four chunks, and three refinement passes on models that refine.
    Highest,
}

impl Quality {
    /// `(passes, chunks covering each sample)`.
    fn settings(self) -> (usize, usize) {
        match self {
            Quality::Medium => (1, 2),
            Quality::High => (3, 2),
            Quality::Highest => (3, 4),
        }
    }

    /// `"medium"`, `"high"` or `"highest"`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "highest" => Some(Self::Highest),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct EncoderConfig {
    dim: usize,
    depth: usize,
    heads: usize,
    #[serde(default)]
    loudest_channel: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct SeparatorConfig {
    stems: usize,
    dim: usize,
    heads: usize,
    bands: usize,
    spectral_dim: usize,
    spectral_heads: usize,
    feature_layers: usize,
    feature_dim: usize,
    #[serde(default)]
    refinement_passes: usize,
    strides: Vec<usize>,
    #[serde(default)]
    conv_kernel: usize,
    #[serde(default)]
    value_gain: bool,
    #[serde(default)]
    band_bias: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct SeparatorEntry {
    prefix: String,
    stems: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct Config {
    stems: Vec<String>,
    encoder: EncoderConfig,
    separator: SeparatorConfig,
    separators: Vec<SeparatorEntry>,
    residual: Option<String>,
    #[serde(default = "yes")]
    extend_edges: bool,
    default_quality: String,
}

fn yes() -> bool {
    true
}

/// A separated stem: its name and its two channels.
#[derive(Debug, Clone, PartialEq)]
pub struct Stem {
    /// `"vocals"`, `"drums"`, `"bass"` or `"other"`.
    pub name: String,
    /// Left and right, each as long as the song, at its sample rate.
    pub channels: [Vec<f32>; 2],
}

/// A Stem Fission model.
pub struct StemFission {
    config: Config,
    encoder: AudioEncoder,
    separators: Vec<(Vec<String>, Separator)>,
    default_quality: Quality,
}

/// Resamples 44.1 kHz stems to and from the song's rate, as Stem Fission
/// does: a Kaiser-windowed sinc 64 zero crossings wide.
fn stem_resampler(from: u32, to: u32) -> SincResampler {
    SincResampler::new(from, to, 64, 0.95, SincWindow::Kaiser(14.77))
}

impl StemFission {
    /// Loads a model from a folder holding `model.safetensors` and
    /// `config.json`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        let config = std::fs::read_to_string(path.join("config.json"))
            .map_err(|e| anyhow!("reading {}: {e}", path.join("config.json").display()))?;
        Self::from_weights(&ModelWeights::new(path)?, &config)
    }

    /// Downloads `model_type` on first use and loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(
        model_type: ModelType,
        cache_dir: Option<PathBuf>,
        quiet: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(model_type, ModelType::StemFissionSmall),
            "{} is not a Stem Fission model",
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

    fn from_weights(weights: &ModelWeights, config: &str) -> Result<Self> {
        let config: Config = serde_json::from_str(config)?;
        let default_quality = Quality::parse(&config.default_quality)
            .ok_or_else(|| anyhow!("unknown quality {}", config.default_quality))?;
        let encoder = AudioEncoder::load(weights, "encoder", config.encoder.clone())?;
        let separators = config
            .separators
            .iter()
            .map(|entry| {
                let s = Separator::load(weights, &entry.prefix, config.separator.clone())?;
                ensure!(
                    s.stems() == entry.stems.len(),
                    "{} returns {} stems, not {}",
                    entry.prefix,
                    s.stems(),
                    entry.stems.len()
                );
                Ok((entry.stems.clone(), s))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config,
            encoder,
            separators,
            default_quality,
        })
    }

    /// The stems [`separate`](Self::separate) returns, in order.
    pub fn stems(&self) -> &[String] {
        &self.config.stems
    }

    /// The quality used when none is given.
    pub fn default_quality(&self) -> Quality {
        self.default_quality
    }

    /// Splits a song, one channel (mono) or two, at any sample rate, into
    /// [`stems`](Self::stems), each stereo and as long as the song.
    /// `progress` gets `(chunks done, chunks)` after each chunk; returning
    /// false stops, with an error.
    pub fn separate(
        &self,
        channels: &[Vec<f32>],
        sample_rate: u32,
        quality: Option<Quality>,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<Stem>> {
        ensure!(
            matches!(channels.len(), 1 | 2),
            "expected mono or stereo audio, got {} channels",
            channels.len()
        );
        let len = channels[0].len();
        ensure!(len > 0, "the audio is empty");
        ensure!(
            channels.iter().all(|c| c.len() == len),
            "the channels differ in length"
        );
        ensure!(sample_rate > 0, "the sample rate must be positive");
        let input: [Vec<f32>; 2] = [channels[0].clone(), channels[channels.len() - 1].clone()];
        let (passes, overlap) = quality.unwrap_or(self.default_quality).settings();

        let mixture = if sample_rate == SAMPLE_RATE {
            input.clone()
        } else {
            let r = stem_resampler(sample_rate, SAMPLE_RATE);
            [r.process(&input[0]), r.process(&input[1])]
        };
        let estimates = self.separate_song(&mixture, passes, overlap, progress)?;
        let back = (sample_rate != SAMPLE_RATE).then(|| stem_resampler(SAMPLE_RATE, sample_rate));
        let mut stems: Vec<Stem> = estimates
            .into_iter()
            .map(|(name, chans)| {
                let chans = chans.map(|c| {
                    let mut c = match &back {
                        Some(r) => r.process(&c),
                        None => c,
                    };
                    c.resize(len, 0.0);
                    c
                });
                Stem {
                    name,
                    channels: chans,
                }
            })
            .collect();
        if let Some(residual) = &self.config.residual {
            let rest = [0, 1].map(|c| {
                (0..len)
                    .map(|i| input[c][i] - stems.iter().map(|s| s.channels[c][i]).sum::<f32>())
                    .collect::<Vec<f32>>()
            });
            stems.push(Stem {
                name: residual.clone(),
                channels: rest,
            });
        }
        self.config
            .stems
            .iter()
            .map(|name| {
                let i = stems
                    .iter()
                    .position(|s| &s.name == name)
                    .ok_or_else(|| anyhow!("no {name} stem"))?;
                Ok(stems.swap_remove(i))
            })
            .collect()
    }

    /// Where each chunk starts in the song padded by `padding` on each side.
    fn chunk_starts(&self, samples: usize, overlap: usize) -> (Vec<usize>, usize) {
        chunk_starts(samples, overlap, self.config.extend_edges)
    }

    /// Separates 44.1 kHz stereo `mixture` into named stereo stems of the
    /// same length.
    fn separate_song(
        &self,
        mixture: &[Vec<f32>; 2],
        passes: usize,
        overlap: usize,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<(String, [Vec<f32>; 2])>> {
        let samples = mixture[0].len();
        let (starts, padding) = self.chunk_starts(samples, overlap);
        let padded = mixture.clone().map(|c| reflect_pad(&c, padding));
        let total_len = padded[0].len();
        let names: Vec<String> = self
            .separators
            .iter()
            .flat_map(|(n, _)| n.iter().cloned())
            .collect();
        let mut total = vec![[vec![0.0f32; total_len], vec![0.0f32; total_len]]; names.len()];
        let mut weight = vec![0.0f32; total_len];
        for (done, &start) in starts.iter().enumerate() {
            let end = (start + CHUNK_LENGTH).min(total_len);
            let window = window(end - start, overlap, start == 0, end == total_len);
            let chunk = [
                padded[0][start..end].to_vec(),
                padded[1][start..end].to_vec(),
            ];
            let estimates = self.separate_chunk(&chunk, passes);
            for (stem, est) in estimates.iter().enumerate() {
                for c in 0..CHANNELS {
                    for (i, (v, w)) in est[c].iter().zip(&window).enumerate() {
                        total[stem][c][start + i] += w * v;
                    }
                }
            }
            for (i, w) in window.iter().enumerate() {
                weight[start + i] += w;
            }
            ensure!(progress(done + 1, starts.len()), "cancelled");
        }
        Ok(names
            .into_iter()
            .zip(total)
            .map(|(name, chans)| {
                let chans = chans.map(|c| {
                    (padding..padding + samples)
                        .map(|i| c[i] / weight[i])
                        .collect()
                });
                (name, chans)
            })
            .collect())
    }

    /// Separates a stereo chunk of at most 8 s into `[stems][channels]`.
    fn separate_chunk(&self, chunk: &[Vec<f32>; 2], passes: usize) -> Vec<[Vec<f32>; 2]> {
        let samples = chunk[0].len();
        let features = self.features(chunk);
        let reflect = self.config.extend_edges && samples > CHUNK_LENGTH / 2;
        let padded = chunk.clone().map(|c| pad_to(&c, CHUNK_LENGTH, reflect));
        self.separators
            .iter()
            .flat_map(|(_, s)| s.forward(&padded, &features, passes))
            .map(|stem| {
                stem.map(|mut c| {
                    c.truncate(samples);
                    c
                })
            })
            .collect()
    }

    /// The encoder's features of a stereo chunk, `[frames, layers, dim]`.
    fn features(&self, chunk: &[Vec<f32>; 2]) -> Array3<f32> {
        self.encoder.forward(&chunk[0], &chunk[1])
    }

    /// The encoder's features of a stereo chunk of at most 8 s at 44.1 kHz,
    /// `[ceil(samples / 441), layers, 1024]`, for tests against the
    /// original.
    #[doc(hidden)]
    pub fn chunk_features(&self, left: &[f32], right: &[f32]) -> Array3<f32> {
        self.encoder.forward(left, right)
    }

    /// The first separator's first-pass masks for a stereo chunk of at most
    /// 8 s at 44.1 kHz, padded to 8 s as [`separate`](Self::separate) pads
    /// it, `[801 * 1025, mask channels]`, for tests against the original.
    #[doc(hidden)]
    pub fn chunk_masks(&self, left: &[f32], right: &[f32]) -> ndarray::Array2<f32> {
        let chunk = [left.to_vec(), right.to_vec()];
        let features = self.features(&chunk);
        let reflect = self.config.extend_edges && left.len() > CHUNK_LENGTH / 2;
        let padded = chunk.map(|c| pad_to(&c, CHUNK_LENGTH, reflect));
        self.separators[0].1.first_masks(&padded, &features)
    }

    /// Resamples a song to the separator's 44.1 kHz as
    /// [`separate`](Self::separate) does.
    #[doc(hidden)]
    pub fn to_model_rate(&self, signal: &[f32], sample_rate: u32) -> Vec<f32> {
        if sample_rate == SAMPLE_RATE {
            signal.to_vec()
        } else {
            stem_resampler(sample_rate, SAMPLE_RATE).process(signal)
        }
    }
}

/// Where each chunk of a song of `samples` starts, with `overlap` chunks
/// covering each sample, and how much the song is padded by reflection on
/// each side first: chunks whose start is past the song hold only padding,
/// and a song of 8 s or less is not padded.
fn chunk_starts(samples: usize, overlap: usize, extend: bool) -> (Vec<usize>, usize) {
    let hop = CHUNK_LENGTH / overlap;
    let margin = CHUNK_LENGTH - hop;
    let padding = if extend && samples > 2 * margin {
        margin
    } else {
        0
    };
    let starts = if extend {
        (0..padding + samples).step_by(hop).collect()
    } else {
        let last = samples.saturating_sub(CHUNK_LENGTH);
        let mut s: Vec<usize> = (0..last).step_by(hop).collect();
        s.push(last);
        s
    };
    (starts, padding)
}

/// A chunk's weights: it fades in and out over 0.8 s, except at the
/// ends of the song.
fn window(length: usize, overlap: usize, first: bool, last: bool) -> Vec<f32> {
    let fade = if overlap > 1 { CHUNK_LENGTH / 10 } else { 0 };
    let mut w = vec![1.0f32; length];
    if fade > 0 {
        if !first {
            let ramp = layers::linspace(0.0, 1.0, fade);
            for (v, r) in w.iter_mut().zip(ramp) {
                *v = r;
            }
        }
        if !last {
            let ramp = layers::linspace(1.0, 0.0, fade);
            let at = length - fade;
            for (i, r) in ramp.into_iter().enumerate() {
                w[at + i] = r;
            }
        }
    }
    w
}

/// `F.pad(x, (pad, pad), mode="reflect")`.
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    if pad == 0 {
        return x.to_vec();
    }
    let n = x.len() as isize;
    (-(pad as isize)..n + pad as isize)
        .map(|i| {
            let j = if i < 0 {
                -i
            } else if i >= n {
                2 * (n - 1) - i
            } else {
                i
            };
            x[j as usize]
        })
        .collect()
}

/// Pads `x` at the end to `len`, by reflection or with zeros.
fn pad_to(x: &[f32], len: usize, reflect: bool) -> Vec<f32> {
    let n = x.len();
    let mut out = x.to_vec();
    if n >= len {
        return out;
    }
    if reflect {
        out.extend((0..len - n).map(|k| x[n - 2 - k]));
    } else {
        out.resize(len, 0.0);
    }
    out
}
