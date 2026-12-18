//! Silero VAD (`snakers4/silero-vad`, MIT): the probability that someone is
//! speaking, for each 32 ms of 16 kHz mono audio.
//!
//! Each step reads 512 new samples and the 64 before them, and carries an LSTM
//! state to the next, so a stream is processed as it arrives. The network is
//! a fixed STFT written as a convolution, four small convolutions and one
//! LSTM cell: about 0.7 M multiply-adds a step, run here as plain loops on
//! one thread.

mod segments;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::models::registry::{
    ModelArchitecture, ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array3};

pub use segments::{SpeechSegment, VadOptions, speech_segments};

/// The sample rate the model reads.
pub const SAMPLE_RATE: u32 = 16_000;
/// New samples per step: 32 ms.
pub const FRAME_SAMPLES: usize = 512;
/// Samples before each step's frame that the step also reads.
const CONTEXT: usize = 64;
const HIDDEN: usize = 128;
/// STFT bins: `n_fft / 2 + 1` for an `n_fft` of 256.
const BINS: usize = 129;

struct Conv {
    /// `[out, in, kernel]`, row-major.
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl Conv {
    fn new(weight: Array3<f32>, bias: Array1<f32>, stride: usize, padding: usize) -> Self {
        let (out_ch, in_ch, kernel) = weight.dim();
        Self {
            weight: flat(weight),
            bias: bias.to_vec(),
            out_ch,
            in_ch,
            kernel,
            stride,
            padding,
        }
    }

    /// `input` is `[in, len]`, row-major; returns `[out, len']` with ReLU.
    fn forward_relu(&self, input: &[f32], len: usize) -> (Vec<f32>, usize) {
        let (k, p) = (self.kernel, self.padding);
        let plen = len + 2 * p;
        let mut padded = vec![0f32; self.in_ch * plen];
        for i in 0..self.in_ch {
            padded[i * plen + p..i * plen + p + len]
                .copy_from_slice(&input[i * len..(i + 1) * len]);
        }
        let out_len = (plen - k) / self.stride + 1;
        // Each output time's window, laid out like a weight row: `[in, kernel]`.
        let row = self.in_ch * k;
        let mut cols = vec![0f32; out_len * row];
        for t in 0..out_len {
            let base = t * self.stride;
            for i in 0..self.in_ch {
                cols[t * row + i * k..t * row + (i + 1) * k]
                    .copy_from_slice(&padded[i * plen + base..i * plen + base + k]);
            }
        }
        let mut out = vec![0f32; self.out_ch * out_len];
        for o in 0..self.out_ch {
            let w = &self.weight[o * row..(o + 1) * row];
            for t in 0..out_len {
                let acc = self.bias[o] + dot(w, &cols[t * row..(t + 1) * row]);
                out[o * out_len + t] = acc.max(0.0);
            }
        }
        (out, out_len)
    }
}

/// Silero VAD's weights.
pub struct SileroVad {
    /// `[2 * BINS, 256]`, row-major: the real then the imaginary STFT basis.
    stft: Vec<f32>,
    convs: [Conv; 4],
    /// `[4 * HIDDEN, HIDDEN]`, row-major, gates in the order input, forget,
    /// cell, output.
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    /// `bias_ih + bias_hh`
    b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
}

/// What a stream carries from one step to the next.
#[derive(Clone)]
pub struct VadState {
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
    context: [f32; CONTEXT],
}

impl Default for VadState {
    fn default() -> Self {
        Self {
            h: [0.0; HIDDEN],
            c: [0.0; HIDDEN],
            context: [0.0; CONTEXT],
        }
    }
}

impl SileroVad {
    /// Loads `model.safetensors` from a folder, or a `.safetensors` file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        Self::from_weights(&ModelWeights::new(path)?)
    }

    pub fn from_weights(weights: &ModelWeights) -> Result<Self> {
        let stft3 = weights.get_array3("stft_conv.weight")?;
        ensure!(
            stft3.dim() == (2 * BINS, 1, 256),
            "stft_conv.weight is {:?}, expected [258, 1, 256]",
            stft3.dim()
        );
        let stft = flat(stft3);
        let conv = |name: &str, stride: usize| -> Result<Conv> {
            Ok(Conv::new(
                weights.get_array3(&format!("{name}.weight"))?,
                weights.get_array1(&format!("{name}.bias"))?,
                stride,
                1,
            ))
        };
        let convs = [
            conv("conv1", 1)?,
            conv("conv2", 2)?,
            conv("conv3", 2)?,
            conv("conv4", 1)?,
        ];
        let w_ih = weights.get_array2("lstm_cell.weight_ih")?;
        let w_hh = weights.get_array2("lstm_cell.weight_hh")?;
        ensure!(
            w_ih.dim() == (4 * HIDDEN, HIDDEN) && w_hh.dim() == (4 * HIDDEN, HIDDEN),
            "the LSTM weights are {:?} and {:?}, expected [512, 128]",
            w_ih.dim(),
            w_hh.dim()
        );
        let b =
            weights.get_array1("lstm_cell.bias_ih")? + weights.get_array1("lstm_cell.bias_hh")?;
        let out_w = weights
            .get_array3("final_conv.weight")?
            .into_shape_with_order(HIDDEN)?;
        let out_b = weights.get_array1("final_conv.bias")?[0];
        Ok(Self {
            stft,
            convs,
            w_ih: flat(w_ih),
            w_hh: flat(w_hh),
            b: b.to_vec(),
            out_w: flat(out_w),
            out_b,
        })
    }

    /// Downloads Silero VAD into the cache if it is not there yet, then loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(cache_dir: Option<PathBuf>, quiet: bool) -> Result<Self> {
        let model_type = ModelType::SileroVad;
        debug_assert_eq!(model_type.architecture(), ModelArchitecture::SileroVad);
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

    /// The probability of speech in `frame`, 512 samples of 16 kHz audio,
    /// following the frames `state` has seen.
    pub fn step(&self, state: &mut VadState, frame: &[f32]) -> f32 {
        assert_eq!(
            frame.len(),
            FRAME_SAMPLES,
            "a step reads {FRAME_SAMPLES} samples"
        );
        // The 64 samples before the frame, the frame, then 64 reflected.
        let mut x = [0f32; CONTEXT + FRAME_SAMPLES + CONTEXT];
        x[..CONTEXT].copy_from_slice(&state.context);
        x[CONTEXT..CONTEXT + FRAME_SAMPLES].copy_from_slice(frame);
        let n = CONTEXT + FRAME_SAMPLES;
        for j in 0..CONTEXT {
            x[n + j] = x[n - 2 - j];
        }
        state
            .context
            .copy_from_slice(&frame[FRAME_SAMPLES - CONTEXT..]);

        // STFT magnitudes: 4 windows of 256 at a hop of 128.
        let windows = (x.len() - 256) / 128 + 1;
        let mut y = vec![0f32; BINS * windows];
        for t in 0..windows {
            let w = &x[t * 128..t * 128 + 256];
            for f in 0..BINS {
                let re = dot(&self.stft[f * 256..(f + 1) * 256], w);
                let im = dot(&self.stft[(BINS + f) * 256..(BINS + f + 1) * 256], w);
                y[f * windows + t] = (re * re + im * im).sqrt();
            }
        }
        let mut len = windows;
        for conv in &self.convs {
            (y, len) = conv.forward_relu(&y, len);
        }
        debug_assert_eq!((y.len(), len), (HIDDEN, 1));

        let mut gates = self.b.clone();
        for (g, gate) in gates.iter_mut().enumerate() {
            let row = g * HIDDEN..(g + 1) * HIDDEN;
            *gate += dot(&self.w_ih[row.clone()], &y) + dot(&self.w_hh[row], &state.h);
        }
        for k in 0..HIDDEN {
            let i = sigmoid(gates[k]);
            let f = sigmoid(gates[HIDDEN + k]);
            let g = gates[2 * HIDDEN + k].tanh();
            let o = sigmoid(gates[3 * HIDDEN + k]);
            state.c[k] = f * state.c[k] + i * g;
            state.h[k] = o * state.c[k].tanh();
        }
        let logit: f32 = self.out_b
            + self
                .out_w
                .iter()
                .zip(&state.h)
                .map(|(w, h)| w * h.max(0.0))
                .sum::<f32>();
        sigmoid(logit)
    }

    /// One probability of speech per 512 samples of 16 kHz mono audio; the
    /// last frame is padded with silence.
    pub fn probabilities(&self, audio: &[f32]) -> Vec<f32> {
        let mut state = VadState::default();
        let mut frame = [0f32; FRAME_SAMPLES];
        audio
            .chunks(FRAME_SAMPLES)
            .map(|chunk| {
                frame[..chunk.len()].copy_from_slice(chunk);
                frame[chunk.len()..].fill(0.0);
                self.step(&mut state, &frame)
            })
            .collect()
    }

    /// The stretches of 16 kHz mono `audio` where someone speaks.
    pub fn speech_segments(&self, audio: &[f32], options: &VadOptions) -> Vec<SpeechSegment> {
        speech_segments(&self.probabilities(audio), audio.len(), options)
    }
}

/// The elements of `a` in row-major order.
fn flat<D: ndarray::Dimension>(a: ndarray::Array<f32, D>) -> Vec<f32> {
    a.as_standard_layout().iter().copied().collect()
}

/// Eight running sums, so the compiler can keep them in one vector register.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let (ac, ar) = a.split_at(a.len() / 8 * 8);
    let (bc, br) = b.split_at(ac.len());
    for (x, y) in ac.chunks_exact(8).zip(bc.chunks_exact(8)) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

/// Silero VAD over a stream: samples go in as they arrive, in any amounts,
/// and one probability comes out per 512.
#[derive(Clone, Default)]
pub struct VadStream {
    state: VadState,
    pending: Vec<f32>,
    frames: usize,
}

impl VadStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// The probabilities of the frames `samples` completes.
    pub fn push(&mut self, vad: &SileroVad, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        let mut rest = samples;
        while !rest.is_empty() {
            let take = (FRAME_SAMPLES - self.pending.len()).min(rest.len());
            self.pending.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pending.len() == FRAME_SAMPLES {
                out.push(vad.step(&mut self.state, &self.pending));
                self.pending.clear();
                self.frames += 1;
            }
        }
        out
    }

    /// The last, partial frame's probability, padded with silence, if
    /// samples are waiting.
    pub fn finish(&mut self, vad: &SileroVad) -> Option<f32> {
        if self.pending.is_empty() {
            return None;
        }
        self.pending.resize(FRAME_SAMPLES, 0.0);
        let p = vad.step(&mut self.state, &self.pending);
        self.pending.clear();
        self.frames += 1;
        Some(p)
    }

    /// Frames scored so far.
    pub fn frames(&self) -> usize {
        self.frames
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
