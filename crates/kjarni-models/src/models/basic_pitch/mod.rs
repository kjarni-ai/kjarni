//! Basic Pitch (Spotify, ICASSP 2022, Apache-2.0): which notes are sounding in
//! 22,050 Hz mono audio, on piano, guitar, voice and other instruments, for
//! each note from A0 to C8 (the 88 piano keys), every 256 samples (about
//! 11.6 ms).
//!
//! The network reads a window of audio as a constant-Q transform (36 bins an
//! octave over 9 octaves), normalised to the window's own range, stacks it at
//! eight harmonic shifts, and runs three small convolution heads: a pitch
//! contour (264 bins, three a semitone), note activity and note onsets (88
//! keys each). Weights come from the original ONNX model, tensor for tensor.

pub mod notes;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, ensure};
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::models::registry::{
    ModelArchitecture, ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::tensor::CpuTensor;
use kjarni_transformers::weights::ModelWeights;
use ndarray::Array2;

/// The sample rate the model reads.
pub const SAMPLE_RATE: u32 = 22_050;
/// Samples between frames.
pub const HOP: usize = 256;
/// The window length the model was exported for.
pub const WINDOW_SAMPLES: usize = 43_844;
/// Frames in a [`WINDOW_SAMPLES`] window.
pub const FRAMES_PER_WINDOW: usize = 172;
/// Piano keys, from MIDI 21 (A0) to 108 (C8).
pub const KEYS: usize = 88;
/// The MIDI number of key 0.
pub const LOWEST_MIDI: u8 = 21;
/// Pitch contour bins, three a semitone.
pub const CONTOUR_BINS: usize = 264;
/// The shortest window: the lowest octave, at 1/256 of the rate, must be
/// longer than its 128-sample reflect padding.
pub const MIN_WINDOW_SAMPLES: usize = 129 * 256;

/// Frames two neighbouring windows of [`BasicPitch::recording`] share.
pub const OVERLAP_FRAMES: usize = 30;

/// How many frames back the heads look, at most: onset reads note one frame
/// either side, note reads the contour six, the contour reads the stack three.
pub const HEAD_CONTEXT: usize = 10;

const OCTAVES: usize = 9;
const BINS_PER_OCTAVE: usize = 36;
const CQT_BINS: usize = 309;
const KERNEL: usize = 256;
/// Bin shifts of the harmonic stack: half the pitch, then harmonics 1 to 7.
const HARMONIC_SHIFTS: [i32; 8] = [-36, 0, 36, 57, 72, 84, 93, 101];
/// Batch normalisation after the log CQT, folded into a scale and a shift.
const NORM_SCALE: f32 = 2.480_741;
const NORM_SHIFT: f32 = -0.876_918_3;

/// Tensor names in `model.safetensors`, the ONNX initializers' own.
mod names {
    pub const CQT_REAL: &str = "const_fold_opt__655";
    pub const CQT_IMAG: &str = "const_fold_opt__664";
    pub const LOWPASS: &str = "const_fold_opt__734";
    pub const CQT_SCALE: &str = "model_1/cq_t2010v2_1/Sqrt;model_1/cq_t2010v2_1/Sqrt";
    pub const ONSET_IN: &str = "const_fold_opt__707";
    pub const CONTOUR_1: &str = "const_fold_opt__727";
    pub const CONTOUR_2: &str = "const_fold_opt__710";
    pub const NOTE_1: &str = "const_fold_opt__738";
    pub const NOTE_2: &str = "const_fold_opt__702";
    pub const ONSET_OUT: &str = "const_fold_opt__680";
    pub const ONSET_IN_BIAS: &str = "model_1/re_lu_3/Relu;model_1/re_lu_3/Relu;model_1/batch_normalization_3/FusedBatchNormV3;model_1/batch_normalization_3/FusedBatchNormV3;model_1/conv2d_4/BiasAdd/ReadVariableOp;model_1/conv2d_4/BiasAdd/ReadVariableOp;model_1/conv2d_4/BiasAdd;model_1/conv2d_4/BiasAdd;model_1/conv2d_2/Conv2D;model_1/conv2d_2/Conv2D;model_1/conv2d_4/Conv2D;model_1/conv2d_4/Conv2D";
    pub const CONTOUR_1_BIAS: &str = "model_1/re_lu_1/Relu;model_1/re_lu_1/Relu;model_1/batch_normalization_2/FusedBatchNormV3;model_1/batch_normalization_2/FusedBatchNormV3;model_1/conv2d_1/BiasAdd/ReadVariableOp;model_1/conv2d_1/BiasAdd/ReadVariableOp;model_1/conv2d_1/BiasAdd;model_1/conv2d_1/BiasAdd;model_1/conv2d_1/Conv2D;model_1/conv2d_1/Conv2D";
    pub const CONTOUR_2_BIAS: &str = "model_1/contours-reduced/BiasAdd/ReadVariableOp;model_1/contours-reduced/BiasAdd/ReadVariableOp";
    pub const NOTE_1_BIAS: &str =
        "model_1/conv2d_2/BiasAdd/ReadVariableOp;model_1/conv2d_2/BiasAdd/ReadVariableOp";
    pub const NOTE_2_BIAS: &str =
        "model_1/conv2d_3/BiasAdd/ReadVariableOp;model_1/conv2d_3/BiasAdd/ReadVariableOp";
    pub const ONSET_OUT_BIAS: &str =
        "model_1/conv2d_5/BiasAdd/ReadVariableOp;model_1/conv2d_5/BiasAdd/ReadVariableOp";
}

/// What the model hears in a window, one row a frame.
#[derive(Debug, Clone)]
pub struct Pitches {
    /// `[frames, 264]`: pitch salience, three bins a semitone.
    pub contour: Array2<f32>,
    /// `[frames, 88]`: the probability each key is sounding.
    pub note: Array2<f32>,
    /// `[frames, 88]`: the probability each key starts sounding.
    pub onset: Array2<f32>,
}

/// A 2-D convolution over `[channels, time, frequency]`.
struct Conv2d {
    /// Row-major `[out, in, kt, kf]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_ch: usize,
    in_ch: usize,
    kt: usize,
    kf: usize,
    stride_f: usize,
    /// Time and frequency padding before and after.
    pad: (usize, usize, usize, usize),
}

impl Conv2d {
    fn load(
        weights: &ModelWeights,
        name: &str,
        bias: &str,
        stride_f: usize,
        pad: (usize, usize, usize, usize),
    ) -> Result<Self> {
        let (shape, weight) = tensor(weights, name)?;
        ensure!(
            shape.len() == 4,
            "{name} is {shape:?}, expected 4 dimensions"
        );
        let (_, bias) = tensor(weights, bias)?;
        ensure!(
            bias.len() == shape[0],
            "{name}'s bias has {} values",
            bias.len()
        );
        Ok(Self {
            weight,
            bias,
            out_ch: shape[0],
            in_ch: shape[1],
            kt: shape[2],
            kf: shape[3],
            stride_f,
            pad,
        })
    }

    /// `x` is `[in, t, f]`; returns `[out, t', f']` with `t'` and `f'`.
    fn forward(&self, x: &[f32], t: usize, f: usize) -> (Vec<f32>, usize, usize) {
        let (pt0, pf0, pt1, pf1) = self.pad;
        let (tp, fp) = (t + pt0 + pt1, f + pf0 + pf1);
        let mut xp = vec![0.0f32; self.in_ch * tp * fp];
        for c in 0..self.in_ch {
            for ti in 0..t {
                let src = &x[(c * t + ti) * f..][..f];
                xp[(c * tp + ti + pt0) * fp + pf0..][..f].copy_from_slice(src);
            }
        }
        let to = tp - self.kt + 1;
        let fo = (fp - self.kf) / self.stride_f + 1;
        let mut out = vec![0.0f32; self.out_ch * to * fo];
        // Strided convolutions read every `stride_f`-th column: split each
        // padded row into its phases once, so every tap reads contiguously.
        let s = self.stride_f;
        let phase_len = fp.div_ceil(s);
        let mut phases = vec![0.0f32; self.in_ch * tp * s * phase_len];
        for row in 0..self.in_ch * tp {
            for (j, &v) in xp[row * fp..][..fp].iter().enumerate() {
                phases[(row * s + j % s) * phase_len + j / s] = v;
            }
        }
        let mut acc = vec![0.0f32; fo];
        for o in 0..self.out_ch {
            for ti in 0..to {
                acc.fill(self.bias[o]);
                for c in 0..self.in_ch {
                    for a in 0..self.kt {
                        let row = (c * tp + ti + a) * s;
                        let taps = &self.weight[((o * self.in_ch + c) * self.kt + a) * self.kf..]
                            [..self.kf];
                        for (b, &w) in taps.iter().enumerate() {
                            let src = &phases[(row + b % s) * phase_len + b / s..][..fo];
                            for (d, &x) in acc.iter_mut().zip(src) {
                                *d += w * x;
                            }
                        }
                    }
                }
                out[(o * to + ti) * fo..][..fo].copy_from_slice(&acc);
            }
        }
        (out, to, fo)
    }
}

/// Basic Pitch, loaded.
pub struct BasicPitch {
    /// `[36, 256]` each: the CQT kernels of one octave (their bias is zero).
    cqt_real: Vec<f32>,
    cqt_imag: Vec<f32>,
    cqt_scale: Vec<f32>,
    lowpass: Vec<f32>,
    contour_1: Conv2d,
    contour_2: Conv2d,
    note_1: Conv2d,
    note_2: Conv2d,
    onset_in: Conv2d,
    onset_out: Conv2d,
}

fn tensor(weights: &ModelWeights, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    match weights.get_typed_tensor(name)? {
        CpuTensor::F32(a) => Ok((a.shape().to_vec(), a.iter().copied().collect())),
        _ => Err(anyhow!("{name} is not f32")),
    }
}

impl BasicPitch {
    /// Loads the model from a folder holding `model.safetensors`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        Self::from_weights(&ModelWeights::new(path)?)
    }

    /// Downloads the model on first use (kjarni-ai/basic-pitch, 155 KB) and
    /// loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(cache_dir: Option<PathBuf>, quiet: bool) -> Result<Self> {
        let model_type = ModelType::BasicPitch;
        debug_assert_eq!(model_type.architecture(), ModelArchitecture::BasicPitch);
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

    /// Loads the model from `model.safetensors` in memory, as a page fetches it.
    pub fn from_bytes(safetensors: &[u8]) -> Result<Self> {
        Self::from_weights(&ModelWeights::from_safetensors_bytes(safetensors, "{}")?)
    }

    pub fn from_weights(weights: &ModelWeights) -> Result<Self> {
        let (rs, cqt_real) = tensor(weights, names::CQT_REAL)?;
        let (is, cqt_imag) = tensor(weights, names::CQT_IMAG)?;
        ensure!(
            rs == [BINS_PER_OCTAVE, 1, 1, KERNEL] && is == rs,
            "the CQT kernels are {rs:?} and {is:?}, expected [36, 1, 1, 256]"
        );
        let (_, lowpass) = tensor(weights, names::LOWPASS)?;
        ensure!(
            lowpass.len() == KERNEL,
            "the low-pass kernel has {} taps",
            lowpass.len()
        );
        let (_, cqt_scale) = tensor(weights, names::CQT_SCALE)?;
        ensure!(
            cqt_scale.len() == CQT_BINS,
            "the CQT scale has {} bins",
            cqt_scale.len()
        );
        let conv = |w: &str, b: &str, stride_f, pad| Conv2d::load(weights, w, b, stride_f, pad);
        Ok(Self {
            cqt_real,
            cqt_imag,
            cqt_scale,
            lowpass,
            contour_1: conv(names::CONTOUR_1, names::CONTOUR_1_BIAS, 1, (1, 19, 1, 19))?,
            contour_2: conv(names::CONTOUR_2, names::CONTOUR_2_BIAS, 1, (2, 2, 2, 2))?,
            note_1: conv(names::NOTE_1, names::NOTE_1_BIAS, 3, (3, 2, 3, 2))?,
            note_2: conv(names::NOTE_2, names::NOTE_2_BIAS, 1, (3, 1, 3, 1))?,
            onset_in: conv(names::ONSET_IN, names::ONSET_IN_BIAS, 3, (2, 1, 2, 1))?,
            onset_out: conv(names::ONSET_OUT, names::ONSET_OUT_BIAS, 1, (1, 1, 1, 1))?,
        })
    }

    /// The pitches in one window of 22,050 Hz mono audio, at least
    /// [`MIN_WINDOW_SAMPLES`] long; [`WINDOW_SAMPLES`] gives 172 frames, as
    /// the model was exported.
    pub fn window(&self, audio: &[f32]) -> Result<Pitches> {
        let (stack, frames) = self.stack(audio)?;
        self.heads(&stack, frames, frames)
    }

    /// The pitches of a whole recording of 22,050 Hz mono audio, one frame
    /// every [`HOP`] samples, as basic-pitch's `run_inference` finds them:
    /// windows of [`WINDOW_SAMPLES`] that overlap by [`OVERLAP_FRAMES`], each
    /// with half the overlap cut from both ends, after as many zeros before
    /// the audio, and the last window padded with zeros.
    pub fn recording(&self, audio: &[f32]) -> Result<Pitches> {
        let half = OVERLAP_FRAMES / 2 * HOP;
        let hop = WINDOW_SAMPLES - OVERLAP_FRAMES * HOP;
        // As basic-pitch counts them, in floating point.
        let fps = (SAMPLE_RATE as usize / HOP) as f64;
        let frames = (audio.len() as f64 * (fps / SAMPLE_RATE as f64)).floor() as usize;
        let mut padded = vec![0.0f32; half];
        padded.extend_from_slice(audio);
        let keep = FRAMES_PER_WINDOW - OVERLAP_FRAMES;
        let mut contour = Array2::zeros((0, CONTOUR_BINS));
        let mut note = Array2::zeros((0, KEYS));
        let mut onset = Array2::zeros((0, KEYS));
        let mut window = vec![0.0f32; WINDOW_SAMPLES];
        let mut at = 0;
        while at < padded.len() && contour.nrows() < frames {
            let end = (at + WINDOW_SAMPLES).min(padded.len());
            window[..end - at].copy_from_slice(&padded[at..end]);
            window[end - at..].fill(0.0);
            let p = self.window(&window)?;
            let mid = ndarray::s![OVERLAP_FRAMES / 2..OVERLAP_FRAMES / 2 + keep, ..];
            contour.append(ndarray::Axis(0), p.contour.slice(mid))?;
            note.append(ndarray::Axis(0), p.note.slice(mid))?;
            onset.append(ndarray::Axis(0), p.onset.slice(mid))?;
            at += hop;
        }
        let rows = frames.min(contour.nrows());
        let top = ndarray::s![..rows, ..];
        Ok(Pitches {
            contour: contour.slice(top).to_owned(),
            note: note.slice(top).to_owned(),
            onset: onset.slice(top).to_owned(),
        })
    }

    /// The last `frames` frames of [`window`](Self::window), the same values,
    /// for listening live: the heads see only [`HEAD_CONTEXT`] frames back,
    /// so they run on those alone.
    pub fn tail(&self, audio: &[f32], frames: usize) -> Result<Pitches> {
        let (stack, total) = self.stack(audio)?;
        ensure!(
            frames <= total,
            "the window has {total} frames, not {frames}"
        );
        let rows = (frames + HEAD_CONTEXT).min(total);
        let mut recent = Vec::with_capacity(HARMONIC_SHIFTS.len() * rows * CONTOUR_BINS);
        for ch in 0..HARMONIC_SHIFTS.len() {
            recent.extend_from_slice(
                &stack[(ch * total + total - rows) * CONTOUR_BINS..][..rows * CONTOUR_BINS],
            );
        }
        self.heads(&recent, rows, frames)
    }

    /// The normalised CQT at each harmonic shift, `[8, frames, 264]`.
    fn stack(&self, audio: &[f32]) -> Result<(Vec<f32>, usize)> {
        ensure!(
            audio.len() >= MIN_WINDOW_SAMPLES,
            "a window needs at least {MIN_WINDOW_SAMPLES} samples, not {}",
            audio.len()
        );
        let (cqt, frames) = self.cqt(audio);
        Ok((harmonic_stack(&normalise(cqt), frames), frames))
    }

    /// The three heads on `rows` frames of the stack, keeping the last `keep`.
    fn heads(&self, stack: &[f32], rows: usize, keep: usize) -> Result<Pitches> {
        let (c, t, f) = self.contour_1.forward(stack, rows, CONTOUR_BINS);
        let (contour, t, f) = self.contour_2.forward(&relu(c), t, f);
        let contour = sigmoid(contour);
        let (n, t2, f2) = self.note_1.forward(&contour, t, f);
        let (note, t2, f2) = self.note_2.forward(&relu(n), t2, f2);
        let note = sigmoid(note);
        let (o, _, _) = self.onset_in.forward(stack, rows, CONTOUR_BINS);
        let mut both = note.clone();
        both.extend(relu(o));
        let (onset, _, _) = self.onset_out.forward(&both, t2, f2);
        let onset = sigmoid(onset);
        let last = |v: Vec<f32>, t: usize, f: usize| {
            Array2::from_shape_vec((keep, f), v[(t - keep) * f..].to_vec())
        };
        Ok(Pitches {
            contour: last(contour, t, f)?,
            note: last(note, t2, f2)?,
            onset: last(onset, t2, f2)?,
        })
    }

    /// The CQT magnitude, `[frames, 309]` row-major.
    fn cqt(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let mut signal = audio.to_vec();
        // Octave 0 (highest) first; each holds [frames][36] real and imaginary.
        let mut octaves: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::with_capacity(OCTAVES);
        for o in 0..OCTAVES {
            let stride = KERNEL >> o;
            let padded = reflect_pad(&signal, KERNEL / 2);
            let frames = (padded.len() - KERNEL) / stride + 1;
            let mut re = vec![0.0f32; frames * BINS_PER_OCTAVE];
            let mut im = vec![0.0f32; frames * BINS_PER_OCTAVE];
            for fr in 0..frames {
                let x = &padded[fr * stride..][..KERNEL];
                for k in 0..BINS_PER_OCTAVE {
                    re[fr * BINS_PER_OCTAVE + k] = dot(x, &self.cqt_real[k * KERNEL..][..KERNEL]);
                    im[fr * BINS_PER_OCTAVE + k] = dot(x, &self.cqt_imag[k * KERNEL..][..KERNEL]);
                }
            }
            octaves.push((re, im, frames));
            if o + 1 < OCTAVES {
                signal = self.halve(&signal);
            }
        }
        let frames = octaves.iter().map(|o| o.2).min().unwrap_or(0);
        let total = OCTAVES * BINS_PER_OCTAVE;
        let skip = total - CQT_BINS;
        let mut mag = vec![0.0f32; frames * CQT_BINS];
        for fr in 0..frames {
            // Lowest octave first, keeping the top 309 of 324 bins.
            for (j, (re, im, _)) in octaves.iter().rev().enumerate() {
                for k in 0..BINS_PER_OCTAVE {
                    let bin = j * BINS_PER_OCTAVE + k;
                    if bin < skip {
                        continue;
                    }
                    let b = bin - skip;
                    let s = self.cqt_scale[b];
                    let (r, i) = (
                        re[fr * BINS_PER_OCTAVE + k] * s,
                        im[fr * BINS_PER_OCTAVE + k] * s,
                    );
                    mag[fr * CQT_BINS + b] = (r * r + i * i).sqrt();
                }
            }
        }
        (mag, frames)
    }

    /// Low-pass filtered and halved: zero padding of 127, stride 2.
    fn halve(&self, x: &[f32]) -> Vec<f32> {
        let pad = KERNEL / 2 - 1;
        let mut p = vec![0.0f32; x.len() + 2 * pad];
        p[pad..pad + x.len()].copy_from_slice(x);
        let n = (p.len() - KERNEL) / 2 + 1;
        (0..n)
            .map(|i| dot(&p[2 * i..][..KERNEL], &self.lowpass))
            .collect()
    }
}

/// Live input: push audio as it arrives and get frames as they are ready.
///
/// A frame is ready `lag` frames after it completes, once the heads have
/// heard that much of what follows it; with no lag a note's onset is judged
/// before the audio that confirms it. Frame `i` is centred [`FRAME_CENTRE`]
/// samples after `i * HOP` into the stream, which starts after silence. Ready
/// frames come from the window of [`WINDOW_SAMPLES`] ending at the last whole
/// frame, as [`BasicPitch::tail`] gives them.
pub struct PitchStream {
    /// The last `WINDOW_SAMPLES + HOP` samples, zeros before the stream.
    audio: Vec<f32>,
    /// Samples since the last whole frame.
    pending: usize,
    /// Frames completed so far.
    completed: usize,
    /// Frames returned so far.
    returned: usize,
    lag: usize,
}

/// Where a frame is centred, in samples after `frame * HOP`: the last frame
/// of a window lies 68 samples before the window's end.
pub const FRAME_CENTRE: usize = HOP - (WINDOW_SAMPLES - (FRAMES_PER_WINDOW - 1) * HOP);

/// The default lag, in frames: enough for the onset head's context.
pub const DEFAULT_LAG: usize = HEAD_CONTEXT;

impl Default for PitchStream {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchStream {
    /// A stream with [`DEFAULT_LAG`].
    pub fn new() -> Self {
        Self::with_lag(DEFAULT_LAG)
    }

    /// A stream returning each frame `lag` frames (of [`HOP`] samples) after
    /// it completes; at most `FRAMES_PER_WINDOW - 1`.
    pub fn with_lag(lag: usize) -> Self {
        Self {
            audio: vec![0.0; WINDOW_SAMPLES + HOP],
            pending: 0,
            completed: 0,
            returned: 0,
            lag: lag.min(FRAMES_PER_WINDOW - 1),
        }
    }

    /// Adds 22,050 Hz mono samples and returns the frames now ready, from
    /// [`frames`](Self::frames) on, or `None` if none are. Frames too old to
    /// be in the window any more are skipped.
    pub fn push(&mut self, model: &BasicPitch, samples: &[f32]) -> Result<Option<Pitches>> {
        let cap = self.audio.len();
        let take = samples.len().min(cap);
        self.audio.drain(..take);
        self.audio
            .extend_from_slice(&samples[samples.len() - take..]);
        self.pending += samples.len();
        self.completed += self.pending / HOP;
        self.pending %= HOP;
        let ready = self.completed.saturating_sub(self.lag);
        // The oldest frame the window still holds.
        let oldest = self.completed.saturating_sub(FRAMES_PER_WINDOW);
        self.returned = self.returned.max(oldest);
        if ready <= self.returned {
            return Ok(None);
        }
        let new = ready - self.returned;
        let end = cap - self.pending;
        let p = model.tail(&self.audio[end - WINDOW_SAMPLES..end], new + self.lag)?;
        self.returned = ready;
        let first = |a: Array2<f32>| a.slice_move(ndarray::s![..new, ..]);
        Ok(Some(Pitches {
            contour: first(p.contour),
            note: first(p.note),
            onset: first(p.onset),
        }))
    }

    /// The index of the next frame [`push`](Self::push) returns.
    pub fn frames(&self) -> usize {
        self.returned
    }
}

/// 10·log10(power), shifted to start at 0, divided by its maximum, then the
/// folded batch normalisation.
fn normalise(mag: Vec<f32>) -> Vec<f32> {
    let mut db: Vec<f32> = mag
        .into_iter()
        .map(|m| 10.0 * (m * m + 1e-10).log10())
        .collect();
    let min = db.iter().copied().fold(f32::INFINITY, f32::min);
    db.iter_mut().for_each(|v| *v -= min);
    let max = db.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    db.iter_mut().for_each(|v| {
        let n = if max == 0.0 { 0.0 } else { *v / max };
        *v = n * NORM_SCALE + NORM_SHIFT;
    });
    db
}

/// `[8, frames, 264]`: the CQT shifted by each harmonic, zero-filled.
fn harmonic_stack(h: &[f32], frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; HARMONIC_SHIFTS.len() * frames * CONTOUR_BINS];
    for (ch, &s) in HARMONIC_SHIFTS.iter().enumerate() {
        for fr in 0..frames {
            let row = &h[fr * CQT_BINS..][..CQT_BINS];
            let dst = &mut out[(ch * frames + fr) * CONTOUR_BINS..][..CONTOUR_BINS];
            for (b, d) in dst.iter_mut().enumerate() {
                let src = b as i32 + s;
                if (0..CQT_BINS as i32).contains(&src) {
                    *d = row[src as usize];
                }
            }
        }
    }
    out
}

/// Pads by mirroring without repeating the edge, as numpy's and ONNX's
/// `reflect` do.
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    out.extend((1..=pad).rev().map(|i| x[i]));
    out.extend_from_slice(x);
    out.extend((0..pad).map(|i| x[n - 2 - i]));
    out
}

fn relu(mut v: Vec<f32>) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x = x.max(0.0));
    v
}

fn sigmoid(mut v: Vec<f32>) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x = 1.0 / (1.0 + (-*x).exp()));
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}
