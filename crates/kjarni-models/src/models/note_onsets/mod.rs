//! When notes start, on piano or guitar: the onset half of the network in
//! "High-resolution Piano Transcription with Pedals by Regressing Onset and
//! Offset Times" (Kong et al., 2020), for whole recordings and live.
//!
//! Audio is 16 kHz mono; each frame is 10 ms and has one value per piano key,
//! which rises to a peak where that key's note starts. Two convolutional
//! towers read a log-mel spectrogram, one for onsets and one for loudness,
//! each ending in a bidirectional GRU; a last bidirectional GRU reads both.
//!
//! Layer sizes come from the weights, under the names the original PyTorch
//! code gives them. The network's frame and offset towers do not affect
//! onsets and are not read if present. No weights are in Kjarni's registry:
//! load them from a file.

mod layers;
mod mel;

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use anyhow::{Result, ensure};
use kjarni_transformers::{linear_layer::LinearLayer, weights::ModelWeights};
use ndarray::{Array2, ArrayView2, Axis, Zip, s};

use layers::{BiGru, GruState, Tower, TowerState, norm, sigmoid};
use mel::LogMel;

/// The sample rate the model reads.
pub const SAMPLE_RATE: u32 = 16_000;
/// Samples per frame: 10 ms.
pub const HOP: usize = 160;
/// The MIDI number of the first key, A0.
pub const LOWEST_MIDI: u8 = 21;
/// Frames the convolutions look ahead, one for each of the eight.
pub const CONV_AHEAD: usize = 8;

/// Frames the convolutions take at once on a whole recording.
const CHUNK: usize = 16;

/// The onset network, loaded.
pub struct NoteOnsets {
    mel: LogMel,
    /// Batch normalisation over the mel bins, folded into a scale and shift.
    mel_scale: Vec<f32>,
    mel_shift: Vec<f32>,
    onset: Tower,
    velocity: Tower,
    gru: BiGru,
    out: LinearLayer,
    keys: usize,
}

impl NoteOnsets {
    /// Loads the model from a `.safetensors` file, or a folder holding
    /// `model.safetensors`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        if path.is_file() {
            return Self::from_bytes(&std::fs::read(path)?);
        }
        Self::from_weights(&ModelWeights::new(path)?)
    }

    /// Loads the model from safetensors in memory, as a page fetches it.
    pub fn from_bytes(safetensors: &[u8]) -> Result<Self> {
        Self::from_weights(&ModelWeights::from_safetensors_bytes(safetensors, "{}")?)
    }

    pub fn from_weights(weights: &ModelWeights) -> Result<Self> {
        let mel = LogMel::new(weights.get_array2("logmel_extractor.melW")?)?;
        let (mel_scale, mel_shift) = norm(weights, "bn0", mel.bins(), layers::EPS_2D)?;
        let onset = Tower::load(weights, "reg_onset_model", mel.bins())?;
        let velocity = Tower::load(weights, "velocity_model", mel.bins())?;
        let gru = BiGru::load(weights, "reg_onset_gru", 0)?;
        let out = layers::linear(weights, "reg_onset_fc")?;
        let keys = onset.keys();
        ensure!(
            velocity.keys() == keys && gru.inputs() == 2 * keys,
            "the towers give {keys} and {} keys, but reg_onset_gru reads {} values",
            velocity.keys(),
            gru.inputs()
        );
        let shape = weights.get_array2("reg_onset_fc.weight")?.dim();
        ensure!(
            shape == (keys, 2 * gru.hidden()),
            "reg_onset_fc.weight is {shape:?}, expected {:?}",
            (keys, 2 * gru.hidden())
        );
        Ok(Self {
            mel,
            mel_scale,
            mel_shift,
            onset,
            velocity,
            gru,
            out,
            keys,
        })
    }

    /// Values per frame: 88 for a piano's keys.
    pub fn keys(&self) -> usize {
        self.keys
    }

    /// The onsets in a whole recording of 16 kHz mono audio,
    /// `[samples / 160 + 1, keys]`; frame `i` is centred `i * 160` samples in.
    pub fn onsets(&self, audio: &[f32]) -> Result<Array2<f32>> {
        let half = self.mel.window() / 2;
        ensure!(
            audio.len() > half,
            "a recording needs more than {half} samples, not {}",
            audio.len()
        );
        // Mirrored at both ends without repeating the edge, as torch does.
        let n = audio.len();
        let mut padded = Vec::with_capacity(n + 2 * half);
        padded.extend((1..=half).rev().map(|i| audio[i]));
        padded.extend_from_slice(audio);
        padded.extend((0..half).map(|i| audio[n - 2 - i]));

        let frames = n / HOP + 1;
        let (mut so, mut sv) = (TowerState::default(), TowerState::default());
        let (mut fo, mut fv) = (Vec::new(), Vec::new());
        for start in (0..frames).step_by(CHUNK) {
            let count = CHUNK.min(frames - start);
            let mel = self.log_mel(&padded[start * HOP..], count);
            let last = start + count == frames;
            fo.extend(self.onset.features(&mut so, &mel, last));
            fv.extend(self.velocity.features(&mut sv, &mel, last));
        }
        let fo = Array2::from_shape_vec((frames, self.onset.width()), fo)?;
        let fv = Array2::from_shape_vec((frames, self.velocity.width()), fv)?;
        Ok(self.heads(&mut HeadState::default(), fo.view(), fv.view(), frames))
    }

    /// `frames` rows of normalised log-mel, the first window at `audio[0]`.
    fn log_mel(&self, audio: &[f32], frames: usize) -> Vec<f32> {
        let bins = self.mel.bins();
        let mut out = vec![0.0f32; frames * bins];
        for (i, row) in out.chunks_exact_mut(bins).enumerate() {
            self.mel.frame(&audio[i * HOP..], row);
            for ((v, a), b) in row.iter_mut().zip(&self.mel_scale).zip(&self.mel_shift) {
                *v = *v * a + b;
            }
        }
        out
    }

    /// The recurrent layers over both towers' features. Memory running
    /// forwards continues from `state` and is left as it was after `keep`
    /// frames; the backward pass starts afresh at the last frame given.
    /// Returns the first `keep` frames.
    fn heads(
        &self,
        state: &mut HeadState,
        onset: ArrayView2<f32>,
        velocity: ArrayView2<f32>,
        keep: usize,
    ) -> Array2<f32> {
        let onset = self.onset.head(&mut state.onset, onset, keep);
        let velocity = self.velocity.head(&mut state.velocity, velocity, keep);
        // Each key's onset, then each key's loudness weighted by it.
        let mut both = Array2::zeros((onset.nrows(), 2 * self.keys));
        both.slice_mut(s![.., ..self.keys]).assign(&onset);
        Zip::from(both.slice_mut(s![.., self.keys..]))
            .and(&onset)
            .and(&velocity)
            .for_each(|b, o, v| *b = o.sqrt() * v);
        let hidden = self
            .gru
            .forward(&mut state.last, self.gru.project(both.view()).view(), keep);
        let mut out = self.out.matmul(&hidden.slice(s![..keep, ..]));
        out.mapv_inplace(sigmoid);
        out
    }
}

/// What the recurrent layers carry from one step to the next.
#[derive(Default)]
struct HeadState {
    onset: Vec<GruState>,
    velocity: Vec<GruState>,
    last: GruState,
}

/// Live input: push audio as it arrives and get frames as they are ready.
///
/// Every convolution runs once per frame, and memory running forwards is kept
/// for the whole stream, so the work per second does not grow. The backward
/// memory hears only `ahead` frames past each step of `step` frames, so
/// values differ slightly from [`NoteOnsets::onsets`], less the larger
/// `ahead` is. A step is ready [`OnsetStream::delay`] samples after its last
/// frame. The stream starts after silence, and [`OnsetStream::finish`] ends it
/// with silence and returns the frames still waiting.
pub struct OnsetStream {
    step: usize,
    ahead: usize,
    /// Samples from the next frame's window on.
    audio: Vec<f32>,
    onset: TowerState,
    velocity: TowerState,
    /// Features no step has returned yet, `[frames, width]`.
    onset_features: Vec<f32>,
    velocity_features: Vec<f32>,
    heads: HeadState,
    returned: usize,
    /// Samples pushed since the stream started.
    heard: usize,
}

/// The default step: 40 ms.
pub const DEFAULT_STEP: usize = 4;
/// The default frames heard past a step. Scores on guitar recordings are then
/// those of a two-second window heard 100 ms ahead.
pub const DEFAULT_AHEAD: usize = 6;

impl OnsetStream {
    /// A stream with [`DEFAULT_STEP`] and [`DEFAULT_AHEAD`].
    pub fn new(model: &NoteOnsets) -> Self {
        Self::with_ahead(model, DEFAULT_STEP, DEFAULT_AHEAD)
    }

    /// A stream returning `step` frames at a time (at least one), each step
    /// having heard `ahead` frames after it besides what the convolutions do.
    pub fn with_ahead(model: &NoteOnsets, step: usize, ahead: usize) -> Self {
        Self {
            step: step.max(1),
            ahead,
            audio: vec![0.0; model.mel.window() / 2],
            onset: TowerState::default(),
            velocity: TowerState::default(),
            onset_features: Vec::new(),
            velocity_features: Vec::new(),
            heads: HeadState::default(),
            returned: 0,
            heard: 0,
        }
    }

    /// Samples from the centre of a step's last frame until the step is
    /// ready: 3,264 (204 ms) by default.
    pub fn delay(&self, model: &NoteOnsets) -> usize {
        model.mel.window() / 2 + (CONV_AHEAD + self.ahead) * HOP
    }

    /// The index of the next frame [`push`](Self::push) returns; frame `i` is
    /// centred `i * 160` samples into the stream.
    pub fn frames(&self) -> usize {
        self.returned
    }

    /// Adds 16 kHz mono samples and returns the frames now ready,
    /// `[frames, keys]`, from [`frames`](Self::frames) on, or `None` if none
    /// are. The values do not depend on how the audio is divided into pushes.
    pub fn push(&mut self, model: &NoteOnsets, samples: &[f32]) -> Option<Array2<f32>> {
        self.audio.extend_from_slice(samples);
        self.heard += samples.len();
        self.read(model);
        self.steps(model, false)
    }

    /// Ends the stream as if silence followed and returns every frame not yet
    /// returned, `[frames, keys]`, or `None` if there are none. The last steps
    /// hear what is left instead of `ahead` frames. Pushed audio of `n`
    /// samples gives `n / 160 + 1` frames in all, as many as
    /// [`NoteOnsets::onsets`] gives. The stream then starts again at frame 0.
    pub fn finish(&mut self, model: &NoteOnsets) -> Option<Array2<f32>> {
        let out = if self.heard == 0 {
            None
        } else {
            self.audio
                .resize(self.audio.len() + model.mel.window() / 2, 0.0);
            self.read(model);
            self.add_features(model, &[], true);
            self.steps(model, true)
        };
        *self = Self::with_ahead(model, self.step, self.ahead);
        out
    }

    /// Features for every frame whose window has arrived, [`CHUNK`] frames
    /// at a time.
    fn read(&mut self, model: &NoteOnsets) {
        while let Some(spare) = self.audio.len().checked_sub(model.mel.window()) {
            let count = (spare / HOP + 1).min(CHUNK);
            let mel = model.log_mel(&self.audio, count);
            self.audio.drain(..count * HOP);
            self.add_features(model, &mel, false);
        }
    }

    /// `last`: silence follows, so the convolutions give their last frames.
    fn add_features(&mut self, model: &NoteOnsets, mel: &[f32], last: bool) {
        self.onset_features
            .extend(model.onset.features(&mut self.onset, mel, last));
        self.velocity_features
            .extend(model.velocity.features(&mut self.velocity, mel, last));
    }

    /// Runs every step that has heard `ahead` frames past it, or, at the end,
    /// every step left with what remains.
    fn steps(&mut self, model: &NoteOnsets, end: bool) -> Option<Array2<f32>> {
        let (wo, wv) = (model.onset.width(), model.velocity.width());
        let mut out: Option<Array2<f32>> = None;
        loop {
            let rows = self.onset_features.len() / wo;
            if rows == 0 || (!end && rows < self.step + self.ahead) {
                return out;
            }
            let need = rows.min(self.step + self.ahead);
            let keep = rows.min(self.step);
            let view = |v, w| ArrayView2::from_shape((need, w), v).expect("whole rows");
            let ready = model.heads(
                &mut self.heads,
                view(&self.onset_features[..need * wo], wo),
                view(&self.velocity_features[..need * wv], wv),
                keep,
            );
            self.onset_features.drain(..keep * wo);
            self.velocity_features.drain(..keep * wv);
            self.returned += keep;
            match &mut out {
                None => out = Some(ready),
                Some(o) => o.append(Axis(0), ready.view()).expect("the same keys"),
            }
        }
    }
}
