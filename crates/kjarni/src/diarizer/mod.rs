//! Who speaks when in a recording, without a transcript.
//!
//! ```ignore
//! use kjarni::diarizer::Diarizer;
//!
//! let diarizer = Diarizer::builder().max_speakers(2).build().await?;
//! for turn in diarizer.diarize_file("meeting.wav")?.turns {
//!     println!("{:.2} - {:.2}  Speaker {}", turn.start, turn.end, turn.speaker + 1);
//! }
//! ```
//!
//! The model is Nemotron 3 Diarization, the one
//! [`TranscriberBuilder::speakers`](crate::transcriber::TranscriberBuilder::speakers)
//! uses. It tells up to 8 voices apart; [`DiarizerBuilder::num_speakers`]
//! splits voices past that. Each speaker's voice comes back too, to recognise
//! them in another recording.

use std::fmt::Write as _;
use std::path::Path;

use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use ndarray::Array2;

pub use crate::transcriber::Diarizer;
use crate::transcriber::speakers::{ACTIVE, keep_speakers};
use crate::transcriber::{
    DIARIZER_SAMPLE_RATE, TranscriberError, TranscriberResult, failed_or_cancelled,
    resample_linear, validate_audio_path,
};
use crate::transcriber::{KnownVoice, SpeakerVoice};

#[cfg(test)]
mod tests;

/// One stretch of speech by one speaker. Two speakers' turns overlap where
/// they talk at once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerTurn {
    /// Seconds from the start of the recording.
    pub start: f32,
    pub end: f32,
    /// Speakers are numbered from 0 in the order they are first heard.
    pub speaker: usize,
}

/// Who speaks when in a recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Diarization {
    /// Sorted by start time, then speaker.
    pub turns: Vec<SpeakerTurn>,
    /// How many speakers are heard.
    pub speakers: usize,
    /// The recording's length in seconds.
    pub duration_secs: f32,
    /// Each speaker's voice, for those heard alone for at least a second:
    /// compare them across recordings with
    /// [`voice_similarity`](crate::transcriber::voice_similarity).
    pub voices: Vec<SpeakerVoice>,
}

impl Diarization {
    /// The turns as RTTM, the format NIST's scoring tools, pyannote and
    /// DIHARD read: one `SPEAKER` line a turn, `file_id` naming the
    /// recording, speakers as `speaker_1`, `speaker_2` and so on.
    pub fn to_rttm(&self, file_id: &str) -> String {
        // RTTM fields are separated by spaces, so a file id cannot hold one.
        let file_id: String = file_id
            .chars()
            .map(|c| if c.is_whitespace() { '_' } else { c })
            .collect();
        let mut out = String::new();
        for t in &self.turns {
            let _ = writeln!(
                out,
                "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> speaker_{} <NA> <NA>",
                t.start,
                t.end - t.start,
                t.speaker + 1
            );
        }
        out
    }
}

/// Builds a [`Diarizer`].
#[derive(Clone, Default)]
pub struct DiarizerBuilder {
    max_speakers: Option<usize>,
    num_speakers: Option<usize>,
    known_voices: Vec<KnownVoice>,
    quiet: bool,
    gpu: bool,
    context: Option<std::sync::Arc<kjarni_transformers::WgpuContext>>,
}

impl std::fmt::Debug for DiarizerBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiarizerBuilder")
            .field("max_speakers", &self.max_speakers)
            .field("num_speakers", &self.num_speakers)
            .field("known_voices", &self.known_voices)
            .field("quiet", &self.quiet)
            .field("gpu", &(self.gpu || self.context.is_some()))
            .finish()
    }
}

impl DiarizerBuilder {
    /// Names at most `n` speakers, the ones heard longest. Speech the model
    /// gives to anyone else goes to whichever kept speaker is heard nearest
    /// it in time.
    pub fn max_speakers(mut self, n: usize) -> Self {
        self.max_speakers = Some(n);
        self
    }

    /// Exactly `n` speakers, for a recording known to have that many: with
    /// too many voices heard, the `n` heard longest are kept as
    /// [`max_speakers`](Self::max_speakers) does; with too few, voices are
    /// told apart by their sound and split, past the model's 8 too. Not with
    /// `max_speakers`.
    pub fn num_speakers(mut self, n: usize) -> Self {
        self.num_speakers = Some(n);
        self
    }

    /// Voices to recognise: a speaker whose voice matches one gets its name in
    /// [`SpeakerVoice::name`], as
    /// [`TranscriberBuilder::known_voices`](crate::transcriber::TranscriberBuilder::known_voices)
    /// does.
    pub fn known_voices(mut self, voices: Vec<KnownVoice>) -> Self {
        self.known_voices = voices;
        self
    }

    /// No download progress on stderr.
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// Runs Nemotron's transformer on the GPU, with the same speaker
    /// probabilities as on the CPU. The voice model stays on the CPU.
    pub fn gpu(mut self) -> Self {
        self.gpu = true;
        self
    }

    /// Runs on the GPU of an existing context, shared with other models.
    pub fn with_context(mut self, ctx: std::sync::Arc<kjarni_transformers::WgpuContext>) -> Self {
        self.context = Some(ctx);
        self
    }

    /// Loads the model, downloading it on first use.
    pub async fn build(self) -> TranscriberResult<Diarizer> {
        if self.max_speakers == Some(0) {
            return Err(TranscriberError::InvalidConfig(
                "max_speakers must be at least 1".into(),
            ));
        }
        crate::transcriber::validation::validate_num_speakers(
            true,
            self.max_speakers,
            self.num_speakers,
        )?;
        crate::transcriber::validation::validate_known_voices(&self.known_voices)?;
        let context = match self.context {
            Some(ctx) => Some(ctx),
            None if self.gpu => Some(
                kjarni_transformers::WgpuContext::new()
                    .await
                    .map_err(|_| TranscriberError::GpuUnavailable)?,
            ),
            None => None,
        };
        let mut diarizer = Diarizer::load_on(self.quiet, context).await?;
        diarizer.max_speakers = self.max_speakers;
        diarizer.num_speakers = self.num_speakers;
        diarizer.known_voices = std::sync::Arc::new(self.known_voices);
        Ok(diarizer)
    }
}

impl Diarizer {
    /// A builder for a diarizer of its own.
    pub fn builder() -> DiarizerBuilder {
        DiarizerBuilder::default()
    }

    /// The most speakers it names, if limited.
    pub fn max_speakers(&self) -> Option<usize> {
        self.max_speakers
    }

    /// This diarizer naming at most `n` speakers, or any number for `None`,
    /// sharing its model: one loaded model can serve requests with
    /// different limits.
    pub fn with_max_speakers(&self, n: Option<usize>) -> TranscriberResult<Diarizer> {
        if n == Some(0) {
            return Err(TranscriberError::InvalidConfig(
                "max_speakers must be at least 1".into(),
            ));
        }
        crate::transcriber::validation::validate_num_speakers(true, n, self.num_speakers)?;
        Ok(Diarizer {
            max_speakers: n,
            ..self.clone()
        })
    }

    /// Exactly this many speakers, if set.
    pub fn num_speakers(&self) -> Option<usize> {
        self.num_speakers
    }

    /// This diarizer naming exactly `n` speakers, or as many as it hears for
    /// `None`, sharing its models, as [`DiarizerBuilder::num_speakers`] does.
    pub fn with_num_speakers(&self, n: Option<usize>) -> TranscriberResult<Diarizer> {
        crate::transcriber::validation::validate_num_speakers(true, self.max_speakers, n)?;
        Ok(Diarizer {
            num_speakers: n,
            ..self.clone()
        })
    }

    /// This diarizer naming the speakers whose voices match `voices`.
    pub fn with_known_voices(&self, voices: Vec<KnownVoice>) -> TranscriberResult<Diarizer> {
        crate::transcriber::validation::validate_known_voices(&voices)?;
        Ok(Diarizer {
            known_voices: std::sync::Arc::new(voices),
            ..self.clone()
        })
    }

    /// Who speaks when in an audio file (WAV, MP3, FLAC, OGG and the other
    /// formats the transcriber reads).
    pub fn diarize_file(&self, path: impl AsRef<Path>) -> TranscriberResult<Diarization> {
        let path = path.as_ref();
        validate_audio_path(path)?;
        let config = AudioLoaderConfig {
            target_sample_rate: DIARIZER_SAMPLE_RATE,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        };
        let audio = load_audio(path, &config).map_err(TranscriberError::AudioLoadFailed)?;
        self.diarize_audio(&audio.samples, audio.sample_rate)
    }

    /// Who speaks when in mono samples at `sample_rate`.
    pub fn diarize_audio(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> TranscriberResult<Diarization> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "sample_rate must be above 0".into(),
            ));
        }
        let audio = if sample_rate == DIARIZER_SAMPLE_RATE {
            std::borrow::Cow::Borrowed(samples)
        } else {
            std::borrow::Cow::Owned(resample_linear(samples, sample_rate, DIARIZER_SAMPLE_RATE))
        };
        let probs = self
            .model
            .speaker_probabilities(&audio)
            .map_err(failed_or_cancelled)?;
        let probs = match self.num_speakers.or(self.max_speakers) {
            Some(n) => fold_speakers(probs, n),
            None => probs,
        };
        let probs = match self.num_speakers {
            Some(n) => crate::transcriber::voices::split_speakers(&self.encoder, probs, &audio, n)?,
            None => probs,
        };
        let (mut d, order) = diarization(&probs, samples.len() as f32 / sample_rate as f32);
        d.voices = crate::transcriber::voices::voices(&self.encoder, &probs, &audio, &order)?;
        crate::transcriber::voices::name_voices(&mut d.voices, &self.known_voices);
        Ok(d)
    }
}

/// `probs` with only the `n` speakers heard longest. A frame where only a
/// dropped speaker is heard goes to the kept speaker heard in the nearest
/// frame, at the dropped speaker's probability.
fn fold_speakers(probs: Array2<f32>, n: usize) -> Array2<f32> {
    let mut kept = keep_speakers(probs.clone(), n);
    let frames = kept.nrows();
    let loudest = |m: &Array2<f32>, f: usize| {
        m.row(f)
            .iter()
            .enumerate()
            .filter(|(_, p)| **p > ACTIVE)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    };
    let orphans: Vec<(usize, f32)> = (0..frames)
        .filter(|&f| loudest(&kept, f).is_none())
        .filter_map(|f| {
            let p = probs
                .row(f)
                .iter()
                .copied()
                .filter(|&p| p > ACTIVE)
                .fold(None, |m: Option<f32>, p| Some(m.map_or(p, |m| m.max(p))))?;
            Some((f, p))
        })
        .collect();
    let mut moves = Vec::with_capacity(orphans.len());
    for (f, p) in orphans {
        let nearest = (1..frames).find_map(|d| {
            let before = f.checked_sub(d).and_then(|b| loudest(&kept, b));
            let after = (f + d < frames).then(|| loudest(&kept, f + d)).flatten();
            before.or(after)
        });
        if let Some(s) = nearest {
            moves.push((f, s, p));
        }
    }
    for (f, s, p) in moves {
        kept[[f, s]] = p;
    }
    kept
}

/// The turns in `probs`, `[frames, speakers]` at 100 frames a second,
/// speakers renumbered in the order they are first heard, and the column of
/// `probs` for each in that order.
fn diarization(probs: &Array2<f32>, duration_secs: f32) -> (Diarization, Vec<usize>) {
    let segments = kjarni_models::models::nemotron_diarization::segments(&probs.view(), ACTIVE);
    let mut order: Vec<usize> = Vec::new();
    let mut turns: Vec<SpeakerTurn> = segments
        .into_iter()
        .map(|s| {
            let speaker = order
                .iter()
                .position(|&o| o == s.speaker)
                .unwrap_or_else(|| {
                    order.push(s.speaker);
                    order.len() - 1
                });
            SpeakerTurn {
                start: s.start,
                end: s.end,
                speaker,
            }
        })
        .collect();
    turns.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.speaker.cmp(&b.speaker)));
    let d = Diarization {
        turns,
        speakers: order.len(),
        duration_secs,
        voices: Vec::new(),
    };
    (d, order)
}
