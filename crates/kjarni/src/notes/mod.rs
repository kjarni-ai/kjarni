//! Which notes are played in a recording, on piano, guitar, voice and other
//! instruments, with Basic Pitch (Spotify, Apache-2.0, 155 KB).
//!
//! ```ignore
//! use kjarni::notes::NoteTranscriber;
//!
//! let bp = NoteTranscriber::builder().build().await?;
//! let found = bp.transcribe_file("guitar.wav")?;
//! for n in &found.notes {
//!     println!("{:.2} - {:.2}  {}", n.start, n.end, n.pitch);
//! }
//! std::fs::write("guitar.mid", found.to_midi())?;
//! ```
//!
//! Notes come out as basic-pitch's `predict` makes them with its defaults:
//! the same start and end frames, MIDI numbers and pitch bends. The raw frames
//! (note activity, onsets and the pitch contour) are there too, for a whole
//! recording or live as audio arrives.

mod midi;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni_models::models::basic_pitch::{
    self, BasicPitch, FRAME_CENTRE, HOP, PitchStream,
    notes::{NoteOptions, frame_time},
};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};

use crate::transcriber::live::StreamResampler;
use crate::transcriber::{
    TranscriberError, TranscriberResult, resample_linear, validate_audio_path,
};

pub use basic_pitch::Pitches as NoteFrames;
pub use basic_pitch::notes::Note;
pub use midi::notes_to_midi;

/// The sample rate the model reads; other rates are resampled to it.
pub const NOTES_SAMPLE_RATE: u32 = basic_pitch::SAMPLE_RATE;

/// Seconds between frames, about 11.6 ms.
pub const NOTES_FRAME_SECS: f64 = HOP as f64 / basic_pitch::SAMPLE_RATE as f64;

/// The MIDI number of the lowest key in the frames (A0); each frame has 88.
pub const NOTES_LOWEST_PITCH: u8 = basic_pitch::LOWEST_MIDI;

/// The notes in a recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NoteTranscription {
    /// By start time, then pitch.
    pub notes: Vec<Note>,
    /// The recording's length in seconds.
    pub duration_secs: f64,
}

impl NoteTranscription {
    /// A standard MIDI file of the notes, as basic-pitch writes one.
    pub fn to_midi(&self) -> Vec<u8> {
        notes_to_midi(&self.notes)
    }
}

/// Builds a [`NoteTranscriber`]. The defaults are basic-pitch's.
#[derive(Debug, Clone, Default)]
pub struct NoteTranscriberBuilder {
    options: NoteOptions,
    cache_dir: Option<PathBuf>,
    quiet: bool,
}

impl NoteTranscriberBuilder {
    /// A note starts where an onset peak reaches this (default 0.5). Lower
    /// finds more notes, and more that are not there.
    pub fn onset_threshold(mut self, threshold: f32) -> Self {
        self.options.onset_threshold = threshold as f64;
        self
    }

    /// A note lasts while its activity stays at or above this (default 0.3).
    pub fn frame_threshold(mut self, threshold: f32) -> Self {
        self.options.frame_threshold = threshold as f64;
        self
    }

    /// Notes shorter than this are dropped (default 127.7 ms).
    pub fn min_note_ms(mut self, ms: f32) -> Self {
        self.options.min_note_frames = NoteOptions::frames_for_ms(ms as f64);
        self
    }

    /// Notes below this frequency are ignored (default none).
    pub fn min_frequency(mut self, hz: f32) -> Self {
        self.options.min_frequency = Some(hz as f64);
        self
    }

    /// Notes at or above this frequency are ignored (default none).
    pub fn max_frequency(mut self, hz: f32) -> Self {
        self.options.max_frequency = Some(hz as f64);
        self
    }

    /// Whether to find notes in the activity left after the onsets (default
    /// on). Off, only onsets start notes.
    pub fn melodia(mut self, on: bool) -> Self {
        self.options.melodia = on;
        self
    }

    /// Where models are kept, instead of the default cache.
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// No download progress on stderr.
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// Loads the model, downloading it on first use.
    pub async fn build(self) -> TranscriberResult<NoteTranscriber> {
        let o = &self.options;
        for (name, v) in [
            ("onset_threshold", o.onset_threshold),
            ("frame_threshold", o.frame_threshold),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(TranscriberError::InvalidConfig(format!(
                    "{name} must be between 0 and 1, not {v}"
                )));
            }
        }
        for (name, hz) in [
            ("min_frequency", o.min_frequency),
            ("max_frequency", o.max_frequency),
        ] {
            if let Some(hz) = hz
                && !(hz > 0.0 && hz.is_finite())
            {
                return Err(TranscriberError::InvalidConfig(format!(
                    "{name} must be above 0 Hz, not {hz}"
                )));
            }
        }
        let model = BasicPitch::from_registry(self.cache_dir, self.quiet)
            .await
            .map_err(TranscriberError::ModelLoadFailed)?;
        Ok(NoteTranscriber {
            model: Arc::new(model),
            options: self.options,
        })
    }
}

/// Finds notes with Basic Pitch. Cheap to clone: clones share the model.
#[derive(Clone)]
pub struct NoteTranscriber {
    model: Arc<BasicPitch>,
    options: NoteOptions,
}

impl NoteTranscriber {
    pub fn builder() -> NoteTranscriberBuilder {
        NoteTranscriberBuilder::default()
    }

    /// The notes in an audio file (WAV, MP3, FLAC, OGG and the other formats
    /// the transcriber reads).
    pub fn transcribe_file(&self, path: impl AsRef<Path>) -> TranscriberResult<NoteTranscription> {
        let samples = load(path.as_ref())?;
        self.transcribe(&samples, NOTES_SAMPLE_RATE)
    }

    /// The notes in mono samples at `sample_rate`.
    pub fn transcribe(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> TranscriberResult<NoteTranscription> {
        let frames = self.frames(samples, sample_rate)?;
        let mut notes = basic_pitch::notes::notes(&frames, &self.options);
        notes.sort_by(|a, b| (a.start, a.pitch).partial_cmp(&(b.start, b.pitch)).unwrap());
        Ok(NoteTranscription {
            notes,
            duration_secs: samples.len() as f64 / sample_rate as f64,
        })
    }

    /// The raw frames of mono samples at `sample_rate`, one every
    /// [`NOTES_FRAME_SECS`]; frame `i` is at [`recording_frame_secs`]`(i)`.
    pub fn frames(&self, samples: &[f32], sample_rate: u32) -> TranscriberResult<NoteFrames> {
        let audio = at_model_rate(samples, sample_rate)?;
        self.model
            .recording(&audio)
            .map_err(TranscriberError::TranscriptionFailed)
    }

    /// The raw frames of an audio file.
    pub fn frames_file(&self, path: impl AsRef<Path>) -> TranscriberResult<NoteFrames> {
        let samples = load(path.as_ref())?;
        self.frames(&samples, NOTES_SAMPLE_RATE)
    }

    /// A stream of mono audio at `sample_rate`, fed as it arrives, giving
    /// frames about 116 ms after their audio.
    pub fn stream(&self, sample_rate: u32) -> TranscriberResult<NoteStream> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "sample_rate must be above 0".into(),
            ));
        }
        Ok(NoteStream {
            model: self.model.clone(),
            resampler: StreamResampler::new(sample_rate, NOTES_SAMPLE_RATE),
            inner: PitchStream::new(),
        })
    }
}

/// Seconds at frame `i` of [`NoteTranscriber::frames`], as basic-pitch times
/// a recording's frames.
pub fn recording_frame_secs(i: usize) -> f64 {
    frame_time(i)
}

/// Frames of a live stream: audio goes in as it arrives, in any amounts.
pub struct NoteStream {
    model: Arc<BasicPitch>,
    resampler: StreamResampler,
    inner: PitchStream,
}

impl NoteStream {
    /// The frames `samples` makes ready, from [`frames`](Self::frames) on;
    /// `None` when none are.
    pub fn push(&mut self, samples: &[f32]) -> TranscriberResult<Option<NoteFrames>> {
        let pcm = self.resampler.push(samples);
        self.inner
            .push(&self.model, &pcm)
            .map_err(TranscriberError::TranscriptionFailed)
    }

    /// The index of the next frame [`push`](Self::push) returns.
    pub fn frames(&self) -> usize {
        self.inner.frames()
    }

    /// Seconds into the stream at the centre of frame `i`.
    pub fn frame_secs(i: usize) -> f64 {
        (i * HOP + FRAME_CENTRE) as f64 / NOTES_SAMPLE_RATE as f64
    }
}

fn load(path: &Path) -> TranscriberResult<Vec<f32>> {
    validate_audio_path(path)?;
    let config = AudioLoaderConfig {
        target_sample_rate: NOTES_SAMPLE_RATE,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    Ok(load_audio(path, &config)
        .map_err(TranscriberError::AudioLoadFailed)?
        .samples)
}

fn at_model_rate(
    samples: &[f32],
    sample_rate: u32,
) -> TranscriberResult<std::borrow::Cow<'_, [f32]>> {
    if sample_rate == 0 {
        return Err(TranscriberError::InvalidConfig(
            "sample_rate must be above 0".into(),
        ));
    }
    Ok(if sample_rate == NOTES_SAMPLE_RATE {
        std::borrow::Cow::Borrowed(samples)
    } else {
        std::borrow::Cow::Owned(resample_linear(samples, sample_rate, NOTES_SAMPLE_RATE))
    })
}
