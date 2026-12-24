//! Types for text to speech.

use std::path::Path;

use thiserror::Error;

use crate::common::KjarniError;
pub use kjarni_transformers::audio::AudioFormat;

/// Errors that can occur during text to speech.
#[derive(Debug, Error)]
pub enum SpeakerError {
    /// Unknown model name.
    #[error("{0}")]
    UnknownModel(String),

    /// Model incompatible with text to speech.
    #[error("Model '{model}' incompatible for text to speech: {reason}")]
    IncompatibleModel { model: String, reason: String },

    /// A voice the model does not have.
    #[error("No voice '{voice}'. Voices: {available}")]
    UnknownVoice { voice: String, available: String },

    /// A voice in a language Kjarni cannot turn text into phonemes for yet.
    #[error(
        "Voice '{0}' speaks a language Kjarni cannot read text in yet; American (a…) and British (b…) English, Spanish (e…), Brazilian Portuguese (p…), Italian (i…), French (f…) and Hindi (h…) voices can. Give it phonemes instead."
    )]
    UnsupportedLanguage(String),

    /// A speed of zero, below, or not a number.
    #[error("Speed must be above 0, not {0}")]
    InvalidSpeed(f32),

    /// Nothing to say.
    #[error("Nothing to speak: the text is empty.")]
    EmptyText,

    /// A model folder without the English dictionaries.
    #[error(
        "No English dictionaries in {0}; text needs them, phonemes do not. The kokoro-82m download has them."
    )]
    NoDictionaries(String),

    /// A pronunciation that cannot be used: phonemes with a symbol Kokoro
    /// has no sound for, or a dictionary line that is not a word and how to
    /// read it.
    #[error("{0}")]
    Pronunciation(String),

    /// Loading, downloading or running the model failed.
    #[error(transparent)]
    Kjarni(#[from] KjarniError),

    /// Synthesis failed.
    #[error("{0:#}")]
    Synthesis(#[from] anyhow::Error),

    /// Writing audio failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// Result type for text to speech operations.
pub type SpeakerResult<T> = Result<T, SpeakerError>;

/// Mono audio.
#[derive(Debug, Clone, PartialEq)]
pub struct Speech {
    /// Samples in [-1, 1].
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Speech {
    /// Length in seconds.
    pub fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// A 16-bit PCM WAV file.
    pub fn to_wav(&self) -> Vec<u8> {
        kjarni_transformers::audio::wav_bytes(&self.samples, self.sample_rate)
    }

    /// 16-bit little-endian PCM samples with no header, as OpenAI's `pcm`.
    pub fn to_pcm16(&self) -> Vec<u8> {
        kjarni_transformers::audio::pcm16_bytes(&self.samples)
    }

    /// Writes a 16-bit PCM WAV file.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> SpeakerResult<()> {
        Ok(std::fs::write(path, self.to_wav())?)
    }

    /// The audio as a file in `format`: WAV, raw PCM, FLAC, Opus or MP3.
    pub fn encode(&self, format: AudioFormat) -> SpeakerResult<Vec<u8>> {
        Ok(kjarni_transformers::audio::encode_audio(
            &self.samples,
            self.sample_rate,
            format,
        )?)
    }

    /// Writes the audio in the format the path's extension names (`.wav`,
    /// `.pcm`, `.flac`, `.opus` or `.ogg`, `.mp3`), and as a 16-bit WAV for any
    /// other extension.
    pub fn write(&self, path: impl AsRef<Path>) -> SpeakerResult<()> {
        let path = path.as_ref();
        let format = AudioFormat::from_path(path).unwrap_or(AudioFormat::Wav);
        Ok(std::fs::write(path, self.encode(format)?)?)
    }
}

/// A token of spoken text, a word or a punctuation mark, and when it is
/// spoken.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenWord {
    /// The token as the text has it.
    pub text: String,
    /// The phonemes it was read as.
    pub phonemes: String,
    /// Start in seconds from the start of the audio.
    pub start: f32,
    /// End in seconds. The space between two words is split between them,
    /// so one word ends where the next starts.
    pub end: f32,
}

impl SpokenWord {
    /// Whether it is a word rather than punctuation: it has a letter or a
    /// digit.
    pub fn is_word(&self) -> bool {
        self.text.chars().any(char::is_alphanumeric)
    }
}

/// Speech and when each of its tokens is spoken.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedSpeech {
    pub speech: Speech,
    /// Every token read, in order; a word nothing could read is left out.
    pub words: Vec<SpokenWord>,
}

/// The limits within which [`Speaker::speak_to_fit`](super::Speaker::speak_to_fit)
/// may change the speed, and how near the length must come.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    /// The slowest speed: 0.8 by default.
    pub min_speed: f32,
    /// The fastest speed: 1.3 by default; much past it speech sounds rushed.
    pub max_speed: f32,
    /// How far from the time given the speech may end, in seconds: 0.05.
    /// Below 0 counts as 0.
    pub tolerance: f32,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            min_speed: 0.8,
            max_speed: 1.3,
            tolerance: 0.05,
        }
    }
}

impl FitOptions {
    pub(super) fn check(&self) -> SpeakerResult<()> {
        for s in [self.min_speed, self.max_speed] {
            if s <= 0.0 || !s.is_finite() {
                return Err(SpeakerError::InvalidSpeed(s));
            }
        }
        if self.min_speed > self.max_speed {
            return Err(SpeakerError::InvalidSpeed(self.min_speed));
        }
        Ok(())
    }
}

/// How a line fitted the time it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Within the tolerance.
    Fits,
    /// Shorter even at the slowest speed: the rest of the time is free.
    Short,
    /// Longer even at the fastest speed, at which it was spoken.
    TooLong,
}

/// A line spoken to fit a time.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSpeech {
    /// The speech, cut to where it is spoken.
    pub speech: Speech,
    /// Its tokens, timed from the start of `speech`.
    pub words: Vec<SpokenWord>,
    /// The speed it was spoken at.
    pub speed: f32,
    pub fit: Fit,
}

/// What one call may set differently from the speaker's defaults.
#[derive(Debug, Clone, Default)]
pub struct SpeakOptions {
    /// A voice, such as `af_heart`; several separated by commas are mixed.
    pub voice: Option<String>,
    /// Above 1 speaks faster.
    pub speed: Option<f32>,
}
