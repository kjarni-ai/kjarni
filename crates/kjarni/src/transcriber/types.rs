//! Types for the transcription API.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

// Task

/// Whisper task type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    /// Transcribe speech in the source language.
    #[default]
    Transcribe,
    /// Translate speech to English.
    Translate,
}

impl fmt::Display for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Task::Transcribe => write!(f, "transcribe"),
            Task::Translate => write!(f, "translate"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    /// Full stitched transcript text.
    pub text: String,
    /// Timed segments (populated when timestamps are enabled, otherwise one
    /// segment per chunk with estimated boundaries).
    pub segments: Vec<TranscriptionSegment>,
    /// Detected or forced language code (e.g. `"en"`).
    pub language: String,
    /// Total audio duration in seconds.
    pub duration_secs: f32,
    /// With speakers on, each speaker's voice, for those heard alone for at
    /// least a second: compare them across recordings with
    /// [`voice_similarity`](super::voice_similarity).
    pub voices: Vec<super::SpeakerVoice>,
}

/// A timed segment of the transcription.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionSegment {
    /// Start time in seconds.
    pub start: f32,
    /// End time in seconds.
    pub end: f32,
    /// Transcribed text.
    pub text: String,
    /// The segment's words, timed, with
    /// [`word_timestamps`](super::TranscriberBuilder::word_timestamps) or
    /// [`speakers`](super::TranscriberBuilder::speakers); otherwise empty.
    pub words: Vec<TranscriptionWord>,
    /// Who speaks, with [`speakers`](super::TranscriberBuilder::speakers):
    /// 0 for the first voice heard, 1 for the next, and so on.
    pub speaker: Option<usize>,
}

/// A word of a transcription and when it was spoken.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionWord {
    /// The word as written, with its leading space and attached punctuation.
    pub text: String,
    /// Start time in seconds.
    pub start: f32,
    /// End time in seconds.
    pub end: f32,
    /// Who says it, with [`speakers`](super::TranscriberBuilder::speakers).
    pub speaker: Option<usize>,
    /// How sure the model was of the word, 0 to 1: Whisper's mean probability
    /// of the word's tokens. `None` for models that do not give one.
    pub probability: Option<f32>,
}

// Streaming Token

/// A single token emitted during streamed transcription.
#[derive(Debug, Clone)]
pub struct TranscribedToken {
    /// Decoded text for this token.
    pub text: String,
    /// Token ID in the Whisper vocabulary.
    pub id: u32,
    /// `true` for timestamp tokens and other special tokens.
    pub is_special: bool,
}

// Progress Reporting

/// Stage of the transcription pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionStage {
    /// Loading and resampling audio from disk.
    LoadingAudio,
    /// Computing mel spectrogram + running the encoder for a chunk.
    Encoding,
    /// Running greedy decode for a chunk.
    Decoding,
    /// Stitching segments from all chunks.
    Stitching,
    /// Finding who speaks, chunk by chunk of the diarizer's frames.
    Diarizing,
}

impl fmt::Display for TranscriptionStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TranscriptionStage::LoadingAudio => write!(f, "Loading audio"),
            TranscriptionStage::Encoding => write!(f, "Encoding"),
            TranscriptionStage::Decoding => write!(f, "Decoding"),
            TranscriptionStage::Stitching => write!(f, "Stitching"),
            TranscriptionStage::Diarizing => write!(f, "Finding speakers"),
        }
    }
}

/// Progress and cancellation for one call to
/// [`Transcriber::transcribe_file_with`](super::Transcriber::transcribe_file_with)
/// or [`Transcriber::transcribe_audio_with`](super::Transcriber::transcribe_audio_with).
#[derive(Clone, Default)]
pub struct TranscribeControl {
    /// Called as the work advances, in place of the builder's progress
    /// callback and its printing.
    pub on_progress: Option<Arc<dyn Fn(&TranscriptionProgress, Option<&str>) + Send + Sync>>,
    /// Once set, the call stops with [`TranscriberError::Cancelled`]: within
    /// a token while Whisper decodes, and at the next chunk or piece
    /// otherwise.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl TranscribeControl {
    /// Whether `cancel` is set.
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed))
    }
}

impl fmt::Debug for TranscribeControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscribeControl")
            .field("on_progress", &self.on_progress.is_some())
            .field("cancel", &self.cancel)
            .finish()
    }
}

/// Progress update emitted during transcription.
#[derive(Debug, Clone)]
pub struct TranscriptionProgress {
    /// Current pipeline stage.
    pub stage: TranscriptionStage,
    /// Current item (e.g. chunk index, 0-based).
    pub current: usize,
    /// Total items, if known.
    pub total: Option<usize>,
}

impl TranscriptionProgress {
    pub fn new(stage: TranscriptionStage, current: usize, total: Option<usize>) -> Self {
        Self {
            stage,
            current,
            total,
        }
    }

    pub fn loading_audio() -> Self {
        Self::new(TranscriptionStage::LoadingAudio, 0, None)
    }

    pub fn encoding(current: usize, total: usize) -> Self {
        Self::new(TranscriptionStage::Encoding, current, Some(total))
    }

    pub fn decoding(current: usize, total: usize) -> Self {
        Self::new(TranscriptionStage::Decoding, current, Some(total))
    }

    pub fn stitching() -> Self {
        Self::new(TranscriptionStage::Stitching, 0, None)
    }
}

/// Callback type for progress reporting.
pub type TranscriptionProgressCallback =
    Box<dyn Fn(&TranscriptionProgress, Option<&str>) + Send + Sync>;

// Errors

/// Errors returned by the transcription API.
#[derive(Debug)]
pub enum TranscriberError {
    /// Failed to load the Whisper model.
    ModelLoadFailed(anyhow::Error),
    /// Audio file path does not exist or is not a file.
    InvalidAudioPath(PathBuf),
    /// Audio format is not supported.
    UnsupportedFormat(String),
    /// Failed to load or resample audio.
    AudioLoadFailed(anyhow::Error),
    /// Error during mel / encode / decode.
    TranscriptionFailed(anyhow::Error),
    /// Invalid configuration value.
    InvalidConfig(String),
    /// GPU was requested but is unavailable.
    GpuUnavailable,
    /// Operation cancelled via callback.
    Cancelled,
}

impl fmt::Display for TranscriberError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelLoadFailed(e) => write!(f, "Model load failed: {}", e),
            Self::InvalidAudioPath(p) => {
                write!(f, "Invalid audio path: {}", p.display())
            }
            Self::UnsupportedFormat(ext) => {
                write!(f, "Unsupported audio format: {}", ext)
            }
            Self::AudioLoadFailed(e) => write!(f, "Audio load failed: {}", e),
            Self::TranscriptionFailed(e) => write!(f, "Transcription failed: {}", e),
            Self::InvalidConfig(msg) => write!(f, "Invalid config: {}", msg),
            Self::GpuUnavailable => write!(f, "GPU is not available"),
            Self::Cancelled => write!(f, "Transcription cancelled"),
        }
    }
}

impl std::error::Error for TranscriberError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ModelLoadFailed(e) | Self::AudioLoadFailed(e) | Self::TranscriptionFailed(e) => {
                Some(e.as_ref())
            }
            _ => None,
        }
    }
}

/// Convenience alias.
pub type TranscriberResult<T> = Result<T, TranscriberError>;
