//! When anyone is speaking in a recording or a stream.
//!
//! ```ignore
//! use kjarni::vad::VoiceDetector;
//!
//! let vad = VoiceDetector::builder().build().await?;
//! for s in vad.detect_file("meeting.wav")?.segments {
//!     println!("{:.2} - {:.2}", s.start, s.end);
//! }
//! ```
//!
//! The model is Silero VAD (1.2 MB, MIT): a probability of speech for every
//! 32 ms of audio, from one CPU thread at several hundred times real time.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni_models::models::silero_vad::{self, SileroVad, VadOptions, VadStream};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};

use crate::transcriber::live::StreamResampler;
use crate::transcriber::{
    TranscriberError, TranscriberResult, resample_linear, validate_audio_path,
};

#[cfg(test)]
mod tests;

/// The sample rate the model reads; other rates are resampled to it.
pub const VAD_SAMPLE_RATE: u32 = silero_vad::SAMPLE_RATE;

/// Seconds of audio each probability covers.
pub const VAD_FRAME_SECS: f32 = silero_vad::FRAME_SAMPLES as f32 / silero_vad::SAMPLE_RATE as f32;

/// One stretch of speech.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechSegment {
    /// Seconds from the start of the recording.
    pub start: f32,
    pub end: f32,
}

/// When anyone speaks in a recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeechDetection {
    /// In order, not overlapping.
    pub segments: Vec<SpeechSegment>,
    /// The recording's length in seconds.
    pub duration_secs: f32,
}

impl SpeechDetection {
    /// Seconds of speech in all.
    pub fn speech_secs(&self) -> f32 {
        self.segments.iter().map(|s| s.end - s.start).sum()
    }
}

/// Builds a [`VoiceDetector`]. The defaults are Silero's own.
#[derive(Debug, Clone, Default)]
pub struct VoiceDetectorBuilder {
    options: VadOptions,
    cache_dir: Option<PathBuf>,
    quiet: bool,
}

impl VoiceDetectorBuilder {
    /// Speech starts where the probability reaches this (default 0.5). Higher
    /// is stricter: less noise taken for speech, more quiet speech missed.
    pub fn threshold(mut self, threshold: f32) -> Self {
        self.options.threshold = threshold;
        self
    }

    /// Speech shorter than this is dropped (default 250 ms).
    pub fn min_speech_ms(mut self, ms: u32) -> Self {
        self.options.min_speech_ms = ms;
        self
    }

    /// Speech ends only after this much silence (default 100 ms).
    pub fn min_silence_ms(mut self, ms: u32) -> Self {
        self.options.min_silence_ms = ms;
        self
    }

    /// Added before and after each segment, without overlapping the next
    /// (default 30 ms).
    pub fn speech_pad_ms(mut self, ms: u32) -> Self {
        self.options.speech_pad_ms = ms;
        self
    }

    /// Longer speech is split, at its longest pause when it has one (default
    /// no limit).
    pub fn max_speech_secs(mut self, secs: f32) -> Self {
        self.options.max_speech_secs = secs as f64;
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
    pub async fn build(self) -> TranscriberResult<VoiceDetector> {
        let o = &self.options;
        if !(0.0..=1.0).contains(&o.threshold) {
            return Err(TranscriberError::InvalidConfig(format!(
                "threshold must be between 0 and 1, not {}",
                o.threshold
            )));
        }
        if o.max_speech_secs.is_nan() || o.max_speech_secs <= 0.0 {
            return Err(TranscriberError::InvalidConfig(format!(
                "max_speech_secs must be above 0, not {}",
                o.max_speech_secs
            )));
        }
        let model = SileroVad::from_registry(self.cache_dir, self.quiet)
            .await
            .map_err(TranscriberError::ModelLoadFailed)?;
        Ok(VoiceDetector {
            model: Arc::new(model),
            options: self.options,
        })
    }
}

/// Finds speech with Silero VAD. Cheap to clone: clones share the model.
#[derive(Clone)]
pub struct VoiceDetector {
    model: Arc<SileroVad>,
    options: VadOptions,
}

impl VoiceDetector {
    pub fn builder() -> VoiceDetectorBuilder {
        VoiceDetectorBuilder::default()
    }

    /// When anyone speaks in an audio file (WAV, MP3, FLAC, OGG and the other
    /// formats the transcriber reads).
    pub fn detect_file(&self, path: impl AsRef<Path>) -> TranscriberResult<SpeechDetection> {
        let path = path.as_ref();
        validate_audio_path(path)?;
        let config = AudioLoaderConfig {
            target_sample_rate: VAD_SAMPLE_RATE,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        };
        let audio = load_audio(path, &config).map_err(TranscriberError::AudioLoadFailed)?;
        self.detect(&audio.samples, audio.sample_rate)
    }

    /// When anyone speaks in mono samples at `sample_rate`.
    pub fn detect(&self, samples: &[f32], sample_rate: u32) -> TranscriberResult<SpeechDetection> {
        let audio = at_model_rate(samples, sample_rate)?;
        let rate = VAD_SAMPLE_RATE as f32;
        let segments = self
            .model
            .speech_segments(&audio, &self.options)
            .into_iter()
            .map(|s| SpeechSegment {
                start: s.start as f32 / rate,
                end: s.end as f32 / rate,
            })
            .collect();
        Ok(SpeechDetection {
            segments,
            duration_secs: samples.len() as f32 / sample_rate as f32,
        })
    }

    /// The probability of speech for each 32 ms of mono samples at
    /// `sample_rate`.
    pub fn probabilities(&self, samples: &[f32], sample_rate: u32) -> TranscriberResult<Vec<f32>> {
        Ok(self
            .model
            .probabilities(&at_model_rate(samples, sample_rate)?))
    }

    /// A stream of mono audio at `sample_rate`, fed as it arrives.
    pub fn stream(&self, sample_rate: u32) -> TranscriberResult<VoiceStream> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "sample_rate must be above 0".into(),
            ));
        }
        Ok(VoiceStream {
            model: self.model.clone(),
            threshold: self.options.threshold,
            resampler: StreamResampler::new(sample_rate, VAD_SAMPLE_RATE),
            inner: VadStream::new(),
        })
    }

    /// The threshold a probability must reach to count as speech.
    pub fn threshold(&self) -> f32 {
        self.options.threshold
    }

    pub(crate) fn model(&self) -> &Arc<SileroVad> {
        &self.model
    }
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
    Ok(if sample_rate == VAD_SAMPLE_RATE {
        std::borrow::Cow::Borrowed(samples)
    } else {
        std::borrow::Cow::Owned(resample_linear(samples, sample_rate, VAD_SAMPLE_RATE))
    })
}

/// Voice detection over a stream: samples go in as they arrive, in any
/// amounts, and a probability of speech comes out for every 32 ms.
pub struct VoiceStream {
    model: Arc<SileroVad>,
    threshold: f32,
    resampler: StreamResampler,
    inner: VadStream,
}

impl VoiceStream {
    /// The probabilities of the 32 ms frames `samples` completes.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        let pcm = self.resampler.push(samples);
        self.inner.push(&self.model, &pcm)
    }

    /// The last frames' probabilities, the final one padded with silence.
    pub fn finish(&mut self) -> Vec<f32> {
        let pcm = self.resampler.finish();
        let mut out = self.inner.push(&self.model, &pcm);
        out.extend(self.inner.finish(&self.model));
        out
    }

    /// Whether a probability counts as speech, by the detector's threshold.
    pub fn is_speech(&self, probability: f32) -> bool {
        probability >= self.threshold
    }

    /// Frames scored so far.
    pub fn frames(&self) -> usize {
        self.inner.frames()
    }
}
