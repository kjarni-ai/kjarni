//! A song split into vocals, drums, bass and other, with Meta's Stem Fission
//! (MIT).
//!
//! ```ignore
//! use kjarni::stems::StemSeparator;
//!
//! let separator = StemSeparator::builder().build().await?;
//! let song = separator.separate_file("song.mp3")?;
//! song.write_wavs("stems/")?; // vocals.wav, drums.wav, bass.wav, other.wav
//! ```
//!
//! Each stem is stereo, as long as the song and at its sample rate. The
//! model works on 8 s chunks at 44.1 kHz; songs at other rates are resampled
//! to it and back.

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni_models::models::stem_fission::StemFission;
use kjarni_transformers::audio::{load_audio_channels, wav_stereo_f32_bytes};
use kjarni_transformers::models::registry::ModelType;

use crate::transcriber::{TranscriberError, TranscriberResult, validate_audio_path};

pub use kjarni_models::models::stem_fission::{Quality, Stem};

/// The stems of a song.
#[derive(Debug, Clone, PartialEq)]
pub struct Stems {
    /// `vocals`, `drums`, `bass` and `other`, in that order.
    pub stems: Vec<Stem>,
    /// The song's sample rate, which the stems keep.
    pub sample_rate: u32,
}

impl Stems {
    /// The stem called `name`.
    pub fn get(&self, name: &str) -> Option<&Stem> {
        self.stems.iter().find(|s| s.name == name)
    }

    /// The song's length in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.stems.first().map_or(0.0, |s| {
            s.channels[0].len() as f64 / self.sample_rate as f64
        })
    }

    /// Writes each stem to `<dir>/<name>.wav`, 32-bit float stereo, and
    /// returns the paths. Creates `dir` if it is missing.
    pub fn write_wavs(&self, dir: impl AsRef<Path>) -> std::io::Result<Vec<PathBuf>> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        self.stems
            .iter()
            .map(|s| {
                let path = dir.join(format!("{}.wav", s.name));
                std::fs::write(
                    &path,
                    wav_stereo_f32_bytes(&s.channels[0], &s.channels[1], self.sample_rate),
                )?;
                Ok(path)
            })
            .collect()
    }
}

/// Builds a [`StemSeparator`].
#[derive(Debug, Clone, Default)]
pub struct StemSeparatorBuilder {
    quality: Option<Quality>,
    cache_dir: Option<PathBuf>,
    quiet: bool,
}

impl StemSeparatorBuilder {
    /// How much work to spend per second of song; the model's default
    /// (medium for the small model) if not set.
    pub fn quality(mut self, quality: Quality) -> Self {
        self.quality = Some(quality);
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

    /// Loads the model, downloading it (1.8 GB) on first use.
    pub async fn build(self) -> TranscriberResult<StemSeparator> {
        let model =
            StemFission::from_registry(ModelType::StemFissionSmall, self.cache_dir, self.quiet)
                .await
                .map_err(TranscriberError::ModelLoadFailed)?;
        Ok(StemSeparator {
            model: Arc::new(model),
            quality: self.quality,
        })
    }
}

/// Splits songs into stems with Stem Fission. Cheap to clone: clones share
/// the model.
#[derive(Clone)]
pub struct StemSeparator {
    model: Arc<StemFission>,
    quality: Option<Quality>,
}

impl StemSeparator {
    pub fn builder() -> StemSeparatorBuilder {
        StemSeparatorBuilder::default()
    }

    /// The stems it returns, in order.
    pub fn stem_names(&self) -> &[String] {
        self.model.stems()
    }

    /// The stems of an audio file (WAV, MP3, FLAC, OGG and the other formats
    /// the transcriber reads).
    pub fn separate_file(&self, path: impl AsRef<Path>) -> TranscriberResult<Stems> {
        self.separate_file_with_progress(path, |_, _| true)
    }

    /// [`separate_file`](Self::separate_file), calling `progress(chunks
    /// done, chunks)` after each 4 s of song; returning false cancels.
    pub fn separate_file_with_progress(
        &self,
        path: impl AsRef<Path>,
        progress: impl FnMut(usize, usize) -> bool,
    ) -> TranscriberResult<Stems> {
        let path = path.as_ref();
        validate_audio_path(path)?;
        let (channels, rate) =
            load_audio_channels(path).map_err(TranscriberError::AudioLoadFailed)?;
        // More than two channels: the first two, as left and right.
        let channels: Vec<Vec<f32>> = channels.into_iter().take(2).collect();
        self.separate_with_progress(&channels, rate, progress)
    }

    /// The stems of a song, mono (one channel) or stereo (two), at
    /// `sample_rate`.
    pub fn separate(&self, channels: &[Vec<f32>], sample_rate: u32) -> TranscriberResult<Stems> {
        self.separate_with_progress(channels, sample_rate, |_, _| true)
    }

    /// [`separate`](Self::separate), calling `progress(chunks done,
    /// chunks)` after each chunk; returning false cancels.
    pub fn separate_with_progress(
        &self,
        channels: &[Vec<f32>],
        sample_rate: u32,
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> TranscriberResult<Stems> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "sample_rate must be above 0".into(),
            ));
        }
        if !matches!(channels.len(), 1 | 2) {
            return Err(TranscriberError::InvalidConfig(format!(
                "expected one or two channels, got {}",
                channels.len()
            )));
        }
        if channels.iter().any(|c| c.is_empty()) {
            return Err(TranscriberError::InvalidConfig("the audio is empty".into()));
        }
        let mut cancelled = false;
        let result =
            self.model
                .separate(channels, sample_rate, self.quality, &mut |done, total| {
                    if !cancelled && !progress(done, total) {
                        cancelled = true;
                    }
                    !cancelled
                });
        if cancelled {
            return Err(TranscriberError::Cancelled);
        }
        let stems = result.map_err(TranscriberError::TranscriptionFailed)?;
        Ok(Stems { stems, sample_rate })
    }
}
