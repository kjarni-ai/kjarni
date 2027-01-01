//! Where the beats and the bar starts (downbeats) are in a recording of
//! music, with Beat This! (CPJKU, MIT).
//!
//! ```ignore
//! use kjarni::beats::BeatTracker;
//!
//! let tracker = BeatTracker::builder().build().await?;
//! let song = tracker.track_file("song.mp3")?;
//! println!("{:.0} bpm", song.tempo_bpm().unwrap_or(0.0));
//! for t in &song.downbeats {
//!     println!("bar at {t:.2} s");
//! }
//! ```
//!
//! Times come out as `beat_this.inference.File2Beats` gives them without the
//! DBN: every 20 ms frame whose beat logit is a local peak above 0, and each
//! downbeat moved onto its nearest beat.

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni_models::models::beat_this::{self, BeatThis};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::ModelType;

use crate::transcriber::{
    TranscriberError, TranscriberResult, resample_linear, validate_audio_path,
};

pub use beat_this::BeatFrames;

/// The sample rate the model reads; other rates are resampled to it.
pub const BEATS_SAMPLE_RATE: u32 = beat_this::SAMPLE_RATE;
/// Seconds between frames: 20 ms.
pub const BEATS_FRAME_SECS: f64 = 1.0 / beat_this::FPS;

/// The beats and bar starts of a recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeatTrack {
    /// Beat times in seconds, in order.
    pub beats: Vec<f64>,
    /// The first beat of each bar, in seconds; each is also in
    /// [`beats`](Self::beats).
    pub downbeats: Vec<f64>,
    /// The recording's length in seconds.
    pub duration_secs: f64,
}

impl BeatTrack {
    /// Beats a minute, from the median gap between beats; `None` with fewer
    /// than two beats.
    pub fn tempo_bpm(&self) -> Option<f64> {
        let mut gaps: Vec<f64> = self.beats.windows(2).map(|w| w[1] - w[0]).collect();
        if gaps.is_empty() {
            return None;
        }
        gaps.sort_by(f64::total_cmp);
        let mid = gaps.len() / 2;
        let median = if gaps.len().is_multiple_of(2) {
            (gaps[mid - 1] + gaps[mid]) / 2.0
        } else {
            gaps[mid]
        };
        Some(60.0 / median)
    }

    /// How many beats each bar has, bar by bar: the beats from one downbeat
    /// up to the next. Beats before the first downbeat and after the last
    /// are not in a whole bar.
    pub fn beats_per_bar(&self) -> Vec<usize> {
        self.downbeats
            .windows(2)
            .map(|w| {
                self.beats
                    .iter()
                    .filter(|&&b| b >= w[0] && b < w[1])
                    .count()
            })
            .collect()
    }
}

/// Builds a [`BeatTracker`].
#[derive(Debug, Clone, Default)]
pub struct BeatTrackerBuilder {
    small: bool,
    cache_dir: Option<PathBuf>,
    quiet: bool,
}

impl BeatTrackerBuilder {
    /// The small model (8 MB) instead of the full one (78 MB): a little less
    /// accurate, and several times faster.
    pub fn small(mut self, small: bool) -> Self {
        self.small = small;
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
    pub async fn build(self) -> TranscriberResult<BeatTracker> {
        let model_type = if self.small {
            ModelType::BeatThisSmall
        } else {
            ModelType::BeatThis
        };
        let model = BeatThis::from_registry(model_type, self.cache_dir, self.quiet)
            .await
            .map_err(TranscriberError::ModelLoadFailed)?;
        Ok(BeatTracker {
            model: Arc::new(model),
        })
    }
}

/// Finds beats with Beat This!. Cheap to clone: clones share the model.
#[derive(Clone)]
pub struct BeatTracker {
    model: Arc<BeatThis>,
}

impl BeatTracker {
    pub fn builder() -> BeatTrackerBuilder {
        BeatTrackerBuilder::default()
    }

    /// The beats of an audio file (WAV, MP3, FLAC, OGG and the other formats
    /// the transcriber reads).
    pub fn track_file(&self, path: impl AsRef<Path>) -> TranscriberResult<BeatTrack> {
        let samples = load(path.as_ref())?;
        self.track(&samples, BEATS_SAMPLE_RATE)
    }

    /// The beats of mono samples at `sample_rate`.
    pub fn track(&self, samples: &[f32], sample_rate: u32) -> TranscriberResult<BeatTrack> {
        let frames = self.frames(samples, sample_rate)?;
        let found = beat_this::beats(&frames);
        Ok(BeatTrack {
            beats: found.beats,
            downbeats: found.downbeats,
            duration_secs: samples.len() as f64 / sample_rate as f64,
        })
    }

    /// The beat and downbeat logits of every 20 ms frame of mono samples at
    /// `sample_rate`: above 0 is likelier than not.
    pub fn frames(&self, samples: &[f32], sample_rate: u32) -> TranscriberResult<BeatFrames> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "sample_rate must be above 0".into(),
            ));
        }
        Ok(if sample_rate == BEATS_SAMPLE_RATE {
            self.model.frames(samples)
        } else {
            self.model
                .frames(&resample_linear(samples, sample_rate, BEATS_SAMPLE_RATE))
        })
    }

    /// The logits of every frame of an audio file.
    pub fn frames_file(&self, path: impl AsRef<Path>) -> TranscriberResult<BeatFrames> {
        let samples = load(path.as_ref())?;
        self.frames(&samples, BEATS_SAMPLE_RATE)
    }
}

fn load(path: &Path) -> TranscriberResult<Vec<f32>> {
    validate_audio_path(path)?;
    let config = AudioLoaderConfig {
        target_sample_rate: BEATS_SAMPLE_RATE,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    Ok(load_audio(path, &config)
        .map_err(TranscriberError::AudioLoadFailed)?
        .samples)
}
