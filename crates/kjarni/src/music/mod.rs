//! New notes for a stretch of a song, around the notes already there.
//!
//! ```ignore
//! use kjarni::music::{FillRequest, MusicWriter, Note};
//!
//! let writer = MusicWriter::builder().build().await?;
//! let request = FillRequest {
//!     notes: my_song,          // every note, before, during and after
//!     start: 8.0,
//!     end: 24.0,
//!     programs: Some(vec![33]), // a fingered bass
//!     count: 3,
//!     ..FillRequest::default()
//! };
//! for s in writer.fill(&request).await?.suggestions {
//!     println!("{} notes", s.notes.len());
//! }
//! ```
//!
//! The model is Stanford's Anticipatory Music Transformer (small, 128M
//! parameters, Apache 2.0), trained on the Lakh MIDI dataset. It sees the
//! notes after the stretch a few seconds before it reaches them, so what it
//! writes leads into them. The notes given are never changed: only new ones
//! come back.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use kjarni_models::models::music_transformer::{Fill, MusicTransformer, tokens::DRUMS};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::models::ModelType;
use serde::{Deserialize, Serialize};

use crate::common::KjarniDevice;

pub use kjarni_models::models::music_transformer::Note;

/// What to write, as JSON reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FillRequest {
    /// The whole song: notes before, during and after the stretch.
    #[serde(default)]
    pub notes: Vec<Note>,
    /// The stretch to write into, in seconds.
    pub start: f64,
    pub end: f64,
    /// The General MIDI programs new notes may use. Leave this and `drums`
    /// out for any instrument.
    #[serde(default)]
    pub programs: Option<Vec<u8>>,
    /// Whether new notes may be drums. Left out: drums only when `programs`
    /// is left out too.
    #[serde(default)]
    pub drums: Option<bool>,
    /// The pitches new notes may use; drums are not limited by this.
    #[serde(default)]
    pub pitches: Option<Vec<u8>>,
    /// 1 samples as the model was trained; lower is safer, 0 always takes
    /// the likeliest note.
    #[serde(default = "one")]
    pub temperature: f32,
    /// Samples only from the likeliest notes that make up this much
    /// probability.
    #[serde(default = "nucleus")]
    pub top_p: f32,
    #[serde(default)]
    pub seed: u64,
    /// How many different suggestions, from seeds `seed`, `seed + 1`, ...
    #[serde(default = "single")]
    pub count: usize,
}

fn one() -> f32 {
    1.0
}
fn nucleus() -> f32 {
    0.95
}
fn single() -> usize {
    1
}

impl Default for FillRequest {
    fn default() -> Self {
        Self {
            notes: Vec::new(),
            start: 0.0,
            end: 0.0,
            programs: None,
            drums: None,
            pitches: None,
            temperature: one(),
            top_p: nucleus(),
            seed: 0,
            count: single(),
        }
    }
}

impl FillRequest {
    /// The instruments new notes may use: programs, and 128 for drums.
    fn instruments(&self) -> Result<Option<Vec<u32>>> {
        let mut out: Vec<u32> = match &self.programs {
            None if self.drums.is_none() => return Ok(None),
            None => Vec::new(),
            Some(p) => p.iter().map(|&p| p as u32).collect(),
        };
        if let Some(p) = out.iter().find(|&&p| p > 127) {
            return Err(anyhow!("program {p} is past 127"));
        }
        if self.drums == Some(true) {
            out.push(DRUMS);
        }
        ensure!(
            !out.is_empty(),
            "no instrument is allowed: give programs, or drums: true"
        );
        Ok(Some(out))
    }
}

/// One suggestion: only the new notes, in time order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Suggestion {
    pub seed: u64,
    pub notes: Vec<Note>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillResponse {
    pub suggestions: Vec<Suggestion>,
}

/// Builds a [`MusicWriter`].
#[derive(Debug, Clone, Default)]
pub struct MusicWriterBuilder {
    device: KjarniDevice,
    cache_dir: Option<PathBuf>,
    quiet: bool,
}

impl MusicWriterBuilder {
    pub fn device(mut self, device: KjarniDevice) -> Self {
        self.device = device;
        self
    }

    pub fn cpu(self) -> Self {
        self.device(KjarniDevice::Cpu)
    }

    /// Run the model on the GPU. Building fails when there is none.
    pub fn gpu(self) -> Self {
        self.device(KjarniDevice::Gpu)
    }

    pub fn cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(path.into());
        self
    }

    /// Suppress the download progress.
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// Loads the model, downloading it (489 MB) the first time.
    pub async fn build(self) -> Result<MusicWriter> {
        let device = self.device.to_device();
        let context: Option<Arc<WgpuContext>> = if self.device.is_gpu() {
            Some(WgpuContext::new().await?)
        } else {
            None
        };
        let model = MusicTransformer::from_registry(
            ModelType::MusicSmall800k,
            self.cache_dir.as_deref(),
            device,
            context,
            self.quiet,
        )
        .await?;
        Ok(MusicWriter { model })
    }
}

/// Writes new notes into songs.
pub struct MusicWriter {
    model: MusicTransformer,
}

impl MusicWriter {
    pub fn builder() -> MusicWriterBuilder {
        MusicWriterBuilder::default()
    }

    /// `request.count` suggestions for the stretch from `start` to `end`.
    pub async fn fill(&self, request: &FillRequest) -> Result<FillResponse> {
        let fill = Fill {
            notes: request.notes.clone(),
            start: request.start,
            end: request.end,
            instruments: request.instruments()?,
            pitches: request.pitches.clone(),
            temperature: request.temperature,
            top_p: request.top_p,
            seed: request.seed,
            count: request.count.max(1),
        };
        let written = self.model.fill(&fill).await?;
        Ok(FillResponse {
            suggestions: written
                .into_iter()
                .enumerate()
                .map(|(k, notes)| Suggestion {
                    seed: request.seed.wrapping_add(k as u64),
                    notes,
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_and_drums_say_which_instruments() {
        let req = |programs: Option<Vec<u8>>, drums| FillRequest {
            programs,
            drums,
            ..FillRequest::default()
        };
        assert_eq!(req(None, None).instruments().unwrap(), None);
        assert_eq!(
            req(None, Some(true)).instruments().unwrap(),
            Some(vec![DRUMS])
        );
        assert_eq!(
            req(Some(vec![33]), None).instruments().unwrap(),
            Some(vec![33])
        );
        assert_eq!(
            req(Some(vec![33]), Some(true)).instruments().unwrap(),
            Some(vec![33, DRUMS])
        );
        assert!(req(None, Some(false)).instruments().is_err());
        assert!(req(Some(vec![128]), None).instruments().is_err());
    }

    #[test]
    fn a_request_reads_from_json_with_defaults() {
        let r: FillRequest = serde_json::from_str(
            r#"{"notes": [{"start": 0, "duration": 0.5, "pitch": 36, "drums": true}],
                "start": 2, "end": 4, "programs": [33]}"#,
        )
        .unwrap();
        assert_eq!(r.notes[0].instrument(), DRUMS);
        assert_eq!((r.temperature, r.top_p, r.count), (1.0, 0.95, 1));
        assert!(
            serde_json::from_str::<FillRequest>(r#"{"start": 0, "end": 1, "tempo": 120}"#).is_err(),
            "unknown fields are refused, not ignored"
        );
    }
}
