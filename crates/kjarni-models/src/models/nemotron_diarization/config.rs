//! The `config.json` of nvidia/Nemotron-3-Diarization, in transformers' format.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub rope_type: Option<String>,
}

/// The transformer that encodes stacked log-mel frames.
#[derive(Debug, Clone, Deserialize)]
pub struct DiarizationAudioConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub num_mel_bins: usize,
    /// Log-mel frames stacked into one encoder frame.
    pub subsampling_factor: usize,
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub hidden_act: Option<String>,
}

/// The speaker classifier on top of the encoder.
#[derive(Debug, Clone, Deserialize)]
pub struct DiarizationHeadConfig {
    pub hidden_size: usize,
    pub num_speakers: usize,
    pub audio_hidden_size: usize,
    pub subsampling_factor: usize,
}

/// How the speaker cache chooses which frames to keep.
#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerCacheConfig {
    pub fifo_length: usize,
    pub speaker_cache_update_period: usize,
    pub speaker_cache_length: usize,
    pub speaker_cache_silence_frames_per_speaker: usize,
    pub prediction_score_threshold: f32,
    pub latest_frames_score_boost: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_positive_scores_rate: f32,
    pub num_speakers: usize,
    pub subsampling_factor: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemotronDiarizationConfig {
    pub audio_config: DiarizationAudioConfig,
    pub head_config: DiarizationHeadConfig,
    pub streaming_config: SpeakerCacheConfig,
    /// Encoder frames per chunk when a whole recording is processed.
    pub chunk_length: usize,
    /// Look-ahead encoder frames each chunk attends to.
    pub chunk_right_context: usize,
    #[serde(default)]
    pub chunk_left_context: usize,
    /// FIFO capacity, in encoder frames, when a whole recording is processed.
    pub fifo_length: usize,
    /// Frames moved from the FIFO to the speaker cache when it overflows, when
    /// a whole recording is processed.
    pub speaker_cache_update_period: usize,
}

impl NemotronDiarizationConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_str(json).context("config.json is not valid JSON")?;
        if root.get("model_type").and_then(|v| v.as_str()) != Some("nemotron3_diarization") {
            bail!("config.json does not describe a Nemotron 3 Diarization model");
        }
        let config: Self = serde_json::from_value(root).context("reading config.json")?;
        let audio = &config.audio_config;
        ensure!(
            audio.hidden_size.is_multiple_of(audio.num_attention_heads),
            "hidden size {} does not divide into {} heads",
            audio.hidden_size,
            audio.num_attention_heads
        );
        if let Some(kv) = audio.num_key_value_heads {
            ensure!(
                kv == audio.num_attention_heads,
                "grouped key/value heads are not implemented for this model"
            );
        }
        if let Some(act) = &audio.hidden_act {
            ensure!(
                act == "gelu",
                "the encoder uses gelu; this config asks for '{act}'"
            );
        }
        let rope = &audio.rope_parameters;
        ensure!(
            rope.partial_rotary_factor.unwrap_or(1.0) == 1.0,
            "partial rotary embeddings are not implemented for this model"
        );
        ensure!(
            rope.rope_type.as_deref().unwrap_or("default") == "default",
            "only the default rotary embedding is implemented for this model"
        );
        ensure!(
            config.head_config.audio_hidden_size == audio.hidden_size
                && config.head_config.subsampling_factor == audio.subsampling_factor
                && config.streaming_config.subsampling_factor == audio.subsampling_factor
                && config.streaming_config.num_speakers == config.head_config.num_speakers,
            "the head, cache and encoder sizes in config.json disagree"
        );
        ensure!(config.chunk_length > 0, "chunk_length must be positive");
        Ok(config)
    }
}
