//! The audio half of a Qwen3-ASR `config.json`. The text decoder is dense
//! Qwen 3 under `text_config`, which [`Qwen3_5Config`] reads.
//!
//! [`Qwen3_5Config`]: crate::models::qwen3_5::Qwen3_5Config

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AsrAudioConfig {
    pub num_mel_bins: usize,
    /// Width of the encoder.
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    /// Channels of the three convolutions.
    pub downsample_hidden_size: usize,
    /// Width of the projected audio, the decoder's hidden size.
    pub output_dim: usize,
    /// Half the frames of one convolution chunk.
    pub n_window: usize,
    /// Frames one attention window spans.
    pub n_window_infer: usize,
    /// Positions one chunk yields, the length of the sinusoid table.
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub activation_function: Option<String>,
    #[serde(default)]
    pub scale_embedding: bool,
}

#[derive(Debug, Clone)]
pub struct Qwen3AsrConfig {
    pub audio: Qwen3AsrAudioConfig,
    /// The token the projected audio replaces in the prompt.
    pub audio_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen3AsrConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_str(json).context("config.json is not valid JSON")?;
        if root.get("model_type").and_then(|v| v.as_str()) != Some("qwen3_asr") {
            bail!("config.json does not describe a Qwen3-ASR model");
        }
        let audio: Qwen3AsrAudioConfig = serde_json::from_value(
            root.get("audio_config")
                .cloned()
                .context("config.json has no audio_config")?,
        )
        .context("reading audio_config")?;
        if let Some(act) = &audio.activation_function
            && act != "gelu"
        {
            bail!("the Qwen3-ASR encoder uses gelu; this config asks for '{act}'");
        }
        if audio.scale_embedding {
            bail!("a scaled audio embedding is not implemented");
        }
        if !audio.d_model.is_multiple_of(audio.encoder_attention_heads) {
            bail!(
                "{} encoder heads do not divide a width of {}",
                audio.encoder_attention_heads,
                audio.d_model
            );
        }
        let chunk = 2 * audio.n_window;
        if chunk == 0 || !audio.n_window_infer.is_multiple_of(chunk) {
            bail!(
                "an attention window of {} frames is not a whole number of {chunk}-frame chunks",
                audio.n_window_infer
            );
        }
        let audio_token_id = root
            .get("audio_token_id")
            .and_then(|v| v.as_u64())
            .context("config.json has no audio_token_id")? as u32;
        let eos_token_ids = match root.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => vec![n.as_u64().context("eos_token_id")? as u32],
            Some(serde_json::Value::Array(ids)) => ids
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect(),
            _ => Vec::new(),
        };
        Ok(Self {
            audio,
            audio_token_id,
            eos_token_ids,
        })
    }
}

impl Qwen3AsrAudioConfig {
    /// Mel frames in one convolution chunk: one second.
    pub fn chunk_frames(&self) -> usize {
        2 * self.n_window
    }

    /// Positions a chunk of `frames` valid mel frames yields: three
    /// convolutions of kernel 3, stride 2 and padding 1.
    pub fn positions_for(frames: usize) -> usize {
        (0..3).fold(frames, |l, _| if l == 0 { 0 } else { (l - 1) / 2 + 1 })
    }

    /// Positions, and so audio tokens, for `frames` mel frames.
    pub fn audio_tokens(&self, frames: usize) -> usize {
        let chunk = self.chunk_frames();
        (frames / chunk) * Self::positions_for(chunk) + Self::positions_for(frames % chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Qwen3AsrAudioConfig {
        Qwen3AsrAudioConfig {
            num_mel_bins: 128,
            d_model: 896,
            encoder_layers: 18,
            encoder_attention_heads: 14,
            encoder_ffn_dim: 3584,
            downsample_hidden_size: 480,
            output_dim: 1024,
            n_window: 50,
            n_window_infer: 800,
            max_position_embeddings: 13,
            activation_function: Some("gelu".into()),
            scale_embedding: false,
        }
    }

    #[test]
    fn audio_tokens_match_the_processor() {
        // transformers' Qwen3ASRProcessor._get_audio_token_length.
        let c = config();
        assert_eq!(c.audio_tokens(1100), 143);
        assert_eq!(c.audio_tokens(730), 95);
        assert_eq!(c.audio_tokens(4000), 520);
        assert_eq!(c.audio_tokens(50), 7);
        assert_eq!(c.audio_tokens(1), 1);
    }
}
