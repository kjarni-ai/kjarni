//! The `config.json` of hexgrad/Kokoro-82M.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

/// The PL-BERT phoneme encoder, an ALBERT. Keys missing from Kokoro's config
/// take transformers' `AlbertConfig` defaults, as Kokoro builds it.
#[derive(Debug, Clone, Deserialize)]
pub struct PlbertConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    #[serde(default = "default_embedding_size")]
    pub embedding_size: usize,
    #[serde(default = "default_albert_eps")]
    pub layer_norm_eps: f32,
}

fn default_embedding_size() -> usize {
    128
}

fn default_albert_eps() -> f32 {
    1e-12
}

/// The iSTFTNet vocoder.
#[derive(Debug, Clone, Deserialize)]
pub struct IstftnetConfig {
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub gen_istft_n_fft: usize,
    pub gen_istft_hop_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KokoroConfig {
    /// Phoneme to token id, one character each.
    pub vocab: HashMap<String, u32>,
    pub n_token: usize,
    pub hidden_dim: usize,
    pub style_dim: usize,
    pub n_layer: usize,
    pub max_dur: usize,
    pub text_encoder_kernel_size: usize,
    pub plbert: PlbertConfig,
    pub istftnet: IstftnetConfig,
    /// The file holding every voice, where they are in one.
    #[serde(default)]
    pub voices_name: Option<String>,
}

impl KokoroConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json).context("parsing Kokoro's config.json")?;
        for (phoneme, &id) in &config.vocab {
            ensure!(
                phoneme.chars().count() == 1,
                "vocab entry {phoneme:?} is not one character"
            );
            ensure!(
                (id as usize) < config.n_token,
                "vocab entry {phoneme:?} has id {id}, past n_token {}",
                config.n_token
            );
        }
        let i = &config.istftnet;
        ensure!(
            i.upsample_rates.len() == i.upsample_kernel_sizes.len() && !i.upsample_rates.is_empty(),
            "istftnet has {} upsample rates and {} kernel sizes",
            i.upsample_rates.len(),
            i.upsample_kernel_sizes.len()
        );
        ensure!(
            i.resblock_kernel_sizes.len() == i.resblock_dilation_sizes.len(),
            "istftnet has {} resblock kernel sizes and {} dilation lists",
            i.resblock_kernel_sizes.len(),
            i.resblock_dilation_sizes.len()
        );
        ensure!(
            config
                .plbert
                .hidden_size
                .is_multiple_of(config.plbert.num_attention_heads),
            "plbert hidden_size {} is not a multiple of its {} heads",
            config.plbert.hidden_size,
            config.plbert.num_attention_heads
        );
        Ok(config)
    }

    /// Audio samples per predicted duration frame: the decoder works at two
    /// frames per duration frame, and each is upsampled by the vocoder's
    /// rates and then its STFT hop.
    pub fn samples_per_frame(&self) -> usize {
        2 * self.istftnet.upsample_rates.iter().product::<usize>()
            * self.istftnet.gen_istft_hop_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
        "istftnet": {"upsample_kernel_sizes": [20, 12], "upsample_rates": [10, 6],
            "gen_istft_hop_size": 5, "gen_istft_n_fft": 20,
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "resblock_kernel_sizes": [3, 7, 11], "upsample_initial_channel": 512},
        "dim_in": 64, "dropout": 0.2, "hidden_dim": 512, "max_conv_dim": 512, "max_dur": 50,
        "multispeaker": true, "n_layer": 3, "n_mels": 80, "n_token": 178, "style_dim": 128,
        "text_encoder_kernel_size": 5,
        "plbert": {"hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 2048,
            "max_position_embeddings": 512, "num_hidden_layers": 12, "dropout": 0.1},
        "vocab": {";": 1, "ˈ": 156, "ɹ": 123}
    }"#;

    #[test]
    fn reads_kokoro_82m() {
        let c = KokoroConfig::from_json(CONFIG).unwrap();
        assert_eq!(c.vocab["ˈ"], 156);
        assert_eq!(c.plbert.embedding_size, 128);
        assert_eq!(c.plbert.layer_norm_eps, 1e-12);
        assert_eq!(c.samples_per_frame(), 600);
    }

    #[test]
    fn refuses_a_vocab_id_past_n_token() {
        let bad = CONFIG.replace("\"ɹ\": 123", "\"ɹ\": 178");
        let err = KokoroConfig::from_json(&bad).unwrap_err().to_string();
        assert!(err.contains("past n_token"), "{err}");
    }
}
