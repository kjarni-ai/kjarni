//! `config-moshi-server.toml`, the config Kyutai's server reads: the paths of
//! the model's files and the shape of its language model.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub context: usize,
    pub max_period: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioInputConfig {
    pub dim: usize,
    #[serde(default)]
    pub final_act: bool,
    #[serde(default)]
    pub bias: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KyutaiConfig {
    pub text_in_vocab_size: usize,
    pub text_out_vocab_size: usize,
    pub audio_codebooks: usize,
    pub transformer: TransformerConfig,
    pub audio_input: Option<AudioInputConfig>,
}

/// The ASR module of the server config, with its paths resolved against the
/// folder the config is in.
#[derive(Debug, Clone)]
pub struct KyutaiFiles {
    pub lm: PathBuf,
    pub mimi: PathBuf,
    pub tokenizer: PathBuf,
    /// Steps between the audio and the text it gives.
    pub delay: usize,
    pub model: KyutaiConfig,
}

#[derive(Deserialize)]
struct Server {
    modules: Modules,
}

#[derive(Deserialize)]
struct Modules {
    asr: Asr,
}

#[derive(Deserialize)]
struct Asr {
    lm_model_file: String,
    text_tokenizer_file: String,
    audio_tokenizer_file: String,
    asr_delay_in_tokens: usize,
    model: KyutaiConfig,
}

impl KyutaiFiles {
    /// Reads `config` and resolves its paths against `base`, the folder the
    /// server is run from.
    pub fn read(config: &Path, base: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config)
            .with_context(|| format!("reading {}", config.display()))?;
        Self::parse(&text, base)
    }

    pub fn parse(text: &str, base: &Path) -> Result<Self> {
        let server: Server = toml::from_str(text).context("parsing the Kyutai server config")?;
        let asr = server.modules.asr;
        if asr.model.audio_input.is_none() && asr.model.audio_codebooks == 0 {
            return Err(anyhow!(
                "the config has neither audio codebooks nor an audio_input"
            ));
        }
        Ok(Self {
            lm: base.join(asr.lm_model_file),
            mimi: base.join(asr.audio_tokenizer_file),
            tokenizer: base.join(asr.text_tokenizer_file),
            delay: asr.asr_delay_in_tokens,
            model: asr.model,
        })
    }
}
