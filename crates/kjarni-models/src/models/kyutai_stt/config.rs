//! The two ways a Kyutai STT model is described: Kyutai's own `config.json`
//! beside its files, and `config-moshi-server.toml`, the config Kyutai's
//! server reads, which names the files by paths.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;

/// Steps per second.
pub const FRAME_RATE: f64 = 12.5;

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
    /// Mimi codebooks the model reads; 0 when it reads the continuous latent.
    pub audio_codebooks: usize,
    /// Codes per codebook. The start token is this value.
    #[serde(default = "default_audio_card")]
    pub audio_card: usize,
    pub transformer: TransformerConfig,
    pub audio_input: Option<AudioInputConfig>,
}

fn default_audio_card() -> usize {
    2048
}

/// A model folder: its files, its shape, and how its audio is fed.
#[derive(Debug, Clone)]
pub struct KyutaiFiles {
    pub lm: PathBuf,
    pub mimi: PathBuf,
    pub tokenizer: PathBuf,
    /// Steps between the audio and the text it gives.
    pub delay: usize,
    /// Seconds of silence before the caller's audio.
    pub lead_in_secs: f64,
    /// Seconds of silence after it, for the text to catch up.
    pub tail_secs: f64,
    /// Step `k` reads the audio of frame `k - frame_lag`.
    pub frame_lag: usize,
    /// A token's time is counted from the frame `time_lag` steps before the
    /// step that gave it, as the model's reference counts it.
    pub time_lag: usize,
    /// Codes of the languages the model hears, when the model says.
    pub languages: Vec<String>,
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

/// Kyutai's `config.json`, the fields STT uses.
#[derive(Deserialize)]
struct HubConfig {
    model_type: String,
    card: usize,
    n_q: usize,
    dim: usize,
    text_card: usize,
    num_heads: usize,
    num_layers: usize,
    context: usize,
    max_period: f32,
    mimi_name: String,
    tokenizer_name: String,
    #[serde(default)]
    stt_config: SttConfig,
}

#[derive(Deserialize, Default)]
struct SttConfig {
    #[serde(default)]
    audio_delay_seconds: f64,
    #[serde(default)]
    audio_silence_prefix_seconds: f64,
}

/// Silence after the audio beyond the delay, as Kyutai's scripts send it.
const HUB_TAIL_EXTRA_SECS: f64 = 1.0;

impl KyutaiFiles {
    /// The config in `dir`: Kyutai's `config.json`, or a server config in it
    /// or in its `model/`.
    pub fn find(dir: &Path) -> Result<Self> {
        let json = dir.join("config.json");
        if json.is_file() {
            return Self::read_hub(&json, dir);
        }
        let toml = [
            dir.join("model/config-moshi-server.toml"),
            dir.join("config-moshi-server.toml"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            anyhow!(
                "{} has neither a Kyutai config.json nor a config-moshi-server.toml",
                dir.display()
            )
        })?;
        Self::read(&toml, dir)
    }

    /// Reads a server config and resolves its paths against `base`, the
    /// folder the server is run from.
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
        // Kyutai's server sends a second of silence first, and with the
        // continuous input each step reads the frame before it.
        let continuous = asr.model.audio_input.is_some();
        Ok(Self {
            lm: base.join(asr.lm_model_file),
            mimi: base.join(asr.audio_tokenizer_file),
            tokenizer: base.join(asr.text_tokenizer_file),
            delay: asr.asr_delay_in_tokens,
            lead_in_secs: 1.0,
            tail_secs: asr.asr_delay_in_tokens as f64 / FRAME_RATE,
            frame_lag: usize::from(continuous),
            time_lag: 0,
            languages: Vec::new(),
            model: asr.model,
        })
    }

    /// Reads Kyutai's `config.json`, whose files sit beside it.
    pub fn read_hub(config: &Path, dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config)
            .with_context(|| format!("reading {}", config.display()))?;
        Self::parse_hub(&text, dir)
    }

    pub fn parse_hub(text: &str, dir: &Path) -> Result<Self> {
        let c: HubConfig = serde_json::from_str(text).context("parsing the Kyutai config.json")?;
        if c.model_type != "stt" {
            return Err(anyhow!(
                "the config.json is for a Kyutai '{}' model, not speech to text",
                c.model_type
            ));
        }
        let delay_secs = c.stt_config.audio_delay_seconds;
        Ok(Self {
            lm: dir.join("model.safetensors"),
            mimi: dir.join(&c.mimi_name),
            languages: languages_of(&c.tokenizer_name),
            tokenizer: dir.join(&c.tokenizer_name),
            delay: (delay_secs * FRAME_RATE).round() as usize,
            lead_in_secs: c.stt_config.audio_silence_prefix_seconds,
            tail_secs: delay_secs + HUB_TAIL_EXTRA_SECS,
            // moshi steps the first frame twice, the first time as the start
            // frame, so each step reads the frame before it, and times a token
            // by that frame.
            frame_lag: 1,
            time_lag: 1,
            model: KyutaiConfig {
                text_in_vocab_size: c.text_card + 1,
                text_out_vocab_size: c.text_card,
                audio_codebooks: c.n_q,
                audio_card: c.card,
                transformer: TransformerConfig {
                    d_model: c.dim,
                    num_heads: c.num_heads,
                    num_layers: c.num_layers,
                    context: c.context,
                    max_period: c.max_period,
                },
                audio_input: None,
            },
        })
    }
}

/// The languages in a Kyutai tokenizer's name, `tokenizer_en_fr_audio_8000.model`.
fn languages_of(tokenizer_name: &str) -> Vec<String> {
    let Some(rest) = tokenizer_name.strip_prefix("tokenizer_") else {
        return Vec::new();
    };
    rest.split('_')
        .take_while(|part| *part != "audio")
        .filter(|part| part.len() == 2 && part.chars().all(|c| c.is_ascii_lowercase()))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUB: &str = r#"{"card": 2048, "n_q": 32, "dep_q": 0, "dim": 2048, "text_card": 8000,
        "existing_text_padding_id": 3, "num_heads": 16, "num_layers": 16, "context": 750,
        "max_period": 100000.0, "model_type": "stt",
        "mimi_name": "mimi-pytorch-e351c8d8@125.safetensors",
        "tokenizer_name": "tokenizer_en_fr_audio_8000.model",
        "stt_config": {"audio_delay_seconds": 0.5, "audio_silence_prefix_seconds": 0.0}}"#;

    #[test]
    fn kyutai_config_json_reads_codes_and_a_half_second_delay() {
        let f = KyutaiFiles::parse_hub(HUB, Path::new("/m")).unwrap();
        assert_eq!(f.lm, Path::new("/m/model.safetensors"));
        assert_eq!(
            f.mimi,
            Path::new("/m/mimi-pytorch-e351c8d8@125.safetensors")
        );
        assert_eq!(
            f.tokenizer,
            Path::new("/m/tokenizer_en_fr_audio_8000.model")
        );
        assert_eq!((f.delay, f.frame_lag, f.time_lag), (6, 1, 1));
        assert_eq!((f.lead_in_secs, f.tail_secs), (0.0, 1.5));
        assert_eq!(f.languages, ["en", "fr"]);
        let m = &f.model;
        assert_eq!((m.audio_codebooks, m.audio_card), (32, 2048));
        assert_eq!((m.text_in_vocab_size, m.text_out_vocab_size), (8001, 8000));
        assert_eq!(m.transformer.context, 750);
        assert!(m.audio_input.is_none());
    }

    #[test]
    fn other_kyutai_models_are_refused() {
        let tts = HUB.replace(r#""model_type": "stt""#, r#""model_type": "tts""#);
        assert!(KyutaiFiles::parse_hub(&tts, Path::new("/m")).is_err());
    }

    #[test]
    fn languages_come_from_the_tokenizer_name() {
        assert_eq!(languages_of("tokenizer_en_audio_4000.model"), ["en"]);
        assert!(languages_of("tokenizer.model").is_empty());
    }
}
