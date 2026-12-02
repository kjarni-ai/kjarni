//! Loading a Kyutai STT folder and running it: whole clips with
//! [`KyutaiStt::transcribe`], or audio as it arrives with
//! [`KyutaiStt::push`] and [`KyutaiStt::finish`].

use std::path::Path;

use anyhow::{Context, Result};
use kjarni_transformers::{tensor::DType, tokenizer::sentencepiece_pieces, weights::ModelWeights};

use super::config::{FRAME_RATE, KyutaiFiles};
use super::lm::{AudioFrame, KyutaiLm};
use super::mimi::{MimiEncoder, MimiQuantizer, SAMPLE_RATE};

/// The text tokens that end a word: padding, and the end-of-word marker.
const PAD: u32 = 0;
const WORD_END: u32 = 3;

/// A word and when it was spoken, in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct KyutaiWord {
    pub text: String,
    pub start: f64,
}

pub struct KyutaiStt {
    mimi: MimiEncoder,
    /// Present when the model reads codes.
    quantizer: Option<MimiQuantizer>,
    lm: KyutaiLm,
    pieces: Vec<String>,
    delay: usize,
    lead_in_secs: f64,
    tail_secs: f64,
    frame_lag: usize,
    languages: Vec<String>,
    // Stream state.
    step: usize,
    text_token: u32,
    previous_latent: Option<Vec<f32>>,
    word: Vec<u32>,
    last_stop: f64,
    /// Seconds of silence fed before the caller's audio.
    lead_in: f64,
    /// Counts the streams started, so a caller can tell its stream is still
    /// the one in progress.
    session: u64,
}

/// How to load a Kyutai model.
#[derive(Default, Clone)]
pub struct KyutaiOptions {
    /// The language model's weights stored as this type: `Q8_0` halves what
    /// each step reads. `None` keeps the file's.
    pub lm_dtype: Option<DType>,
    /// Runs the language model's transformer on this GPU.
    pub gpu: Option<std::sync::Arc<kjarni_transformers::WgpuContext>>,
}

impl KyutaiStt {
    /// Loads a model folder: Kyutai's `config.json` with the files beside
    /// it, as on Hugging Face, or a `config-moshi-server.toml` in it or in its
    /// `model/`, with paths relative to the folder.
    pub fn from_folder(dir: &Path) -> Result<Self> {
        Self::from_folder_with(dir, &KyutaiOptions::default())
    }

    /// [`Self::from_folder`] with a weight type or a GPU.
    pub fn from_folder_with(dir: &Path, options: &KyutaiOptions) -> Result<Self> {
        let files = KyutaiFiles::find(dir)?;
        let mimi_weights = ModelWeights::new(&files.mimi)?;
        let mimi = MimiEncoder::load(&mimi_weights).context("loading Mimi")?;
        let quantizer = if files.model.audio_input.is_none() {
            Some(
                MimiQuantizer::load(&mimi_weights, files.model.audio_codebooks)
                    .context("loading Mimi's quantizer")?,
            )
        } else {
            None
        };
        let lm = KyutaiLm::load(
            &ModelWeights::new(&files.lm)?,
            files.model.clone(),
            options.lm_dtype,
            options.gpu.as_ref(),
        )
        .context("loading the language model")?;
        let tokenizer = std::fs::read(&files.tokenizer)
            .with_context(|| format!("reading {}", files.tokenizer.display()))?;
        let mut stt = Self {
            mimi,
            quantizer,
            lm,
            pieces: sentencepiece_pieces(&tokenizer)?,
            delay: files.delay,
            lead_in_secs: files.lead_in_secs,
            tail_secs: files.tail_secs,
            frame_lag: files.frame_lag,
            languages: files.languages,
            step: 0,
            text_token: 0,
            previous_latent: None,
            word: Vec::new(),
            last_stop: 0.0,
            lead_in: 0.0,
            session: 0,
        };
        stt.reset()?;
        Ok(stt)
    }

    /// Downloads `model_type` into Kjarni's cache if it is not there yet, then
    /// loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(
        model_type: kjarni_transformers::models::registry::ModelType,
        cache_dir: Option<std::path::PathBuf>,
        options: &KyutaiOptions,
        quiet: bool,
    ) -> Result<Self> {
        use kjarni_transformers::models::registry::{
            ModelArchitecture, WeightsFormat, download_model_files, get_default_cache_dir,
        };
        anyhow::ensure!(
            model_type.architecture() == ModelArchitecture::KyutaiStt,
            "{} is not a Kyutai STT model",
            model_type.cli_name()
        );
        let dir = model_type.cache_dir(&cache_dir.unwrap_or_else(get_default_cache_dir));
        download_model_files(
            &dir,
            &model_type.info().paths,
            WeightsFormat::SafeTensors,
            quiet,
        )
        .await?;
        Self::from_folder_with(&dir, options)
    }

    /// Starts a new stream, with the silence the model expects first.
    pub fn reset(&mut self) -> Result<()> {
        self.mimi.reset()?;
        self.lm.reset();
        self.step = 0;
        self.text_token = self.lm.text_start_token();
        self.previous_latent = None;
        self.word.clear();
        self.last_stop = 0.0;
        self.lead_in = 0.0;
        self.session += 1;
        let lead_in = (self.lead_in_secs * SAMPLE_RATE as f64).round() as usize;
        self.push(&vec![0.0; lead_in])?;
        self.lead_in = self.lead_in_secs;
        Ok(())
    }

    /// Which stream is in progress: it changes with every [`reset`](Self::reset).
    pub fn session(&self) -> u64 {
        self.session
    }

    /// The languages the model hears, as codes, when its files say.
    pub fn languages(&self) -> &[String] {
        &self.languages
    }

    /// The text trails the audio by this many seconds.
    pub fn delay_secs(&self) -> f64 {
        self.delay as f64 / FRAME_RATE
    }

    /// Adds 24 kHz mono samples and returns the words they complete.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<KyutaiWord>> {
        let latents = self.mimi.push(pcm)?;
        let mut words = Vec::new();
        for latent in latents.rows() {
            // Step 0 reads the start frame. After it, step k reads frame
            // k - frame_lag: the latent before it for the continuous input,
            // its own frame's codes for Kyutai's.
            let logits = if self.step == 0 {
                self.lm.step(self.text_token, AudioFrame::Start)?
            } else if let Some(q) = &self.quantizer {
                let codes = q.encode(latent);
                self.lm.step(self.text_token, AudioFrame::Codes(&codes))?
            } else if self.frame_lag == 1 {
                let previous = self.previous_latent.as_deref().unwrap_or_default();
                self.lm
                    .step(self.text_token, AudioFrame::Latent(previous))?
            } else {
                self.lm.step(
                    self.text_token,
                    AudioFrame::Latent(latent.as_slice().unwrap_or_default()),
                )?
            };
            self.previous_latent = Some(latent.to_vec());
            let token = argmax(&logits);
            self.text_token = token;
            self.step += 1;
            if self.step < self.delay {
                continue;
            }
            if token == PAD || token == WORD_END {
                if let Some(word) = self.take_word() {
                    words.push(word);
                }
            } else {
                self.word.push(token);
            }
            if token == PAD {
                self.last_stop = (self.step - self.delay) as f64 / FRAME_RATE;
            }
        }
        Ok(words)
    }

    /// Feeds enough silence for the text to catch up with the audio, and
    /// returns the remaining words.
    pub fn finish(&mut self) -> Result<Vec<KyutaiWord>> {
        // The silence also completes any part of a frame still pending.
        let tail = (self.tail_secs * SAMPLE_RATE as f64).round() as usize;
        let mut words = self.push(&vec![0.0; tail])?;
        words.extend(self.take_word());
        Ok(words)
    }

    /// Transcribes a whole clip, 24 kHz mono.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Vec<KyutaiWord>> {
        self.reset()?;
        let mut words = self.push(pcm)?;
        words.extend(self.finish()?);
        Ok(words)
    }

    fn take_word(&mut self) -> Option<KyutaiWord> {
        if self.word.is_empty() {
            return None;
        }
        let tokens = std::mem::take(&mut self.word);
        Some(KyutaiWord {
            text: self.decode(&tokens),
            start: (self.last_stop - self.lead_in).max(0.0),
        })
    }

    /// SentencePiece decoding: pieces joined, `▁` as a space, `<0xNN>` as
    /// that byte.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            let piece = self
                .pieces
                .get(t as usize)
                .map(String::as_str)
                .unwrap_or("");
            match piece
                .strip_prefix("<0x")
                .and_then(|p| p.strip_suffix('>'))
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
            {
                Some(byte) => bytes.push(byte),
                None => bytes.extend_from_slice(piece.replace('\u{2581}', " ").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &x)| {
            if x > best.1 { (i, x) } else { best }
        })
        .0 as u32
}
