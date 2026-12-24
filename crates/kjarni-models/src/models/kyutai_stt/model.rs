//! Loading a Kyutai STT folder and running it: whole clips with
//! [`KyutaiStt::transcribe`], or audio as it arrives with
//! [`KyutaiStt::push`] and [`KyutaiStt::finish`].

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use kjarni_transformers::{tensor::DType, tokenizer::sentencepiece_pieces, weights::ModelWeights};

use super::config::{FRAME_RATE, KyutaiFiles};
use super::lm::{AudioFrame, KyutaiLm, LmStep, LmStream};
use super::mimi::{MimiEncoder, MimiQuantizer, MimiStream, SAMPLE_RATE};

/// The text tokens that end a word: padding, and the end-of-word marker.
const PAD: u32 = 0;
const WORD_END: u32 = 3;

/// A word and when it was spoken, in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct KyutaiWord {
    pub text: String,
    pub start: f64,
}

/// A loaded model, shared by every stream: cloning it is cheap.
#[derive(Clone)]
pub struct KyutaiModel {
    inner: Arc<Shared>,
}

struct Shared {
    mimi: MimiEncoder,
    /// Present when the model reads codes.
    quantizer: Option<MimiQuantizer>,
    lm: KyutaiLm,
    pieces: Vec<String>,
    delay: usize,
    lead_in_secs: f64,
    tail_secs: f64,
    frame_lag: usize,
    time_lag: usize,
    languages: Vec<String>,
}

/// One stream of audio being transcribed: everything that depends on what it
/// has heard so far. Made by [`KyutaiModel::stream`].
pub struct KyutaiStream {
    mimi: MimiStream,
    lm: LmStream,
    step: usize,
    text_token: u32,
    previous_latent: Option<Vec<f32>>,
    /// The codes of the frame before, which the next step reads.
    previous_codes: Option<Vec<u32>>,
    word: Vec<u32>,
    last_stop: f64,
    /// Seconds of silence fed before the caller's audio.
    lead_in: f64,
}

/// How to load a Kyutai model.
#[derive(Clone)]
pub struct KyutaiOptions {
    /// The language model's weights stored as this type: `Q8_0` halves what
    /// each step reads. `None` keeps the file's.
    pub lm_dtype: Option<DType>,
    /// Runs the language model's transformer on this GPU.
    pub gpu: Option<std::sync::Arc<kjarni_transformers::WgpuContext>>,
    /// How many streams the GPU keeps room for at once. Each takes the
    /// language model's window of keys and values, about 200 MB for
    /// `stt-1b-en_fr`. The CPU has no limit.
    pub max_streams: usize,
}

impl Default for KyutaiOptions {
    fn default() -> Self {
        Self {
            lm_dtype: None,
            gpu: None,
            max_streams: 1,
        }
    }
}

/// What one stream's step reads, before it is lent to the batch.
enum FrameInput {
    Start,
    Codes(Vec<u32>),
    Latent(Vec<f32>),
}

impl KyutaiModel {
    /// Loads a model folder: Kyutai's `config.json` with the files beside
    /// it, as on Hugging Face, or a `config-moshi-server.toml` in it or in its
    /// `model/`, with paths relative to the folder.
    pub fn from_folder(dir: &Path) -> Result<Self> {
        Self::from_folder_with(dir, &KyutaiOptions::default())
    }

    /// [`Self::from_folder`] with a weight type, a GPU or room for more
    /// streams.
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
            options.max_streams,
        )
        .context("loading the language model")?;
        let tokenizer = std::fs::read(&files.tokenizer)
            .with_context(|| format!("reading {}", files.tokenizer.display()))?;
        Ok(Self {
            inner: Arc::new(Shared {
                mimi,
                quantizer,
                lm,
                pieces: sentencepiece_pieces(&tokenizer)?,
                delay: files.delay,
                lead_in_secs: files.lead_in_secs,
                tail_secs: files.tail_secs,
                frame_lag: files.frame_lag,
                time_lag: files.time_lag,
                languages: files.languages,
            }),
        })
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

    /// A new stream, already fed the silence the model expects first. On
    /// the GPU it holds one of [`KyutaiOptions::max_streams`] until dropped.
    pub fn stream(&self) -> Result<KyutaiStream> {
        let s = &*self.inner;
        let mut stream = KyutaiStream {
            mimi: s.mimi.stream(),
            lm: s.lm.stream()?,
            step: 0,
            text_token: s.lm.text_start_token(),
            previous_latent: None,
            previous_codes: None,
            word: Vec::new(),
            last_stop: 0.0,
            lead_in: 0.0,
        };
        let lead_in = (s.lead_in_secs * SAMPLE_RATE as f64).round() as usize;
        self.push(&mut stream, &vec![0.0; lead_in])?;
        stream.lead_in = s.lead_in_secs;
        Ok(stream)
    }

    /// The languages the model hears, as codes, when its files say.
    pub fn languages(&self) -> &[String] {
        &self.inner.languages
    }

    /// The text trails the audio by this many seconds.
    pub fn delay_secs(&self) -> f64 {
        self.inner.delay as f64 / FRAME_RATE
    }

    /// Adds 24 kHz mono samples to `stream` and returns the words they
    /// complete.
    pub fn push(&self, stream: &mut KyutaiStream, pcm: &[f32]) -> Result<Vec<KyutaiWord>> {
        Ok(self
            .push_batch(&mut [(stream, pcm)])?
            .pop()
            .expect("one stream"))
    }

    /// Adds each stream's samples and returns, per stream in order, the
    /// words they complete. Mimi encodes the streams in parallel, then the
    /// language model steps them together, one batch per 80 ms frame, so a
    /// step reads its weights once for every stream. Each stream gets the
    /// words it would get alone.
    pub fn push_batch(
        &self,
        items: &mut [(&mut KyutaiStream, &[f32])],
    ) -> Result<Vec<Vec<KyutaiWord>>> {
        let s = &*self.inner;
        // Mimi for every stream, then, for models that read codes, every
        // stream's frames through the quantizer together.
        let latents = {
            let pcm: Vec<&[f32]> = items.iter().map(|(_, pcm)| *pcm).collect();
            let mut mimi: Vec<&mut MimiStream> = items
                .iter_mut()
                .map(|(stream, _)| &mut stream.mimi)
                .collect();
            s.mimi.push_many(&mut mimi, &pcm)?
        };
        let mut codes: Vec<Vec<Vec<u32>>> = match &s.quantizer {
            Some(q) => {
                let views: Vec<_> = latents.iter().map(|l| l.view()).collect();
                let all = ndarray::concatenate(ndarray::Axis(0), &views)?;
                let mut all = q.encode_rows(all.view()).into_iter();
                latents
                    .iter()
                    .map(|l| all.by_ref().take(l.nrows()).collect())
                    .collect()
            }
            None => Vec::new(),
        };
        let frames = latents.iter().map(|l| l.nrows()).max().unwrap_or(0);
        let mut words: Vec<Vec<KyutaiWord>> = vec![Vec::new(); items.len()];

        // `f` is a frame number for every stream, not a position in one list.
        #[allow(clippy::needless_range_loop)]
        for f in 0..frames {
            // The streams with a frame at `f`, and what each step reads: step 0
            // the start frame; after it, step k reads frame k - frame_lag, as
            // codes or as the continuous latent.
            let mut active = Vec::new();
            let mut inputs = Vec::new();
            for (i, (stream, _)) in items.iter_mut().enumerate() {
                if f >= latents[i].nrows() {
                    continue;
                }
                let latent = latents[i].row(f);
                let input = if stream.step == 0 {
                    FrameInput::Start
                } else if s.quantizer.is_some() && s.frame_lag == 1 {
                    FrameInput::Codes(stream.previous_codes.take().unwrap_or_default())
                } else if s.quantizer.is_some() {
                    FrameInput::Codes(std::mem::take(&mut codes[i][f]))
                } else if s.frame_lag == 1 {
                    FrameInput::Latent(stream.previous_latent.take().unwrap_or_default())
                } else {
                    FrameInput::Latent(latent.to_vec())
                };
                stream.previous_latent = Some(latent.to_vec());
                if s.quantizer.is_some() && s.frame_lag == 1 {
                    stream.previous_codes = Some(std::mem::take(&mut codes[i][f]));
                }
                active.push(i);
                inputs.push(input);
            }
            let mut steps: Vec<LmStep> = Vec::with_capacity(active.len());
            let mut next = active.iter().peekable();
            for (i, (stream, _)) in items.iter_mut().enumerate() {
                if next.peek() != Some(&&i) {
                    continue;
                }
                next.next();
                let frame = match &inputs[steps.len()] {
                    FrameInput::Start => AudioFrame::Start,
                    FrameInput::Codes(c) => AudioFrame::Codes(c),
                    FrameInput::Latent(l) => AudioFrame::Latent(l),
                };
                steps.push(LmStep {
                    text_token: stream.text_token,
                    stream: &mut stream.lm,
                    frame,
                });
            }
            let logits = s.lm.step_batch(&mut steps)?;
            drop(steps);
            for (&i, logits) in active.iter().zip(&logits) {
                let stream = &mut *items[i].0;
                if let Some(word) = self.advance(stream, argmax(logits)) {
                    words[i].push(word);
                }
            }
        }
        Ok(words)
    }

    /// Takes one step's token into `stream`, returning the word it ends.
    fn advance(&self, stream: &mut KyutaiStream, token: u32) -> Option<KyutaiWord> {
        let (delay, lag) = (self.inner.delay, self.inner.time_lag);
        stream.text_token = token;
        stream.step += 1;
        if stream.step < delay {
            return None;
        }
        let word = if token == PAD || token == WORD_END {
            self.take_word(stream)
        } else if self.starts_word(token) && !stream.word.is_empty() {
            // A piece starting with `▁` begins a word even with no pad before
            // it; the new word starts at this token's frame.
            let word = self.take_word(stream);
            stream.last_stop = token_secs(stream.step - 1, delay + lag);
            stream.word.push(token);
            word
        } else {
            stream.word.push(token);
            None
        };
        if token == PAD {
            // The next word starts no earlier than the next step's token.
            stream.last_stop = token_secs(stream.step, delay + lag);
        }
        word
    }

    /// Feeds enough silence for the text to catch up with the audio, and
    /// returns the remaining words.
    pub fn finish(&self, stream: &mut KyutaiStream) -> Result<Vec<KyutaiWord>> {
        let mut words = self.push(stream, &vec![0.0; self.tail_samples()])?;
        words.extend(self.take_word(stream));
        Ok(words)
    }

    /// How much silence [`Self::finish`] feeds, in 24 kHz samples: enough for
    /// the text to catch up with the audio, and to complete any part of a
    /// frame still pending. A caller feeding it in pieces, through
    /// [`Self::push_batch`], ends with [`Self::take_word`].
    pub fn tail_samples(&self) -> usize {
        (self.inner.tail_secs * SAMPLE_RATE as f64).round() as usize
    }

    /// The word `stream` is in the middle of, ended: the last step of
    /// [`Self::finish`].
    pub fn take_word(&self, stream: &mut KyutaiStream) -> Option<KyutaiWord> {
        if stream.word.is_empty() {
            return None;
        }
        let tokens = std::mem::take(&mut stream.word);
        let text = self.decode(&tokens);
        // A lone `▁` before a pad is no word.
        (!text.is_empty()).then(|| KyutaiWord {
            text,
            start: (stream.last_stop - stream.lead_in).max(0.0),
        })
    }

    /// Whether `token`'s piece begins with SentencePiece's word marker `▁`.
    fn starts_word(&self, token: u32) -> bool {
        self.inner
            .pieces
            .get(token as usize)
            .is_some_and(|p| p.starts_with('\u{2581}'))
    }

    /// SentencePiece decoding: pieces joined, `▁` as a space, `<0xNN>` as
    /// that byte.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            let piece = self
                .inner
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

/// The time, in the audio, of the token step `step` gives: `delay` frames
/// before the step, where `delay` includes the model's time lag.
fn token_secs(step: usize, delay: usize) -> f64 {
    step.saturating_sub(delay) as f64 / FRAME_RATE
}

/// A model with one stream of its own: the simple way to transcribe one
/// recording or one live source at a time.
pub struct KyutaiStt {
    model: KyutaiModel,
    stream: Option<KyutaiStream>,
    /// Counts the streams started, so a caller can tell its stream is still
    /// the one in progress.
    session: u64,
}

impl KyutaiStt {
    /// Loads a model folder; see [`KyutaiModel::from_folder`].
    pub fn from_folder(dir: &Path) -> Result<Self> {
        Self::new(KyutaiModel::from_folder(dir)?)
    }

    /// [`Self::from_folder`] with a weight type or a GPU.
    pub fn from_folder_with(dir: &Path, options: &KyutaiOptions) -> Result<Self> {
        Self::new(KyutaiModel::from_folder_with(dir, options)?)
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
        Self::new(KyutaiModel::from_registry(model_type, cache_dir, options, quiet).await?)
    }

    /// One stream on `model`.
    pub fn new(model: KyutaiModel) -> Result<Self> {
        let mut stt = Self {
            model,
            stream: None,
            session: 0,
        };
        stt.reset()?;
        Ok(stt)
    }

    /// The shared model, for starting more streams on it.
    pub fn model(&self) -> &KyutaiModel {
        &self.model
    }

    /// Starts a new stream, with the silence the model expects first.
    pub fn reset(&mut self) -> Result<()> {
        // The old stream gives back its GPU slot before the new one takes one.
        self.stream = None;
        self.stream = Some(self.model.stream()?);
        self.session += 1;
        Ok(())
    }

    /// Which stream is in progress: it changes with every [`reset`](Self::reset).
    pub fn session(&self) -> u64 {
        self.session
    }

    /// The languages the model hears, as codes, when its files say.
    pub fn languages(&self) -> &[String] {
        self.model.languages()
    }

    /// The text trails the audio by this many seconds.
    pub fn delay_secs(&self) -> f64 {
        self.model.delay_secs()
    }

    fn stream(&mut self) -> Result<&mut KyutaiStream> {
        if self.stream.is_none() {
            self.reset()?;
        }
        Ok(self.stream.as_mut().expect("just made"))
    }

    /// Adds 24 kHz mono samples and returns the words they complete.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<KyutaiWord>> {
        let model = self.model.clone();
        model.push(self.stream()?, pcm)
    }

    /// Feeds enough silence for the text to catch up with the audio, and
    /// returns the remaining words.
    pub fn finish(&mut self) -> Result<Vec<KyutaiWord>> {
        let model = self.model.clone();
        model.finish(self.stream()?)
    }

    /// Transcribes a whole clip, 24 kHz mono.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Vec<KyutaiWord>> {
        self.reset()?;
        let mut words = self.push(pcm)?;
        words.extend(self.finish()?);
        Ok(words)
    }

    /// SentencePiece decoding: pieces joined, `▁` as a space, `<0xNN>` as
    /// that byte.
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.model.decode(tokens)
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
