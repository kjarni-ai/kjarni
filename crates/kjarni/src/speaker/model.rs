//! Core Speaker implementation.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use kjarni_models::models::kokoro::gpu::GpuDecoder;
use kjarni_models::models::kokoro::{KokoroModel, Noise, Voice};
use kjarni_models::tts::g2p::byt5::Byt5Fallback;
use kjarni_models::tts::g2p::overrides::{self, BadPronunciation, Reading};
use kjarni_models::tts::g2p::spanish::SpanishG2p;
use kjarni_models::tts::g2p::tagger::Tagger;
use kjarni_models::tts::g2p::{
    DEFAULT_TAGGER, EnglishG2p, Fallback, PhonemeToken, lexicon_file, tagger_file,
};
use kjarni_models::tts::timing::{TokenIds, token_spans};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::models::{ModelArchitecture, ModelType};

use crate::common::{DownloadPolicy, KjarniDevice, KjarniError, ensure_model_downloaded};

use super::builder::SpeakerBuilder;
use super::text::{Piece, crossfade, pieces, pieces_at};
use super::types::{SpeakOptions, SpeakerError, SpeakerResult, Speech, SpokenWord, TimedSpeech};

/// Samples two pieces of speech overlap by where they join: 10 ms.
const JOIN_SAMPLES: usize = 240;

/// byt5-g2p, loaded from its folder the first time a word needs it.
struct LazyByt5 {
    dir: PathBuf,
    british: bool,
    model: Mutex<Option<Byt5Fallback>>,
}

impl Fallback for LazyByt5 {
    fn phonemes(&self, word: &str) -> anyhow::Result<Option<String>> {
        let mut model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("byt5-g2p poisoned"))?;
        if model.is_none() {
            *model = Some(Byt5Fallback::from_folder(&self.dir, self.british)?);
        }
        model.as_ref().expect("loaded").phonemes(word)
    }
}

/// Speaks text with Kokoro-82M: English or Spanish text to phonemes, then
/// speech.
pub struct Speaker {
    model: KokoroModel,
    /// The decoder's weights on the GPU, when built for one. The text
    /// encoder and the prosody predictor stay on the CPU: they are small and
    /// step through an LSTM, and the decoder is nearly all the time.
    gpu: Option<GpuDecoder>,
    model_name: String,
    lexicon: Option<PathBuf>,
    /// spaCy's English tagger beside the weights, which reads heteronyms
    /// by part of speech as misaki does; without it a few rules stand in.
    tagger: Option<PathBuf>,
    tagger_loaded: OnceLock<Arc<Tagger>>,
    byt5: Option<PathBuf>,
    american: OnceLock<Arc<EnglishG2p>>,
    british: OnceLock<Arc<EnglishG2p>>,
    spanish: OnceLock<Arc<SpanishG2p>>,
    /// Words read as the user says, ahead of the dictionaries.
    words: Vec<(String, Reading)>,
    voice: String,
    speed: f32,
    seed: u64,
}

/// Fetches spaCy's English tagger beside the weights when they were
/// downloaded before it was published with them. Without it a few rules
/// stand in, so a failed download is only reported.
pub(super) async fn fetch_tagger(dir: &std::path::Path, model_type: ModelType, quiet: bool) {
    if tagger_file(dir).exists() {
        return;
    }
    let base = model_type.info().paths.config_url;
    let url = format!(
        "{}{DEFAULT_TAGGER}",
        base.strip_suffix("config.json").unwrap_or(base)
    );
    if let Err(e) =
        kjarni_transformers::models::registry::download_file(dir, DEFAULT_TAGGER, &url, quiet).await
        && !quiet
    {
        eprintln!("Could not download the English tagger ({e}); heteronyms are read by rules.");
    }
}

/// A G2P error as [`SpeakerError::Pronunciation`] when a pronunciation
/// caused it.
fn pronunciation(e: anyhow::Error) -> SpeakerError {
    match e.downcast_ref::<BadPronunciation>() {
        Some(bad) => SpeakerError::Pronunciation(bad.to_string()),
        None => SpeakerError::Synthesis(e),
    }
}

fn check_speed(speed: f32) -> SpeakerResult<f32> {
    if speed.is_finite() && speed > 0.0 {
        Ok(speed)
    } else {
        Err(SpeakerError::InvalidSpeed(speed))
    }
}

/// The language a voice reads text in, by the first letter of its name or
/// of the first of several mixed: `a` American English, `b` British, `e`
/// Spanish.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Language {
    American,
    British,
    Spanish,
}

fn language(voice: &str) -> SpeakerResult<Language> {
    match voice.trim().chars().next() {
        Some('a') => Ok(Language::American),
        Some('b') => Ok(Language::British),
        Some('e') => Ok(Language::Spanish),
        _ => Err(SpeakerError::UnsupportedLanguage(voice.to_string())),
    }
}

/// Text to phonemes in one of the languages.
enum G2p {
    English(Arc<EnglishG2p>),
    Spanish(Arc<SpanishG2p>),
}

impl G2p {
    fn tokens(&self, text: &str) -> SpeakerResult<Vec<PhonemeToken>> {
        match self {
            G2p::English(g) => g.tokens(text).map_err(pronunciation),
            G2p::Spanish(g) => Ok(g.tokens(text)),
        }
    }
}

impl Speaker {
    /// A Speaker with default settings: `af_heart` at normal speed.
    pub async fn new(model: &str) -> SpeakerResult<Self> {
        SpeakerBuilder::new(model).build().await
    }

    /// Create a builder for custom configuration.
    pub fn builder(model: &str) -> SpeakerBuilder {
        SpeakerBuilder::new(model)
    }

    pub(crate) async fn from_builder(b: SpeakerBuilder) -> SpeakerResult<Self> {
        let speed = check_speed(b.speed)?;
        let cache = b.cache_dir.as_deref();
        let (dir, model_name) = match &b.model_path {
            Some(path) => (
                path.clone(),
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string()),
            ),
            None => {
                let model_type = ModelType::from_cli_name(&b.model)
                    .ok_or_else(|| SpeakerError::UnknownModel(unknown_model(&b.model)))?;
                if model_type.architecture() != ModelArchitecture::Kokoro {
                    return Err(SpeakerError::IncompatibleModel {
                        model: b.model.clone(),
                        reason: "it is not a text-to-speech model. Use kokoro-82m.".to_string(),
                    });
                }
                let dir =
                    ensure_model_downloaded(model_type, cache, b.download_policy, b.quiet).await?;
                if b.download_policy != DownloadPolicy::Never {
                    fetch_tagger(&dir, model_type, b.quiet).await;
                }
                (dir, model_type.cli_name().to_string())
            }
        };
        let byt5 = if b.fallback {
            Some(
                ensure_model_downloaded(ModelType::ByT5G2p, cache, b.download_policy, b.quiet)
                    .await?,
            )
        } else {
            None
        };
        let model = KokoroModel::from_folder(&dir).map_err(|source| KjarniError::LoadFailed {
            model: model_name.clone(),
            source,
        })?;
        let gpu = if b.device == KjarniDevice::Gpu {
            let context = WgpuContext::new()
                .await
                .map_err(|_| KjarniError::GpuUnavailable)?;
            let decoder =
                model
                    .gpu_decoder(&context)
                    .map_err(|source| KjarniError::LoadFailed {
                        model: model_name.clone(),
                        source,
                    })?;
            Some(decoder)
        } else {
            None
        };
        let lexicon = lexicon_file(&dir).ok().filter(|p| p.exists());
        let tagger = Some(tagger_file(&dir)).filter(|p| p.exists());
        let speaker = Self {
            model,
            gpu,
            model_name,
            lexicon,
            tagger,
            tagger_loaded: OnceLock::new(),
            byt5,
            american: OnceLock::new(),
            british: OnceLock::new(),
            spanish: OnceLock::new(),
            words: Vec::new(),
            voice: b.voice,
            speed,
            seed: b.seed,
        };
        let mut speaker = speaker;
        for path in &b.lexicons {
            speaker.load_lexicon(path)?;
        }
        for (word, how) in &b.words {
            speaker.pronounce(word, how)?;
        }
        // An unknown default voice fails here rather than at the first call.
        speaker
            .model
            .voice(&speaker.voice)
            .map_err(|_| speaker.unknown_voice(&speaker.voice))?;
        Ok(speaker)
    }

    fn unknown_voice(&self, voice: &str) -> SpeakerError {
        SpeakerError::UnknownVoice {
            voice: voice.to_string(),
            available: self.voices().join(", "),
        }
    }

    /// Whether the decoder runs on the GPU.
    pub fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// One piece of phonemes spoken: on the GPU when there is one, with the
    /// noise seeded by the piece's place so the same text gives the same audio.
    pub(super) fn synthesize(
        &self,
        phonemes: &str,
        voice: &Voice,
        speed: f32,
        piece: usize,
    ) -> SpeakerResult<Vec<f32>> {
        Ok(self.synthesize_timed(phonemes, voice, speed, piece)?.0)
    }

    /// [`Self::synthesize`], with the frames each token lasts.
    fn synthesize_timed(
        &self,
        phonemes: &str,
        voice: &Voice,
        speed: f32,
        piece: usize,
    ) -> SpeakerResult<(Vec<f32>, Vec<usize>)> {
        let noise = Noise::Seed(self.seed ^ piece as u64);
        let Some(gpu) = &self.gpu else {
            let out = self.model.synthesize(phonemes, voice, speed, noise)?;
            return Ok((out.audio, out.durations));
        };
        let ids = self.model.tokenize(phonemes)?;
        let style = voice.style(phonemes.chars().count());
        let prosody = self.model.predict(&ids, style, speed)?;
        // The readback drives the device itself, so this needs no runtime.
        let audio =
            futures::executor::block_on(self.model.decode_gpu(gpu, &prosody, style, noise))?;
        Ok((audio, prosody.durations))
    }

    /// The registry name, or the name of the folder the model was loaded from.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Samples per second of the audio.
    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate()
    }

    /// The voices, by name: `af_heart`, `bm_george` and the rest.
    pub fn voices(&self) -> Vec<String> {
        self.model.voices().map(str::to_string).collect()
    }

    /// The voice a call without one speaks in.
    pub fn default_voice(&self) -> &str {
        &self.voice
    }

    fn g2p(&self, language: Language) -> SpeakerResult<G2p> {
        if language == Language::Spanish {
            if let Some(g2p) = self.spanish.get() {
                return Ok(G2p::Spanish(g2p.clone()));
            }
            let mut g2p = SpanishG2p::new();
            g2p.add_words(&self.words).map_err(pronunciation)?;
            let g2p = Arc::new(g2p);
            return Ok(G2p::Spanish(self.spanish.get_or_init(|| g2p).clone()));
        }
        self.english(language == Language::British)
            .map(G2p::English)
    }

    fn english(&self, british: bool) -> SpeakerResult<Arc<EnglishG2p>> {
        let cell = if british {
            &self.british
        } else {
            &self.american
        };
        if let Some(g2p) = cell.get() {
            return Ok(g2p.clone());
        }
        let lexicon = self
            .lexicon
            .as_deref()
            .ok_or_else(|| SpeakerError::NoDictionaries(self.model_name.clone()))?;
        let fallback = self.byt5.as_ref().map(|dir| {
            Box::new(LazyByt5 {
                dir: dir.clone(),
                british,
                model: Mutex::new(None),
            }) as Box<dyn Fallback>
        });
        let mut g2p = EnglishG2p::from_file(lexicon, british, fallback)?;
        if let Some(path) = &self.tagger {
            let tagger = match self.tagger_loaded.get() {
                Some(t) => t.clone(),
                None => {
                    let t = Arc::new(Tagger::from_file(path)?);
                    self.tagger_loaded.get_or_init(|| t).clone()
                }
            };
            g2p.set_tagger(tagger);
        }
        g2p.add_words(&self.words).map_err(pronunciation)?;
        let g2p = Arc::new(g2p);
        Ok(cell.get_or_init(|| g2p).clone())
    }

    /// Read `word` as `how` says, ahead of the built-in dictionaries:
    /// `/phonemes/`, such as `/kjˈɑɹni/`, or another spelling, such as
    /// `kyarnee`, read as that spelling is. It is found as dictionary words
    /// are, capitalised or not and with endings such as `'s`. Phonemes with
    /// a symbol Kokoro has no sound for are refused.
    ///
    /// Text can also give a pronunciation where a word is used, in misaki's
    /// markup: `[Kjarni](/kjˈɑɹni/)`, or `[read](+2)` for more stress.
    pub fn pronounce(&mut self, word: &str, how: &str) -> SpeakerResult<()> {
        self.add_words(vec![(word.to_string(), Reading::parse(how))])
    }

    /// [`Self::pronounce`] for each word in a dictionary file: one word per
    /// line, then `/phonemes/` or another spelling; `#` starts a comment.
    ///
    /// ```text
    /// Kjarni   /kjˈɑɹni/
    /// Nguyen   win
    /// ```
    pub fn load_lexicon(&mut self, path: impl AsRef<Path>) -> SpeakerResult<()> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| SpeakerError::Pronunciation(format!("reading {}: {e}", path.display())))?;
        let words = overrides::parse_dictionary(&text).map_err(|e| {
            SpeakerError::Pronunciation(format!("{}: {}", path.display(), pronunciation(e)))
        })?;
        self.add_words(words)
    }

    fn add_words(&mut self, words: Vec<(String, Reading)>) -> SpeakerResult<()> {
        for (word, reading) in &words {
            if word.is_empty() || word.contains(char::is_whitespace) {
                return Err(SpeakerError::Pronunciation(format!(
                    "\"{word}\" is not one word; a pronunciation is for a single word"
                )));
            }
            match reading {
                Reading::Phonemes(ps) => {
                    overrides::check_phonemes(word, ps).map_err(pronunciation)?
                }
                Reading::Spelling(s) if s.trim().is_empty() => {
                    return Err(SpeakerError::Pronunciation(format!(
                        "\"{word}\" needs /phonemes/ or a spelling to read it as"
                    )));
                }
                Reading::Spelling(_) => {}
            }
        }
        self.words.extend(words);
        // Built again, with the words, when next needed.
        self.american.take();
        self.british.take();
        self.spanish.take();
        Ok(())
    }

    pub(super) fn resolve(&self, options: &SpeakOptions) -> SpeakerResult<(String, Voice, f32)> {
        let name = options.voice.clone().unwrap_or_else(|| self.voice.clone());
        let voice = self
            .model
            .voice(&name)
            .map_err(|_| self.unknown_voice(&name))?;
        let speed = check_speed(options.speed.unwrap_or(self.speed))?;
        Ok((name, voice, speed))
    }

    /// The phonemes Kokoro reads for `text` in a voice's language: American
    /// English for `a…` voices, British for `b…`, Spanish for `e…`.
    pub fn phonemes(&self, text: &str, voice: Option<&str>) -> SpeakerResult<String> {
        Ok(self.spoken(text, voice)?.0)
    }

    /// [`Self::phonemes`], and each token read with the byte offset of its
    /// phonemes in them.
    fn spoken(
        &self,
        text: &str,
        voice: Option<&str>,
    ) -> SpeakerResult<(String, Vec<(PhonemeToken, usize)>)> {
        let g2p = self.g2p(language(voice.unwrap_or(&self.voice))?)?;
        let mut out = String::new();
        let mut tokens = Vec::new();
        // Paragraphs one at a time; within one, the G2P sees whole sentences.
        for paragraph in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let read = g2p.tokens(paragraph)?;
            let ps: String = read
                .iter()
                .map(|t| format!("{}{}", t.phonemes, t.whitespace))
                .collect();
            if ps.trim().is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            // Where the paragraph's phonemes, less leading space, start.
            let base = out.len() as isize - (ps.len() - ps.trim_start().len()) as isize;
            let mut at = 0;
            for t in read {
                let len = t.phonemes.len() + t.whitespace.len();
                if !t.phonemes.is_empty() {
                    tokens.push((t, (base + at as isize) as usize));
                }
                at += len;
            }
            out.push_str(ps.trim());
        }
        Ok((out, tokens))
    }

    /// `text` spoken in the default voice and speed.
    pub fn speak(&self, text: &str) -> SpeakerResult<Speech> {
        self.speak_with(text, &SpeakOptions::default())
    }

    /// `text` spoken with `options` in place of the defaults. Long text is
    /// spoken a few sentences at a time and joined.
    pub fn speak_with(&self, text: &str, options: &SpeakOptions) -> SpeakerResult<Speech> {
        let mut audio = Vec::new();
        for piece in self.stream_with(text, options)? {
            crossfade(&mut audio, &piece?.samples, JOIN_SAMPLES);
        }
        Ok(Speech {
            samples: audio,
            sample_rate: self.sample_rate(),
        })
    }

    /// `text` spoken with `options`, as [`Self::speak_with`], with when each
    /// of its words and punctuation marks is spoken. The times are Kokoro's
    /// pipeline's, from the frames its duration predictor gives each phoneme.
    pub fn speak_timed(&self, text: &str, options: &SpeakOptions) -> SpeakerResult<TimedSpeech> {
        let (name, voice, speed) = self.resolve(options)?;
        let (phonemes, tokens) = self.spoken(text, Some(&name))?;
        let pieces = pieces_at(&phonemes);
        if pieces.is_empty() {
            return Err(SpeakerError::EmptyText);
        }
        let rate = self.sample_rate() as f32;
        let mut audio = Vec::new();
        let mut words = Vec::new();
        for (i, piece) in pieces.iter().enumerate() {
            let (samples, durations) = self.synthesize_timed(&piece.text, &voice, speed, i)?;
            let start = audio.len() - JOIN_SAMPLES.min(audio.len()).min(samples.len());
            let offset = start as f32 / rate;
            for (token, span) in self.piece_spans(piece, &tokens, &durations) {
                words.push(SpokenWord {
                    text: token.text.clone(),
                    phonemes: token.phonemes.clone(),
                    start: offset + span.start as f32,
                    end: offset + span.end as f32,
                });
            }
            crossfade(&mut audio, &samples, JOIN_SAMPLES);
        }
        Ok(TimedSpeech {
            speech: Speech {
                samples: audio,
                sample_rate: self.sample_rate(),
            },
            words,
        })
    }

    /// The tokens a piece holds, each with its time in the piece's audio.
    fn piece_spans<'t>(
        &self,
        piece: &Piece,
        tokens: &'t [(PhonemeToken, usize)],
        durations: &[usize],
    ) -> Vec<(&'t PhonemeToken, kjarni_models::tts::timing::Span)> {
        // Each token's phonemes in the piece's text, in order.
        let mut placed: Vec<(&PhonemeToken, usize, usize)> = tokens
            .iter()
            .filter_map(|(t, at)| {
                let start = piece.position(*at)?;
                let end = (start + t.phonemes.len()).min(piece.text.len());
                Some((t, start, end))
            })
            .collect();
        placed.sort_by_key(|&(_, start, _)| start);
        let ids = |s: &str| s.chars().filter(|&c| self.model.knows(c)).count();
        let counts: Vec<TokenIds> = placed
            .iter()
            .enumerate()
            .map(|(k, &(_, start, end))| {
                let next = placed.get(k + 1).map_or(piece.text.len(), |p| p.1).max(end);
                TokenIds {
                    phonemes: ids(&piece.text[start..end]),
                    space: ids(&piece.text[end..next]),
                }
            })
            .collect();
        token_spans(&counts, durations, self.model.frames_per_second())
            .into_iter()
            .zip(placed)
            .filter_map(|(span, (t, _, _))| Some((t, span?)))
            .collect()
    }

    /// Phonemes, as [`Self::phonemes`] gives them or in another language's
    /// symbols Kokoro knows, spoken in any voice.
    pub fn speak_phonemes(&self, phonemes: &str, options: &SpeakOptions) -> SpeakerResult<Speech> {
        let (_, voice, speed) = self.resolve(options)?;
        let mut audio = Vec::new();
        for (i, piece) in pieces(phonemes).iter().enumerate() {
            let out = self.synthesize(piece, &voice, speed, i)?;
            crossfade(&mut audio, &out, JOIN_SAMPLES);
        }
        if audio.is_empty() {
            return Err(SpeakerError::EmptyText);
        }
        Ok(Speech {
            samples: audio,
            sample_rate: self.sample_rate(),
        })
    }

    /// `text` spoken a few sentences at a time, each piece made when it is
    /// asked for, so playing can start before the rest is made.
    pub fn stream_with(
        &self,
        text: &str,
        options: &SpeakOptions,
    ) -> SpeakerResult<SpeechStream<'_>> {
        let (name, voice, speed) = self.resolve(options)?;
        let phonemes = self.phonemes(text, Some(&name))?;
        let pieces = pieces(&phonemes);
        if pieces.is_empty() {
            return Err(SpeakerError::EmptyText);
        }
        Ok(SpeechStream {
            speaker: self,
            voice,
            speed,
            pieces: pieces.into_iter().enumerate(),
        })
    }

    /// [`Self::stream_with`] in the default voice and speed.
    pub fn stream(&self, text: &str) -> SpeakerResult<SpeechStream<'_>> {
        self.stream_with(text, &SpeakOptions::default())
    }
}

/// Speech a piece at a time, from [`Speaker::stream`].
pub struct SpeechStream<'a> {
    speaker: &'a Speaker,
    voice: Voice,
    speed: f32,
    pieces: std::iter::Enumerate<std::vec::IntoIter<String>>,
}

impl Iterator for SpeechStream<'_> {
    type Item = SpeakerResult<Speech>;

    fn next(&mut self) -> Option<Self::Item> {
        let (i, piece) = self.pieces.next()?;
        let s = self.speaker;
        Some(
            s.synthesize(&piece, &self.voice, self.speed, i)
                .map(|samples| Speech {
                    samples,
                    sample_rate: s.sample_rate(),
                }),
        )
    }
}

fn unknown_model(name: &str) -> String {
    let similar = ModelType::find_similar(name);
    match similar.first() {
        Some((suggestion, _)) => format!("Unknown model '{name}'. Did you mean '{suggestion}'?"),
        None => format!("Unknown model '{name}'. Use kokoro-82m."),
    }
}
