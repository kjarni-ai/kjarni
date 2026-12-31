//! Core Speaker implementation.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use kjarni_models::models::kokoro::gpu::GpuDecoder;
use kjarni_models::models::kokoro::{KokoroModel, Noise, Voice};
use kjarni_models::tts::g2p::byt5::Byt5Fallback;
use kjarni_models::tts::g2p::french::FrenchG2p;
use kjarni_models::tts::g2p::hindi::HindiG2p;
use kjarni_models::tts::g2p::italian::ItalianG2p;
use kjarni_models::tts::g2p::overrides::{self, BadPronunciation, Reading};
use kjarni_models::tts::g2p::portuguese::PortugueseG2p;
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
use super::captions::{CaptionOptions, CaptionTrack, Cue, SpokenCue, assign_voices, spoken_text};
use super::text::{Piece, crossfade, pieces, pieces_at};
use super::types::{
    Fit, FitOptions, FittedSpeech, SpeakOptions, SpeakerError, SpeakerResult, Speech, SpokenWord,
    TimedSpeech,
};

/// Samples two pieces of speech overlap by where they join: 10 ms.
const JOIN_SAMPLES: usize = 240;

/// Samples faded in and out where a fitted line is cut: 5 ms.
const EDGE_FADE: usize = 120;

/// A line to fit: its pieces, its tokens with where they are in the
/// phonemes, and each piece's raw durations.
struct Line {
    pieces: Vec<Piece>,
    tokens: Vec<(PhonemeToken, usize)>,
    raw: Vec<Vec<f32>>,
}

/// Samples in pieces of these lengths once joined.
fn joined_length(lengths: &[usize]) -> usize {
    lengths.iter().fold(0, |total, &len| {
        total - JOIN_SAMPLES.min(total).min(len) + len
    })
}

/// Where the speech is: from the first token's start to the last word's
/// end, or the whole of `total` seconds when nothing is timed.
fn speech_span(words: &[SpokenWord], total: f32) -> (f32, f32) {
    let start = words.first().map_or(0.0, |w| w.start);
    let end = words
        .iter()
        .rev()
        .find(|w| w.is_word())
        .or(words.last())
        .map_or(total, |w| w.end);
    (start.min(total), end.min(total).max(start.min(total)))
}

/// The speed within `fit`'s limits whose length is within its tolerance of
/// `target`, `preferred` if that one is, else the nearest found. Length
/// never rises with speed (each token's frames only round down further), so
/// the speeds between a too-slow and a too-fast one are halved down; each
/// length is the durations alone, cheap to ask for.
fn choose_speed(length: impl Fn(f32) -> f32, target: f32, preferred: f32, fit: &FitOptions) -> f32 {
    let off = |l: f32| (l - target).abs();
    let speed = preferred.clamp(fit.min_speed, fit.max_speed);
    let len = length(speed);
    if off(len) <= fit.tolerance {
        return speed;
    }
    // The limit on the side the speed must move to: nothing past it.
    let edge = if len > target {
        fit.max_speed
    } else {
        fit.min_speed
    };
    let edge_len = length(edge);
    if (len > target) == (edge_len > target) {
        return edge;
    }
    let mut best = if off(edge_len) < off(len) {
        (edge, edge_len)
    } else {
        (speed, len)
    };
    let (mut slow, mut fast) = if len > target {
        (speed, edge)
    } else {
        (edge, speed)
    };
    for _ in 0..40 {
        let mid = (slow + fast) / 2.0;
        let l = length(mid);
        if off(l) < off(best.1) {
            best = (mid, l);
        }
        if off(l) <= fit.tolerance || fast - slow < 1e-5 {
            break;
        }
        if l > target {
            slow = mid;
        } else {
            fast = mid;
        }
    }
    best.0
}

/// Speech cut to where it is spoken, faded in and out over 5 ms, with its
/// tokens moved to match and those outside it left out.
fn cut_to_speech(timed: TimedSpeech, rate: u32) -> (Speech, Vec<SpokenWord>) {
    let total = timed.speech.duration();
    let (start, end) = speech_span(&timed.words, total);
    let at = |t: f32| ((t * rate as f32).round() as usize).min(timed.speech.samples.len());
    let (from, to) = (at(start), at(end));
    let mut samples = timed.speech.samples[from..to].to_vec();
    let fade = EDGE_FADE.min(samples.len() / 2);
    let n = samples.len();
    for i in 0..fade {
        let g = (i + 1) as f32 / (fade + 1) as f32;
        samples[i] *= g;
        samples[n - 1 - i] *= g;
    }
    let length = n as f32 / rate as f32;
    let offset = from as f32 / rate as f32;
    let words = timed
        .words
        .into_iter()
        .filter(|w| w.end > offset && w.start - offset < length)
        .map(|w| SpokenWord {
            start: (w.start - offset).max(0.0),
            end: (w.end - offset).min(length),
            ..w
        })
        .collect();
    (
        Speech {
            samples,
            sample_rate: rate,
        },
        words,
    )
}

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

/// Speaks text with Kokoro-82M: English, Spanish, Brazilian Portuguese, Italian, French or Hindi text to phonemes, then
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
    portuguese: OnceLock<Arc<PortugueseG2p>>,
    italian: OnceLock<Arc<ItalianG2p>>,
    french: OnceLock<Arc<FrenchG2p>>,
    hindi: OnceLock<Arc<HindiG2p>>,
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
/// Spanish, `p` Brazilian Portuguese, `i` Italian, `f` French, `h` Hindi.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Language {
    American,
    British,
    Spanish,
    Portuguese,
    Italian,
    French,
    Hindi,
}

fn language(voice: &str) -> SpeakerResult<Language> {
    match voice.trim().chars().next() {
        Some('a') => Ok(Language::American),
        Some('b') => Ok(Language::British),
        Some('e') => Ok(Language::Spanish),
        Some('p') => Ok(Language::Portuguese),
        Some('i') => Ok(Language::Italian),
        Some('f') => Ok(Language::French),
        Some('h') => Ok(Language::Hindi),
        _ => Err(SpeakerError::UnsupportedLanguage(voice.to_string())),
    }
}

/// Text to phonemes in one of the languages.
enum G2p {
    English(Arc<EnglishG2p>),
    Spanish(Arc<SpanishG2p>),
    Portuguese(Arc<PortugueseG2p>),
    Italian(Arc<ItalianG2p>),
    French(Arc<FrenchG2p>),
    Hindi(Arc<HindiG2p>),
}

impl G2p {
    /// The tokens of `text`; Hindi reads a word in Latin letters with
    /// `english`.
    fn tokens(
        &self,
        text: &str,
        english: &dyn Fn(&str) -> Option<String>,
    ) -> SpeakerResult<Vec<PhonemeToken>> {
        match self {
            G2p::English(g) => g.tokens(text).map_err(pronunciation),
            G2p::Spanish(g) => Ok(g.tokens(text)),
            G2p::Portuguese(g) => Ok(g.tokens(text)),
            G2p::Italian(g) => Ok(g.tokens(text)),
            G2p::French(g) => Ok(g.tokens(text)),
            G2p::Hindi(g) => Ok(g.tokens_with(text, Some(english))),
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
            portuguese: OnceLock::new(),
            italian: OnceLock::new(),
            french: OnceLock::new(),
            hindi: OnceLock::new(),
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
        if language == Language::Portuguese {
            if let Some(g2p) = self.portuguese.get() {
                return Ok(G2p::Portuguese(g2p.clone()));
            }
            let mut g2p = PortugueseG2p::new();
            g2p.add_words(&self.words).map_err(pronunciation)?;
            let g2p = Arc::new(g2p);
            return Ok(G2p::Portuguese(self.portuguese.get_or_init(|| g2p).clone()));
        }
        if language == Language::Italian {
            if let Some(g2p) = self.italian.get() {
                return Ok(G2p::Italian(g2p.clone()));
            }
            let mut g2p = ItalianG2p::new();
            g2p.add_words(&self.words).map_err(pronunciation)?;
            let g2p = Arc::new(g2p);
            return Ok(G2p::Italian(self.italian.get_or_init(|| g2p).clone()));
        }
        if language == Language::French {
            if let Some(g2p) = self.french.get() {
                return Ok(G2p::French(g2p.clone()));
            }
            let mut g2p = FrenchG2p::new();
            g2p.add_words(&self.words).map_err(pronunciation)?;
            let g2p = Arc::new(g2p);
            return Ok(G2p::French(self.french.get_or_init(|| g2p).clone()));
        }
        if language == Language::Hindi {
            if let Some(g2p) = self.hindi.get() {
                return Ok(G2p::Hindi(g2p.clone()));
            }
            let mut g2p = HindiG2p::new();
            g2p.add_words(&self.words).map_err(pronunciation)?;
            let g2p = Arc::new(g2p);
            return Ok(G2p::Hindi(self.hindi.get_or_init(|| g2p).clone()));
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
        self.portuguese.take();
        self.italian.take();
        self.french.take();
        self.hindi.take();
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
    /// English for `a…` voices, British for `b…`, Spanish for `e…`,
    /// Brazilian Portuguese for `p…`, Italian for `i…`, French for `f…`, Hindi
    /// for `h…`.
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
        // Words in Latin letters in Hindi text, read in British English as
        // Kokoro's pipeline reads them; loaded only when one comes.
        let english = |word: &str| {
            let read = self.english(true).ok()?.phonemize(word).ok()?;
            let read = read.trim();
            (!read.is_empty() && !read.contains('❓')).then(|| read.to_string())
        };
        let mut out = String::new();
        let mut tokens = Vec::new();
        // Paragraphs one at a time; within one, the G2P sees whole sentences.
        for paragraph in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let read = g2p.tokens(paragraph, &english)?;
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
        self.speak_pieces(&pieces, &tokens, &voice, speed)
    }

    /// The pieces spoken at `speed` and joined, with every token's time.
    fn speak_pieces(
        &self,
        pieces: &[Piece],
        tokens: &[(PhonemeToken, usize)],
        voice: &Voice,
        speed: f32,
    ) -> SpeakerResult<TimedSpeech> {
        let mut audio = Vec::new();
        let mut durations = Vec::new();
        let mut lengths = Vec::new();
        for (i, piece) in pieces.iter().enumerate() {
            let (samples, frames) = self.synthesize_timed(&piece.text, voice, speed, i)?;
            lengths.push(samples.len());
            durations.push(frames);
            crossfade(&mut audio, &samples, JOIN_SAMPLES);
        }
        Ok(TimedSpeech {
            speech: Speech {
                samples: audio,
                sample_rate: self.sample_rate(),
            },
            words: self.place(pieces, tokens, &durations, &lengths),
        })
    }

    /// Every token's time in the joined audio of `pieces`, from each piece's
    /// durations and its length in samples.
    fn place(
        &self,
        pieces: &[Piece],
        tokens: &[(PhonemeToken, usize)],
        durations: &[Vec<usize>],
        lengths: &[usize],
    ) -> Vec<SpokenWord> {
        let rate = self.sample_rate() as f32;
        let mut total = 0;
        let mut words = Vec::new();
        for ((piece, frames), &len) in pieces.iter().zip(durations).zip(lengths) {
            // Where the piece starts once joined to the audio before it.
            let start = total - JOIN_SAMPLES.min(total).min(len);
            total = start + len;
            let offset = start as f32 / rate;
            for (token, span) in self.piece_spans(piece, tokens, frames) {
                words.push(SpokenWord {
                    text: token.text.clone(),
                    phonemes: token.phonemes.clone(),
                    start: offset + span.start as f32,
                    end: offset + span.end as f32,
                });
            }
        }
        words
    }

    /// How long `text`'s speech lasts at the speaker's speed, from the
    /// first token's start to the last word's end, without making audio:
    /// [`Self::speak_to_fit`] fits this length.
    pub fn predict_length(&self, text: &str, options: &SpeakOptions) -> SpeakerResult<f32> {
        let (name, voice, speed) = self.resolve(options)?;
        let line = self.line(text, &name, &voice)?;
        Ok(self.line_length(&line, speed))
    }

    /// `text` spoken to last `seconds`, as a translated caption must in the
    /// time its line had: the silence at either end is cut, and the speed
    /// chosen within `fit`'s limits so the speech lasts `seconds`. A line
    /// that is too long even at the fastest speed is spoken at that speed
    /// and reported [`Fit::TooLong`], for the caller to let it run on or ask
    /// for a shorter line; one too short at the slowest is [`Fit::Short`].
    /// The speed starts from the speaker's own. A time of 0 or less fits
    /// nothing.
    pub fn speak_to_fit(
        &self,
        text: &str,
        seconds: f32,
        options: &SpeakOptions,
        fit: &FitOptions,
    ) -> SpeakerResult<FittedSpeech> {
        fit.check()?;
        let fit = &FitOptions {
            tolerance: fit.tolerance.max(0.0),
            ..*fit
        };
        // No time at all, or none that is a number, fits nothing.
        let seconds = if seconds.is_nan() { 0.0 } else { seconds };
        let (name, voice, speed) = self.resolve(options)?;
        let line = self.line(text, &name, &voice)?;
        let length = |s: f32| self.line_length(&line, s);
        let speed = choose_speed(length, seconds, speed, fit);
        let predicted = length(speed);
        let timed = self.speak_pieces(&line.pieces, &line.tokens, &voice, speed)?;
        let (speech, words) = cut_to_speech(timed, self.sample_rate());
        let outcome = if (predicted - seconds).abs() <= fit.tolerance {
            Fit::Fits
        } else if predicted > seconds {
            Fit::TooLong
        } else {
            Fit::Short
        };
        Ok(FittedSpeech {
            speech,
            words,
            speed,
            fit: outcome,
        })
    }

    /// Captions spoken in place as one track: each at its start, fitted to
    /// its time with [`Self::speak_to_fit`], a voice for each speaker the
    /// captions name, silence between. A caption too long for its time may
    /// run into the gap before the next one; one too long even for that is
    /// spoken at the fastest speed and overlaps what follows, and its
    /// [`SpokenCue`] says so. Sounds in brackets are not spoken.
    pub fn speak_captions(
        &self,
        cues: &[Cue],
        options: &CaptionOptions,
    ) -> SpeakerResult<CaptionTrack> {
        options.fit.check()?;
        for (_, voice) in &options.voices {
            self.model
                .voice(voice)
                .map_err(|_| self.unknown_voice(voice))?;
        }
        let voices = assign_voices(cues, &options.voices, &self.voice, &self.voices());
        let rate = self.sample_rate() as f32;
        let mut track: Vec<f32> = Vec::new();
        let mut spoken = Vec::new();
        for (index, cue) in cues.iter().enumerate() {
            let text = spoken_text(&cue.text);
            if text.is_empty() {
                continue;
            }
            let voice = cue
                .speaker
                .as_ref()
                .and_then(|s| voices.iter().find(|(n, _)| n == s))
                .map_or(self.voice.clone(), |(_, v)| v.clone());
            let speak = SpeakOptions {
                voice: Some(voice.clone()),
                speed: None,
            };
            let slot = cue.end - cue.start;
            let mut fitted = self.speak_to_fit(&text, slot, &speak, &options.fit)?;
            let mut ran_on = false;
            let next = cues[index + 1..]
                .iter()
                .find(|c| !spoken_text(&c.text).is_empty())
                .map(|c| c.start);
            if fitted.fit == Fit::TooLong
                && let Some(next) = next.filter(|&n| n > cue.end)
            {
                // Into the gap, as far as it needs at its own pace and no
                // further than the next caption.
                let room = next - cue.start;
                let natural = self.predict_length(&text, &speak)?;
                let again = self.speak_to_fit(&text, natural.min(room), &speak, &options.fit)?;
                if again.fit != Fit::TooLong {
                    fitted = again;
                    ran_on = true;
                }
            }
            let at = (cue.start.max(0.0) * rate).round() as usize;
            let samples = &fitted.speech.samples;
            if track.len() < at + samples.len() {
                track.resize(at + samples.len(), 0.0);
            }
            for (t, s) in track[at..].iter_mut().zip(samples) {
                *t += s;
            }
            spoken.push(SpokenCue {
                index,
                start: at as f32 / rate,
                end: (at + samples.len()) as f32 / rate,
                voice,
                speed: fitted.speed,
                fit: fitted.fit,
                ran_on,
            });
        }
        let last = cues.iter().map(|c| c.end).fold(0.0f32, f32::max);
        let length = ((last * rate).round() as usize).max(track.len());
        track.resize(length, 0.0);
        Ok(CaptionTrack {
            speech: Speech {
                samples: track,
                sample_rate: self.sample_rate(),
            },
            cues: spoken,
            voices,
        })
    }

    /// A line's phonemes, pieces, tokens and raw durations.
    fn line(&self, text: &str, name: &str, voice: &Voice) -> SpeakerResult<Line> {
        let (phonemes, tokens) = self.spoken(text, Some(name))?;
        let pieces = pieces_at(&phonemes);
        if pieces.is_empty() {
            return Err(SpeakerError::EmptyText);
        }
        let raw = pieces
            .iter()
            .map(|p| {
                let ids = self.model.tokenize(&p.text)?;
                let style = voice.style(p.text.chars().count());
                self.model.raw_durations(&ids, style)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Line {
            pieces,
            tokens,
            raw,
        })
    }

    /// The speech's length at `speed`, from the durations alone.
    fn line_length(&self, line: &Line, speed: f32) -> f32 {
        let durations: Vec<Vec<usize>> = line
            .raw
            .iter()
            .map(|r| KokoroModel::durations_at(r, speed))
            .collect();
        let frame = self.model.samples_per_frame();
        let lengths: Vec<usize> = durations
            .iter()
            .map(|d| d.iter().sum::<usize>() * frame)
            .collect();
        let words = self.place(&line.pieces, &line.tokens, &durations, &lengths);
        let total = joined_length(&lengths) as f32 / self.sample_rate() as f32;
        let (start, end) = speech_span(&words, total);
        end - start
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

#[cfg(test)]
mod fit_tests {
    use super::*;

    /// 3 s of speech at speed 1, in 25 ms steps as Kokoro's frames round.
    fn stepped(s: f32) -> f32 {
        (3.0 / s / 0.025).floor() * 0.025
    }

    #[test]
    fn the_speed_found_fits_the_time() {
        let fit = FitOptions::default();
        for target in [2.4, 2.5, 2.9, 3.0, 3.3, 3.7] {
            let s = choose_speed(stepped, target, 1.0, &fit);
            assert!(
                (fit.min_speed..=fit.max_speed).contains(&s),
                "{target}: {s}"
            );
            assert!(
                (stepped(s) - target).abs() <= fit.tolerance,
                "{target}: {s} gives {}",
                stepped(s)
            );
        }
    }

    #[test]
    fn the_preferred_speed_is_kept_when_it_fits() {
        let fit = FitOptions::default();
        assert_eq!(choose_speed(stepped, 3.0, 1.0, &fit), 1.0);
        assert_eq!(choose_speed(stepped, 2.75, 1.1, &fit), 1.1);
    }

    #[test]
    fn past_the_limits_the_limit_is_taken() {
        let fit = FitOptions::default();
        // 3 s at 1.3 is still 2.3 s: too long for 1 s.
        assert_eq!(choose_speed(stepped, 1.0, 1.0, &fit), 1.3);
        assert_eq!(choose_speed(stepped, 0.0, 1.0, &fit), 1.3);
        // 3 s at 0.8 is 3.75 s: short of 6 s.
        assert_eq!(choose_speed(stepped, 6.0, 1.0, &fit), 0.8);
    }

    #[test]
    fn speech_spans_from_the_first_token_to_the_last_word() {
        let w = |text: &str, start, end| SpokenWord {
            text: text.into(),
            phonemes: String::new(),
            start,
            end,
        };
        let words = [w("“", 0.2, 0.25), w("Hi", 0.25, 0.6), w(".", 0.6, 0.9)];
        assert_eq!(speech_span(&words, 1.2), (0.2, 0.6));
        assert_eq!(speech_span(&[], 1.2), (0.0, 1.2));
        assert_eq!(speech_span(&[w("!", 0.1, 0.4)], 1.2), (0.1, 0.4));
    }

    #[test]
    fn a_cut_keeps_the_speech_and_moves_its_words() {
        let rate = 1000;
        let timed = TimedSpeech {
            speech: Speech {
                samples: vec![1.0; 1000],
                sample_rate: rate,
            },
            words: vec![
                SpokenWord {
                    text: "Hi".into(),
                    phonemes: String::new(),
                    start: 0.25,
                    end: 0.75,
                },
                SpokenWord {
                    text: ".".into(),
                    phonemes: String::new(),
                    start: 0.75,
                    end: 0.9,
                },
            ],
        };
        let (speech, words) = cut_to_speech(timed, rate);
        assert_eq!(speech.samples.len(), 500);
        assert_eq!(words.len(), 1);
        assert_eq!((words[0].start, words[0].end), (0.0, 0.5));
        // Faded in and out, untouched between.
        assert!(speech.samples[0] < 0.01 && speech.samples[499] < 0.01);
        assert_eq!(speech.samples[250], 1.0);
    }
}
