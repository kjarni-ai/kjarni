use std::path::Path;
use std::sync::Arc;

use futures::Stream;

use kjarni_models::models::kyutai_stt::{
    KyutaiStt, KyutaiWord, mimi::SAMPLE_RATE as KYUTAI_SAMPLE_RATE,
};
use kjarni_models::models::qwen3_asr::{
    AsrOptions, LANGUAGES, Qwen3AsrModel, language_name, split_at_pauses,
};
use kjarni_models::models::whisper::WhisperModel;
use kjarni_models::models::whisper::{
    WHISPER_SAMPLE_RATE, WhisperChunkResult, WhisperSegment, WhisperTask, WhisperTranscriberConfig,
};
use kjarni_transformers::Device;
use kjarni_transformers::audio::{AudioLoaderConfig, compute_mel_spectrogram, load_audio};

use super::builder::TranscriberBuilder;
use super::live::LiveTranscription;
use super::types::*;
use super::validation;

/// 30-second chunks decoded together. Past four, each more adds its own
/// cross-attention cache to every step and the gain is small.
const DECODE_BATCH: usize = 4;

/// Qwen3-ASR hears a long recording in pieces of at most this many seconds,
/// each cut at the quietest point of its last `QWEN_SEARCH_SECS`.
const QWEN_PIECE_SECS: usize = 60;
const QWEN_SEARCH_SECS: usize = 10;
/// With timestamps asked for, each piece is a segment, so the pieces are cut
/// shorter: Qwen3-ASR does not time its words, and these are its timestamps.
const QWEN_TIMED_PIECE_SECS: usize = 15;
const QWEN_TIMED_SEARCH_SECS: usize = 5;

/// Where Qwen3-ASR cuts `samples` into pieces.
fn qwen_pieces(samples: &[f32], timestamps: bool) -> Vec<std::ops::Range<usize>> {
    let (piece, search) = if timestamps {
        (QWEN_TIMED_PIECE_SECS, QWEN_TIMED_SEARCH_SECS)
    } else {
        (QWEN_PIECE_SECS, QWEN_SEARCH_SECS)
    };
    let rate = WHISPER_SAMPLE_RATE as usize;
    split_at_pauses(samples, piece * rate, search * rate)
}

/// Kyutai's word stream is fed this much audio at a time when streaming.
const KYUTAI_FEED_SECS: f32 = 0.5;
/// A timed Kyutai segment ends at a sentence's end or after this many words.
const KYUTAI_SEGMENT_WORDS: usize = 24;

/// The model behind a transcriber.
#[derive(Clone)]
pub(crate) enum Engine {
    Whisper(Arc<WhisperModel>),
    Qwen3Asr(Arc<Qwen3AsrModel>),
    /// A stream with state, so one job at a time.
    Kyutai(Arc<std::sync::Mutex<KyutaiStt>>),
}

/// Which family a speech model is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelKind {
    Whisper,
    Qwen3Asr,
    Kyutai,
}

impl Engine {
    pub(crate) fn check(&self, language: Option<&str>, task: Task) -> TranscriberResult<()> {
        match self {
            Engine::Kyutai(m) => {
                let stt = m.lock().unwrap_or_else(|e| e.into_inner());
                check_kyutai(stt.languages(), language, task)
            }
            _ => check_settings(self.kind(), language, task),
        }
    }

    fn kind(&self) -> ModelKind {
        match self {
            Engine::Whisper(_) => ModelKind::Whisper,
            Engine::Qwen3Asr(_) => ModelKind::Qwen3Asr,
            Engine::Kyutai(_) => ModelKind::Kyutai,
        }
    }

    /// The rate the model hears audio at.
    fn sample_rate(&self) -> u32 {
        match self {
            Engine::Kyutai(_) => KYUTAI_SAMPLE_RATE as u32,
            _ => WHISPER_SAMPLE_RATE,
        }
    }
}

/// A Kyutai model hears the languages its files name, and writes what it
/// hears. A model whose files name none, such as one from a server config,
/// takes any setting, as nothing says what it would refuse.
pub(crate) fn check_kyutai(
    languages: &[String],
    language: Option<&str>,
    task: Task,
) -> TranscriberResult<()> {
    if languages.is_empty() {
        return Ok(());
    }
    if task == Task::Translate {
        return Err(TranscriberError::InvalidConfig(
            "Kyutai STT transcribes but does not translate; use a Whisper model to translate"
                .into(),
        ));
    }
    match language {
        Some(l) if !languages.iter().any(|k| k == l) => {
            Err(TranscriberError::InvalidConfig(format!(
                "this Kyutai model hears {}, not '{l}'",
                languages.join(" and ")
            )))
        }
        _ => Ok(()),
    }
}

/// Refuses settings the model cannot honour, rather than quietly ignoring
/// them. Whisper takes them all.
pub(crate) fn check_settings(
    kind: ModelKind,
    language: Option<&str>,
    task: Task,
) -> TranscriberResult<()> {
    match kind {
        ModelKind::Whisper => return Ok(()),
        // Which languages a Kyutai model hears is in its files, so it is
        // checked once the model is loaded, by `check_kyutai`.
        ModelKind::Kyutai => return Ok(()),
        ModelKind::Qwen3Asr => {}
    }
    if task == Task::Translate {
        return Err(TranscriberError::InvalidConfig(
            "Qwen3-ASR transcribes but does not translate; use a Whisper model to translate".into(),
        ));
    }
    if let Some(l) = language
        && language_name(l).is_none()
    {
        let codes: Vec<&str> = LANGUAGES.iter().map(|(code, _)| *code).collect();
        return Err(TranscriberError::InvalidConfig(format!(
            "Qwen3-ASR does not know the language '{l}'; it knows {}",
            codes.join(", ")
        )));
    }
    Ok(())
}

/// High-level speech-to-text, with Whisper or Qwen3-ASR.
pub struct Transcriber {
    model: Engine,
    model_name: String,
    language: Option<String>,
    task: Task,
    timestamps: bool,
    max_tokens_per_chunk: usize,
    device: Device,
    quiet: bool,
    progress_callback: Option<TranscriptionProgressCallback>,
}

/// Sends an error down the stream if the task feeding it panics. Otherwise the
/// channel just closes, which looks like a transcription that found no speech.
pub(super) async fn report_panic<T>(
    job: tokio::task::JoinHandle<()>,
    tx: tokio::sync::mpsc::Sender<TranscriberResult<T>>,
) {
    if let Err(e) = job.await
        && e.is_panic()
    {
        let error = anyhow::anyhow!("the transcription task panicked: {e}");
        let _ = tx
            .send(Err(TranscriberError::TranscriptionFailed(error)))
            .await;
    }
}

impl Transcriber {
    /// Create a builder targeting the given model
    pub fn builder(model: &str) -> TranscriberBuilder {
        TranscriberBuilder::new(model)
    }

    pub(crate) fn new(
        model: Engine,
        model_name: String,
        language: Option<String>,
        task: Task,
        timestamps: bool,
        max_tokens_per_chunk: usize,
        device: Device,
        quiet: bool,
        progress_callback: Option<TranscriptionProgressCallback>,
    ) -> Self {
        Self {
            model,
            model_name,
            language,
            task,
            timestamps,
            max_tokens_per_chunk,
            device,
            quiet,
            progress_callback,
        }
    }

    /// The same model with other settings for one job. The weights are shared,
    /// not reloaded, so this is cheap; the progress callback is not carried over.
    pub fn with_settings(
        &self,
        language: Option<&str>,
        task: Task,
        timestamps: bool,
    ) -> TranscriberResult<Self> {
        validation::validate_config(language, self.max_tokens_per_chunk)?;
        self.model.check(language, task)?;
        Ok(Self {
            model: self.model.clone(),
            model_name: self.model_name.clone(),
            language: language.map(str::to_string),
            task,
            timestamps,
            max_tokens_per_chunk: self.max_tokens_per_chunk,
            device: self.device,
            quiet: self.quiet,
            progress_callback: None,
        })
    }

    /// Starts transcribing audio as it arrives, such as from a microphone:
    /// mono samples at `sample_rate`, pushed a piece at a time. Needs a
    /// streaming model, `kyutai-stt-1b-en-fr`; Whisper and Qwen3-ASR hear a
    /// whole piece of audio before they write anything.
    pub fn live(&self, sample_rate: u32) -> TranscriberResult<LiveTranscription> {
        match &self.model {
            Engine::Kyutai(m) => LiveTranscription::start(m.clone(), sample_rate),
            _ => Err(TranscriberError::InvalidConfig(format!(
                "live transcription needs a streaming model such as kyutai-stt-1b-en-fr; \
                 {} hears a whole piece of audio before it writes",
                self.model_name
            ))),
        }
    }

    /// Human-readable model name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Device the model is running on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Transcribe an audio file on disk.
    pub fn transcribe_file(
        &self,
        path: impl AsRef<Path>,
    ) -> TranscriberResult<TranscriptionResult> {
        let path = path.as_ref();
        validation::validate_audio_path(path)?;

        self.report_progress(
            TranscriptionStage::LoadingAudio,
            0,
            0,
            Some(&path.display().to_string()),
        );

        let audio = load_audio(path, &self.audio_loader_config())
            .map_err(TranscriberError::AudioLoadFailed)?;

        let duration_secs = audio.samples.len() as f32 / audio.sample_rate as f32;
        self.transcribe_audio_inner(&audio.samples, duration_secs)
    }

    /// Transcribes with Kyutai: the recording streamed through in one pass,
    /// each word timed by when the model wrote it.
    fn transcribe_kyutai(
        &self,
        model: &std::sync::Mutex<KyutaiStt>,
        samples: &[f32],
        duration_secs: f32,
    ) -> TranscriberResult<TranscriptionResult> {
        let mut stt = model.lock().unwrap_or_else(|e| e.into_inner());
        // The model does not say which language it heard: the one asked for,
        // or the only one it knows.
        let language = match (&self.language, stt.languages()) {
            (Some(l), _) => l.clone(),
            (None, [only]) => only.clone(),
            _ => String::new(),
        };
        let failed = TranscriberError::TranscriptionFailed;
        stt.reset().map_err(failed)?;
        let piece = 10 * KYUTAI_SAMPLE_RATE;
        let total = samples.len().div_ceil(piece).max(1);
        let mut words = Vec::new();
        for (i, chunk) in samples.chunks(piece).enumerate() {
            self.report_progress(
                TranscriptionStage::Decoding,
                i,
                total,
                Some(&format!("{}s of {:.0}s", i * 10, duration_secs)),
            );
            words.extend(stt.push(chunk).map_err(failed)?);
        }
        words.extend(stt.finish().map_err(failed)?);
        self.report_progress(TranscriptionStage::Stitching, 0, 0, None);
        let text = words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let segments = if self.timestamps {
            kyutai_segments(&words, duration_secs)
        } else if text.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptionSegment {
                start: 0.0,
                end: duration_secs,
                text: text.clone(),
            }]
        };
        Ok(TranscriptionResult {
            text,
            segments,
            language,
            duration_secs,
        })
    }

    /// Transcribe raw audio samples.
    pub fn transcribe_audio(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> TranscriberResult<TranscriptionResult> {
        // Light resampling guard — linear interpolation for mismatched rates
        let rate = self.model.sample_rate();
        let (samples_cow, effective_rate) = if sample_rate != rate {
            let resampled = resample_linear(samples, sample_rate, rate);
            (resampled, rate)
        } else {
            (samples.to_vec(), sample_rate)
        };

        let duration_secs = samples_cow.len() as f32 / effective_rate as f32;
        self.transcribe_audio_inner(&samples_cow, duration_secs)
    }

    /// Core transcription loop shared by file and raw-audio entry points.
    fn transcribe_audio_inner(
        &self,
        samples: &[f32],
        duration_secs: f32,
    ) -> TranscriberResult<TranscriptionResult> {
        let model = match &self.model {
            Engine::Whisper(m) => m.clone(),
            Engine::Qwen3Asr(m) => return self.transcribe_qwen(m, samples, duration_secs),
            Engine::Kyutai(m) => return self.transcribe_kyutai(m, samples, duration_secs),
        };
        let mut config = self.build_config();
        // Decoded with timestamps either way: they mark where Whisper's text
        // runs past the audio in a window, which is how invented text is told
        // from speech. Without timestamps asked for, each window becomes one
        // segment again below.
        config.timestamps = true;
        let mel_config = model.expected_mel_config();

        let chunks = WhisperModel::chunk_audio(samples, WHISPER_SAMPLE_RATE);
        let total_chunks = chunks.len();
        let mut chunk_results: Vec<WhisperChunkResult> = Vec::with_capacity(total_chunks);

        // Chunks decode DECODE_BATCH at a time. Decoding reads all the
        // decoder's weights for every token, which is what bounds its speed,
        // and a batch shares each read: four chunks together decode in half
        // the time of four one after another, with the same output.
        for (group, batch) in chunks.chunks(DECODE_BATCH).enumerate() {
            let first = group * DECODE_BATCH;
            let mut encoded = Vec::with_capacity(batch.len());
            for (j, chunk) in batch.iter().enumerate() {
                self.report_progress(
                    TranscriptionStage::Encoding,
                    first + j,
                    total_chunks,
                    Some(&format!("Chunk {}/{}", first + j + 1, total_chunks)),
                );
                let mel = compute_mel_spectrogram(&chunk.samples, &mel_config)
                    .map_err(TranscriberError::TranscriptionFailed)?;
                encoded.push(
                    model
                        .encode_mel(&mel)
                        .map_err(TranscriberError::TranscriptionFailed)?,
                );
            }

            // No language given: Whisper decides from the first chunk, as
            // OpenAI's own transcribe does, and the whole file uses it.
            if config.language.is_none() {
                config.language = Some(
                    model
                        .detect_language(&encoded[0])
                        .map_err(TranscriberError::TranscriptionFailed)?,
                );
            }

            self.report_progress(
                TranscriptionStage::Decoding,
                first,
                total_chunks,
                Some(&format!(
                    "Chunks {}-{}/{}",
                    first + 1,
                    first + batch.len(),
                    total_chunks
                )),
            );
            let results = model
                .decode_chunks(&encoded, &config, batch)
                .map_err(TranscriberError::TranscriptionFailed)?;
            // A window is padded to 30 seconds of audio. Whisper can carry on
            // into the silence, continuing a phrase it expects; a segment that
            // starts there is invented and dropped, and none runs past the end.
            for (mut result, chunk) in results.into_iter().zip(batch) {
                model
                    .transcribe_rest(samples, &config, chunk, &mut result, None)
                    .map_err(TranscriberError::TranscriptionFailed)?;
                let end = chunk.start_secs + chunk.duration_secs;
                // Whisper writes [BLANK_AUDIO] for a stretch of silence.
                result
                    .segments
                    .retain(|s| s.start < end && s.text.trim() != "[BLANK_AUDIO]");
                for segment in &mut result.segments {
                    segment.end = segment.end.min(end);
                }
                result.text = result.segments.iter().map(|s| s.text.as_str()).collect();
                if !self.timestamps && !result.segments.is_empty() {
                    result.segments = vec![WhisperSegment {
                        start: chunk.start_secs,
                        end,
                        text: result.text.clone(),
                    }];
                }
                chunk_results.push(result);
            }
        }

        // Stitch
        self.report_progress(TranscriptionStage::Stitching, 0, 0, None);

        let (text, segments) = WhisperModel::stitch_segments(chunk_results);

        let language = config.language.unwrap_or_else(|| "en".to_string());

        Ok(TranscriptionResult {
            text,
            segments: segments
                .into_iter()
                .map(|s| TranscriptionSegment {
                    start: s.start,
                    end: s.end,
                    text: s.text,
                })
                .collect(),
            language,
            duration_secs,
        })
    }

    /// Transcribes with Qwen3-ASR: each piece of a long recording on its own,
    /// one segment per piece. The model does not time its words, so the
    /// segments' times are where the audio was cut.
    fn transcribe_qwen(
        &self,
        model: &Qwen3AsrModel,
        samples: &[f32],
        duration_secs: f32,
    ) -> TranscriberResult<TranscriptionResult> {
        let pieces = qwen_pieces(samples, self.timestamps);
        let options = AsrOptions {
            language: self.language.clone(),
            ..Default::default()
        };
        let rate = WHISPER_SAMPLE_RATE as f32;
        let mut segments = Vec::with_capacity(pieces.len());
        let mut detected: Option<String> = None;
        for (i, piece) in pieces.iter().enumerate() {
            self.report_progress(
                TranscriptionStage::Decoding,
                i,
                pieces.len(),
                Some(&format!("Piece {}/{}", i + 1, pieces.len())),
            );
            let out = model
                .transcribe(&samples[piece.clone()], &options)
                .map_err(TranscriberError::TranscriptionFailed)?;
            if detected.is_none() {
                detected = out.language;
            }
            if !out.text.is_empty() {
                segments.push(TranscriptionSegment {
                    start: piece.start as f32 / rate,
                    end: piece.end as f32 / rate,
                    text: out.text,
                });
            }
        }
        self.report_progress(TranscriptionStage::Stitching, 0, 0, None);

        let language = self
            .language
            .as_deref()
            .and_then(language_name)
            .map(str::to_string)
            .or(detected);
        // As a code, like Whisper's; "und" (undetermined) when the model heard
        // no language, as for silence.
        let code = language
            .and_then(|name| {
                LANGUAGES
                    .iter()
                    .find(|(_, n)| *n == name)
                    .map(|(c, _)| c.to_string())
            })
            .unwrap_or_else(|| "und".to_string());
        let joiner = if matches!(code.as_str(), "zh" | "yue" | "ja") {
            ""
        } else {
            " "
        };
        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(joiner);
        Ok(TranscriptionResult {
            text,
            segments,
            language: code,
            duration_secs,
        })
    }

    /// Stream decoded tokens from an audio file.
    pub async fn stream_file(
        &self,
        path: impl AsRef<Path>,
    ) -> TranscriberResult<
        std::pin::Pin<Box<dyn Stream<Item = TranscriberResult<TranscribedToken>> + Send>>,
    > {
        let path = path.as_ref();
        validation::validate_audio_path(path)?;

        let audio = load_audio(path, &self.audio_loader_config())
            .map_err(TranscriberError::AudioLoadFailed)?;

        self.stream_audio(audio.samples, audio.sample_rate).await
    }

    /// Stream decoded tokens from raw audio samples
    pub async fn stream_audio(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
    ) -> TranscriberResult<
        std::pin::Pin<Box<dyn Stream<Item = TranscriberResult<TranscribedToken>> + Send>>,
    > {
        // Resample if needed
        let rate = self.model.sample_rate();
        let samples = if sample_rate != rate {
            resample_linear(&samples, sample_rate, rate)
        } else {
            samples
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<TranscriberResult<TranscribedToken>>(64);

        let model = match &self.model {
            Engine::Whisper(m) => m.clone(),
            Engine::Kyutai(m) => {
                let model = m.clone();
                let panic_tx = tx.clone();
                let job = tokio::task::spawn_blocking(move || {
                    let mut stt = model.lock().unwrap_or_else(|e| e.into_inner());
                    let mut first = true;
                    let mut send = |words: anyhow::Result<Vec<KyutaiWord>>| -> bool {
                        let words = match words {
                            Ok(w) => w,
                            Err(e) => {
                                let _ =
                                    tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                                return false;
                            }
                        };
                        for word in words {
                            let text = if first {
                                word.text
                            } else {
                                format!(" {}", word.text)
                            };
                            first = false;
                            // Kyutai's stream is words; ids are not passed on.
                            let token = TranscribedToken {
                                text,
                                id: 0,
                                is_special: false,
                            };
                            if tx.blocking_send(Ok(token)).is_err() {
                                return false;
                            }
                        }
                        true
                    };
                    if !send(stt.reset().map(|_| Vec::new())) {
                        return;
                    }
                    let piece = (KYUTAI_FEED_SECS * KYUTAI_SAMPLE_RATE as f32) as usize;
                    for chunk in samples.chunks(piece) {
                        if !send(stt.push(chunk)) {
                            return;
                        }
                    }
                    send(stt.finish());
                });
                tokio::spawn(report_panic(job, panic_tx));
                let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                return Ok(Box::pin(stream));
            }
            Engine::Qwen3Asr(m) => {
                let model = m.clone();
                let options = AsrOptions {
                    language: self.language.clone(),
                    ..Default::default()
                };
                let panic_tx = tx.clone();
                let timestamps = self.timestamps;
                let job = tokio::task::spawn_blocking(move || {
                    let pieces = qwen_pieces(&samples, timestamps);
                    for (i, piece) in pieces.into_iter().enumerate() {
                        let mut first = true;
                        let sent = model.transcribe_with(&samples[piece], &options, |text| {
                            // Pieces after the first start on a new word.
                            let text = if first && i > 0 {
                                format!(" {}", text.trim_start())
                            } else {
                                text.to_string()
                            };
                            first = false;
                            // Qwen3-ASR's stream is text; ids are not passed on.
                            let token = TranscribedToken {
                                text,
                                id: 0,
                                is_special: false,
                            };
                            tx.blocking_send(Ok(token)).is_ok()
                        });
                        if let Err(e) = sent {
                            let _ = tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                            return;
                        }
                        if tx.is_closed() {
                            return;
                        }
                    }
                });
                tokio::spawn(report_panic(job, panic_tx));
                let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                return Ok(Box::pin(stream));
            }
        };
        let mut config = self.build_config();
        let mel_config = model.expected_mel_config();

        let panic_tx = tx.clone();
        let job = tokio::task::spawn_blocking(move || {
            let chunks = WhisperModel::chunk_audio(&samples, WHISPER_SAMPLE_RATE);

            for chunk in &chunks {
                // Mel spectrogram
                let mel = match compute_mel_spectrogram(&chunk.samples, &mel_config) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                        return;
                    }
                };

                // Encode
                let encoder_out = match model.encode_mel(&mel) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                        return;
                    }
                };

                // No language given: detected from the first chunk.
                if config.language.is_none() {
                    match model.detect_language(&encoder_out) {
                        Ok(code) => config.language = Some(code),
                        Err(e) => {
                            let _ = tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                            return;
                        }
                    }
                }

                // Decode with per-token callback into channel
                let tx_ref = &tx;
                let first_special = model.first_special_token();
                let mut on_token = |id: u32, text: &str| -> bool {
                    let token = TranscribedToken {
                        text: text.to_string(),
                        id,
                        is_special: id >= first_special,
                    };
                    tx_ref.blocking_send(Ok(token)).is_ok()
                };

                let decoded = model
                    .decode_chunk(&encoder_out, &config, chunk, Some(&mut on_token))
                    .and_then(|mut result| {
                        model.transcribe_rest(
                            &samples,
                            &config,
                            chunk,
                            &mut result,
                            Some(&mut on_token),
                        )
                    });
                if let Err(e) = decoded {
                    let _ = tx.blocking_send(Err(TranscriberError::TranscriptionFailed(e)));
                    return;
                }
            }
            // tx drops -> stream ends
        });
        tokio::spawn(report_panic(job, panic_tx));

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream))
    }
    /// Build the low-level decode config from high-level settings.
    fn build_config(&self) -> WhisperTranscriberConfig {
        WhisperTranscriberConfig {
            language: self.language.clone(),
            task: match self.task {
                Task::Transcribe => WhisperTask::Transcribe,
                Task::Translate => WhisperTask::Translate,
            },
            timestamps: self.timestamps,
            max_tokens_per_chunk: self.max_tokens_per_chunk,
        }
    }

    /// Audio loader config: 16 kHz mono, 30-second truncation.
    fn audio_loader_config(&self) -> AudioLoaderConfig {
        AudioLoaderConfig {
            target_sample_rate: self.model.sample_rate(),
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        }
    }

    /// Report progress via callback or stderr.
    fn report_progress(
        &self,
        stage: TranscriptionStage,
        current: usize,
        total: usize,
        msg: Option<&str>,
    ) {
        if let Some(ref cb) = self.progress_callback {
            let progress = TranscriptionProgress::new(
                stage,
                current,
                if total > 0 { Some(total) } else { None },
            );
            cb(&progress, msg);
        } else if !self.quiet {
            self.report_stderr(stage, current, total, msg);
        }
    }

    /// Default stderr progress output (used when `quiet == false` and no callback).
    fn report_stderr(
        &self,
        stage: TranscriptionStage,
        current: usize,
        total: usize,
        msg: Option<&str>,
    ) {
        match stage {
            TranscriptionStage::LoadingAudio => {
                if let Some(m) = msg {
                    eprintln!("Loading audio: {}", m);
                }
            }
            TranscriptionStage::Encoding | TranscriptionStage::Decoding => {
                if total > 0 {
                    eprint!("\r  {} [{}/{}]", stage, current + 1, total);
                    if let Some(m) = msg {
                        eprint!(" {}", m);
                    }
                }
            }
            TranscriptionStage::Stitching => {
                eprintln!();
            }
        }
    }
}

/// Resample audio via linear interpolation.
pub(super) fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() {
        return samples.to_vec();
    }

    let ratio = to_rate as f64 / from_rate as f64;
    let out_len = (samples.len() as f64 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src = i as f64 / ratio;
        let lo = src.floor() as usize;
        let hi = (lo + 1).min(samples.len() - 1);
        let frac = (src - lo as f64) as f32;
        output.push(samples[lo] + (samples[hi] - samples[lo]) * frac);
    }

    output
}

/// Kyutai's words as segments, each ending at a sentence's end or after
/// [`KYUTAI_SEGMENT_WORDS`], and lasting until the next one starts.
pub(super) fn kyutai_segments(
    words: &[KyutaiWord],
    duration_secs: f32,
) -> Vec<TranscriptionSegment> {
    let mut groups: Vec<&[KyutaiWord]> = Vec::new();
    let mut start = 0;
    for (i, word) in words.iter().enumerate() {
        let sentence_end = word.text.ends_with(['.', '?', '!']);
        if sentence_end || i + 1 - start == KYUTAI_SEGMENT_WORDS {
            groups.push(&words[start..=i]);
            start = i + 1;
        }
    }
    if start < words.len() {
        groups.push(&words[start..]);
    }
    let starts: Vec<f32> = groups.iter().map(|g| g[0].start as f32).collect();
    groups
        .iter()
        .enumerate()
        .map(|(i, g)| TranscriptionSegment {
            start: starts[i],
            end: starts
                .get(i + 1)
                .copied()
                .unwrap_or(duration_secs)
                .max(starts[i]),
            text: g
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        })
        .collect()
}
