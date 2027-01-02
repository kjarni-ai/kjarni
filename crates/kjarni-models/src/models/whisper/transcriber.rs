//! Whisper transcription logic: chunking, greedy decode, timestamp parsing
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};
use ndarray::{Array2, Array3, Axis, s};

use kjarni_transformers::{
    Cache, LanguageModel,
    audio::compute_mel_spectrogram,
    cache::CpuBeamKVCache,
    cpu::encoder::CpuEncoderOps,
    encoder_decoder::traits::{
        CpuCrossAttentionKVCache, CpuEncoderDecoderOps, EncoderDecoderLanguageModel,
    },
};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use kjarni_transformers::{
    WgpuContext,
    cpu::encoder::{GpuEncoderOps, prelude::EncoderLanguageModel},
    encoder_decoder::traits::{GpuCrossAttentionKVCache, GpuEncoderDecoderOps},
    gpu::{GpuFrameContext, GpuTensor},
    models::base::ModelInput,
    traits::InferenceModel,
};

use super::WhisperModel;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use super::alignment::gpu_alignment_attention;
use super::alignment::{
    WhisperWord, alignment_attention, alignment_heads, row_times, split_words, truncate_long_words,
};
use super::suppress::Suppressed;

/// Whisper native sample rate.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Duration of one Whisper chunk in seconds.
pub const WHISPER_CHUNK_LENGTH_SECS: f32 = 30.0;

/// Number of samples in one 30-second chunk at 16 kHz.
pub const WHISPER_CHUNK_SAMPLES: usize = 480_000;

const SOT_TOKEN: u32 = 50258; // <|startoftranscript|>
// large-v3 added a language, which moved every token after the language tokens, so
// these are looked up in the tokenizer. The values are whisper-small's.
const TRANSCRIBE_TOKEN: u32 = 50359; // <|transcribe|>
const TRANSLATE_TOKEN: u32 = 50358; // <|translate|>
const NO_TIMESTAMPS_TOKEN: u32 = 50363; // <|notimestamps|>
const START_OF_PREV_TOKEN: u32 = 50361; // <|startofprev|>
const TIMESTAMP_BEGIN: u32 = 50364; // <|0.00|>
const FIRST_SPECIAL_TOKEN: u32 = 50257;

/// Whisper's language codes. Their token ids are looked up in the
/// tokenizer, since large-v3 added one and moved the rest.
const LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Each timestamp token represents 0.02 seconds.
const TIMESTAMP_RESOLUTION: f32 = 0.02;

/// What Whisper writes for a stretch of silence.
const BLANK_AUDIO: &str = "[BLANK_AUDIO]";

/// Passes a streamed decode on to its caller, keeping back the segments that
/// [`WhisperModel::transcribe_samples`] drops: one that opens past the
/// window's audio, in its padding, and [`BLANK_AUDIO`]. A segment's text is
/// held only while it could still be one of those, so text flows as it is
/// decoded. Timestamps and other special tokens pass at once. A character
/// whose bytes span several tokens is passed on whole, with its last token.
struct SegmentGate<'a> {
    on_token: &'a mut dyn FnMut(u32, &str) -> bool,
    tokenizer: &'a tokenizers::Tokenizer,
    /// Tokens holding the first bytes of a character, until its last arrives.
    partial: Vec<u32>,
    /// Off for a decode without timestamps, which has no segments.
    timed: bool,
    timestamp_begin: u32,
    first_special: u32,
    /// How much of the window is audio, in seconds.
    audio_secs: f32,
    /// Where the open segment starts in the window, once a timestamp opens it.
    open: Option<f32>,
    held: Vec<(u32, String)>,
    text: String,
    flowing: bool,
}

impl<'a> SegmentGate<'a> {
    /// Takes one generated token; false when the caller wants no more.
    fn generated(&mut self, id: u32) -> bool {
        if id >= self.first_special {
            let text = self.tokenizer.decode(&[id], false).unwrap_or_default();
            return self.flush_partial() && self.token(id, &text);
        }
        self.partial.push(id);
        let text = self
            .tokenizer
            .decode(&self.partial, false)
            .unwrap_or_default();
        // A character is at most four bytes, so at most four tokens.
        if text.ends_with('\u{FFFD}') && self.partial.len() < 4 {
            return true;
        }
        self.partial.clear();
        self.token(id, &text)
    }

    /// Passes on `ids[*sent..upto]`, skipping end-of-text, and moves `sent`
    /// to `upto`; false when the caller wants no more.
    fn release(&mut self, ids: &[u32], sent: &mut usize, upto: usize, eos: u32) -> bool {
        while *sent < upto {
            let id = ids[*sent];
            *sent += 1;
            if id != eos && !self.generated(id) {
                return false;
            }
        }
        true
    }

    /// Passes on a character left unfinished, as the tokenizer decodes it.
    fn flush_partial(&mut self) -> bool {
        let Some(&last) = self.partial.last() else {
            return true;
        };
        let text = self
            .tokenizer
            .decode(&self.partial, false)
            .unwrap_or_default();
        self.partial.clear();
        self.token(last, &text)
    }

    /// Takes one decoded token; false when the caller wants no more.
    fn token(&mut self, id: u32, text: &str) -> bool {
        if !self.timed || (id >= self.first_special && id < self.timestamp_begin) {
            return (self.on_token)(id, text);
        }
        if id >= self.timestamp_begin {
            let at = (id - self.timestamp_begin) as f32 * TIMESTAMP_RESOLUTION;
            // Any timestamp after the opening one closes the segment, and
            // the next opens where it ends.
            if self.open.is_some() && !self.close() {
                return false;
            }
            self.open = Some(at);
            return (self.on_token)(id, text);
        }
        if self.open.is_some_and(|start| start >= self.audio_secs) {
            return true;
        }
        if self.flowing {
            return (self.on_token)(id, text);
        }
        self.text.push_str(text);
        self.held.push((id, text.to_string()));
        if BLANK_AUDIO.starts_with(self.text.trim_start()) {
            return true;
        }
        self.flowing = true;
        self.flush()
    }

    /// Ends the open segment, passing on what it held unless it is dropped.
    fn close(&mut self) -> bool {
        if !self.flush_partial() {
            return false;
        }
        let trimmed = self.text.trim();
        let keep = !trimmed.is_empty() && trimmed != BLANK_AUDIO;
        let sent = if keep { self.flush() } else { true };
        self.held.clear();
        self.text.clear();
        self.flowing = false;
        sent
    }

    fn flush(&mut self) -> bool {
        for (id, text) in self.held.drain(..) {
            if !(self.on_token)(id, &text) {
                return false;
            }
        }
        true
    }
}

/// The most tokens of a prompt kept, from its end: half the decoder's 448
/// positions less `<|startofprev|>`, as OpenAI's transcribe keeps.
pub const MAX_PROMPT_TOKENS: usize = 223;

/// How likely the model rated `id` among every token, from its `logits`.
fn token_probability(logits: &ndarray::ArrayView1<f32>, id: u32) -> f32 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    let sum: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    logits
        .get(id as usize)
        .map_or(0.0, |&x| (x - max).exp() / sum)
}

/// The least audio left in a window for a new segment to open: half a second.
const MIN_SEGMENT_TOKENS: u32 = 25;

/// The timestamp token at which a window's audio ends and its padding begins.
fn audio_end_timestamp(chunk: &AudioChunk, timestamp_begin: u32) -> u32 {
    timestamp_begin + (chunk.duration_secs / TIMESTAMP_RESOLUTION).round() as u32
}

/// Configuration for Whisper transcription, passed down from the high-level API.
#[derive(Debug, Clone)]
pub struct WhisperTranscriberConfig {
    /// Language code (e.g. `"en"`). `None` decodes as English; callers that
    /// want detection run `WhisperModel::detect_language` first.
    pub language: Option<String>,
    /// Task: transcribe or translate to English.
    pub task: WhisperTask,
    /// Whether to parse timestamp tokens into timed segments.
    pub timestamps: bool,
    /// Maximum tokens to generate per 30-second chunk.
    pub max_tokens_per_chunk: usize,
    /// Whether to time each word, from the decoder's cross-attention.
    pub word_timestamps: bool,
    /// Stops the transcription with [`Cancelled`] once set, checked before
    /// each token and each window.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Text Whisper reads as if it came before the recording, such as names
    /// and terms it should spell as given. It goes in after `<|startofprev|>`
    /// before the first window, as transformers' long-form decoding does, and
    /// its last [`MAX_PROMPT_TOKENS`] tokens are kept. Whisper can skip speech
    /// that does not fit a prompt.
    pub prompt: Option<String>,
    /// Put `prompt` before every window rather than the first, as OpenAI's
    /// `carry_initial_prompt` does. A window the prompt does not fit can then
    /// lose speech.
    pub carry_prompt: bool,
}

/// The error a transcription returns when its `cancel` flag was set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the transcription was cancelled")
    }
}

impl std::error::Error for Cancelled {}

impl WhisperTranscriberConfig {
    /// The config for a pass over a window: with the prompt for the first
    /// pass over the first window, or every pass with `carry_prompt`, and
    /// without it otherwise.
    pub fn for_pass(&self, first: bool) -> Self {
        let mut config = self.clone();
        if !first && !self.carry_prompt {
            config.prompt = None;
        }
        config
    }

    /// [`Cancelled`] once the `cancel` flag is set.
    pub fn check_cancelled(&self) -> Result<()> {
        match &self.cancel {
            Some(flag) if flag.load(Ordering::Relaxed) => Err(Cancelled.into()),
            _ => Ok(()),
        }
    }
}

impl Default for WhisperTranscriberConfig {
    fn default() -> Self {
        Self {
            language: None,
            task: WhisperTask::Transcribe,
            timestamps: false,
            max_tokens_per_chunk: 448,
            word_timestamps: false,
            cancel: None,
            prompt: None,
            carry_prompt: false,
        }
    }
}

/// Whisper task type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperTask {
    /// Transcribe audio in the source language.
    Transcribe,
    /// Translate audio to English.
    Translate,
}

/// A timed segment of transcription.
#[derive(Debug, Clone)]
pub struct WhisperSegment {
    /// Start time in seconds (absolute, after chunk-offset).
    pub start: f32,
    /// End time in seconds (absolute, after chunk-offset).
    pub end: f32,
    /// Transcribed text for this segment.
    pub text: String,
    /// The segment's words and when each was spoken, with
    /// `word_timestamps`; otherwise empty.
    pub words: Vec<WhisperWord>,
}

/// Result of decoding a single 30-second chunk.
#[derive(Debug, Clone)]
pub struct WhisperChunkResult {
    /// Timed segments within this chunk.
    pub segments: Vec<WhisperSegment>,
    /// Full joined text for this chunk.
    pub text: String,
}

/// Windows decoded together. Decoding reads all the decoder's weights for
/// every token, which is what bounds its speed, and a batch shares each read:
/// four windows together decode in half the time of four one after another,
/// with the same output. Past four, each more adds its own cross-attention
/// cache to every step and the gain is small.
pub const DECODE_BATCH: usize = 4;

/// Where [`WhisperModel::transcribe_samples`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperProgress {
    /// Encoding window `chunk` of `total`, counted from 0.
    Encoding { chunk: usize, total: usize },
    /// Decoding `count` windows from `first` on, of `total`.
    Decoding {
        first: usize,
        count: usize,
        total: usize,
    },
}

/// A whole recording transcribed by [`WhisperModel::transcribe_samples`].
#[derive(Debug, Clone)]
pub struct WhisperTranscription {
    pub text: String,
    /// Timed segments with `config.timestamps`; otherwise one per window.
    pub segments: Vec<WhisperSegment>,
    /// The language asked for, or the one Whisper heard in the first window.
    pub language: String,
}

/// One window of audio for Whisper: up to 30 seconds of it, zero-padded to 30.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    /// Where the window starts in the whole recording.
    pub start_secs: f32,
    /// How much of the window is audio rather than padding.
    pub duration_secs: f32,
}

/// The least untranscribed audio at the end of a window that is decoded again.
const MIN_TAIL_SECS: f32 = 1.0;
/// The same at the end of the recording, where no later window would hear
/// it: a word in the last second, such as speech cut off mid-sentence, is
/// otherwise in no transcript.
const MIN_END_TAIL_SECS: f32 = 0.25;
/// A tail whose mean energy is below this fraction of its window's is silence.
const TAIL_SPEECH_ENERGY: f32 = 0.1;
/// The most times one window's remainder is decoded again.
const MAX_RESUMES: usize = 4;

/// The audio between `reached` and `window_end` as a window of its own, when
/// there is at least `min_secs` of it and it is not silence.
///
/// `samples` is the whole recording at 16 kHz. Nothing is returned when the
/// transcript reached nothing past `window_start`: decoding the same audio again
/// would give the same result.
fn untranscribed_tail(
    samples: &[f32],
    window_start: f32,
    window_end: f32,
    reached: f32,
    min_secs: f32,
) -> Option<AudioChunk> {
    if reached <= window_start || window_end - reached < min_secs {
        return None;
    }
    let sr = WHISPER_SAMPLE_RATE as f32;
    let at = |secs: f32| ((secs * sr).round() as usize).min(samples.len());
    let (start, from, end) = (at(window_start), at(reached), at(window_end));
    let energy = |s: &[f32]| s.iter().map(|x| x * x).sum::<f32>() / s.len().max(1) as f32;
    if from >= end
        || energy(&samples[from..end]) < TAIL_SPEECH_ENERGY * energy(&samples[start..end])
    {
        return None;
    }
    let mut window = samples[from..end].to_vec();
    window.resize(WHISPER_CHUNK_SAMPLES, 0.0);
    Some(AudioChunk {
        samples: window,
        start_secs: from as f32 / sr,
        duration_secs: (end - from) as f32 / sr,
    })
}

/// How far back from a window's 30-second limit to look for a pause to cut at.
const CUT_SEARCH_SECS: f32 = 5.0;
/// The stretch whose energy is compared when choosing where to cut.
const CUT_WINDOW_SECS: f32 = 0.2;

/// Where to cut in `samples[lo..hi]`: the middle of the latest
/// `CUT_WINDOW_SECS` stretch about as quiet as the quietest one. Taking the
/// latest pause rather than the very quietest keeps windows full, so a minute
/// of speech fits in two windows rather than spilling a few seconds into a third.
fn quietest_point(samples: &[f32], lo: usize, hi: usize, sample_rate: u32) -> usize {
    let window = (CUT_WINDOW_SECS * sample_rate as f32) as usize;
    let step = (window / 10).max(1);
    let energies: Vec<(usize, f32)> = (lo..=hi.saturating_sub(window))
        .step_by(step)
        .map(|at| (at, samples[at..at + window].iter().map(|x| x * x).sum()))
        .collect();
    let quietest = energies.iter().fold(f32::INFINITY, |m, &(_, e)| m.min(e));
    // Twice the quietest, or a level of 1e-3 (-60 dB), whichever is higher.
    let quiet_enough = (2.0 * quietest).max(1e-6 * window as f32);
    energies
        .iter()
        .rev()
        .find(|&&(_, e)| e <= quiet_enough)
        .map_or(hi, |&(at, _)| at + window / 2)
}

/// Runs Whisper's async work to the end from synchronous code.
///
/// Natively this blocks, unconstrained: each GPU step takes the GPU pool's tokio
/// lock, and called from inside a tokio task each take spends that task's
/// cooperative budget, which `block_on` never gives back to tokio to refill;
/// once it is spent the lock spins as pending.
///
/// The browser cannot block. There, work on the CPU finishes without waiting and
/// work on WebGPU has to be awaited through the `_async` methods.
fn finish<T>(work: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    #[cfg(not(target_arch = "wasm32"))]
    return pollster::block_on(tokio::task::unconstrained(work));
    #[cfg(target_arch = "wasm32")]
    futures::FutureExt::now_or_never(Box::pin(work)).unwrap_or_else(|| {
        Err(anyhow!(
            "Whisper on WebGPU has to be awaited: call the `_async` methods"
        ))
    })
}

/// A Whisper text decoder stepped a token at a time, on the device the model is on.
pub(super) enum DecoderSteps<'a> {
    Cpu {
        ops: &'a dyn CpuEncoderDecoderOps,
        encoder: Array3<f32>,
        encoder_mask: Array2<f32>,
        cross_kv: CpuCrossAttentionKVCache,
        cache: Box<dyn Cache>,
    },
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    Gpu {
        ops: &'a dyn GpuEncoderDecoderOps,
        context: Arc<WgpuContext>,
        encoder: GpuTensor,
        cross_kv: GpuCrossAttentionKVCache,
        cache: Box<dyn Cache>,
    },
}

/// Encoder frames of `chunk` that hold audio rather than padding.
fn audio_frames(chunk: &AudioChunk) -> usize {
    (chunk.duration_secs * WHISPER_SAMPLE_RATE as f32 / 320.0) as usize
}

/// When each generated token was spoken, in seconds from the start of the
/// recording, from the alignment heads' attention over the prompt and the
/// tokens read: `[tokens, frames]` per head.
fn times_from_attention(
    attention: Vec<Array2<f32>>,
    prompt_len: usize,
    chunk: &AudioChunk,
) -> Vec<f32> {
    let generated_rows: Vec<Array2<f32>> = attention
        .into_iter()
        .map(|a| a.slice(s![prompt_len.., ..]).to_owned())
        .collect();
    let mut times: Vec<f32> = row_times(&generated_rows)
        .into_iter()
        .map(|t| t + chunk.start_secs)
        .collect();
    // The last token is never read as input, so it takes the time before it.
    let last = times.last().copied().unwrap_or(chunk.start_secs);
    times.push(last);
    times
}

impl DecoderSteps<'_> {
    /// When each token of each row of `generated` was spoken, in seconds from
    /// the start of the recording: one pass of the decoder over the prompt and
    /// the generated tokens, with the alignment heads' attention read on the
    /// way. On the CPU each row is a pass of its own; on the GPU the batch is
    /// one.
    pub(super) async fn token_times(
        &self,
        model: &WhisperModel,
        prompt: &[u32],
        generated: &[&[u32]],
        chunks: &[&AudioChunk],
    ) -> Result<Vec<Vec<f32>>> {
        let c = model.config();
        let heads = alignment_heads(
            c.decoder_layers,
            c.decoder_attention_heads,
            c.d_model,
            c.vocab_size,
        );
        // The last token of a row is never read as input, as in generation.
        let read = |ids: &[u32]| {
            let mut tokens = prompt.to_vec();
            tokens.extend_from_slice(&ids[..ids.len().saturating_sub(1)]);
            tokens
        };
        match self {
            DecoderSteps::Cpu { ops, cross_kv, .. } => generated
                .iter()
                .zip(chunks)
                .enumerate()
                .map(|(row, (ids, chunk))| {
                    if ids.is_empty() {
                        return Ok(Vec::new());
                    }
                    let attention = alignment_attention(
                        *ops,
                        cross_kv,
                        row,
                        &read(ids),
                        &heads,
                        audio_frames(chunk),
                    )?;
                    Ok(times_from_attention(attention, prompt.len(), chunk))
                })
                .collect(),
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
            DecoderSteps::Gpu {
                ops,
                context,
                cross_kv,
                ..
            } => {
                let rows: Vec<Vec<u32>> = generated.iter().map(|ids| read(ids)).collect();
                let longest = rows.iter().map(Vec::len).max().unwrap_or(0);
                // Rows are padded at the end, which the causal mask keeps from
                // changing what comes before.
                let tokens = Array2::from_shape_fn((rows.len(), longest), |(r, j)| {
                    rows[r].get(j).or(rows[r].last()).copied().unwrap_or(0)
                });
                let frames: Vec<usize> = chunks.iter().map(|c| audio_frames(c)).collect();
                let attention =
                    gpu_alignment_attention(*ops, context, cross_kv, &tokens, &heads, &frames)
                        .await?;
                Ok(attention
                    .into_iter()
                    .zip(generated.iter().zip(chunks))
                    .map(|(heads, (ids, chunk))| {
                        if ids.is_empty() {
                            return Vec::new();
                        }
                        let read = prompt.len() + ids.len() - 1;
                        let heads = heads
                            .into_iter()
                            .map(|a| a.slice(s![..read, ..]).to_owned())
                            .collect();
                        times_from_attention(heads, prompt.len(), chunk)
                    })
                    .collect())
            }
        }
    }

    /// Feeds `input_ids`, `[batch, tokens]`, and returns logits whose last
    /// position predicts the next token.
    pub(super) async fn step(&mut self, input_ids: &Array2<u32>) -> Result<Array3<f32>> {
        match self {
            DecoderSteps::Cpu {
                ops,
                encoder,
                encoder_mask,
                cross_kv,
                cache,
            } => {
                let cache = cache
                    .as_any_mut()
                    .downcast_mut::<CpuBeamKVCache>()
                    .ok_or_else(|| anyhow!("Expected CpuBeamKVCache"))?;
                // Rows step in lockstep, so none is ever padded, and the decoder's
                // padding mask only broadcasts at batch 1.
                let padding_mask =
                    (input_ids.nrows() == 1).then(|| Array2::<f32>::ones(input_ids.dim()));
                #[allow(
                    deprecated,
                    reason = "internal caller of an API deprecated without a named replacement"
                )]
                let output = ops.decoder().forward(
                    input_ids,
                    encoder,
                    padding_mask.as_ref(),
                    Some(encoder_mask),
                    Some(cache),
                    Some(cross_kv),
                )?;
                for (i, (k, v)) in output.new_self_attn_kv.into_iter().enumerate() {
                    cache.update(i, &k, &v)?;
                }
                cache.increment_len(input_ids.ncols());
                ops.project_to_logits(&output.last_hidden_state)
            }
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
            DecoderSteps::Gpu {
                ops,
                context,
                encoder,
                cross_kv,
                cache,
            } => {
                // The GPU KV cache appends one token per call, so a prompt goes in
                // one token at a time and only the last position's logits are read.
                let mut last = None;
                for column in input_ids.columns() {
                    let batch = column.len();
                    let position = cache.get_seq_length();
                    let tokens = column.to_owned().into_shape_with_order((batch, 1))?;
                    let tokens = GpuTensor::from_ndarray(context, &tokens)?;
                    let mask = Array2::<f32>::ones((batch, position + 1));
                    let mask = GpuTensor::from_ndarray(context, &mask)?;

                    let pool = context.get_inference_pool();
                    let pool_guard = pool.lock().await;
                    let mut frame = GpuFrameContext::new(context, pool_guard);
                    let (cmd, pool) = frame.resources();
                    let embedded = ops.embed_decoder_tokens(
                        cmd,
                        pool,
                        ModelInput::TokensGpu(&tokens),
                        position,
                    )?;
                    let embedded = ops.decoder().embed_norm(cmd, pool, &embedded)?;
                    let output = ops.decoder().forward_layers(
                        cmd,
                        pool,
                        &embedded,
                        encoder,
                        &mask,
                        position,
                        Some(cache.as_mut()),
                        Some(cross_kv),
                        0,
                        ops.decoder().num_layers(),
                    )?;
                    let logits = ops.project_to_logits(&mut frame, &output.last_hidden_state)?;
                    frame.finish();
                    cache.increment_len(1);
                    last = Some(logits);
                }
                last.ok_or_else(|| anyhow!("no tokens to decode"))?
                    .to_ndarray_3d()
                    .await
            }
        }
    }
}

impl WhisperModel {
    /// Split audio into windows of at most 30 seconds, cut at pauses.
    ///
    /// A window cut mid-word loses the word: Whisper drops an unfinished phrase
    /// at the end of one window and guesses at the fragment that opens the
    /// next, so a sentence spanning a fixed 30-second cut goes missing. Each
    /// cut is made at the quietest point of the window's last five seconds.
    pub fn chunk_audio(samples: &[f32], sample_rate: u32) -> Vec<AudioChunk> {
        let chunk_size = (WHISPER_CHUNK_LENGTH_SECS * sample_rate as f32) as usize;
        let search = (CUT_SEARCH_SECS * sample_rate as f32) as usize;
        let secs = |n: usize| n as f32 / sample_rate as f32;

        let mut chunks = Vec::new();
        let mut offset = 0;
        while offset < samples.len() {
            let end = if samples.len() - offset <= chunk_size {
                samples.len()
            } else {
                let limit = offset + chunk_size;
                quietest_point(samples, limit - search, limit, sample_rate)
            };
            let mut chunk = samples[offset..end].to_vec();
            chunk.resize(chunk_size, 0.0);
            chunks.push(AudioChunk {
                samples: chunk,
                start_secs: secs(offset),
                duration_secs: secs(end - offset),
            });
            offset = end;
        }
        chunks
    }

    /// Encode a mel spectrogram into encoder hidden states
    pub fn encode_mel(&self, mel: &Array2<f32>) -> Result<Array3<f32>> {
        finish(self.encode_mel_async(mel))
    }

    /// [`Self::encode_mel`], awaited: the form that runs on WebGPU.
    pub async fn encode_mel_async(&self, mel: &Array2<f32>) -> Result<Array3<f32>> {
        // [n_mels, time] -> [1, n_mels, time]
        let mel_batch = mel
            .clone()
            .insert_axis(ndarray::Axis(0))
            .as_standard_layout()
            .to_owned();

        // Convolutional frontend + positional embeddings
        let embedded = CpuEncoderOps::embed_audio(self, &mel_batch)?;
        let embedded = embedded.as_standard_layout().to_owned();

        // Transformer encoder
        let seq_len = embedded.dim().1;
        let attention_mask = Array2::<f32>::ones((1, seq_len));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        if self.encoder_gpu_ops().is_some() {
            return self.encode_on_gpu(&embedded, &attention_mask).await;
        }
        let encoder = CpuEncoderOps::encoder(self);
        let output = encoder.forward(&embedded, &attention_mask)?;

        Ok(output.last_hidden_state)
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    async fn encode_on_gpu(
        &self,
        embedded: &Array3<f32>,
        attention_mask: &Array2<f32>,
    ) -> Result<Array3<f32>> {
        let context = self
            .context()
            .ok_or_else(|| anyhow!("Whisper on a GPU has no GPU context"))?;
        let hidden = GpuTensor::from_ndarray(&context, embedded)?;
        let mask = GpuTensor::from_ndarray(&context, attention_mask)?;

        let pool = context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&context, pool_guard);
        let (cmd, pool) = frame.resources();

        let encoder = GpuEncoderOps::encoder(self);
        let layers = encoder.forward_layers(cmd, pool, &hidden, &mask, 0, encoder.num_layers())?;
        let output = encoder.final_norm(cmd, pool, &layers)?;
        frame.finish();

        output.to_ndarray_3d().await
    }

    /// A decoder ready to step over `encoder_hidden_states`, with room for
    /// `max_len` tokens per row.
    pub(super) async fn decoder_steps(
        &self,
        encoder_hidden_states: &Array3<f32>,
        max_len: usize,
    ) -> Result<DecoderSteps<'_>> {
        let batch = encoder_hidden_states.dim().0;
        let cache = self.new_cache(batch, max_len, batch)?;
        if let Some(ops) = self.encoder_decoder_cpu_ops() {
            let cross_kv = ops
                .decoder()
                .precompute_cross_attention_kv(encoder_hidden_states)?;
            return Ok(DecoderSteps::Cpu {
                ops,
                encoder: encoder_hidden_states.to_owned(),
                encoder_mask: Array2::ones((batch, encoder_hidden_states.dim().1)),
                cross_kv,
                cache,
            });
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        return self.gpu_decoder_steps(encoder_hidden_states, cache).await;
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-gpu")))]
        Err(anyhow!("Whisper loaded without a CPU decoder"))
    }

    /// [`Self::decoder_steps`] on the GPU.
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    async fn gpu_decoder_steps(
        &self,
        encoder_hidden_states: &Array3<f32>,
        cache: Box<dyn Cache>,
    ) -> Result<DecoderSteps<'_>> {
        let ops = self
            .encoder_decoder_gpu_ops()
            .ok_or_else(|| anyhow!("Whisper loaded without a decoder"))?;
        let context = self
            .context()
            .ok_or_else(|| anyhow!("Whisper on a GPU has no GPU context"))?;
        let encoder = GpuTensor::from_ndarray(&context, encoder_hidden_states)?;
        let cross_kv = {
            let pool = context.get_inference_pool();
            let pool_guard = pool.lock().await;
            let mut frame = GpuFrameContext::new(&context, pool_guard);
            let (cmd, pool) = frame.resources();
            let kv = ops
                .decoder()
                .precompute_cross_attention_kv(cmd, pool, &encoder);
            frame.finish();
            kv
        }?;
        Ok(DecoderSteps::Gpu {
            ops,
            context,
            encoder,
            cross_kv,
            cache,
        })
    }

    /// Decode encoder hidden states into text segments
    pub fn decode_chunk(
        &self,
        encoder_hidden_states: &Array3<f32>,
        config: &WhisperTranscriberConfig,
        chunk: &AudioChunk,
        on_token: Option<&mut dyn FnMut(u32, &str) -> bool>,
    ) -> Result<WhisperChunkResult> {
        finish(self.decode_chunk_async(encoder_hidden_states, config, chunk, on_token))
    }

    /// [`Self::decode_chunk`], awaited: the form that runs on WebGPU.
    pub async fn decode_chunk_async(
        &self,
        encoder_hidden_states: &Array3<f32>,
        config: &WhisperTranscriberConfig,
        chunk: &AudioChunk,
        on_token: Option<&mut dyn FnMut(u32, &str) -> bool>,
    ) -> Result<WhisperChunkResult> {
        let chunk_time_offset = chunk.start_secs;
        let mut on_token = on_token.map(|on_token| SegmentGate {
            on_token,
            tokenizer: self.tokenizer(),
            partial: Vec::new(),
            timed: config.timestamps,
            timestamp_begin: self.timestamp_begin(),
            first_special: self.first_special_token(),
            audio_secs: chunk.duration_secs,
            open: None,
            held: Vec::new(),
            text: String::new(),
            flowing: false,
        });
        let timestamp_begin = self.timestamp_begin();
        let audio_end = audio_end_timestamp(chunk, timestamp_begin);
        let eos_token_id = self
            .eos_token_id()
            .unwrap_or_else(|| self.first_special_token());
        let prompt_tokens = self.build_prompt_tokens(config);
        let max_new = self.max_new_tokens(config, prompt_tokens.len());

        let max_len = prompt_tokens.len() + max_new;
        let mut steps = self.decoder_steps(encoder_hidden_states, max_len).await?;

        // First predicted token from the last prompt position
        let input_ids = Array2::from_shape_vec((1, prompt_tokens.len()), prompt_tokens.clone())?;
        let logits = steps.step(&input_ids).await?;
        let last_logits = logits.slice(s![0, -1_i32, ..]);

        let mut next_token = Self::pick_token(
            &last_logits,
            &[],
            config,
            eos_token_id,
            audio_end,
            timestamp_begin,
            &self.suppressed,
        );
        let mut generated_ids: Vec<u32> = vec![next_token];
        let mut probs: Vec<f32> = vec![token_probability(&last_logits, next_token)];

        // Tokens reach the callback once no loop can still take them back.
        let mut sent = 0;
        if let Some(ref mut gate) = on_token
            && !gate.release(
                &generated_ids,
                &mut sent,
                loop_safe_len(&generated_ids, timestamp_begin),
                eos_token_id,
            )
        {
            let times = self
                .word_times(&steps, &prompt_tokens, &[&generated_ids], &[chunk], config)
                .await?
                .pop()
                .flatten();
            return self.finalize_chunk(generated_ids, &probs, config, chunk_time_offset, times);
        }
        for _step in 1..max_new {
            config.check_cancelled()?;
            if next_token == eos_token_id {
                break;
            }

            let step_ids = Array2::from_shape_vec((1, 1), vec![next_token])?;
            let logits = steps.step(&step_ids).await?;
            let last_logits = logits.slice(s![0, -1_i32, ..]);

            next_token = Self::pick_token(
                &last_logits,
                &generated_ids,
                config,
                eos_token_id,
                audio_end,
                timestamp_begin,
                &self.suppressed,
            );
            generated_ids.push(next_token);
            probs.push(token_probability(&last_logits, next_token));
            if let Some(keep) = looping_tail(&generated_ids, timestamp_begin) {
                generated_ids.truncate(keep);
                break;
            }

            if let Some(ref mut gate) = on_token
                && !gate.release(
                    &generated_ids,
                    &mut sent,
                    loop_safe_len(&generated_ids, timestamp_begin),
                    eos_token_id,
                )
            {
                break;
            }
        }
        // What is left is final; text after the last timestamp is a segment
        // of its own.
        if let Some(ref mut gate) = on_token
            && gate.release(&generated_ids, &mut sent, generated_ids.len(), eos_token_id)
        {
            gate.close();
        }

        let times = self
            .word_times(&steps, &prompt_tokens, &[&generated_ids], &[chunk], config)
            .await?
            .pop()
            .flatten();
        self.finalize_chunk(generated_ids, &probs, config, chunk_time_offset, times)
    }

    /// [`DecoderSteps::token_times`] for each row, when `config` asks for word
    /// times.
    async fn word_times(
        &self,
        steps: &DecoderSteps<'_>,
        prompt: &[u32],
        generated: &[&[u32]],
        chunks: &[&AudioChunk],
        config: &WhisperTranscriberConfig,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        if !config.word_timestamps {
            return Ok(vec![None; generated.len()]);
        }
        Ok(steps
            .token_times(self, prompt, generated, chunks)
            .await?
            .into_iter()
            .map(Some)
            .collect())
    }

    /// Decodes the speech at the end of `chunk` that `result` stops short of,
    /// and adds its segments to `result`.
    ///
    /// Whisper can end a window early. After reading a music intro as a single
    /// segment, whisper-small closed the first window of a LibriVox recording
    /// at 23.8 seconds, and the five seconds of speech after it, "Four score
    /// and seven years ago", were in no transcript. OpenAI's transcribe moves on
    /// from the last timestamp a window reached rather than from the window's
    /// end, which decodes such audio again; this does the same for a window
    /// already decoded. `samples` is the whole recording at 16 kHz.
    pub fn transcribe_rest(
        &self,
        samples: &[f32],
        config: &WhisperTranscriberConfig,
        chunk: &AudioChunk,
        result: &mut WhisperChunkResult,
        on_token: Option<&mut dyn FnMut(u32, &str) -> bool>,
    ) -> Result<()> {
        finish(self.transcribe_rest_async(samples, config, chunk, result, on_token))
    }

    /// [`Self::transcribe_rest`], awaited: the form that runs on WebGPU.
    pub async fn transcribe_rest_async(
        &self,
        samples: &[f32],
        config: &WhisperTranscriberConfig,
        chunk: &AudioChunk,
        result: &mut WhisperChunkResult,
        mut on_token: Option<&mut dyn FnMut(u32, &str) -> bool>,
    ) -> Result<()> {
        let end = chunk.start_secs + chunk.duration_secs;
        let reached = |segments: &[WhisperSegment]| {
            segments
                .iter()
                .filter(|s| s.start < end)
                .map(|s| s.end.min(end))
                .fold(chunk.start_secs, f32::max)
        };
        let mel_config = self.expected_mel_config();
        let recording_end = samples.len() as f32 / WHISPER_SAMPLE_RATE as f32;
        let min_secs = if end >= recording_end - 0.01 {
            MIN_END_TAIL_SECS
        } else {
            MIN_TAIL_SECS
        };
        for _ in 0..MAX_RESUMES {
            let before = reached(&result.segments);
            let Some(tail) = untranscribed_tail(samples, chunk.start_secs, end, before, min_secs)
            else {
                break;
            };
            let mel = compute_mel_spectrogram(&tail.samples, &mel_config)?;
            let encoded = self.encode_mel_async(&mel).await?;
            let callback: Option<&mut dyn FnMut(u32, &str) -> bool> = match &mut on_token {
                Some(f) => Some(&mut **f),
                None => None,
            };
            let more = self
                .decode_chunk_async(&encoded, config, &tail, callback)
                .await?;
            result
                .segments
                .extend(more.segments.into_iter().filter(|s| s.start < end));
            if reached(&result.segments) <= before {
                break;
            }
        }
        result.text = result.segments.iter().map(|s| s.text.as_str()).collect();
        Ok(())
    }

    /// Decodes several chunks at once, greedily, each exactly as
    /// `decode_chunk` would alone.
    ///
    /// Decoding is bound by memory, not arithmetic: every token reads all of
    /// the decoder's weights, half a gigabyte for whisper-small, to do very
    /// little with them. Chunks are independent, so a batch steps together
    /// and shares each read. A chunk that has finished is fed end-of-text
    /// until the rest are done; its result stops at its own end.
    pub fn decode_chunks(
        &self,
        encoder_hidden_states: &[Array3<f32>],
        config: &WhisperTranscriberConfig,
        chunks: &[AudioChunk],
    ) -> Result<Vec<WhisperChunkResult>> {
        finish(self.decode_chunks_async(encoder_hidden_states, config, chunks))
    }

    /// [`Self::decode_chunks`], awaited: the form that runs on WebGPU.
    pub async fn decode_chunks_async(
        &self,
        encoder_hidden_states: &[Array3<f32>],
        config: &WhisperTranscriberConfig,
        chunks: &[AudioChunk],
    ) -> Result<Vec<WhisperChunkResult>> {
        let n = encoder_hidden_states.len();
        if n <= 1 {
            let mut results = Vec::with_capacity(n);
            for (e, chunk) in encoder_hidden_states.iter().zip(chunks) {
                results.push(self.decode_chunk_async(e, config, chunk, None).await?);
            }
            return Ok(results);
        }
        let eos_token_id = self
            .eos_token_id()
            .unwrap_or_else(|| self.first_special_token());
        let prompt_tokens = self.build_prompt_tokens(config);
        let max_new = self.max_new_tokens(config, prompt_tokens.len());
        let views: Vec<_> = encoder_hidden_states.iter().map(|e| e.view()).collect();
        let encoder = ndarray::concatenate(Axis(0), &views)?;
        let max_len = prompt_tokens.len() + max_new;
        let mut steps = self.decoder_steps(&encoder, max_len).await?;

        let timestamp_begin = self.timestamp_begin();
        let mut input_ids =
            Array2::from_shape_fn((n, prompt_tokens.len()), |(_, j)| prompt_tokens[j]);
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut probs: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut done = vec![false; n];
        for _ in 0..max_new {
            config.check_cancelled()?;
            let logits = steps.step(&input_ids).await?;
            let mut next = vec![eos_token_id; n];
            for b in 0..n {
                if done[b] {
                    continue;
                }
                let row = logits.slice(s![b, -1_i32, ..]);
                next[b] = Self::pick_token(
                    &row,
                    &generated[b],
                    config,
                    eos_token_id,
                    audio_end_timestamp(&chunks[b], timestamp_begin),
                    timestamp_begin,
                    &self.suppressed,
                );
                generated[b].push(next[b]);
                probs[b].push(token_probability(&row, next[b]));
                done[b] = next[b] == eos_token_id;
                if let Some(keep) = looping_tail(&generated[b], timestamp_begin) {
                    generated[b].truncate(keep);
                    done[b] = true;
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
            input_ids = Array2::from_shape_vec((n, 1), next)?;
        }

        let times = self
            .word_times(
                &steps,
                &prompt_tokens,
                &generated.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                &chunks.iter().collect::<Vec<_>>(),
                config,
            )
            .await?;
        generated
            .into_iter()
            .zip(probs)
            .zip(chunks)
            .zip(times)
            .map(|(((ids, probs), chunk), times)| {
                self.finalize_chunk(ids, &probs, config, chunk.start_secs, times)
            })
            .collect()
    }

    /// The language spoken in a chunk, as Whisper itself decides it: given
    /// only start-of-transcript, the language token it rates highest.
    /// An English-only model is English.
    pub fn detect_language(&self, encoder_hidden_states: &Array3<f32>) -> Result<String> {
        finish(self.detect_language_async(encoder_hidden_states))
    }

    /// [`Self::detect_language`], awaited: the form that runs on WebGPU.
    pub async fn detect_language_async(
        &self,
        encoder_hidden_states: &Array3<f32>,
    ) -> Result<String> {
        if !self.is_multilingual() {
            return Ok("en".to_string());
        }
        let encoder = encoder_hidden_states.slice(s![0..1, .., ..]).to_owned();
        let mut steps = self.decoder_steps(&encoder, 1).await?;
        let logits = steps
            .step(&Array2::from_elem((1, 1), self.start_of_transcript()))
            .await?;
        let logits = logits.slice(s![0, -1_i32, ..]);
        LANGUAGES
            .iter()
            .filter_map(|code| {
                let id = self.resolve_language_token(code)? as usize;
                (id < logits.len()).then(|| (*code, logits[id]))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(code, _)| code.to_string())
            .ok_or_else(|| anyhow!("this model has no language tokens"))
    }

    /// The next token, greedily, never a special token or one of `suppressed`. With timestamps on, Whisper's own rules
    /// apply (`ApplyTimestampRules` in OpenAI's decoding.py): a segment opens
    /// with a timestamp in the first second, timestamps come in pairs and never
    /// go back, and one is taken whenever the timestamps together are likelier
    /// than the best text token. Left to plain argmax, Whisper rarely closes a
    /// segment, so nothing marks text it invents past the end of the audio.
    ///
    /// No segment opens within `MIN_SEGMENT_SECS` of `audio_end`, the timestamp
    /// where the window's audio gives way to padding: past the speech, Whisper
    /// fills the silence with a two-second segment after another to 30 seconds.
    fn pick_token(
        logits: &ndarray::ArrayView1<f32>,
        generated: &[u32],
        config: &WhisperTranscriberConfig,
        eos_token_id: u32,
        audio_end: u32,
        timestamp_begin: u32,
        suppressed: &Suppressed,
    ) -> u32 {
        let argmax = |allowed: &dyn Fn(u32) -> bool| {
            logits
                .iter()
                .enumerate()
                .filter(|&(id, _)| allowed(id as u32))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(eos_token_id, |(id, _)| id as u32)
        };
        // <|endoftext|> is the first special token in every Whisper vocabulary.
        // Nor are non-speech symbols, or a blank or the end as the first token.
        let first = generated.is_empty();
        let is_text = |id: u32| {
            id < eos_token_id
                && !(if first {
                    suppressed.at_start(id)
                } else {
                    suppressed.always(id)
                })
        };
        if !config.timestamps {
            return argmax(&|id| is_text(id) || (id == eos_token_id && !first));
        }

        let is_ts = |id: u32| id >= timestamp_begin;
        let last_was_ts = generated.last().is_some_and(|&t| is_ts(t));
        let penultimate_was_ts = generated.len() < 2 || is_ts(generated[generated.len() - 2]);
        let (mut text_ok, ts_ok) = match (last_was_ts, penultimate_was_ts) {
            // A segment just closed: the next opens one or ends the chunk.
            (true, false) => (false, true),
            // A segment just opened: text comes next.
            (true, true) => (true, false),
            _ => (true, true),
        };
        let first_ts = match generated.iter().rev().find(|&&t| is_ts(t)) {
            // The timestamp that opens a segment may repeat the one that
            // closed the last; any other must be later.
            Some(&t) if last_was_ts && !penultimate_was_ts => t,
            Some(&t) => t + 1,
            None => timestamp_begin,
        };
        // The first segment starts within the first second.
        let last_ts = if generated.is_empty() {
            text_ok = false;
            timestamp_begin + 50
        } else {
            u32::MAX
        };
        // A timestamp right after a closing one opens the next segment.
        let opening = last_was_ts && !penultimate_was_ts;
        let last_ts = if opening {
            last_ts.min(audio_end.saturating_sub(MIN_SEGMENT_TOKENS))
        } else {
            last_ts
        };
        let ts_allowed = |id: u32| ts_ok && is_ts(id) && id >= first_ts && id <= last_ts;
        // The chunk may end anywhere but before its first token.
        let text_allowed =
            |id: u32| (text_ok && is_text(id)) || (id == eos_token_id && !generated.is_empty());

        if ts_ok {
            // Take a timestamp when they are together likelier than any text,
            // <|endoftext|> included, as OpenAI's and transformers' timestamp
            // rules do: also right after a segment closes, when the choice is
            // between opening the next and ending the chunk.
            let max = logits.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let ts_mass: f32 = logits
                .iter()
                .enumerate()
                .filter(|&(id, _)| ts_allowed(id as u32))
                .map(|(_, &x)| (x - max).exp())
                .sum();
            let best_text = logits
                .iter()
                .enumerate()
                .filter(|&(id, _)| text_allowed(id as u32))
                .fold(f32::NEG_INFINITY, |m, (_, &x)| m.max(x));
            if ts_mass > (best_text - max).exp() {
                return argmax(&ts_allowed);
            }
        }
        argmax(&|id| text_allowed(id) || ts_allowed(id))
    }

    /// Build the decoder prompt token sequence for the given config.
    fn build_prompt_tokens(&self, config: &WhisperTranscriberConfig) -> Vec<u32> {
        let mut tokens = self.previous_text_tokens(config);
        tokens.push(self.start_of_transcript());
        // English-only models take no language or task token.
        if !self.is_multilingual() {
            if !config.timestamps {
                tokens.push(self.special_token("<|notimestamps|>", NO_TIMESTAMPS_TOKEN));
            }
            return tokens;
        }

        // Language token — resolve via tokenizer, fallback to English
        let lang = config.language.as_deref().unwrap_or("en");
        tokens.push(self.resolve_language_token(lang).unwrap_or(50259));

        // Task token
        match config.task {
            WhisperTask::Transcribe => {
                tokens.push(self.special_token("<|transcribe|>", TRANSCRIBE_TOKEN))
            }
            WhisperTask::Translate => {
                tokens.push(self.special_token("<|translate|>", TRANSLATE_TOKEN))
            }
        }

        // Suppress timestamp generation unless requested
        if !config.timestamps {
            tokens.push(self.special_token("<|notimestamps|>", NO_TIMESTAMPS_TOKEN));
        }

        tokens
    }

    /// `<|startofprev|>` and the prompt's tokens, which go before
    /// `<|startoftranscript|>`: none without a prompt. The prompt is read
    /// with a leading space, as OpenAI's transcribe encodes it.
    fn previous_text_tokens(&self, config: &WhisperTranscriberConfig) -> Vec<u32> {
        let Some(prompt) = config.prompt.as_deref().map(str::trim) else {
            return Vec::new();
        };
        if prompt.is_empty() {
            return Vec::new();
        }
        let ids = self
            .tokenizer()
            .encode(format!(" {prompt}"), false)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default();
        let kept = &ids[ids.len().saturating_sub(MAX_PROMPT_TOKENS)..];
        let mut tokens = vec![self.special_token("<|startofprev|>", START_OF_PREV_TOKEN)];
        tokens.extend_from_slice(kept);
        tokens
    }

    /// The most tokens one window may write: `max_tokens_per_chunk`, less
    /// what the prompt takes of the decoder's positions.
    fn max_new_tokens(&self, config: &WhisperTranscriberConfig, prompt_len: usize) -> usize {
        let positions = self.config().max_target_positions;
        config
            .max_tokens_per_chunk
            .min(positions.saturating_sub(prompt_len))
            .max(1)
    }

    /// A special token's id in this model's tokenizer.
    fn special_token(&self, token: &str, fallback: u32) -> u32 {
        self.tokenizer().token_to_id(token).unwrap_or(fallback)
    }

    /// The id of `<|startoftranscript|>`, which opens every decoder prompt.
    fn start_of_transcript(&self) -> u32 {
        self.special_token("<|startoftranscript|>", SOT_TOKEN)
    }

    /// The id of `<|endoftext|>`, the first special token: every id below
    /// it is text. 50257 in the multilingual models, 50256 in the `.en` ones.
    pub fn first_special_token(&self) -> u32 {
        self.special_token("<|endoftext|>", FIRST_SPECIAL_TOKEN)
    }

    /// Whether the model knows more than English, as transformers decides
    /// it: by the size of its vocabulary.
    pub fn is_multilingual(&self) -> bool {
        self.config().vocab_size >= 51865
    }

    /// The id of `<|0.00|>`: this and every id above it are timestamps.
    fn timestamp_begin(&self) -> u32 {
        self.special_token("<|0.00|>", TIMESTAMP_BEGIN)
    }

    /// Resolve a language code
    fn resolve_language_token(&self, language: &str) -> Option<u32> {
        let tag = format!("<|{}|>", language.to_lowercase());
        self.tokenizer().token_to_id(&tag)
    }

    /// Convert generated token IDs into a WhisperChunkResult
    fn finalize_chunk(
        &self,
        generated_ids: Vec<u32>,
        probs: &[f32],
        config: &WhisperTranscriberConfig,
        chunk_offset: f32,
        times: Option<Vec<f32>>,
    ) -> Result<WhisperChunkResult> {
        if config.timestamps {
            let mut segments = Self::parse_timestamp_segments(
                &generated_ids,
                self.tokenizer(),
                chunk_offset,
                self.timestamp_begin(),
                self.first_special_token(),
                times.as_deref(),
                probs,
            );
            let mut words: Vec<&mut WhisperWord> = segments
                .iter_mut()
                .flat_map(|s| s.words.iter_mut())
                .collect();
            truncate_long_words(&mut words);
            let text = segments
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join("");
            Ok(WhisperChunkResult { segments, text })
        } else {
            // No timestamps — single segment spanning the whole chunk
            let text_ids: Vec<u32> = generated_ids
                .iter()
                .filter(|&&id| id < self.first_special_token())
                .copied()
                .collect();

            let text = self
                .tokenizer()
                .decode(&text_ids, true)
                .map_err(|e| anyhow!("Tokenizer decode error: {}", e))?;

            let segment = WhisperSegment {
                start: chunk_offset,
                end: chunk_offset + WHISPER_CHUNK_LENGTH_SECS,
                text: text.clone(),
                words: Vec::new(),
            };

            Ok(WhisperChunkResult {
                segments: vec![segment],
                text,
            })
        }
    }

    /// Parse a stream of token IDs
    fn parse_timestamp_segments(
        token_ids: &[u32],
        tokenizer: &tokenizers::Tokenizer,
        chunk_offset: f32,
        timestamp_begin: u32,
        first_special: u32,
        times: Option<&[f32]>,
        probs: &[f32],
    ) -> Vec<WhisperSegment> {
        let mut segments = Vec::new();
        let mut current_start: Option<f32> = None;
        let mut current_tokens: Vec<u32> = Vec::new();
        // Where each of `current_tokens` is in `token_ids`.
        let mut current_positions: Vec<usize> = Vec::new();
        let words_of = |tokens: &[u32], positions: &[usize]| {
            let Some(times) = times else {
                return Vec::new();
            };
            split_words(tokenizer, tokens)
                .into_iter()
                .map(|(text, indices)| {
                    let first = positions[indices[0]];
                    let after = positions[*indices.last().expect("a word has tokens")] + 1;
                    // As OpenAI's word probability: the mean of its tokens'.
                    let word_probs: Vec<f32> = indices
                        .iter()
                        .filter_map(|&i| probs.get(positions[i]).copied())
                        .collect();
                    let probability = (!word_probs.is_empty())
                        .then(|| word_probs.iter().sum::<f32>() / word_probs.len() as f32);
                    WhisperWord {
                        text,
                        start: times[first],
                        end: times[after.min(times.len() - 1)],
                        probability,
                    }
                })
                .collect()
        };

        for (position, &id) in token_ids.iter().enumerate() {
            if id >= timestamp_begin {
                // Timestamp token
                let time = (id - timestamp_begin) as f32 * TIMESTAMP_RESOLUTION + chunk_offset;

                if current_start.is_none() {
                    // Opening timestamp
                    current_start = Some(time);
                } else {
                    // Closing timestamp — emit segment
                    let text_ids: Vec<u32> = current_tokens
                        .iter()
                        .filter(|&&t| t < first_special)
                        .copied()
                        .collect();

                    let text = tokenizer.decode(&text_ids, true).unwrap_or_default();

                    if !text.trim().is_empty() {
                        segments.push(WhisperSegment {
                            start: current_start.unwrap(),
                            end: time,
                            text,
                            words: words_of(&text_ids, &current_positions),
                        });
                    }

                    // Next segment starts at this timestamp
                    current_start = Some(time);
                    current_tokens.clear();
                    current_positions.clear();
                }
            } else if id < first_special {
                current_tokens.push(id);
                current_positions.push(position);
            }
            // Other special tokens are ignored
        }

        // Trailing text without a closing timestamp
        if let Some(start) = current_start
            && !current_tokens.is_empty()
        {
            let text_ids: Vec<u32> = current_tokens
                .iter()
                .filter(|&&t| t < first_special)
                .copied()
                .collect();

            let text = tokenizer.decode(&text_ids, true).unwrap_or_default();

            if !text.trim().is_empty() {
                segments.push(WhisperSegment {
                    start,
                    end: start + WHISPER_CHUNK_LENGTH_SECS,
                    text,
                    words: words_of(&text_ids, &current_positions),
                });
            }
        }

        segments
    }

    /// Transcribes a whole recording, 16 kHz mono: windows cut at pauses,
    /// encoded, then decoded [`DECODE_BATCH`] at a time. Without a language in
    /// `config`, Whisper picks one from the first window and the whole
    /// recording uses it. Windows are decoded with timestamps either way:
    /// they mark where Whisper's text runs past the audio in a window, which
    /// is how invented text is told from speech.
    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        config: &WhisperTranscriberConfig,
        progress: impl FnMut(WhisperProgress),
    ) -> Result<WhisperTranscription> {
        finish(self.transcribe_samples_async(samples, config, progress))
    }

    /// [`Self::transcribe_samples`], awaited: the form that runs on WebGPU.
    pub async fn transcribe_samples_async(
        &self,
        samples: &[f32],
        config: &WhisperTranscriberConfig,
        mut progress: impl FnMut(WhisperProgress),
    ) -> Result<WhisperTranscription> {
        let timestamps = config.timestamps;
        let mut config = config.clone();
        config.timestamps = true;
        let mel_config = self.expected_mel_config();
        let chunks = Self::chunk_audio(samples, WHISPER_SAMPLE_RATE);
        let total = chunks.len();
        let mut chunk_results = Vec::with_capacity(total);

        for (group, batch) in chunks.chunks(DECODE_BATCH).enumerate() {
            let first = group * DECODE_BATCH;
            let mut encoded = Vec::with_capacity(batch.len());
            for (j, chunk) in batch.iter().enumerate() {
                config.check_cancelled()?;
                progress(WhisperProgress::Encoding {
                    chunk: first + j,
                    total,
                });
                let mel = compute_mel_spectrogram(&chunk.samples, &mel_config)?;
                encoded.push(self.encode_mel_async(&mel).await?);
            }
            if config.language.is_none() {
                config.language = Some(self.detect_language_async(&encoded[0]).await?);
            }
            progress(WhisperProgress::Decoding {
                first,
                count: batch.len(),
                total,
            });
            // The prompt goes before the first window's first pass only.
            let later = config.for_pass(false);
            let results = if group > 0 {
                self.decode_chunks_async(&encoded, &later, batch).await?
            } else if later.prompt != config.prompt && batch.len() > 1 {
                let mut results = self
                    .decode_chunks_async(&encoded[..1], &config, &batch[..1])
                    .await?;
                results.extend(
                    self.decode_chunks_async(&encoded[1..], &later, &batch[1..])
                        .await?,
                );
                results
            } else {
                self.decode_chunks_async(&encoded, &config, batch).await?
            };
            // A window is padded to 30 seconds of audio. Whisper can carry on
            // into the silence, continuing a phrase it expects; a segment that
            // starts there is invented and dropped, and none runs past the end.
            for (mut result, chunk) in results.into_iter().zip(batch) {
                self.transcribe_rest_async(samples, &later, chunk, &mut result, None)
                    .await?;
                let end = chunk.start_secs + chunk.duration_secs;
                // Whisper writes [BLANK_AUDIO] for a stretch of silence.
                result
                    .segments
                    .retain(|s| s.start < end && s.text.trim() != BLANK_AUDIO);
                for segment in &mut result.segments {
                    segment.end = segment.end.min(end);
                    for word in &mut segment.words {
                        word.end = word.end.min(end);
                        word.start = word.start.min(word.end);
                    }
                }
                result.text = result.segments.iter().map(|s| s.text.as_str()).collect();
                if !timestamps && !result.segments.is_empty() {
                    let words = result
                        .segments
                        .iter_mut()
                        .flat_map(|s| std::mem::take(&mut s.words))
                        .collect();
                    result.segments = vec![WhisperSegment {
                        start: chunk.start_secs,
                        end,
                        text: result.text.clone(),
                        words,
                    }];
                }
                chunk_results.push(result);
            }
        }

        let (text, segments) = Self::stitch_segments(chunk_results);
        Ok(WhisperTranscription {
            text,
            segments,
            language: config.language.unwrap_or_else(|| "en".to_string()),
        })
    }

    /// Stitch results from multiple chunks into a single transcription.
    pub fn stitch_segments(
        chunk_results: Vec<WhisperChunkResult>,
    ) -> (String, Vec<WhisperSegment>) {
        if chunk_results.is_empty() {
            return (String::new(), Vec::new());
        }

        let mut full_text = String::new();
        let mut all_segments: Vec<WhisperSegment> = Vec::new();

        for result in chunk_results {
            full_text.push_str(&result.text);
            all_segments.extend(result.segments);
        }

        (full_text, all_segments)
    }
}

/// The longest cycle [`looping_tail`] looks for, in tokens.
const MAX_PERIOD: usize = 16;
/// How many times running a cycle repeats before [`looping_tail`] ends the
/// decode.
const LOOP_REPEATS: usize = 4;

/// How many of `ids` no later [`looping_tail`] can cut: all but the tokens
/// that already repeat the ones a period before them, for any period it
/// looks for. A loop is cut back to its first copy, so every token it
/// removes is a repeat, and streaming only the first `loop_safe_len` tokens
/// never sends one. Ordinary speech repeats little, so little waits.
fn loop_safe_len(ids: &[u32], timestamp_begin: u32) -> usize {
    let at_risk = (1..=MAX_PERIOD)
        .map(|period| {
            ids.iter()
                .enumerate()
                .skip(period)
                .rev()
                .take_while(|&(j, &id)| id < timestamp_begin && id == ids[j - period])
                .count()
        })
        .max()
        .unwrap_or(0);
    ids.len() - at_risk
}

/// Where a greedy decode has fallen into a loop, if it has: the length to
/// keep, which is everything before the cycle repeated plus one copy of it.
///
/// Greedy decoding can lock onto a phrase and repeat it to the token limit,
/// most often in languages the model knows less well: a minute of Icelandic
/// came out as "er því að" two hundred times, and took three times longer
/// than its sense would have. A cycle of up to `MAX_PERIOD` tokens seen
/// `LOOP_REPEATS` times running at the end ends the chunk.
fn looping_tail(ids: &[u32], timestamp_begin: u32) -> Option<usize> {
    (1..=MAX_PERIOD).find_map(|period| {
        let span = period * LOOP_REPEATS;
        if ids.len() < span {
            return None;
        }
        let tail = &ids[ids.len() - span..];
        let cycle = &tail[..period];
        // Timestamps are never part of a real loop's evidence: each one is a
        // new moment, and a run of "<|t|> word <|t|> word" is speech.
        if cycle.iter().any(|&t| t >= timestamp_begin) {
            return None;
        }
        tail.chunks(period)
            .all(|c| c == cycle)
            .then_some(ids.len() - span + period)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// <|endoftext|> in the multilingual vocabulary.
    const EOT_TOKEN: u32 = 50257;

    /// The multilingual vocabulary's `<|0.00|>`.
    const TS: u32 = 50364;

    /// Feeds `tokens` through a gate over a window of `audio_secs` of audio
    /// and returns what reached the caller in order, a timestamp as "|".
    fn gated(audio_secs: f32, tokens: &[(u32, &str)]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut cb = |id: u32, text: &str| {
            out.push(if id >= TS { "|".into() } else { text.into() });
            true
        };
        let tokenizer = bytes_tokenizer();
        let mut gate = SegmentGate {
            on_token: &mut cb,
            tokenizer: &tokenizer,
            partial: Vec::new(),
            timed: true,
            timestamp_begin: TS,
            first_special: EOT_TOKEN,
            audio_secs,
            open: None,
            held: Vec::new(),
            text: String::new(),
            flowing: false,
        };
        for &(id, text) in tokens {
            assert!(gate.token(id, text));
        }
        gate.close();
        out
    }

    /// Byte-level BPE with no merges: every byte its own token, ids 0 to 255,
    /// so every character past ASCII spans tokens, as many do in Whisper's.
    fn bytes_tokenizer() -> tokenizers::Tokenizer {
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort();
        let vocab: Vocab = alphabet
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        tokenizer
    }

    /// The text a streamed decode passes on, and the text it keeps, for
    /// `generated` picked one at a time, as `decode_chunk_async` streams
    /// them: cut at a loop, released once no loop can take them back, and
    /// the rest at the end.
    fn stream_text(generated: &[u32]) -> (String, String) {
        let mut sent_text = String::new();
        let mut cb = |_: u32, text: &str| {
            sent_text.push_str(text);
            true
        };
        let tokenizer = bytes_tokenizer();
        let mut gate = SegmentGate {
            on_token: &mut cb,
            tokenizer: &tokenizer,
            partial: Vec::new(),
            timed: false,
            timestamp_begin: TS,
            first_special: EOT_TOKEN,
            audio_secs: 30.0,
            open: None,
            held: Vec::new(),
            text: String::new(),
            flowing: false,
        };
        let mut ids = Vec::new();
        let mut sent = 0;
        for &id in generated {
            ids.push(id);
            if let Some(keep) = looping_tail(&ids, TS) {
                ids.truncate(keep);
                break;
            }
            assert!(gate.release(&ids, &mut sent, loop_safe_len(&ids, TS), EOT_TOKEN));
        }
        assert!(gate.release(&ids, &mut sent, ids.len(), EOT_TOKEN));
        gate.close();
        let kept: Vec<u32> = ids.into_iter().filter(|&id| id < EOT_TOKEN).collect();
        (sent_text, tokenizer.decode(&kept, false).unwrap())
    }

    /// The Hindi clip in #557 looped on one word after the sentence; the
    /// stream sent three more copies than the transcript kept. Loops of
    /// every period the decode cuts stream exactly what it keeps.
    #[test]
    fn a_looping_decode_streams_only_what_it_keeps() {
        let sentence: Vec<u32> = (b'a'..=b'z').map(u32::from).collect();
        for period in 1..=MAX_PERIOD {
            let cycle: Vec<u32> = (0..period as u32).map(|i| 0x30 + i).collect();
            let mut generated = sentence.clone();
            for _ in 0..10 {
                generated.extend(&cycle);
            }
            let (sent, kept) = stream_text(&generated);
            let once = [sentence.as_slice(), &cycle].concat();
            assert_eq!(
                kept,
                bytes_tokenizer().decode(&once, false).unwrap(),
                "period {period}"
            );
            assert_eq!(sent, kept, "period {period}");
        }
    }

    /// Text that does not repeat is passed on as it comes: only a token
    /// that repeats the one a period before it waits.
    #[test]
    fn text_without_repeats_streams_at_once() {
        let ids: Vec<u32> = b"the quick brown fox"
            .iter()
            .map(|&b| u32::from(b))
            .collect();
        // Only a letter or space that matches the one a period back waits,
        // and a sentence ends on few of those.
        let safe = loop_safe_len(&ids, TS);
        assert!(
            ids.len() - safe <= 1,
            "{} of {} wait",
            ids.len() - safe,
            ids.len()
        );
        assert_eq!(loop_safe_len(&[1, 2, 3, 1, 2], TS), 3);
        assert_eq!(loop_safe_len(&[1, 2, 3, 4], TS), 4);
        // A timestamp is never a repeat.
        assert_eq!(loop_safe_len(&[TS, 5, TS, 5], TS), 3);
        let (sent, kept) = stream_text(&[ids.as_slice(), &[EOT_TOKEN]].concat());
        assert_eq!(sent, kept);
        assert_eq!(kept, bytes_tokenizer().decode(&ids, false).unwrap());
    }

    /// What reaches the caller when `ids` are generated one at a time.
    fn streamed(tokenizer: &tokenizers::Tokenizer, ids: &[u32]) -> Vec<String> {
        let mut out = Vec::new();
        let mut cb = |_: u32, text: &str| {
            out.push(text.to_string());
            true
        };
        let mut gate = SegmentGate {
            on_token: &mut cb,
            tokenizer,
            partial: Vec::new(),
            timed: false,
            timestamp_begin: TS,
            first_special: EOT_TOKEN,
            audio_secs: 30.0,
            open: None,
            held: Vec::new(),
            text: String::new(),
            flowing: false,
        };
        for &id in ids {
            assert!(gate.generated(id));
        }
        gate.close();
        out
    }

    #[test]
    fn a_character_split_across_tokens_streams_whole() {
        let tokenizer = bytes_tokenizer();
        for text in [
            " नमस्ते! यह आवाज़ हिंदी बोलती है।",
            " 你好，世界",
            " Ελληνικά and ASCII",
        ] {
            let ids = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
            // Decoded alone, a token of a split character is not text.
            let alone: String = ids
                .iter()
                .map(|&id| tokenizer.decode(&[id], false).unwrap())
                .collect();
            assert!(alone.contains('\u{FFFD}'), "{text}: no character was split");

            let out = streamed(&tokenizer, &ids);
            assert!(out.iter().all(|t| !t.contains('\u{FFFD}')), "{out:?}");
            assert_eq!(out.concat(), tokenizer.decode(&ids, false).unwrap());
            assert_eq!(out.concat(), text);
        }
    }

    #[test]
    fn a_character_cut_off_at_the_end_is_still_passed_on() {
        let tokenizer = bytes_tokenizer();
        let ids = tokenizer.encode(" न", false).unwrap().get_ids().to_vec();
        // The space, then the first two of न's three bytes.
        let out = streamed(&tokenizer, &ids[..3]);
        assert_eq!(out.concat(), tokenizer.decode(&ids[..3], false).unwrap());
    }

    #[test]
    fn a_streamed_segment_flows_once_it_cannot_be_dropped() {
        let out = gated(
            10.0,
            &[(TS, ""), (1, " Four"), (2, " score"), (TS + 50, "")],
        );
        assert_eq!(out, ["|", " Four", " score", "|"]);
        // " [" might begin [BLANK_AUDIO]; " [Music" cannot, and both go out.
        let out = gated(10.0, &[(TS, ""), (3, " ["), (4, "Music"), (5, "]")]);
        assert_eq!(out, ["|", " [", "Music", "]"]);
    }

    #[test]
    fn a_streamed_blank_audio_segment_is_dropped() {
        let blank = [
            (3, " ["),
            (6, "BL"),
            (7, "ANK"),
            (8, "_"),
            (9, "AUDIO"),
            (5, "]"),
        ];
        let mut tokens = vec![(TS, "")];
        tokens.extend(blank);
        tokens.extend([(TS + 100, ""), (1, " Four"), (TS + 200, "")]);
        assert_eq!(gated(10.0, &tokens), ["|", "|", " Four", "|"]);
        // Trailing, without a closing timestamp.
        let mut tokens = vec![(TS, "")];
        tokens.extend(blank);
        assert_eq!(gated(10.0, &tokens), ["|"]);
    }

    #[test]
    fn a_streamed_segment_in_the_padding_is_dropped() {
        // Audio ends at 4 s; a segment opening at 4 s is in the padding.
        let tokens = [
            (TS, ""),
            (1, " Four"),
            (TS + 200, ""),
            (TS + 200, ""),
            (2, " you"),
            (TS + 250, ""),
        ];
        assert_eq!(gated(4.0, &tokens), ["|", " Four", "|", "|", "|"]);
    }

    /// Ten seconds at 16 kHz: speech (a tone) up to `quiet_from`, silence after.
    fn speech_then_silence(quiet_from: f32) -> Vec<f32> {
        (0..160_000)
            .map(|i| {
                if (i as f32) / 16_000.0 < quiet_from {
                    (i as f32 * 0.05).sin() * 0.3
                } else {
                    0.0
                }
            })
            .collect()
    }

    #[test]
    fn the_untranscribed_end_of_a_window_is_decoded_again() {
        let samples = speech_then_silence(10.0);
        let tail = untranscribed_tail(&samples, 0.0, 10.0, 6.0, MIN_TAIL_SECS)
            .expect("four seconds of speech left");
        assert_eq!(tail.start_secs, 6.0);
        assert_eq!(tail.duration_secs, 4.0);
        assert_eq!(tail.samples.len(), WHISPER_CHUNK_SAMPLES);
        assert_eq!(&tail.samples[..64_000], &samples[96_000..]);
        assert!(
            tail.samples[64_000..].iter().all(|&x| x == 0.0),
            "padded with silence"
        );
    }

    #[test]
    fn a_window_transcribed_to_its_end_is_left_alone() {
        let samples = speech_then_silence(10.0);
        assert!(
            untranscribed_tail(&samples, 0.0, 10.0, 9.5, MIN_TAIL_SECS).is_none(),
            "under a second left"
        );
        assert!(untranscribed_tail(&samples, 0.0, 10.0, 10.0, MIN_END_TAIL_SECS).is_none());
    }

    #[test]
    fn speech_in_the_last_second_of_a_recording_is_decoded_again() {
        // Within a recording the next window hears it; at the end nothing
        // would, and a word cut off there was in no transcript.
        let samples = speech_then_silence(10.0);
        let tail = untranscribed_tail(&samples, 0.0, 10.0, 9.1, MIN_END_TAIL_SECS)
            .expect("0.9 seconds of speech left at the end");
        assert!((tail.start_secs - 9.1).abs() < 1e-3);
        assert!((tail.duration_secs - 0.9).abs() < 1e-3);
        assert!(
            untranscribed_tail(&samples, 0.0, 10.0, 9.9, MIN_END_TAIL_SECS).is_none(),
            "a tenth of a second is too little to decode"
        );
    }

    #[test]
    fn a_silent_remainder_is_not_decoded_again() {
        // Decoding silence is where Whisper invents text.
        let samples = speech_then_silence(5.0);
        assert!(untranscribed_tail(&samples, 0.0, 10.0, 5.0, MIN_END_TAIL_SECS).is_none());
    }

    #[test]
    fn a_window_with_no_transcript_is_not_decoded_again() {
        // The same audio decoded again gives the same nothing.
        let samples = speech_then_silence(10.0);
        assert!(untranscribed_tail(&samples, 0.0, 10.0, 0.0, MIN_TAIL_SECS).is_none());
        assert!(untranscribed_tail(&samples, 2.0, 10.0, 2.0, MIN_TAIL_SECS).is_none());
    }

    #[test]
    fn test_chunk_audio_short() {
        let samples = vec![1.0; 100_000]; // ~6.25 s
        let chunks = WhisperModel::chunk_audio(&samples, 16_000);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].samples.len(), WHISPER_CHUNK_SAMPLES);
        assert_eq!(chunks[0].samples[0], 1.0);
        assert_eq!(chunks[0].samples[100_000], 0.0); // zero-padded
        assert_eq!(chunks[0].start_secs, 0.0);
        assert_eq!(chunks[0].duration_secs, 6.25);
    }

    #[test]
    fn test_chunk_audio_exact() {
        let samples = vec![1.0; WHISPER_CHUNK_SAMPLES];
        let chunks = WhisperModel::chunk_audio(&samples, 16_000);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].samples.len(), WHISPER_CHUNK_SAMPLES);
    }

    #[test]
    fn test_chunk_audio_empty() {
        let chunks = WhisperModel::chunk_audio(&[], 16_000);
        assert!(chunks.is_empty());
    }

    #[test]
    fn long_audio_is_cut_at_a_pause() {
        // 50 s of sound with a half-second pause at 27 s.
        let sr = 16_000;
        let mut samples = vec![0.5f32; 50 * sr];
        samples[27 * sr..27 * sr + sr / 2].fill(0.0);
        let chunks = WhisperModel::chunk_audio(&samples, sr as u32);

        assert_eq!(chunks.len(), 2);
        let cut = chunks[1].start_secs;
        assert!((27.0..27.5).contains(&cut), "cut at {cut}");
        assert_eq!(chunks[0].duration_secs, cut);
        assert!((chunks[1].duration_secs - (50.0 - cut)).abs() < 1e-3);
        // Every sample lands in exactly one window, in order.
        let joined: Vec<f32> = chunks
            .iter()
            .flat_map(|c| c.samples[..(c.duration_secs * sr as f32).round() as usize].to_vec())
            .collect();
        assert_eq!(joined, samples);
    }

    #[test]
    fn audio_without_a_pause_still_fits_its_windows() {
        let samples = vec![0.5f32; 95 * 16_000];
        let chunks = WhisperModel::chunk_audio(&samples, 16_000);
        let (last, full) = chunks.split_last().unwrap();
        assert!(
            full.iter()
                .all(|c| (25.0..=30.0).contains(&c.duration_secs))
        );
        assert!(last.duration_secs <= 30.0);
        let total: f32 = chunks.iter().map(|c| c.duration_secs).sum();
        assert!((total - 95.0).abs() < 1e-3);
    }

    const VOCAB: usize = 51_865;

    fn pick(logits: &ndarray::Array1<f32>, generated: &[u32], audio_end_secs: f32) -> u32 {
        let config = WhisperTranscriberConfig {
            timestamps: true,
            ..Default::default()
        };
        let audio_end = TIMESTAMP_BEGIN + (audio_end_secs / TIMESTAMP_RESOLUTION) as u32;
        WhisperModel::pick_token(
            &logits.view(),
            generated,
            &config,
            EOT_TOKEN,
            audio_end,
            TIMESTAMP_BEGIN,
            &Suppressed::default(),
        )
    }

    /// The fallback ids are whisper-small's, read from its tokenizer.
    #[test]
    #[ignore = "needs whisper-small in the local model cache"]
    fn fallback_ids_match_the_whisper_small_tokenizer() {
        let path = kjarni_transformers::models::get_default_cache_dir()
            .join("openai_whisper-small/tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(path).unwrap();
        for (token, id) in [
            ("<|transcribe|>", TRANSCRIBE_TOKEN),
            ("<|translate|>", TRANSLATE_TOKEN),
            ("<|notimestamps|>", NO_TIMESTAMPS_TOKEN),
            ("<|0.00|>", TIMESTAMP_BEGIN),
        ] {
            assert_eq!(tokenizer.token_to_id(token), Some(id), "{token}");
        }
    }

    /// On large-v3 `<|notimestamps|>` sits where whisper-small's `<|0.00|>` does.
    #[test]
    fn the_token_before_the_first_timestamp_is_not_a_timestamp() {
        const LARGE_V3_BEGIN: u32 = 50365;
        let config = WhisperTranscriberConfig {
            timestamps: true,
            ..Default::default()
        };
        let mut logits = ndarray::Array1::<f32>::zeros(51_866);
        logits[(LARGE_V3_BEGIN - 1) as usize] = 9.0;
        logits[(LARGE_V3_BEGIN + 3) as usize] = 1.0;

        let token = WhisperModel::pick_token(
            &logits.view(),
            &[],
            &config,
            EOT_TOKEN,
            LARGE_V3_BEGIN + 1500,
            LARGE_V3_BEGIN,
            &Suppressed::default(),
        );

        assert_eq!(token, LARGE_V3_BEGIN + 3);
    }

    #[test]
    fn a_chunk_opens_with_a_timestamp_in_its_first_second() {
        let mut logits = ndarray::Array1::<f32>::zeros(VOCAB);
        logits[400] = 10.0; // text
        logits[EOT_TOKEN as usize] = 9.0;
        logits[(TIMESTAMP_BEGIN + 200) as usize] = 5.0; // 4 s: too late
        logits[(TIMESTAMP_BEGIN + 10) as usize] = 1.0;
        assert_eq!(pick(&logits, &[], 30.0), TIMESTAMP_BEGIN + 10);
    }

    #[test]
    fn no_segment_opens_in_the_padding() {
        let mut logits = ndarray::Array1::<f32>::zeros(VOCAB);
        // A segment closed at 11 s in an 11.2 s window: Whisper would open
        // another, but half a second is not left, so the chunk ends.
        let closed = [TIMESTAMP_BEGIN, 400, TIMESTAMP_BEGIN + 550];
        logits[(TIMESTAMP_BEGIN + 550) as usize] = 10.0;
        logits[EOT_TOKEN as usize] = 1.0;
        assert_eq!(pick(&logits, &closed, 11.2), EOT_TOKEN);
        // With audio left, it opens one.
        assert_eq!(pick(&logits, &closed, 20.0), TIMESTAMP_BEGIN + 550);
    }

    /// distil-large-v3 on the 30 s two-speakers clip, after "your country."
    /// closed at 10.40 s: <|endoftext|> scored -2.83 and the likeliest
    /// timestamp, 12.24 s, -2.97, but the timestamps together 0.93. As in
    /// transformers the next segment opens, instead of the window ending.
    #[test]
    fn timestamps_together_likelier_than_the_end_open_the_next_segment() {
        let mut logits = ndarray::Array1::<f32>::from_elem(VOCAB, -30.0);
        let closed = [TIMESTAMP_BEGIN, 400, 13, TIMESTAMP_BEGIN + 520];
        logits[EOT_TOKEN as usize] = -2.83;
        logits[(TIMESTAMP_BEGIN + 612) as usize] = -2.97;
        for t in 600..640 {
            if t != 612 {
                logits[(TIMESTAMP_BEGIN + t) as usize] = -3.4;
            }
        }
        assert_eq!(pick(&logits, &closed, 30.0), TIMESTAMP_BEGIN + 612);
        // With the timestamps together less likely than the end, it ends.
        let mut alone = ndarray::Array1::<f32>::from_elem(VOCAB, -30.0);
        alone[EOT_TOKEN as usize] = -2.83;
        alone[(TIMESTAMP_BEGIN + 612) as usize] = -2.97;
        assert_eq!(pick(&alone, &closed, 30.0), EOT_TOKEN);
    }

    #[test]
    fn timestamps_together_likelier_than_any_text_close_the_segment() {
        let mut logits = ndarray::Array1::<f32>::zeros(VOCAB);
        let open = [TIMESTAMP_BEGIN, 400];
        logits.fill(-20.0);
        logits[401] = 3.0;
        // No single timestamp beats the text token, but forty of them do.
        for t in 100..140 {
            logits[(TIMESTAMP_BEGIN + t) as usize] = 1.0;
        }
        logits[(TIMESTAMP_BEGIN + 120) as usize] = 1.5;
        assert_eq!(pick(&logits, &open, 30.0), TIMESTAMP_BEGIN + 120);
        // A segment that has just opened takes text, never a timestamp.
        assert_eq!(pick(&logits, &[TIMESTAMP_BEGIN], 30.0), 401);
    }

    #[test]
    fn a_repeated_phrase_ends_the_chunk_after_one_copy() {
        let phrase = [10, 11, 12];
        let mut ids = vec![1, 2, 3];
        for _ in 0..3 {
            ids.extend(phrase);
        }
        assert_eq!(
            looping_tail(&ids, TIMESTAMP_BEGIN),
            None,
            "three times is still speech"
        );
        ids.extend(phrase);
        assert_eq!(looping_tail(&ids, TIMESTAMP_BEGIN), Some(6));
        // A single token stuck.
        assert_eq!(looping_tail(&[5, 7, 7, 7, 7], TIMESTAMP_BEGIN), Some(2));
        // Distinct timestamps keep the same word from counting as a loop.
        let stamped: Vec<u32> = (0..8).flat_map(|i| [TIMESTAMP_BEGIN + i, 42]).collect();
        assert_eq!(looping_tail(&stamped, TIMESTAMP_BEGIN), None);
    }

    /// " *" (1853) is whisper's likeliest first word on the noise opening an
    /// AMI meeting, from which it went on to "*Squeak*" to the end of the
    /// window; transformers never picks a non-speech token.
    #[test]
    fn a_non_speech_token_is_never_picked() {
        let suppressed = Suppressed::of(&[1853]);
        let mut logits = ndarray::Array1::<f32>::zeros(VOCAB);
        logits[1853] = 10.0;
        logits[1097] = 8.0;
        logits[(TIMESTAMP_BEGIN + 5) as usize] = 1.0;
        let opened = [TIMESTAMP_BEGIN];
        for timestamps in [true, false] {
            let config = WhisperTranscriberConfig {
                timestamps,
                ..Default::default()
            };
            let generated: &[u32] = if timestamps { &opened } else { &[400] };
            let token = WhisperModel::pick_token(
                &logits.view(),
                generated,
                &config,
                EOT_TOKEN,
                TIMESTAMP_BEGIN + 1500,
                TIMESTAMP_BEGIN,
                &suppressed,
            );
            assert_eq!(token, 1097, "timestamps {timestamps}");
        }
    }

    /// Without timestamps, as transformers' `begin_suppress_tokens`: the
    /// first token is neither a blank nor the end.
    #[test]
    fn a_token_s_probability_is_its_softmax_over_every_token() {
        let logits = ndarray::arr1(&[1.0f32, 3.0, 0.5, -2.0]);
        let total: f32 = logits.iter().map(|x| x.exp()).sum();
        for id in 0..4u32 {
            let want = logits[id as usize].exp() / total;
            let got = token_probability(&logits.view(), id);
            assert!((got - want).abs() < 1e-6, "{id}: {got} vs {want}");
        }
        // Large logits do not overflow.
        let big = ndarray::arr1(&[1000.0f32, 1000.0]);
        assert!((token_probability(&big.view(), 0) - 0.5).abs() < 1e-6);
        assert_eq!(token_probability(&big.view(), 7), 0.0);
    }

    #[test]
    fn a_transcript_opens_with_a_word() {
        let config = WhisperTranscriberConfig::default();
        let mut logits = ndarray::Array1::<f32>::zeros(VOCAB);
        logits[EOT_TOKEN as usize] = 10.0;
        logits[220] = 9.0;
        logits[400] = 1.0;
        let pick = |generated: &[u32]| {
            WhisperModel::pick_token(
                &logits.view(),
                generated,
                &config,
                EOT_TOKEN,
                TIMESTAMP_BEGIN + 1500,
                TIMESTAMP_BEGIN,
                &Suppressed::of(&[]),
            )
        };
        assert_eq!(pick(&[]), 400);
        assert_eq!(pick(&[400]), EOT_TOKEN);
    }
}
