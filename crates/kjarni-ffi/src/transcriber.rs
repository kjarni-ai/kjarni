//! Speech-to-text (Whisper, Kyutai, Qwen3-ASR) over the C ABI.
//!
//! A handle owns a loaded model. Audio comes in as a file path, or as raw mono
//! PCM samples for a host that captures audio itself, such as a microphone in a
//! game or a desktop app. The language is detected from the audio unless one is
//! given.

use crate::callback::KjarniCancelToken;
use crate::error::set_last_error;
use crate::{KjarniDevice, KjarniErrorCode, get_runtime, opt_str};
use kjarni::transcriber::{
    TranscribeControl, Transcriber, TranscriberError, TranscriptionProgress, TranscriptionResult,
    TranscriptionSegment, TranscriptionStage, segments_to_srt, segments_to_vtt,
};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::Arc;

/// Configuration for a Transcriber.
#[repr(C)]
pub struct KjarniTranscriberConfig {
    pub device: KjarniDevice,
    /// Model name, e.g. "whisper-small" (the default), "whisper-large-v3-turbo", "whisper-large-v3", "kyutai-stt-1b-en-fr", "qwen3-asr-0.6b" or "parakeet-tdt-0.6b-v3".
    pub model_name: *const c_char,
    /// Spoken language as an ISO code such as "en" or "is". Null detects it from
    /// the audio.
    pub language: *const c_char,
    /// Non-zero translates the speech into English instead of transcribing it.
    pub translate: i32,
    /// Non-zero suppresses progress output.
    pub quiet: i32,
    /// Folder holding a Whisper, Kyutai or Qwen3-ASR model, used instead of
    /// `model_name` (which is ignored when set). The folder's own config decides
    /// the model family: `config-moshi-server.toml` (in the folder or `model/`)
    /// or `config.json` with `"model_type": "stt"` loads Kyutai, `"whisper"`
    /// loads Whisper, and `"qwen3_asr"` loads Qwen3-ASR. Null uses the registry.
    pub model_path: *const c_char,
    /// Non-zero times each word: a transcript then has `words`.
    pub word_timestamps: i32,
    /// Non-zero says who speaks: each segment and word gets a speaker, and a
    /// segment is split where its speaker changes. Loads NVIDIA's Nemotron 3
    /// Diarization with the model (a 400 MB download on first use), and times
    /// words as `word_timestamps` does.
    pub speakers: i32,
    /// Text the model should expect, such as the names and terms in the
    /// recording spelled as they should be written. Whisper reads it as if it
    /// were said before the recording; Qwen3-ASR as its context.
    /// Null for none. Kyutai takes no prompt.
    pub prompt: *const c_char,
    /// With `speakers`, at most this many speakers: the voices heard longest
    /// are kept, and the words of others go to whoever is heard nearest them.
    /// 0 for no limit.
    pub max_speakers: i32,
    /// With `speakers`, exactly this many speakers, for a recording known to
    /// have that many: fewer are kept as `max_speakers` does, and when too
    /// few are heard, voices are told apart by their embeddings and split.
    /// 0 for as many as are heard. Not with `max_speakers`.
    pub num_speakers: i32,
    /// With `speakers`, `known_voices_len` names to give speakers whose
    /// voices match: each speaker's [`KjarniSpeakerVoice::name`] is the most
    /// alike of these above `KJARNI_SAME_SPEAKER_THRESHOLD`, each name used
    /// once. Null when `known_voices_len` is 0.
    pub known_voice_names: *const *const c_char,
    /// `known_voices_len` embeddings of `KJARNI_VOICE_EMBEDDING_DIM` numbers
    /// each, one after another, from an earlier transcript's voices.
    pub known_voice_embeddings: *const f32,
    pub known_voices_len: usize,
}

/// Numbers in a voice embedding.
pub const KJARNI_VOICE_EMBEDDING_DIM: usize = 192;

/// Voices more alike than this, by [`kjarni_voice_similarity`], are taken for
/// the same speaker. Measured on LibriSpeech test-clean: 1% of different
/// speakers' 3 s clips score above it.
pub const KJARNI_SAME_SPEAKER_THRESHOLD: f32 = 0.30;

/// Get default transcriber configuration.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_transcriber_config_default() -> KjarniTranscriberConfig {
    KjarniTranscriberConfig {
        device: KjarniDevice::Cpu,
        model_name: ptr::null(),
        language: ptr::null(),
        translate: 0,
        quiet: 0,
        model_path: ptr::null(),
        word_timestamps: 0,
        speakers: 0,
        prompt: ptr::null(),
        max_speakers: 0,
        num_speakers: 0,
        known_voice_names: ptr::null(),
        known_voice_embeddings: ptr::null(),
        known_voices_len: 0,
    }
}

/// A speaker's voice in a transcript. `name` is owned by the enclosing
/// [`KjarniTranscription`].
#[repr(C)]
pub struct KjarniSpeakerVoice {
    /// The speaker, as numbered in segments and words.
    pub speaker: i32,
    /// Seconds of the speaker's speech, heard alone, the embedding was taken
    /// from.
    pub speech_secs: f32,
    /// The known voice it matched, or null.
    pub name: *mut c_char,
    /// ECAPA-TDNN's numbers for the voice; compare two with
    /// [`kjarni_voice_similarity`].
    pub embedding: [f32; KJARNI_VOICE_EMBEDDING_DIM],
}

/// How alike two voice embeddings of `len` numbers are, from -1 to 1 (cosine
/// similarity); above `KJARNI_SAME_SPEAKER_THRESHOLD` they are taken for the
/// same speaker. 0 when either is null or all zeros.
///
/// # Safety
///
/// `a` and `b` must each be null or point to `len` readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_voice_similarity(a: *const f32, b: *const f32, len: usize) -> f32 {
    crate::panic::guard("kjarni_voice_similarity", 0.0, || {
        if a.is_null() || b.is_null() || len == 0 {
            return 0.0;
        }
        let (a, b) = unsafe {
            (
                std::slice::from_raw_parts(a, len),
                std::slice::from_raw_parts(b, len),
            )
        };
        kjarni::transcriber::voice_similarity(a, b)
    })
}

/// Opaque handle to a Transcriber.
pub struct KjarniTranscriber {
    pub(crate) inner: Transcriber,
}

/// One timed piece of a transcript. `text` is owned by the enclosing
/// [`KjarniTranscription`].
#[repr(C)]
pub struct KjarniTranscriptionSegment {
    /// Start, in seconds from the beginning of the audio.
    pub start: f32,
    /// End, in seconds from the beginning of the audio.
    pub end: f32,
    pub text: *mut c_char,
    /// Who speaks, numbered from 0 in the order they are first heard, with
    /// `speakers` on; otherwise -1.
    pub speaker: i32,
}

/// One timed word of a transcript. `text` is owned by the enclosing
/// [`KjarniTranscription`].
#[repr(C)]
pub struct KjarniTranscriptionWord {
    /// Start, in seconds from the beginning of the audio.
    pub start: f32,
    /// End, in seconds from the beginning of the audio.
    pub end: f32,
    /// The word with its leading space and attached punctuation, as in the
    /// segment's text.
    pub text: *mut c_char,
    /// Who says it, as in [`KjarniTranscriptionSegment::speaker`]; -1 without
    /// `speakers`.
    pub speaker: i32,
    /// How sure the model was of the word, 0 to 1; -1 where the model gives
    /// none (Kyutai).
    pub probability: f32,
    /// The index in `segments` of the segment the word is in.
    pub segment: usize,
}

/// A transcript. Free with [`kjarni_transcription_free`].
#[repr(C)]
pub struct KjarniTranscription {
    /// The whole transcript.
    pub text: *mut c_char,
    /// The language transcribed, as an ISO code: the one given, or the one
    /// detected.
    pub language: *mut c_char,
    pub duration_secs: f32,
    pub segments: *mut KjarniTranscriptionSegment,
    pub len: usize,
    /// Every segment's words, in order, with `word_timestamps` or `speakers`;
    /// otherwise null. Null too where the model did not time its words.
    pub words: *mut KjarniTranscriptionWord,
    pub words_len: usize,
    /// With `speakers`, each speaker's voice, for those heard alone for at
    /// least a second; otherwise null.
    pub voices: *mut KjarniSpeakerVoice,
    pub voices_len: usize,
}

impl KjarniTranscription {
    fn empty() -> Self {
        Self {
            text: ptr::null_mut(),
            language: ptr::null_mut(),
            duration_secs: 0.0,
            segments: ptr::null_mut(),
            len: 0,
            words: ptr::null_mut(),
            words_len: 0,
            voices: ptr::null_mut(),
            voices_len: 0,
        }
    }

    /// Text with an interior NUL cannot cross as a C string; such characters are
    /// dropped rather than truncating everything after them.
    fn c_string(s: &str) -> *mut c_char {
        CString::new(s.replace('\0', ""))
            .expect("NULs removed")
            .into_raw()
    }

    fn from_result(result: TranscriptionResult) -> Self {
        let segments: Vec<KjarniTranscriptionSegment> = result
            .segments
            .iter()
            .map(|s| KjarniTranscriptionSegment {
                start: s.start,
                end: s.end,
                text: Self::c_string(&s.text),
                speaker: speaker_number(s.speaker),
            })
            .collect();
        let words: Vec<KjarniTranscriptionWord> = result
            .segments
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                s.words.iter().map(move |w| KjarniTranscriptionWord {
                    start: w.start,
                    end: w.end,
                    text: Self::c_string(&w.text),
                    speaker: speaker_number(w.speaker),
                    probability: w.probability.unwrap_or(-1.0),
                    segment: i,
                })
            })
            .collect();
        let (segments, len) = into_c_array(segments);
        let (words, words_len) = into_c_array(words);
        let (voices, voices_len) = voices_to_c(&result.voices);
        Self {
            text: Self::c_string(&result.text),
            language: Self::c_string(&result.language),
            duration_secs: result.duration_secs,
            segments,
            len,
            words,
            words_len,
            voices,
            voices_len,
        }
    }
}

/// The known voices in `config`.
///
/// # Safety
///
/// `config`'s known-voice pointers must hold `known_voices_len` entries.
unsafe fn known_voices(
    config: &KjarniTranscriberConfig,
) -> Result<Vec<kjarni::transcriber::KnownVoice>, KjarniErrorCode> {
    unsafe {
        read_known_voices(
            config.known_voice_names,
            config.known_voice_embeddings,
            config.known_voices_len,
        )
    }
}

/// `n` known voices: names, and embeddings of `KJARNI_VOICE_EMBEDDING_DIM`
/// numbers one after another.
///
/// # Safety
///
/// With `n` above 0, `names` must hold `n` C strings and `embeddings`
/// `n * KJARNI_VOICE_EMBEDDING_DIM` floats.
pub(crate) unsafe fn read_known_voices(
    names: *const *const c_char,
    embeddings: *const f32,
    n: usize,
) -> Result<Vec<kjarni::transcriber::KnownVoice>, KjarniErrorCode> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if names.is_null() || embeddings.is_null() {
        set_last_error("known_voices_len is set but a known-voice pointer is null");
        return Err(KjarniErrorCode::NullPointer);
    }
    let names = unsafe { std::slice::from_raw_parts(names, n) };
    let numbers = unsafe { std::slice::from_raw_parts(embeddings, n * KJARNI_VOICE_EMBEDDING_DIM) };
    let mut voices = Vec::with_capacity(n);
    for (i, &name) in names.iter().enumerate() {
        let name = match unsafe { opt_str(name) } {
            Ok(Some(name)) => name,
            Ok(None) => {
                set_last_error(format!("known voice {i} has a null name"));
                return Err(KjarniErrorCode::NullPointer);
            }
            Err(e) => return Err(e),
        };
        voices.push(kjarni::transcriber::KnownVoice {
            name: name.to_string(),
            embedding: numbers
                [i * KJARNI_VOICE_EMBEDDING_DIM..(i + 1) * KJARNI_VOICE_EMBEDDING_DIM]
                .to_vec(),
        });
    }
    Ok(voices)
}

/// `voices` as a C array, freed with [`free_voices`]; null when empty.
pub(crate) fn voices_to_c(
    voices: &[kjarni::transcriber::SpeakerVoice],
) -> (*mut KjarniSpeakerVoice, usize) {
    into_c_array(
        voices
            .iter()
            .map(|v| {
                let mut embedding = [0.0; KJARNI_VOICE_EMBEDDING_DIM];
                let n = v.embedding.len().min(KJARNI_VOICE_EMBEDDING_DIM);
                embedding[..n].copy_from_slice(&v.embedding[..n]);
                KjarniSpeakerVoice {
                    speaker: v.speaker as i32,
                    speech_secs: v.speech_secs,
                    name: v
                        .name
                        .as_deref()
                        .map_or(ptr::null_mut(), KjarniTranscription::c_string),
                    embedding,
                }
            })
            .collect(),
    )
}

/// Frees an array from [`voices_to_c`] and its names.
///
/// # Safety
///
/// `voices` and `len` must come from one [`voices_to_c`] call, not freed before.
pub(crate) unsafe fn free_voices(voices: *mut KjarniSpeakerVoice, len: usize) {
    unsafe { free_c_array(voices, len, |v| free_c_string(v.name)) }
}

/// A speaker as C sees it: -1 for none.
fn speaker_number(speaker: Option<usize>) -> i32 {
    speaker.map_or(-1, |s| s as i32)
}

/// `items` as a pointer and length for C, freed with [`free_c_array`]; null
/// when empty.
fn into_c_array<T>(items: Vec<T>) -> (*mut T, usize) {
    let len = items.len();
    if len == 0 {
        return (ptr::null_mut(), 0);
    }
    (Box::into_raw(items.into_boxed_slice()) as *mut T, len)
}

/// Frees an array from [`into_c_array`], after `free_item` has seen each item.
///
/// # Safety
///
/// `items` and `len` must come from one [`into_c_array`] call, not freed before.
unsafe fn free_c_array<T>(items: *mut T, len: usize, free_item: impl Fn(&mut T)) {
    if items.is_null() || len == 0 {
        return;
    }
    unsafe {
        let slice = std::slice::from_raw_parts_mut(items, len);
        for item in slice.iter_mut() {
            free_item(item);
        }
        let _ = Box::from_raw(slice as *mut [T]);
    }
}

/// Frees a string from [`KjarniTranscription::c_string`], if there is one.
///
/// # Safety
///
/// `text` must be null or such a string, not freed before.
unsafe fn free_c_string(text: *mut c_char) {
    if !text.is_null() {
        let _ = unsafe { CString::from_raw(text) };
    }
}

/// Free a transcript and every string in it.
///
/// # Safety
///
/// - `transcription` must be a value written by a transcribe call, passed here
///   exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcription_free(transcription: KjarniTranscription) {
    crate::panic::guard("kjarni_transcription_free", (), || unsafe {
        if !transcription.text.is_null() {
            let _ = CString::from_raw(transcription.text);
        }
        if !transcription.language.is_null() {
            let _ = CString::from_raw(transcription.language);
        }
        free_c_array(transcription.segments, transcription.len, |s| {
            free_c_string(s.text)
        });
        free_c_array(transcription.words, transcription.words_len, |w| {
            free_c_string(w.text)
        });
        free_voices(transcription.voices, transcription.voices_len);
    })
}

/// Reads `len` C segments into Rust ones. `segments` may be null when `len` is 0.
unsafe fn read_segments(
    segments: *const KjarniTranscriptionSegment,
    len: usize,
) -> Result<Vec<TranscriptionSegment>, KjarniErrorCode> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if segments.is_null() {
        return Err(KjarniErrorCode::NullPointer);
    }
    let raw_segments = unsafe { std::slice::from_raw_parts(segments, len) };
    let mut rust_segments = Vec::with_capacity(len);
    for raw in raw_segments {
        let text = if raw.text.is_null() {
            String::new()
        } else {
            match unsafe { CStr::from_ptr(raw.text) }.to_str() {
                Ok(s) => s.to_string(),
                Err(_) => return Err(KjarniErrorCode::InvalidUtf8),
            }
        };
        rust_segments.push(TranscriptionSegment {
            start: raw.start,
            end: raw.end,
            text,
            words: Vec::new(),
            speaker: usize::try_from(raw.speaker).ok(),
        });
    }
    Ok(rust_segments)
}

/// The voices of a transcription being formatted, for their speakers'
/// names; the embeddings are not needed and are left empty. Null reads as
/// none.
unsafe fn read_voice_names(
    voices: *const KjarniSpeakerVoice,
    len: usize,
) -> Result<Vec<kjarni::transcriber::SpeakerVoice>, KjarniErrorCode> {
    if len == 0 || voices.is_null() {
        return Ok(Vec::new());
    }
    let raw_voices = unsafe { std::slice::from_raw_parts(voices, len) };
    let mut out = Vec::with_capacity(len);
    for raw in raw_voices {
        let Ok(speaker) = usize::try_from(raw.speaker) else {
            continue;
        };
        let name = if raw.name.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(raw.name) }.to_str() {
                Ok(s) => Some(s.to_string()),
                Err(_) => return Err(KjarniErrorCode::InvalidUtf8),
            }
        };
        out.push(kjarni::transcriber::SpeakerVoice {
            speaker,
            embedding: Vec::new(),
            speech_secs: raw.speech_secs,
            name,
        });
    }
    Ok(out)
}

unsafe fn format_subtitles(
    fn_name: &'static str,
    segments: *const KjarniTranscriptionSegment,
    len: usize,
    out: *mut *mut c_char,
    format: fn(&[TranscriptionSegment]) -> String,
) -> KjarniErrorCode {
    crate::panic::guard(fn_name, KjarniErrorCode::Panic, || -> KjarniErrorCode {
        unsafe {
            if out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = ptr::null_mut();
            match read_segments(segments, len) {
                Ok(segments) => {
                    *out = crate::owned_c_string(&format(&segments));
                    KjarniErrorCode::Ok
                }
                Err(code) => code,
            }
        }
    })
}

unsafe fn format_transcription(
    fn_name: &'static str,
    transcription: *const KjarniTranscription,
    out: *mut *mut c_char,
    format: fn(&TranscriptionResult) -> String,
) -> KjarniErrorCode {
    crate::panic::guard(fn_name, KjarniErrorCode::Panic, || -> KjarniErrorCode {
        unsafe {
            if out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = ptr::null_mut();
            if transcription.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            let t = &*transcription;
            let text = if t.text.is_null() {
                String::new()
            } else {
                match CStr::from_ptr(t.text).to_str() {
                    Ok(s) => s.to_string(),
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                }
            };
            let segments = match read_segments(t.segments, t.len) {
                Ok(segments) => segments,
                Err(code) => return code,
            };
            let voices = match read_voice_names(t.voices, t.voices_len) {
                Ok(voices) => voices,
                Err(code) => return code,
            };
            let result = TranscriptionResult {
                text,
                segments,
                language: String::new(),
                duration_secs: t.duration_secs,
                voices,
            };
            *out = crate::owned_c_string(&format(&result));
            KjarniErrorCode::Ok
        }
    })
}

/// Format a whole transcription as SubRip (`.srt`) subtitle text.
///
/// Uses its segments, as `kjarni_transcription_to_srt` does, and labels a
/// speaker whose entry in `voices` has a `name` with it, `Host: `. A transcription
/// with no segments but some text becomes one cue from 0 to `duration_secs`
/// (0 when the duration is negative or not finite); one with no text gives an
/// empty string.
///
/// # Safety
///
/// - `transcription` must point to a valid `KjarniTranscription`, such as one
///   filled by `kjarni_transcriber_transcribe_file`. Its `segments` must point to
///   `len` readable segments (null when `len` is 0), and every non-null string
///   must be nul-terminated UTF-8.
/// - `out` must be a valid, writable pointer. On success it receives a string
///   the caller frees with `kjarni_string_free`; on failure it is set to null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcription_srt(
    transcription: *const KjarniTranscription,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    unsafe {
        format_transcription(
            "kjarni_transcription_srt",
            transcription,
            out,
            TranscriptionResult::to_srt,
        )
    }
}

/// Format a whole transcription as WebVTT (`.vtt`) subtitle text.
///
/// Uses its segments, as `kjarni_transcription_to_vtt` does, and puts the
/// `name` of a speaker's entry in `voices` in its voice span, `<v Host>`. A transcription
/// with no segments but some text becomes one cue from 0 to `duration_secs`
/// (0 when the duration is negative or not finite); one with no text gives
/// just the `WEBVTT` header.
///
/// # Safety
///
/// - `transcription` must point to a valid `KjarniTranscription`, such as one
///   filled by `kjarni_transcriber_transcribe_file`. Its `segments` must point to
///   `len` readable segments (null when `len` is 0), and every non-null string
///   must be nul-terminated UTF-8.
/// - `out` must be a valid, writable pointer. On success it receives a string
///   the caller frees with `kjarni_string_free`; on failure it is set to null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcription_vtt(
    transcription: *const KjarniTranscription,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    unsafe {
        format_transcription(
            "kjarni_transcription_vtt",
            transcription,
            out,
            TranscriptionResult::to_vtt,
        )
    }
}

/// Format transcription segments as SubRip (`.srt`) subtitle text.
///
/// A segment whose `speaker` is 0 or more has its cues labelled `Speaker 1: `,
/// numbered from 1.
///
/// Long segments are wrapped on word boundaries at 42 characters per line and at
/// most 2 lines per cue, with timestamps distributed proportionally.
///
/// # Safety
///
/// - `segments` must point to `len` readable `KjarniTranscriptionSegment`
///   values (it may be null when `len` is 0). Each non-null `text` pointer must
///   be nul-terminated UTF-8.
/// - `out` must be a valid, writable pointer. On success it receives a string
///   the caller frees with `kjarni_string_free`; on failure it is set to null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcription_to_srt(
    segments: *const KjarniTranscriptionSegment,
    len: usize,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    unsafe {
        format_subtitles(
            "kjarni_transcription_to_srt",
            segments,
            len,
            out,
            segments_to_srt,
        )
    }
}

/// Format transcription segments as WebVTT (`.vtt`) subtitle text.
///
/// A segment whose `speaker` is 0 or more has its cues labelled `<v Speaker 1>`,
/// numbered from 1.
///
/// Always begins with the `WEBVTT` header. Long segments are wrapped on word
/// boundaries at 42 characters per line and at most 2 lines per cue, with
/// timestamps distributed proportionally.
///
/// # Safety
///
/// - `segments` must point to `len` readable `KjarniTranscriptionSegment`
///   values (it may be null when `len` is 0). Each non-null `text` pointer must
///   be nul-terminated UTF-8.
/// - `out` must be a valid, writable pointer. On success it receives a string
///   the caller frees with `kjarni_string_free`; on failure it is set to null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcription_to_vtt(
    segments: *const KjarniTranscriptionSegment,
    len: usize,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    unsafe {
        format_subtitles(
            "kjarni_transcription_to_vtt",
            segments,
            len,
            out,
            segments_to_vtt,
        )
    }
}

/// Where a transcription is, as its progress callback is told.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KjarniTranscriptionStage {
    /// Reading and resampling the file.
    LoadingAudio = 0,
    /// Encoding 30-second window `current` of `total`.
    Encoding = 1,
    /// Decoding from window `current`, of `total`; most of the time goes here.
    Decoding = 2,
    /// Joining the windows' text.
    Stitching = 3,
    /// Finding who speaks: chunk `current` of `total`.
    Diarizing = 4,
}

/// Receives how far a transcription has got: its `stage`, a
/// `KjarniTranscriptionStage`; the items of that stage done, counted from 0;
/// the items in it, 0 when not known; and the caller's `user_data`.
pub type KjarniTranscriptionProgressFn = Option<
    extern "C" fn(
        stage: KjarniTranscriptionStage,
        current: usize,
        total: usize,
        user_data: *mut c_void,
    ),
>;

/// A caller's `user_data`, passed back to its callback on the calling thread.
#[derive(Clone, Copy)]
struct UserData(*mut c_void);
// SAFETY: the C API documents that the callback is called with it on the
// calling thread, for the length of the call; it is not used after.
unsafe impl Send for UserData {}
unsafe impl Sync for UserData {}

/// The progress callback and cancel flag of one call.
///
/// # Safety
///
/// `cancel_token` must be null or a live token, and `progress` callable with
/// `user_data`, for the length of the call.
unsafe fn control(
    progress: KjarniTranscriptionProgressFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
) -> TranscribeControl {
    let user_data = UserData(user_data);
    TranscribeControl {
        on_progress: progress.map(|callback| {
            Arc::new(move |p: &TranscriptionProgress, _: Option<&str>| {
                let stage = match p.stage {
                    TranscriptionStage::LoadingAudio => KjarniTranscriptionStage::LoadingAudio,
                    TranscriptionStage::Encoding => KjarniTranscriptionStage::Encoding,
                    TranscriptionStage::Decoding => KjarniTranscriptionStage::Decoding,
                    TranscriptionStage::Stitching => KjarniTranscriptionStage::Stitching,
                    TranscriptionStage::Diarizing => KjarniTranscriptionStage::Diarizing,
                };
                let user_data = user_data;
                callback(stage, p.current, p.total.unwrap_or(0), user_data.0);
            }) as Arc<dyn Fn(&TranscriptionProgress, Option<&str>) + Send + Sync>
        }),
        cancel: unsafe { cancel_token.as_ref() }.map(|t| t.inner.clone()),
    }
}

pub(crate) fn error_code(e: &TranscriberError) -> KjarniErrorCode {
    match e {
        TranscriberError::ModelLoadFailed(_) => KjarniErrorCode::LoadFailed,
        TranscriberError::InvalidAudioPath(_)
        | TranscriberError::UnsupportedFormat(_)
        | TranscriberError::InvalidConfig(_) => KjarniErrorCode::InvalidConfig,
        TranscriberError::AudioLoadFailed(_) | TranscriberError::TranscriptionFailed(_) => {
            KjarniErrorCode::InferenceFailed
        }
        TranscriberError::GpuUnavailable => KjarniErrorCode::GpuUnavailable,
        TranscriberError::Cancelled => KjarniErrorCode::Cancelled,
    }
}

/// Create a new Transcriber. Downloads the model on first use.
///
/// # Safety
///
/// - `config` must be null (defaults) or point to a valid config whose strings
///   are null or nul-terminated.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcriber_new(
    config: *const KjarniTranscriberConfig,
    out: *mut *mut KjarniTranscriber,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_transcriber_new",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }
                let default_config = kjarni_transcriber_config_default();
                let config = if config.is_null() {
                    &default_config
                } else {
                    &*config
                };
                let model = match opt_str(config.model_name) {
                    Ok(m) => m.unwrap_or("whisper-small"),
                    Err(e) => return e,
                };
                let language = match opt_str(config.language) {
                    Ok(l) => l,
                    Err(e) => return e,
                };
                let model_path = match opt_str(config.model_path) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let prompt = match opt_str(config.prompt) {
                    Ok(p) => p,
                    Err(e) => return e,
                };

                let mut builder = Transcriber::builder(model).timestamps(true);
                if let Some(path) = model_path {
                    builder = builder.model_path(path);
                }
                builder = match config.device {
                    KjarniDevice::Gpu => builder.gpu(),
                    KjarniDevice::Cpu => builder.cpu(),
                };
                if let Some(lang) = language {
                    builder = builder.language(lang);
                }
                if config.translate != 0 {
                    builder = builder.translate();
                }
                if config.quiet != 0 {
                    builder = builder.quiet();
                }
                builder = builder
                    .word_timestamps(config.word_timestamps != 0)
                    .speakers(config.speakers != 0);
                if let Some(prompt) = prompt {
                    builder = builder.prompt(prompt);
                }
                if config.max_speakers > 0 {
                    builder = builder.max_speakers(config.max_speakers as usize);
                }
                if config.num_speakers > 0 {
                    builder = builder.num_speakers(config.num_speakers as usize);
                }
                match known_voices(config) {
                    Ok(voices) if !voices.is_empty() => builder = builder.known_voices(voices),
                    Ok(_) => {}
                    Err(e) => return e,
                }

                match get_runtime().block_on(builder.build()) {
                    Ok(inner) => {
                        *out = Box::into_raw(Box::new(KjarniTranscriber { inner }));
                        KjarniErrorCode::Ok
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        error_code(&e)
                    }
                }
            }
        },
    )
}

/// Free a Transcriber.
///
/// # Safety
///
/// - `transcriber` must be null, or a handle from `kjarni_transcriber_new` not
///   already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcriber_free(transcriber: *mut KjarniTranscriber) {
    crate::panic::guard("kjarni_transcriber_free", (), || unsafe {
        if !transcriber.is_null() {
            let _ = Box::from_raw(transcriber);
        }
    })
}

/// Transcribe an audio file (wav, mp3, flac, ogg, oga, opus, m4a, mp4, m4b, mov, aac, webm, weba, mkv or mka).
///
/// # Safety
///
/// - `transcriber` must be a live handle; `path` a nul-terminated string.
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure; free it with `kjarni_transcription_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcriber_transcribe_file(
    transcriber: *const KjarniTranscriber,
    path: *const c_char,
    out: *mut KjarniTranscription,
) -> KjarniErrorCode {
    unsafe {
        kjarni_transcriber_transcribe_file_with(
            transcriber,
            path,
            None,
            ptr::null_mut(),
            ptr::null(),
            out,
        )
    }
}

/// [`kjarni_transcriber_transcribe_file`], reporting progress to `progress`
/// and stopped by `cancel_token`.
///
/// `progress` is called on the calling thread, with `user_data`, as the work
/// advances; it may be null. Once `cancel_token` is cancelled, from any
/// thread, the call returns `KJARNI_ERROR_CANCELLED`: within a token while
/// Whisper decodes, and at the next chunk otherwise. It may be null.
///
/// # Safety
///
/// - As for `kjarni_transcriber_transcribe_file`.
/// - `progress`, if not null, must be safe to call with `user_data` for the
///   length of the call.
/// - `cancel_token` must be null, or a live handle from
///   `kjarni_cancel_token_new` that is not freed during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcriber_transcribe_file_with(
    transcriber: *const KjarniTranscriber,
    path: *const c_char,
    progress: KjarniTranscriptionProgressFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
    out: *mut KjarniTranscription,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_transcriber_transcribe_file_with",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            let control = &unsafe { control(progress, user_data, cancel_token) };
            unsafe {
                if transcriber.is_null() || path.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }
                *out = KjarniTranscription::empty();
                let path = match CStr::from_ptr(path).to_str() {
                    Ok(p) => p,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };
                match (*transcriber).inner.transcribe_file_with(path, control) {
                    Ok(result) => {
                        *out = KjarniTranscription::from_result(result);
                        KjarniErrorCode::Ok
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        error_code(&e)
                    }
                }
            }
        },
    )
}

/// Transcribe raw mono PCM samples in -1..1 at any sample rate; they are
/// resampled to 16 kHz.
///
/// # Safety
///
/// - `transcriber` must be a live handle.
/// - `samples` must point to `len` readable floats (it may be null when `len` is 0).
/// - `out` must be a valid, writable pointer; free it with
///   `kjarni_transcription_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_transcriber_transcribe_pcm(
    transcriber: *const KjarniTranscriber,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniTranscription,
) -> KjarniErrorCode {
    unsafe {
        kjarni_transcriber_transcribe_pcm_with(
            transcriber,
            samples,
            len,
            sample_rate,
            None,
            ptr::null_mut(),
            ptr::null(),
            out,
        )
    }
}

/// [`kjarni_transcriber_transcribe_pcm`], reporting progress and stopped as
/// [`kjarni_transcriber_transcribe_file_with`] is.
///
/// # Safety
///
/// - As for `kjarni_transcriber_transcribe_pcm`.
/// - `progress`, `user_data` and `cancel_token` as for
///   `kjarni_transcriber_transcribe_file_with`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kjarni_transcriber_transcribe_pcm_with(
    transcriber: *const KjarniTranscriber,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    progress: KjarniTranscriptionProgressFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
    out: *mut KjarniTranscription,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_transcriber_transcribe_pcm_with",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            let control = &unsafe { control(progress, user_data, cancel_token) };
            unsafe {
                if transcriber.is_null() || out.is_null() || (samples.is_null() && len > 0) {
                    return KjarniErrorCode::NullPointer;
                }
                *out = KjarniTranscription::empty();
                if sample_rate == 0 {
                    set_last_error("sample_rate must be greater than zero".to_string());
                    return KjarniErrorCode::InvalidConfig;
                }
                let samples: &[f32] = if len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(samples, len)
                };
                match (*transcriber)
                    .inner
                    .transcribe_audio_with(samples, sample_rate, control)
                {
                    Ok(result) => {
                        *out = KjarniTranscription::from_result(result);
                        KjarniErrorCode::Ok
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        error_code(&e)
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder whose config.json says it holds a `model_type` model.
    fn folder_of(model_type: &str) -> (tempfile::TempDir, std::ffi::CString) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type": "{model_type}"}}"#),
        )
        .unwrap();
        let path = std::ffi::CString::new(dir.path().to_str().unwrap()).unwrap();
        (dir, path)
    }

    #[test]
    fn a_folder_of_another_family_is_invalid_config() {
        let (_dir, path) = folder_of("bart");
        unsafe {
            let mut config = kjarni_transcriber_config_default();
            config.model_path = path.as_ptr();
            config.quiet = 1;
            let mut t = ptr::null_mut();
            assert_eq!(
                kjarni_transcriber_new(&config, &mut t),
                KjarniErrorCode::InvalidConfig
            );
            assert!(t.is_null());
        }
    }

    #[test]
    fn defaults_detect_the_language() {
        let c = kjarni_transcriber_config_default();
        assert!(c.model_name.is_null() && c.language.is_null());
        assert_eq!((c.translate, c.quiet), (0, 0));
    }

    #[test]
    fn null_arguments_are_errors_not_crashes() {
        unsafe {
            assert_eq!(
                kjarni_transcriber_new(ptr::null(), ptr::null_mut()),
                KjarniErrorCode::NullPointer
            );
            let mut out = KjarniTranscription::empty();
            assert_eq!(
                kjarni_transcriber_transcribe_file(ptr::null(), ptr::null(), &mut out),
                KjarniErrorCode::NullPointer
            );
            assert_eq!(
                kjarni_transcriber_transcribe_pcm(ptr::null(), ptr::null(), 0, 16000, &mut out),
                KjarniErrorCode::NullPointer
            );
            kjarni_transcriber_free(ptr::null_mut());
            kjarni_transcription_free(KjarniTranscription::empty());
        }
    }

    /// Every string in a result is freed exactly once, including segments.
    #[test]
    fn a_transcription_round_trips_through_its_free() {
        let result = TranscriptionResult {
            text: "Hello there.".into(),
            segments: vec![
                kjarni::transcriber::TranscriptionSegment {
                    start: 0.0,
                    end: 1.5,
                    text: "Hello".into(),
                    ..Default::default()
                },
                kjarni::transcriber::TranscriptionSegment {
                    start: 1.5,
                    end: 2.0,
                    text: "the\0re.".into(),
                    ..Default::default()
                },
            ],
            language: "en".into(),
            duration_secs: 2.0,
            voices: Vec::new(),
        };
        let c = KjarniTranscription::from_result(result);
        unsafe {
            assert_eq!(CStr::from_ptr(c.text).to_str().unwrap(), "Hello there.");
            assert_eq!(CStr::from_ptr(c.language).to_str().unwrap(), "en");
            assert_eq!(c.len, 2);
            let second = &*c.segments.add(1);
            assert_eq!(second.start, 1.5);
            assert_eq!(CStr::from_ptr(second.text).to_str().unwrap(), "there.");
            kjarni_transcription_free(c);
        }
    }

    /// The real model, when it is cached: a second of silence transcribes without
    /// error and reports its duration.
    #[test]
    #[ignore = "downloads whisper-small"]
    fn transcribes_pcm_with_whisper_small() {
        crate::test_models::ensure("whisper-small", false);
        unsafe {
            let mut config = kjarni_transcriber_config_default();
            config.quiet = 1;
            config.language = c"en".as_ptr();
            let mut t = ptr::null_mut();
            assert_eq!(kjarni_transcriber_new(&config, &mut t), KjarniErrorCode::Ok);
            let silence = vec![0.0f32; 16000];
            let mut out = KjarniTranscription::empty();
            let code = kjarni_transcriber_transcribe_pcm(
                t,
                silence.as_ptr(),
                silence.len(),
                16000,
                &mut out,
            );
            assert_eq!(code, KjarniErrorCode::Ok);
            assert!((out.duration_secs - 1.0).abs() < 0.01);
            assert_eq!(CStr::from_ptr(out.language).to_str().unwrap(), "en");
            kjarni_transcription_free(out);
            kjarni_transcriber_free(t);
        }
    }

    /// A call reports its stages to the callback, with its user data, and a
    /// cancelled token stops it with `KJARNI_ERROR_CANCELLED`.
    #[test]
    #[ignore = "downloads whisper-small"]
    fn a_call_reports_progress_and_stops_when_cancelled() {
        crate::test_models::ensure("whisper-small", false);
        extern "C" fn record(
            stage: KjarniTranscriptionStage,
            _current: usize,
            _total: usize,
            user_data: *mut c_void,
        ) {
            let seen = unsafe { &mut *(user_data as *mut Vec<KjarniTranscriptionStage>) };
            seen.push(stage);
        }
        unsafe {
            let mut config = kjarni_transcriber_config_default();
            config.quiet = 1;
            config.language = c"en".as_ptr();
            let mut t = ptr::null_mut();
            assert_eq!(kjarni_transcriber_new(&config, &mut t), KjarniErrorCode::Ok);
            let speech = vec![0.0f32; 16000];
            let mut seen: Vec<KjarniTranscriptionStage> = Vec::new();
            let token = crate::callback::kjarni_cancel_token_new();
            let mut out = KjarniTranscription::empty();
            let code = kjarni_transcriber_transcribe_pcm_with(
                t,
                speech.as_ptr(),
                speech.len(),
                16000,
                Some(record),
                &mut seen as *mut _ as *mut c_void,
                token,
                &mut out,
            );
            assert_eq!(code, KjarniErrorCode::Ok);
            kjarni_transcription_free(out);
            assert!(
                seen.contains(&KjarniTranscriptionStage::Encoding),
                "{seen:?}"
            );
            assert!(
                seen.contains(&KjarniTranscriptionStage::Decoding),
                "{seen:?}"
            );
            assert_eq!(seen.last(), Some(&KjarniTranscriptionStage::Stitching));

            crate::callback::kjarni_cancel_token_cancel(token);
            let mut out = KjarniTranscription::empty();
            let code = kjarni_transcriber_transcribe_pcm_with(
                t,
                speech.as_ptr(),
                speech.len(),
                16000,
                None,
                ptr::null_mut(),
                token,
                &mut out,
            );
            assert_eq!(code, KjarniErrorCode::Cancelled);
            assert!(out.segments.is_null() && out.words.is_null());
            kjarni_transcription_free(out);
            crate::callback::kjarni_cancel_token_free(token);
            kjarni_transcriber_free(t);
        }
    }

    #[test]
    fn subtitle_null_and_empty_inputs_behave_as_documented() {
        unsafe {
            assert_eq!(
                kjarni_transcription_to_srt(ptr::null(), 0, ptr::null_mut()),
                KjarniErrorCode::NullPointer
            );
            assert_eq!(
                kjarni_transcription_to_vtt(ptr::null(), 0, ptr::null_mut()),
                KjarniErrorCode::NullPointer
            );

            let mut out = ptr::dangling_mut::<c_char>();
            assert_eq!(
                kjarni_transcription_to_srt(ptr::null(), 1, &mut out),
                KjarniErrorCode::NullPointer
            );
            assert!(out.is_null());

            out = ptr::dangling_mut::<c_char>();
            assert_eq!(
                kjarni_transcription_to_vtt(ptr::null(), 1, &mut out),
                KjarniErrorCode::NullPointer
            );
            assert!(out.is_null());

            assert_eq!(
                kjarni_transcription_to_srt(ptr::null(), 0, &mut out),
                KjarniErrorCode::Ok
            );
            assert_eq!(CStr::from_ptr(out).to_str().unwrap(), "");
            crate::kjarni_string_free(out);

            assert_eq!(
                kjarni_transcription_to_vtt(ptr::null(), 0, &mut out),
                KjarniErrorCode::Ok
            );
            assert_eq!(CStr::from_ptr(out).to_str().unwrap(), "WEBVTT\n\n");
            crate::kjarni_string_free(out);
        }
    }

    /// The sizes the C#, Go and Python bindings mirror by hand, and test the
    /// same numbers against.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn struct_sizes_match_the_bindings() {
        use std::mem::size_of;
        assert_eq!(size_of::<KjarniTranscriptionSegment>(), 24);
        assert_eq!(size_of::<KjarniTranscriptionWord>(), 32);
        assert_eq!(size_of::<KjarniTranscription>(), 72);
        assert_eq!(size_of::<KjarniTranscriberConfig>(), 88);
        assert_eq!(size_of::<KjarniSpeakerVoice>(), 784);
        // num_speakers sits in what was padding after max_speakers.
        assert_eq!(
            std::mem::offset_of!(KjarniTranscriberConfig, num_speakers),
            60
        );
    }

    #[test]
    fn subtitle_cues_name_a_segment_s_speaker() {
        let text = CString::new("Ask not.").unwrap();
        let segs = [KjarniTranscriptionSegment {
            start: 0.0,
            end: 1.5,
            text: text.as_ptr() as *mut c_char,
            speaker: 1,
        }];
        unsafe {
            let mut srt = ptr::null_mut();
            assert_eq!(
                kjarni_transcription_to_srt(segs.as_ptr(), segs.len(), &mut srt),
                KjarniErrorCode::Ok
            );
            assert_eq!(
                CStr::from_ptr(srt).to_str().unwrap(),
                "1\n00:00:00,000 --> 00:00:01,500\nSpeaker 2: Ask not.\n\n"
            );
            crate::kjarni_string_free(srt);
        }
    }

    #[test]
    fn known_voices_are_read_from_the_config() {
        let anna = CString::new("Anna").unwrap();
        let bjorn = CString::new("Björn").unwrap();
        let names = [anna.as_ptr(), bjorn.as_ptr()];
        let numbers: Vec<f32> = (0..2 * KJARNI_VOICE_EMBEDDING_DIM)
            .map(|i| i as f32)
            .collect();
        let mut config = kjarni_transcriber_config_default();
        assert!(unsafe { known_voices(&config) }.unwrap().is_empty());
        config.known_voices_len = 2;
        assert_eq!(
            unsafe { known_voices(&config) }.err(),
            Some(KjarniErrorCode::NullPointer)
        );
        config.known_voice_names = names.as_ptr();
        config.known_voice_embeddings = numbers.as_ptr();
        let voices = unsafe { known_voices(&config) }.unwrap();
        assert_eq!(voices[1].name, "Björn");
        assert_eq!(voices[1].embedding[0], 192.0);
        assert_eq!(voices[1].embedding.len(), KJARNI_VOICE_EMBEDDING_DIM);
    }

    #[test]
    fn a_transcript_carries_its_words_and_speakers() {
        use kjarni::transcriber::TranscriptionWord;
        let word = |text: &str, start: f32, speaker: usize| TranscriptionWord {
            text: text.into(),
            start,
            end: start + 0.5,
            speaker: Some(speaker),
            probability: None,
        };
        let result = TranscriptionResult {
            text: " Ask not. Four score.".into(),
            segments: vec![
                TranscriptionSegment {
                    start: 0.0,
                    end: 1.0,
                    text: " Ask not.".into(),
                    words: vec![word(" Ask", 0.0, 0), word(" not.", 0.5, 0)],
                    speaker: Some(0),
                },
                TranscriptionSegment {
                    start: 1.0,
                    end: 2.0,
                    text: " Four score.".into(),
                    words: vec![word(" Four", 1.0, 1), word(" score.", 1.5, 1)],
                    speaker: Some(1),
                },
                TranscriptionSegment {
                    start: 2.0,
                    end: 3.0,
                    text: " Hm.".into(),
                    ..Default::default()
                },
            ],
            language: "en".into(),
            duration_secs: 3.0,
            voices: vec![
                kjarni::transcriber::SpeakerVoice {
                    speaker: 0,
                    embedding: (0..192).map(|i| i as f32).collect(),
                    speech_secs: 12.5,
                    name: Some("Anna".into()),
                },
                kjarni::transcriber::SpeakerVoice {
                    speaker: 1,
                    embedding: vec![1.0; 192],
                    speech_secs: 3.0,
                    name: None,
                },
            ],
        };
        let t = KjarniTranscription::from_result(result);
        unsafe {
            let voices = std::slice::from_raw_parts(t.voices, t.voices_len);
            assert_eq!(voices.len(), 2);
            assert_eq!((voices[0].speaker, voices[0].speech_secs), (0, 12.5));
            assert_eq!(CStr::from_ptr(voices[0].name).to_str().unwrap(), "Anna");
            assert_eq!(voices[0].embedding[191], 191.0);
            assert!(voices[1].name.is_null());
            let same = kjarni_voice_similarity(
                voices[1].embedding.as_ptr(),
                voices[1].embedding.as_ptr(),
                KJARNI_VOICE_EMBEDDING_DIM,
            );
            assert!((same - 1.0).abs() < 1e-6);
            assert_eq!(
                kjarni_voice_similarity(ptr::null(), voices[1].embedding.as_ptr(), 192),
                0.0
            );
            let segments = std::slice::from_raw_parts(t.segments, t.len);
            let speakers: Vec<i32> = segments.iter().map(|s| s.speaker).collect();
            assert_eq!(speakers, [0, 1, -1]);
            let words = std::slice::from_raw_parts(t.words, t.words_len);
            let got: Vec<(&str, f32, i32, usize)> = words
                .iter()
                .map(|w| {
                    let text = CStr::from_ptr(w.text).to_str().unwrap();
                    (text, w.start, w.speaker, w.segment)
                })
                .collect();
            assert_eq!(
                got,
                [
                    (" Ask", 0.0, 0, 0),
                    (" not.", 0.5, 0, 0),
                    (" Four", 1.0, 1, 1),
                    (" score.", 1.5, 1, 1),
                ]
            );
            kjarni_transcription_free(t);
        }
        // Without words, the array is null.
        let t = KjarniTranscription::from_result(TranscriptionResult {
            text: " Hi.".into(),
            segments: vec![TranscriptionSegment {
                text: " Hi.".into(),
                ..Default::default()
            }],
            language: "en".into(),
            duration_secs: 1.0,
            voices: Vec::new(),
        });
        assert!(t.words.is_null());
        assert_eq!(t.words_len, 0);
        unsafe { kjarni_transcription_free(t) };
    }

    #[test]
    fn subtitle_c_api_formats_segments_and_rejects_invalid_utf8() {
        let first = CString::new("From A --> B").unwrap();
        let third = CString::new("Þórður sagði halló við alla í Reykjavík í dag.").unwrap();
        let segs = [
            KjarniTranscriptionSegment {
                start: 0.0,
                end: 1.5,
                text: first.as_ptr() as *mut c_char,
                speaker: -1,
            },
            KjarniTranscriptionSegment {
                start: 1.5,
                end: 2.0,
                text: ptr::null_mut(),
                speaker: -1,
            },
            KjarniTranscriptionSegment {
                start: 2.0,
                end: 5.0,
                text: third.as_ptr() as *mut c_char,
                speaker: -1,
            },
        ];

        unsafe {
            let mut srt = ptr::null_mut();
            assert_eq!(
                kjarni_transcription_to_srt(segs.as_ptr(), segs.len(), &mut srt),
                KjarniErrorCode::Ok
            );
            assert_eq!(
                CStr::from_ptr(srt).to_str().unwrap(),
                "1\n00:00:00,000 --> 00:00:01,500\nFrom A --> B\n\n\
                 2\n00:00:02,000 --> 00:00:05,000\n\
                 Þórður sagði halló við alla í Reykjavík í\ndag.\n\n"
            );
            crate::kjarni_string_free(srt);

            let mut vtt = ptr::null_mut();
            assert_eq!(
                kjarni_transcription_to_vtt(segs.as_ptr(), segs.len(), &mut vtt),
                KjarniErrorCode::Ok
            );
            assert_eq!(
                CStr::from_ptr(vtt).to_str().unwrap(),
                "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nFrom A -- > B\n\n\
                 00:00:02.000 --> 00:00:05.000\n\
                 Þórður sagði halló við alla í Reykjavík í\ndag.\n\n"
            );
            crate::kjarni_string_free(vtt);

            let bad_utf8: [u8; 2] = [0xff, 0x00];
            let bad_seg = [KjarniTranscriptionSegment {
                start: 0.0,
                end: 1.0,
                text: bad_utf8.as_ptr() as *mut c_char,
                speaker: -1,
            }];
            let mut err_out = ptr::dangling_mut::<c_char>();
            assert_eq!(
                kjarni_transcription_to_srt(bad_seg.as_ptr(), bad_seg.len(), &mut err_out),
                KjarniErrorCode::InvalidUtf8
            );
            assert!(err_out.is_null());
        }
    }

    /// Formats a hand-built transcription with the whole-result functions.
    fn whole(text: Option<&str>, duration: f32, segments: &[(f32, f32, &str)]) -> (String, String) {
        let text = text.map(|t| CString::new(t).unwrap());
        let seg_texts: Vec<CString> = segments
            .iter()
            .map(|(_, _, t)| CString::new(*t).unwrap())
            .collect();
        let mut segs: Vec<KjarniTranscriptionSegment> = segments
            .iter()
            .zip(&seg_texts)
            .map(|((start, end, _), t)| KjarniTranscriptionSegment {
                start: *start,
                end: *end,
                text: t.as_ptr() as *mut c_char,
                speaker: -1,
            })
            .collect();
        let t = KjarniTranscription {
            text: text
                .as_ref()
                .map_or(ptr::null_mut(), |t| t.as_ptr() as *mut c_char),
            language: ptr::null_mut(),
            duration_secs: duration,
            segments: if segs.is_empty() {
                ptr::null_mut()
            } else {
                segs.as_mut_ptr()
            },
            len: segs.len(),
            words: ptr::null_mut(),
            words_len: 0,
            voices: ptr::null_mut(),
            voices_len: 0,
        };
        unsafe {
            let mut srt = ptr::null_mut();
            let mut vtt = ptr::null_mut();
            assert_eq!(kjarni_transcription_srt(&t, &mut srt), KjarniErrorCode::Ok);
            assert_eq!(kjarni_transcription_vtt(&t, &mut vtt), KjarniErrorCode::Ok);
            let out = (
                CStr::from_ptr(srt).to_str().unwrap().to_string(),
                CStr::from_ptr(vtt).to_str().unwrap().to_string(),
            );
            crate::kjarni_string_free(srt);
            crate::kjarni_string_free(vtt);
            out
        }
    }

    #[test]
    fn a_transcription_without_segments_is_one_cue_over_its_duration() {
        let (srt, vtt) = whole(Some("Hello there."), 3.5, &[]);
        assert_eq!(srt, "1\n00:00:00,000 --> 00:00:03,500\nHello there.\n\n");
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:00.000 --> 00:00:03.500\nHello there.\n\n"
        );

        for bad in [f32::NAN, f32::INFINITY, -2.0] {
            let (srt, vtt) = whole(Some("Hi."), bad, &[]);
            assert_eq!(srt, "1\n00:00:00,000 --> 00:00:00,000\nHi.\n\n", "{bad}");
            assert_eq!(
                vtt, "WEBVTT\n\n00:00:00.000 --> 00:00:00.000\nHi.\n\n",
                "{bad}"
            );
        }

        for empty in [None, Some(""), Some("  ")] {
            assert_eq!(
                whole(empty, 3.5, &[]),
                (String::new(), "WEBVTT\n\n".to_string())
            );
        }
    }

    #[test]
    fn a_transcription_names_speakers_from_its_voices() {
        let texts = [
            CString::new("Ask not.").unwrap(),
            CString::new("Four score.").unwrap(),
        ];
        let mut segs: Vec<KjarniTranscriptionSegment> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| KjarniTranscriptionSegment {
                start: i as f32,
                end: i as f32 + 1.0,
                text: t.as_ptr() as *mut c_char,
                speaker: i as i32,
            })
            .collect();
        let host = CString::new("Host").unwrap();
        let mut voices = [
            KjarniSpeakerVoice {
                speaker: 0,
                speech_secs: 1.0,
                name: host.as_ptr() as *mut c_char,
                embedding: [0.0; KJARNI_VOICE_EMBEDDING_DIM],
            },
            KjarniSpeakerVoice {
                speaker: 1,
                speech_secs: 1.0,
                name: ptr::null_mut(),
                embedding: [0.0; KJARNI_VOICE_EMBEDDING_DIM],
            },
        ];
        let mut t = KjarniTranscription {
            text: ptr::null_mut(),
            language: ptr::null_mut(),
            duration_secs: 2.0,
            segments: segs.as_mut_ptr(),
            len: segs.len(),
            words: ptr::null_mut(),
            words_len: 0,
            voices: voices.as_mut_ptr(),
            voices_len: voices.len(),
        };
        let format = |t: &KjarniTranscription| unsafe {
            let mut srt = ptr::null_mut();
            let mut vtt = ptr::null_mut();
            assert_eq!(kjarni_transcription_srt(t, &mut srt), KjarniErrorCode::Ok);
            assert_eq!(kjarni_transcription_vtt(t, &mut vtt), KjarniErrorCode::Ok);
            let out = (
                CStr::from_ptr(srt).to_str().unwrap().to_string(),
                CStr::from_ptr(vtt).to_str().unwrap().to_string(),
            );
            crate::kjarni_string_free(srt);
            crate::kjarni_string_free(vtt);
            out
        };
        let (srt, vtt) = format(&t);
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:01,000\nHost: Ask not.\n\n\
             2\n00:00:01,000 --> 00:00:02,000\nSpeaker 2: Four score.\n\n"
        );
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v Host>Ask not.\n\n\
             00:00:01.000 --> 00:00:02.000\n<v Speaker 2>Four score.\n\n"
        );

        // Without voices, as a binding that leaves them out passes it.
        t.voices = ptr::null_mut();
        t.voices_len = 0;
        assert!(format(&t).0.contains("Speaker 1: Ask not."));
        // A null pointer with a length reads as no voices too.
        t.voices_len = 2;
        assert!(format(&t).0.contains("Speaker 1: Ask not."));
    }

    #[test]
    fn a_transcription_with_segments_uses_them_not_its_text() {
        let segments = [(0.0, 1.0, "One."), (1.0, 2.25, "Two.")];
        let (srt, vtt) = whole(Some("ignored"), 9.0, &segments);
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:01,000\nOne.\n\n2\n00:00:01,000 --> 00:00:02,250\nTwo.\n\n"
        );
        assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nOne.\n\n"));
        assert!(!srt.contains("ignored") && !vtt.contains("ignored"));
    }

    #[test]
    fn whole_transcription_formatting_refuses_null_arguments() {
        unsafe {
            let mut out: *mut c_char = ptr::dangling_mut();
            assert_eq!(
                kjarni_transcription_srt(ptr::null(), &mut out),
                KjarniErrorCode::NullPointer
            );
            assert!(out.is_null());
            assert_eq!(
                kjarni_transcription_vtt(ptr::null(), &mut out),
                KjarniErrorCode::NullPointer
            );
            let t = KjarniTranscription::empty();
            assert_eq!(
                kjarni_transcription_srt(&t, ptr::null_mut()),
                KjarniErrorCode::NullPointer
            );
            let broken = KjarniTranscription {
                len: 2,
                ..KjarniTranscription::empty()
            };
            assert_eq!(
                kjarni_transcription_vtt(&broken, &mut out),
                KjarniErrorCode::NullPointer
            );
        }
    }
}
