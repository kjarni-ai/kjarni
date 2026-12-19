//! When anyone speaks (Silero VAD) over the C ABI.
//!
//! A detector handle owns the loaded model (1.2 MB). A recording comes back as
//! speech segments in seconds; a stream gives a probability of speech for
//! every 32 ms of audio pushed into it.

use crate::error::set_last_error;
use crate::transcriber::error_code;
use crate::{KjarniErrorCode, KjarniFloatArray, get_runtime};
use kjarni::transcriber::TranscriberError;
use kjarni::vad::{SpeechDetection, VoiceDetector, VoiceStream};
use std::ffi::{CStr, c_char};
use std::ptr;

/// Configuration for a voice detector. Start from
/// [`kjarni_vad_config_default`]: its values are Silero's own.
#[repr(C)]
pub struct KjarniVadConfig {
    /// Speech starts where the probability reaches this, from 0 to 1.
    pub threshold: f32,
    /// Speech shorter than this many milliseconds is dropped.
    pub min_speech_ms: u32,
    /// Speech ends only after this many milliseconds of silence.
    pub min_silence_ms: u32,
    /// Milliseconds added before and after each segment, without overlapping
    /// the next.
    pub speech_pad_ms: u32,
    /// Longer speech is split, at its longest pause when it has one. 0 for no
    /// limit.
    pub max_speech_secs: f32,
    /// Non-zero suppresses download progress.
    pub quiet: i32,
}

/// The default configuration: threshold 0.5, 250 ms minimum speech, 100 ms
/// minimum silence, 30 ms padding, no length limit.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_vad_config_default() -> KjarniVadConfig {
    KjarniVadConfig {
        threshold: 0.5,
        min_speech_ms: 250,
        min_silence_ms: 100,
        speech_pad_ms: 30,
        max_speech_secs: 0.0,
        quiet: 0,
    }
}

/// One stretch of speech, in seconds from the start of the recording.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KjarniSpeechSegment {
    pub start: f32,
    pub end: f32,
}

/// When anyone speaks. Free with [`kjarni_speech_detection_free`].
#[repr(C)]
pub struct KjarniSpeechDetection {
    /// In order, not overlapping.
    pub segments: *mut KjarniSpeechSegment,
    pub len: usize,
    /// The recording's length in seconds.
    pub duration_secs: f32,
}

impl KjarniSpeechDetection {
    fn empty() -> Self {
        Self {
            segments: ptr::null_mut(),
            len: 0,
            duration_secs: 0.0,
        }
    }

    fn from_result(d: SpeechDetection) -> Self {
        let segments: Box<[KjarniSpeechSegment]> = d
            .segments
            .iter()
            .map(|s| KjarniSpeechSegment {
                start: s.start,
                end: s.end,
            })
            .collect();
        let len = segments.len();
        Self {
            segments: if len == 0 {
                ptr::null_mut()
            } else {
                Box::into_raw(segments) as *mut KjarniSpeechSegment
            },
            len,
            duration_secs: d.duration_secs,
        }
    }
}

/// Opaque handle to a voice detector.
pub struct KjarniVad {
    inner: VoiceDetector,
}

/// Opaque handle to a voice detection stream.
pub struct KjarniVadStream {
    inner: VoiceStream,
}

fn fail(e: TranscriberError) -> KjarniErrorCode {
    set_last_error(e.to_string());
    error_code(&e)
}

/// Create a voice detector. Downloads Silero VAD (1.2 MB) on first use.
///
/// # Safety
///
/// - `config` must be null (defaults) or point to a valid config.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_new(
    config: *const KjarniVadConfig,
    out: *mut *mut KjarniVad,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_vad_new", KjarniErrorCode::Panic, || unsafe {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = ptr::null_mut();
        let default_config = kjarni_vad_config_default();
        let c = config.as_ref().unwrap_or(&default_config);
        let mut builder = VoiceDetector::builder()
            .threshold(c.threshold)
            .min_speech_ms(c.min_speech_ms)
            .min_silence_ms(c.min_silence_ms)
            .speech_pad_ms(c.speech_pad_ms);
        if c.max_speech_secs > 0.0 {
            builder = builder.max_speech_secs(c.max_speech_secs);
        } else if c.max_speech_secs < 0.0 || c.max_speech_secs.is_nan() {
            set_last_error(format!(
                "max_speech_secs must be 0 (no limit) or above, not {}",
                c.max_speech_secs
            ));
            return KjarniErrorCode::InvalidConfig;
        }
        if c.quiet != 0 {
            builder = builder.quiet();
        }
        match get_runtime().block_on(builder.build()) {
            Ok(inner) => {
                *out = Box::into_raw(Box::new(KjarniVad { inner }));
                KjarniErrorCode::Ok
            }
            Err(e) => fail(e),
        }
    })
}

/// Free a voice detector. Streams made from it stay usable.
///
/// # Safety
///
/// `vad` must be null, or a handle from `kjarni_vad_new` not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_free(vad: *mut KjarniVad) {
    crate::panic::guard("kjarni_vad_free", (), || unsafe {
        if !vad.is_null() {
            let _ = Box::from_raw(vad);
        }
    })
}

unsafe fn detect_into(
    func: &'static str,
    vad: *const KjarniVad,
    out: *mut KjarniSpeechDetection,
    detect: impl FnOnce(&VoiceDetector) -> Result<SpeechDetection, KjarniErrorCode>,
) -> KjarniErrorCode {
    crate::panic::guard(func, KjarniErrorCode::Panic, || unsafe {
        if vad.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = KjarniSpeechDetection::empty();
        match detect(&(*vad).inner) {
            Ok(d) => {
                *out = KjarniSpeechDetection::from_result(d);
                KjarniErrorCode::Ok
            }
            Err(code) => code,
        }
    })
}

/// When anyone speaks in an audio file (WAV, MP3, FLAC, OGG and the other
/// formats the transcriber reads).
///
/// # Safety
///
/// - `vad` must be a live handle; `path` a nul-terminated string.
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure; free it with `kjarni_speech_detection_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_detect_file(
    vad: *const KjarniVad,
    path: *const c_char,
    out: *mut KjarniSpeechDetection,
) -> KjarniErrorCode {
    unsafe {
        detect_into("kjarni_vad_detect_file", vad, out, |v| {
            if path.is_null() {
                return Err(KjarniErrorCode::NullPointer);
            }
            let Ok(path) = CStr::from_ptr(path).to_str() else {
                return Err(KjarniErrorCode::InvalidUtf8);
            };
            v.detect_file(path).map_err(fail)
        })
    }
}

/// When anyone speaks in `len` mono samples at `sample_rate`.
///
/// # Safety
///
/// - `vad` must be a live handle; `samples` must point to `len` floats (or be
///   null with `len` 0).
/// - `out` as for `kjarni_vad_detect_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_detect_audio(
    vad: *const KjarniVad,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniSpeechDetection,
) -> KjarniErrorCode {
    unsafe {
        detect_into("kjarni_vad_detect_audio", vad, out, |v| {
            let samples = if len == 0 {
                &[][..]
            } else if samples.is_null() {
                return Err(KjarniErrorCode::NullPointer);
            } else {
                std::slice::from_raw_parts(samples, len)
            };
            v.detect(samples, sample_rate).map_err(fail)
        })
    }
}

/// Free a speech detection's segments.
///
/// # Safety
///
/// `detection` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_speech_detection_free(detection: KjarniSpeechDetection) {
    crate::panic::guard("kjarni_speech_detection_free", (), || unsafe {
        if !detection.segments.is_null() && detection.len > 0 {
            let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                detection.segments,
                detection.len,
            ));
        }
    })
}

/// Start a stream of mono audio at `sample_rate`. It shares the detector's
/// model and outlives it.
///
/// # Safety
///
/// `vad` must be a live handle; `out` a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_stream_new(
    vad: *const KjarniVad,
    sample_rate: u32,
    out: *mut *mut KjarniVadStream,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_vad_stream_new", KjarniErrorCode::Panic, || unsafe {
        if vad.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = ptr::null_mut();
        match (*vad).inner.stream(sample_rate) {
            Ok(inner) => {
                *out = Box::into_raw(Box::new(KjarniVadStream { inner }));
                KjarniErrorCode::Ok
            }
            Err(e) => fail(e),
        }
    })
}

/// Push `len` samples, any number at a time. `out` gets a probability of
/// speech for each 32 ms of audio they complete, often none; free it with
/// `kjarni_float_array_free`.
///
/// # Safety
///
/// - `stream` must be a live handle; `samples` must point to `len` floats
///   (or be null with `len` 0).
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_stream_push(
    stream: *mut KjarniVadStream,
    samples: *const f32,
    len: usize,
    out: *mut KjarniFloatArray,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_vad_stream_push",
        KjarniErrorCode::Panic,
        || unsafe {
            if stream.is_null() || out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = KjarniFloatArray::empty();
            let samples = if len == 0 {
                &[][..]
            } else if samples.is_null() {
                return KjarniErrorCode::NullPointer;
            } else {
                std::slice::from_raw_parts(samples, len)
            };
            *out = float_array((*stream).inner.push(samples));
            KjarniErrorCode::Ok
        },
    )
}

/// The last frames' probabilities, the final one padded with silence. The
/// stream can be pushed to again afterwards, as if from silence.
///
/// # Safety
///
/// As for `kjarni_vad_stream_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_stream_finish(
    stream: *mut KjarniVadStream,
    out: *mut KjarniFloatArray,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_vad_stream_finish",
        KjarniErrorCode::Panic,
        || unsafe {
            if stream.is_null() || out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = float_array((*stream).inner.finish());
            KjarniErrorCode::Ok
        },
    )
}

/// Free a stream.
///
/// # Safety
///
/// `stream` must be null, or a handle from `kjarni_vad_stream_new` not
/// already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_vad_stream_free(stream: *mut KjarniVadStream) {
    crate::panic::guard("kjarni_vad_stream_free", (), || unsafe {
        if !stream.is_null() {
            let _ = Box::from_raw(stream);
        }
    })
}

fn float_array(v: Vec<f32>) -> KjarniFloatArray {
    if v.is_empty() {
        KjarniFloatArray::empty()
    } else {
        KjarniFloatArray::from_vec(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn fixture(name: &str) -> CString {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures")
            .join(name);
        CString::new(p.to_str().unwrap()).unwrap()
    }

    fn detector(config: KjarniVadConfig) -> *mut KjarniVad {
        let mut vad = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_vad_new(&config, &mut vad) },
            KjarniErrorCode::Ok
        );
        vad
    }

    fn quiet() -> KjarniVadConfig {
        KjarniVadConfig {
            quiet: 1,
            ..kjarni_vad_config_default()
        }
    }

    /// The C API gives what the Rust API does, for a file and for samples.
    #[test]
    fn a_file_and_its_samples_give_the_rust_segments() {
        let vad = detector(quiet());
        let want = get_runtime()
            .block_on(VoiceDetector::builder().quiet().build())
            .unwrap()
            .detect_file(fixture("two_speakers.flac").to_str().unwrap())
            .unwrap();
        assert_eq!(want.segments.len(), 13);

        let mut d = KjarniSpeechDetection::empty();
        let path = fixture("two_speakers.flac");
        assert_eq!(
            unsafe { kjarni_vad_detect_file(vad, path.as_ptr(), &mut d) },
            KjarniErrorCode::Ok
        );
        let got = unsafe { std::slice::from_raw_parts(d.segments, d.len) };
        assert_eq!(d.len, 13);
        assert_eq!(d.duration_secs, want.duration_secs);
        for (g, w) in got.iter().zip(&want.segments) {
            assert_eq!((g.start, g.end), (w.start, w.end));
        }
        unsafe { kjarni_speech_detection_free(d) };

        let mut d = KjarniSpeechDetection::empty();
        let silence = vec![0f32; 32_000];
        assert_eq!(
            unsafe {
                kjarni_vad_detect_audio(vad, silence.as_ptr(), silence.len(), 16_000, &mut d)
            },
            KjarniErrorCode::Ok
        );
        assert_eq!((d.len, d.duration_secs), (0, 2.0));
        unsafe {
            kjarni_speech_detection_free(d);
            kjarni_vad_free(vad);
        }
    }

    /// A stream gives one probability per 32 ms, across pushes and finish,
    /// and keeps working after the detector is freed.
    #[test]
    fn a_stream_scores_every_32_ms_and_outlives_its_detector() {
        let vad = detector(quiet());
        let mut stream = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_vad_stream_new(vad, 16_000, &mut stream) },
            KjarniErrorCode::Ok
        );
        unsafe { kjarni_vad_free(vad) };
        let audio: Vec<f32> = (0..5_000)
            .map(|i| ((i as f32) * 0.05).sin() * 0.1)
            .collect();
        let mut probs = Vec::new();
        for piece in audio.chunks(700) {
            let mut out = KjarniFloatArray::empty();
            assert_eq!(
                unsafe { kjarni_vad_stream_push(stream, piece.as_ptr(), piece.len(), &mut out) },
                KjarniErrorCode::Ok
            );
            if out.len > 0 {
                probs.extend_from_slice(unsafe { std::slice::from_raw_parts(out.data, out.len) });
            }
            unsafe { crate::kjarni_float_array_free(out) };
        }
        assert_eq!(probs.len(), 5_000 / 512);
        let mut out = KjarniFloatArray::empty();
        assert_eq!(
            unsafe { kjarni_vad_stream_finish(stream, &mut out) },
            KjarniErrorCode::Ok
        );
        assert_eq!(out.len, 1);
        unsafe {
            crate::kjarni_float_array_free(out);
            kjarni_vad_stream_free(stream);
        }
    }

    #[test]
    fn bad_arguments_are_errors() {
        let mut vad = ptr::null_mut();
        let bad = KjarniVadConfig {
            threshold: 2.0,
            ..quiet()
        };
        assert_eq!(
            unsafe { kjarni_vad_new(&bad, &mut vad) },
            KjarniErrorCode::InvalidConfig
        );
        assert!(vad.is_null());
        let bad = KjarniVadConfig {
            max_speech_secs: -1.0,
            ..quiet()
        };
        assert_eq!(
            unsafe { kjarni_vad_new(&bad, &mut vad) },
            KjarniErrorCode::InvalidConfig
        );

        let vad = detector(quiet());
        let mut d = KjarniSpeechDetection::empty();
        assert_eq!(
            unsafe { kjarni_vad_detect_audio(vad, ptr::null(), 4, 16_000, &mut d) },
            KjarniErrorCode::NullPointer
        );
        assert_eq!(
            unsafe { kjarni_vad_detect_audio(vad, [0f32; 4].as_ptr(), 4, 0, &mut d) },
            KjarniErrorCode::InvalidConfig
        );
        let mut stream = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_vad_stream_new(vad, 0, &mut stream) },
            KjarniErrorCode::InvalidConfig
        );
        assert!(stream.is_null());
        unsafe { kjarni_vad_free(vad) };
    }
}
