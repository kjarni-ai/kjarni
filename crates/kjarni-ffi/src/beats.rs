//! Beats and bar starts (Beat This!) over the C ABI.
//!
//! A tracker handle owns the loaded model (78 MB, or 8 MB for the small
//! one). A recording comes back as beat and downbeat times in seconds; the
//! raw logits, one pair every 20 ms, are there too.

use crate::error::set_last_error;
use crate::transcriber::error_code;
use crate::{KjarniErrorCode, get_runtime};
use kjarni::beats::{BeatFrames, BeatTrack, BeatTracker};
use kjarni::transcriber::TranscriberError;
use std::ffi::{CStr, c_char};
use std::ptr;

/// Configuration for a beat tracker. Start from
/// [`kjarni_beats_config_default`].
#[repr(C)]
pub struct KjarniBeatsConfig {
    /// Non-zero loads the small model (8 MB) instead of the full one (78 MB).
    pub small: i32,
    /// Non-zero suppresses download progress.
    pub quiet: i32,
}

/// The default configuration: the full model, with download progress.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_beats_config_default() -> KjarniBeatsConfig {
    KjarniBeatsConfig { small: 0, quiet: 0 }
}

/// The beats and bar starts of a recording. Free with
/// [`kjarni_beat_track_free`].
#[repr(C)]
pub struct KjarniBeatTrack {
    /// Beat times in seconds, in order.
    pub beats: *mut f64,
    pub beats_len: usize,
    /// The first beat of each bar, in seconds; each is also a beat.
    pub downbeats: *mut f64,
    pub downbeats_len: usize,
    /// The recording's length in seconds.
    pub duration_secs: f64,
}

/// A beat and a downbeat logit for every 20 ms frame: above 0 is likelier
/// than not. Free with [`kjarni_beat_frames_free`].
#[repr(C)]
pub struct KjarniBeatFrames {
    pub beat: *mut f32,
    pub downbeat: *mut f32,
    pub len: usize,
}

/// Opaque handle to a beat tracker.
pub struct KjarniBeats {
    inner: BeatTracker,
}

fn fail(e: TranscriberError) -> KjarniErrorCode {
    set_last_error(e.to_string());
    error_code(&e)
}

fn boxed<T>(v: Vec<T>) -> (*mut T, usize) {
    let len = v.len();
    if len == 0 {
        (ptr::null_mut(), 0)
    } else {
        (Box::into_raw(v.into_boxed_slice()) as *mut T, len)
    }
}

unsafe fn unbox<T>(p: *mut T, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) };
    }
}

impl KjarniBeatTrack {
    fn empty() -> Self {
        Self {
            beats: ptr::null_mut(),
            beats_len: 0,
            downbeats: ptr::null_mut(),
            downbeats_len: 0,
            duration_secs: 0.0,
        }
    }

    fn from_track(t: BeatTrack) -> Self {
        let (beats, beats_len) = boxed(t.beats);
        let (downbeats, downbeats_len) = boxed(t.downbeats);
        Self {
            beats,
            beats_len,
            downbeats,
            downbeats_len,
            duration_secs: t.duration_secs,
        }
    }
}

impl KjarniBeatFrames {
    fn empty() -> Self {
        Self {
            beat: ptr::null_mut(),
            downbeat: ptr::null_mut(),
            len: 0,
        }
    }

    fn from_frames(f: BeatFrames) -> Self {
        let (beat, len) = boxed(f.beat);
        let (downbeat, _) = boxed(f.downbeat);
        Self {
            beat,
            downbeat,
            len,
        }
    }
}

/// Create a beat tracker. Downloads Beat This! on first use.
///
/// # Safety
///
/// - `config` must be null (defaults) or point to a valid config.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beats_new(
    config: *const KjarniBeatsConfig,
    out: *mut *mut KjarniBeats,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_beats_new", KjarniErrorCode::Panic, || unsafe {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = ptr::null_mut();
        let default_config = kjarni_beats_config_default();
        let c = config.as_ref().unwrap_or(&default_config);
        let mut builder = BeatTracker::builder().small(c.small != 0);
        if c.quiet != 0 {
            builder = builder.quiet();
        }
        match get_runtime().block_on(builder.build()) {
            Ok(inner) => {
                *out = Box::into_raw(Box::new(KjarniBeats { inner }));
                KjarniErrorCode::Ok
            }
            Err(e) => fail(e),
        }
    })
}

/// Free a beat tracker.
///
/// # Safety
///
/// `beats` must be null, or a handle from `kjarni_beats_new` not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beats_free(beats: *mut KjarniBeats) {
    crate::panic::guard("kjarni_beats_free", (), || unsafe {
        if !beats.is_null() {
            let _ = Box::from_raw(beats);
        }
    })
}

unsafe fn path_arg<'a>(path: *const c_char) -> Result<&'a str, KjarniErrorCode> {
    if path.is_null() {
        return Err(KjarniErrorCode::NullPointer);
    }
    unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|_| KjarniErrorCode::InvalidUtf8)
}

unsafe fn samples_arg<'a>(samples: *const f32, len: usize) -> Result<&'a [f32], KjarniErrorCode> {
    if len == 0 {
        Ok(&[])
    } else if samples.is_null() {
        Err(KjarniErrorCode::NullPointer)
    } else {
        Ok(unsafe { std::slice::from_raw_parts(samples, len) })
    }
}

unsafe fn track_into(
    func: &'static str,
    beats: *const KjarniBeats,
    out: *mut KjarniBeatTrack,
    run: impl FnOnce(&BeatTracker) -> Result<BeatTrack, KjarniErrorCode>,
) -> KjarniErrorCode {
    crate::panic::guard(func, KjarniErrorCode::Panic, || unsafe {
        if beats.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = KjarniBeatTrack::empty();
        match run(&(*beats).inner) {
            Ok(t) => {
                *out = KjarniBeatTrack::from_track(t);
                KjarniErrorCode::Ok
            }
            Err(code) => code,
        }
    })
}

/// The beats of an audio file (WAV, MP3, FLAC, OGG and the other formats the
/// transcriber reads).
///
/// # Safety
///
/// - `beats` must be a live handle; `path` a nul-terminated string.
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure; free it with `kjarni_beat_track_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beats_track_file(
    beats: *const KjarniBeats,
    path: *const c_char,
    out: *mut KjarniBeatTrack,
) -> KjarniErrorCode {
    unsafe {
        track_into("kjarni_beats_track_file", beats, out, |t| {
            t.track_file(path_arg(path)?).map_err(fail)
        })
    }
}

/// The beats of `len` mono samples at `sample_rate`.
///
/// # Safety
///
/// - `beats` must be a live handle; `samples` must point to `len` floats (or
///   be null with `len` 0).
/// - `out` as for `kjarni_beats_track_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beats_track_audio(
    beats: *const KjarniBeats,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniBeatTrack,
) -> KjarniErrorCode {
    unsafe {
        track_into("kjarni_beats_track_audio", beats, out, |t| {
            t.track(samples_arg(samples, len)?, sample_rate)
                .map_err(fail)
        })
    }
}

/// Free a beat track's times.
///
/// # Safety
///
/// `track` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beat_track_free(track: KjarniBeatTrack) {
    crate::panic::guard("kjarni_beat_track_free", (), || unsafe {
        unbox(track.beats, track.beats_len);
        unbox(track.downbeats, track.downbeats_len);
    })
}

/// The beat and downbeat logits of `len` mono samples at `sample_rate`, one
/// pair every 20 ms.
///
/// # Safety
///
/// - `beats` must be a live handle; `samples` must point to `len` floats (or
///   be null with `len` 0).
/// - `out` must be a valid, writable pointer, written on success and on
///   failure; free it with `kjarni_beat_frames_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beats_frames_audio(
    beats: *const KjarniBeats,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniBeatFrames,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_beats_frames_audio",
        KjarniErrorCode::Panic,
        || unsafe {
            if beats.is_null() || out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = KjarniBeatFrames::empty();
            let samples = match samples_arg(samples, len) {
                Ok(s) => s,
                Err(code) => return code,
            };
            match (*beats).inner.frames(samples, sample_rate) {
                Ok(f) => {
                    *out = KjarniBeatFrames::from_frames(f);
                    KjarniErrorCode::Ok
                }
                Err(e) => fail(e),
            }
        },
    )
}

/// Free beat frames.
///
/// # Safety
///
/// `frames` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_beat_frames_free(frames: KjarniBeatFrames) {
    crate::panic::guard("kjarni_beat_frames_free", (), || unsafe {
        unbox(frames.beat, frames.len);
        unbox(frames.downbeat, frames.len);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn drums() -> CString {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures/drums_120bpm.wav");
        CString::new(p.to_str().unwrap()).unwrap()
    }

    fn tracker() -> *mut KjarniBeats {
        let config = KjarniBeatsConfig { small: 1, quiet: 1 };
        let mut b = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_beats_new(&config, &mut b) },
            KjarniErrorCode::Ok
        );
        b
    }

    /// beat_this 1.1.0's own times for the fixture with the small model.
    #[test]
    fn a_file_gives_beat_this_s_own_beats() {
        let b = tracker();
        let mut t = KjarniBeatTrack::empty();
        assert_eq!(
            unsafe { kjarni_beats_track_file(b, drums().as_ptr(), &mut t) },
            KjarniErrorCode::Ok
        );
        let beats = unsafe { std::slice::from_raw_parts(t.beats, t.beats_len) };
        let downbeats = unsafe { std::slice::from_raw_parts(t.downbeats, t.downbeats_len) };
        let want: Vec<f64> = (0..24).map(|i| ((26 + 50 * i) as f64) / 100.0).collect();
        assert_eq!(beats, want.as_slice());
        assert_eq!(downbeats, [0.26, 2.26, 4.26, 6.26, 8.26, 10.26]);
        assert_eq!(t.duration_secs, 12.0);
        unsafe { kjarni_beat_track_free(t) };

        let silence = vec![0f32; 22_050 * 2];
        let mut f = KjarniBeatFrames::empty();
        assert_eq!(
            unsafe {
                kjarni_beats_frames_audio(b, silence.as_ptr(), silence.len(), 22_050, &mut f)
            },
            KjarniErrorCode::Ok
        );
        assert_eq!(f.len, 101);
        let beat = unsafe { std::slice::from_raw_parts(f.beat, f.len) };
        assert!(beat.iter().all(|&v| v < 0.0), "silence has no beat");
        unsafe {
            kjarni_beat_frames_free(f);
            kjarni_beats_free(b);
        }
    }

    #[test]
    fn bad_arguments_are_errors() {
        let b = tracker();
        let mut t = KjarniBeatTrack::empty();
        assert_eq!(
            unsafe { kjarni_beats_track_audio(b, ptr::null(), 4, 22_050, &mut t) },
            KjarniErrorCode::NullPointer
        );
        assert_eq!(
            unsafe { kjarni_beats_track_audio(b, [0f32; 4].as_ptr(), 4, 0, &mut t) },
            KjarniErrorCode::InvalidConfig
        );
        let missing = CString::new("/no/such/file.wav").unwrap();
        assert_ne!(
            unsafe { kjarni_beats_track_file(b, missing.as_ptr(), &mut t) },
            KjarniErrorCode::Ok
        );
        unsafe {
            kjarni_beat_track_free(t);
            kjarni_beats_free(b);
        }
    }
}
