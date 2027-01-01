//! Stem separation (Stem Fission) over the C ABI.
//!
//! A separator handle owns the loaded model (1.8 GB). A song comes back as
//! four stereo stems, vocals, drums, bass and other, each as long as the
//! song and at its sample rate.

use crate::error::set_last_error;
use crate::transcriber::error_code;
use crate::{KjarniErrorCode, get_runtime};
use kjarni::stems::{Quality, StemSeparator, Stems};
use kjarni::transcriber::TranscriberError;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

/// Configuration for a stem separator. Start from
/// [`kjarni_stems_config_default`].
#[repr(C)]
pub struct KjarniStemsConfig {
    /// 0 for the model's default (medium), 1 medium, 2 high, 3 highest:
    /// highest covers every sample with twice the chunks, in twice the time.
    pub quality: i32,
    /// Non-zero suppresses download progress.
    pub quiet: i32,
}

/// The default configuration: the model's own quality, with download
/// progress.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_stems_config_default() -> KjarniStemsConfig {
    KjarniStemsConfig {
        quality: 0,
        quiet: 0,
    }
}

/// Called after each chunk with the chunks done and the chunks in all;
/// returning false cancels, and the call returns `KJARNI_ERROR_CANCELLED`.
pub type KjarniStemsProgressFn =
    Option<extern "C" fn(done: usize, total: usize, user_data: *mut c_void) -> bool>;

/// One stem: its name and two channels of `len` samples.
#[repr(C)]
pub struct KjarniStem {
    /// "vocals", "drums", "bass" or "other".
    pub name: *mut c_char,
    pub left: *mut f32,
    pub right: *mut f32,
    pub len: usize,
}

/// The stems of a song. Free with [`kjarni_stems_result_free`].
#[repr(C)]
pub struct KjarniStems {
    /// `count` stems: vocals, drums, bass and other, in that order.
    pub stems: *mut KjarniStem,
    pub count: usize,
    /// The song's sample rate, which the stems keep.
    pub sample_rate: u32,
}

/// Opaque handle to a stem separator.
pub struct KjarniStemSeparator {
    inner: StemSeparator,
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

unsafe fn unbox<T>(p: *mut T, len: usize) -> Option<Box<[T]>> {
    if !p.is_null() && len > 0 {
        Some(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) })
    } else {
        None
    }
}

impl KjarniStems {
    fn empty() -> Self {
        Self {
            stems: ptr::null_mut(),
            count: 0,
            sample_rate: 0,
        }
    }

    fn from_stems(s: Stems) -> Self {
        let stems: Vec<KjarniStem> = s
            .stems
            .into_iter()
            .map(|stem| {
                let [l, r] = stem.channels;
                let (left, len) = boxed(l);
                let (right, _) = boxed(r);
                KjarniStem {
                    name: CString::new(stem.name).unwrap_or_default().into_raw(),
                    left,
                    right,
                    len,
                }
            })
            .collect();
        let (stems, count) = boxed(stems);
        Self {
            stems,
            count,
            sample_rate: s.sample_rate,
        }
    }

    /// A copy as [`Stems`], for writing.
    unsafe fn to_stems(&self) -> Stems {
        let stems = if self.stems.is_null() {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(self.stems, self.count) }
        };
        Stems {
            stems: stems
                .iter()
                .map(|s| {
                    let channel = |p: *mut f32| {
                        if p.is_null() {
                            Vec::new()
                        } else {
                            unsafe { std::slice::from_raw_parts(p, s.len) }.to_vec()
                        }
                    };
                    kjarni::stems::Stem {
                        name: if s.name.is_null() {
                            String::new()
                        } else {
                            unsafe { CStr::from_ptr(s.name) }
                                .to_string_lossy()
                                .into_owned()
                        },
                        channels: [channel(s.left), channel(s.right)],
                    }
                })
                .collect(),
            sample_rate: self.sample_rate,
        }
    }
}

/// Create a stem separator. Downloads Stem Fission (1.8 GB) on first use.
///
/// # Safety
///
/// - `config` must be null (defaults) or point to a valid config.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_new(
    config: *const KjarniStemsConfig,
    out: *mut *mut KjarniStemSeparator,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_stems_new", KjarniErrorCode::Panic, || unsafe {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = ptr::null_mut();
        let default_config = kjarni_stems_config_default();
        let c = config.as_ref().unwrap_or(&default_config);
        let mut builder = StemSeparator::builder();
        match c.quality {
            0 => {}
            1 => builder = builder.quality(Quality::Medium),
            2 => builder = builder.quality(Quality::High),
            3 => builder = builder.quality(Quality::Highest),
            q => {
                set_last_error(format!("quality must be 0 to 3, not {q}"));
                return KjarniErrorCode::InvalidConfig;
            }
        }
        if c.quiet != 0 {
            builder = builder.quiet();
        }
        match get_runtime().block_on(builder.build()) {
            Ok(inner) => {
                *out = Box::into_raw(Box::new(KjarniStemSeparator { inner }));
                KjarniErrorCode::Ok
            }
            Err(e) => fail(e),
        }
    })
}

/// Free a stem separator.
///
/// # Safety
///
/// `separator` must be null, or a handle from `kjarni_stems_new` not already
/// freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_free(separator: *mut KjarniStemSeparator) {
    crate::panic::guard("kjarni_stems_free", (), || unsafe {
        if !separator.is_null() {
            let _ = Box::from_raw(separator);
        }
    })
}

fn progress_fn(
    progress: KjarniStemsProgressFn,
    user_data: *mut c_void,
) -> impl FnMut(usize, usize) -> bool {
    move |done, total| match progress {
        Some(f) => f(done, total, user_data),
        None => true,
    }
}

unsafe fn separate_into(
    func: &'static str,
    separator: *const KjarniStemSeparator,
    out: *mut KjarniStems,
    run: impl FnOnce(&StemSeparator) -> Result<Stems, KjarniErrorCode>,
) -> KjarniErrorCode {
    crate::panic::guard(func, KjarniErrorCode::Panic, || unsafe {
        if separator.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = KjarniStems::empty();
        match run(&(*separator).inner) {
            Ok(s) => {
                *out = KjarniStems::from_stems(s);
                KjarniErrorCode::Ok
            }
            Err(code) => code,
        }
    })
}

/// The stems of an audio file (WAV, MP3, FLAC, OGG and the other formats the
/// transcriber reads).
///
/// # Safety
///
/// - `separator` must be a live handle; `path` a nul-terminated string.
/// - `progress` may be null; `user_data` is passed to it as is.
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure; free it with `kjarni_stems_result_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_separate_file(
    separator: *const KjarniStemSeparator,
    path: *const c_char,
    progress: KjarniStemsProgressFn,
    user_data: *mut c_void,
    out: *mut KjarniStems,
) -> KjarniErrorCode {
    unsafe {
        separate_into("kjarni_stems_separate_file", separator, out, |s| {
            if path.is_null() {
                return Err(KjarniErrorCode::NullPointer);
            }
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| KjarniErrorCode::InvalidUtf8)?;
            s.separate_file_with_progress(path, progress_fn(progress, user_data))
                .map_err(fail)
        })
    }
}

/// The stems of `len` samples per channel at `sample_rate`: stereo, or mono
/// when `right` is null.
///
/// # Safety
///
/// - `separator` must be a live handle; `left` (and `right` unless null) must
///   point to `len` floats.
/// - `progress`, `user_data` and `out` as for `kjarni_stems_separate_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_separate_audio(
    separator: *const KjarniStemSeparator,
    left: *const f32,
    right: *const f32,
    len: usize,
    sample_rate: u32,
    progress: KjarniStemsProgressFn,
    user_data: *mut c_void,
    out: *mut KjarniStems,
) -> KjarniErrorCode {
    unsafe {
        separate_into("kjarni_stems_separate_audio", separator, out, |s| {
            if left.is_null() {
                return Err(KjarniErrorCode::NullPointer);
            }
            let mut channels = vec![std::slice::from_raw_parts(left, len).to_vec()];
            if !right.is_null() {
                channels.push(std::slice::from_raw_parts(right, len).to_vec());
            }
            s.separate_with_progress(&channels, sample_rate, progress_fn(progress, user_data))
                .map_err(fail)
        })
    }
}

/// Write each stem to `<dir>/<name>.wav`, 32-bit float stereo, creating
/// `dir` if it is missing.
///
/// # Safety
///
/// `stems` must point to stems Kjarni wrote; `dir` a nul-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_write_wavs(
    stems: *const KjarniStems,
    dir: *const c_char,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_stems_write_wavs",
        KjarniErrorCode::Panic,
        || unsafe {
            if stems.is_null() || dir.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            let Ok(dir) = CStr::from_ptr(dir).to_str() else {
                return KjarniErrorCode::InvalidUtf8;
            };
            match (*stems).to_stems().write_wavs(dir) {
                Ok(_) => KjarniErrorCode::Ok,
                Err(e) => {
                    set_last_error(format!("writing to {dir}: {e}"));
                    KjarniErrorCode::Unknown
                }
            }
        },
    )
}

/// Free the stems of a song.
///
/// # Safety
///
/// `stems` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_stems_result_free(stems: KjarniStems) {
    crate::panic::guard("kjarni_stems_result_free", (), || unsafe {
        if let Some(list) = unbox(stems.stems, stems.count) {
            for s in list.iter() {
                if !s.name.is_null() {
                    let _ = CString::from_raw(s.name);
                }
                unbox(s.left, s.len);
                unbox(s.right, s.len);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn separator() -> *mut KjarniStemSeparator {
        let config = KjarniStemsConfig {
            quality: 0,
            quiet: 1,
        };
        let mut s = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_stems_new(&config, &mut s) },
            KjarniErrorCode::Ok
        );
        s
    }

    extern "C" fn stop_at_once(_: usize, _: usize, calls: *mut c_void) -> bool {
        unsafe { *(calls as *mut usize) += 1 };
        false
    }

    /// Four seconds of a mono tone at 22,050 Hz: four named stereo stems of
    /// that length, written to WAVs; a callback that returns false cancels.
    #[test]
    #[ignore = "downloads kjarni-ai/stem-fission-small (1.8 GB)"]
    fn audio_splits_into_named_stems() {
        let s = separator();
        let tone: Vec<f32> = (0..4 * 22_050)
            .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 22_050.0).sin())
            .collect();
        let mut out = KjarniStems::empty();
        let mut calls = 0usize;
        assert_eq!(
            unsafe {
                kjarni_stems_separate_audio(
                    s,
                    tone.as_ptr(),
                    ptr::null(),
                    tone.len(),
                    22_050,
                    Some(stop_at_once),
                    &mut calls as *mut usize as *mut c_void,
                    &mut out,
                )
            },
            KjarniErrorCode::Cancelled
        );
        assert_eq!(calls, 1);
        unsafe { kjarni_stems_result_free(out) };

        let mut out = KjarniStems::empty();
        assert_eq!(
            unsafe {
                kjarni_stems_separate_audio(
                    s,
                    tone.as_ptr(),
                    ptr::null(),
                    tone.len(),
                    22_050,
                    None,
                    ptr::null_mut(),
                    &mut out,
                )
            },
            KjarniErrorCode::Ok
        );
        assert_eq!(out.count, 4);
        assert_eq!(out.sample_rate, 22_050);
        let stems = unsafe { std::slice::from_raw_parts(out.stems, out.count) };
        let names: Vec<String> = stems
            .iter()
            .map(|s| {
                unsafe { CStr::from_ptr(s.name) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, ["vocals", "drums", "bass", "other"]);
        assert!(stems.iter().all(|s| s.len == tone.len()));

        let dir = std::env::temp_dir().join(format!("kjarni-ffi-stems-{}", std::process::id()));
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe { kjarni_stems_write_wavs(&out, c_dir.as_ptr()) },
            KjarniErrorCode::Ok
        );
        assert!(dir.join("other.wav").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
        unsafe {
            kjarni_stems_result_free(out);
            kjarni_stems_free(s);
        }
    }

    #[test]
    fn bad_arguments_are_errors() {
        let mut s = ptr::null_mut();
        let config = KjarniStemsConfig {
            quality: 9,
            quiet: 1,
        };
        assert_eq!(
            unsafe { kjarni_stems_new(&config, &mut s) },
            KjarniErrorCode::InvalidConfig
        );
        assert!(s.is_null());
        let mut out = KjarniStems::empty();
        assert_eq!(
            unsafe {
                kjarni_stems_separate_audio(
                    ptr::null(),
                    [0f32; 4].as_ptr(),
                    ptr::null(),
                    4,
                    22_050,
                    None,
                    ptr::null_mut(),
                    &mut out,
                )
            },
            KjarniErrorCode::NullPointer
        );
        unsafe { kjarni_stems_result_free(out) };
    }
}
