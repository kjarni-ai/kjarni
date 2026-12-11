//! Model downloads, for an app that fetches its models up front with a
//! progress bar rather than inside a constructor.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Arc;

use kjarni::registry::{DownloadCancelled, DownloadProgress, DownloadWatch};

use crate::callback::KjarniCancelToken;
use crate::error::set_last_error;
use crate::{KjarniErrorCode, get_runtime};

/// Receives how far a model download has got: the file arriving, its bytes on
/// disk, its size (0 when not known), the bytes fetched by this call so far
/// across all its files, and the caller's `user_data`. Called on the calling
/// thread, about every megabyte and at the end of each file. `file` is valid
/// only during the call.
pub type KjarniDownloadProgressFn = Option<
    extern "C" fn(
        file: *const c_char,
        file_done: u64,
        file_total: u64,
        done: u64,
        user_data: *mut c_void,
    ),
>;

/// The registry name `name` points at, or the error code for it.
unsafe fn model_name<'a>(name: *const c_char) -> Result<&'a str, KjarniErrorCode> {
    if name.is_null() {
        return Err(KjarniErrorCode::NullPointer);
    }
    unsafe { CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| KjarniErrorCode::InvalidUtf8)
}

fn unknown(e: anyhow::Error) -> KjarniErrorCode {
    set_last_error(e.to_string());
    KjarniErrorCode::ModelNotFound
}

/// Whether the model `name`, such as "whisper-small", is in the model cache.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `out` must be a valid, writable pointer; it receives 1 or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_is_downloaded(
    name: *const c_char,
    out: *mut i32,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_is_downloaded", KjarniErrorCode::Panic, || {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        match kjarni::registry::is_model_downloaded(name) {
            Ok(yes) => {
                unsafe { *out = i32::from(yes) };
                KjarniErrorCode::Ok
            }
            Err(e) => unknown(e),
        }
    })
}

/// About how many bytes downloading the model `name` fetches, from the
/// registry: a total for a progress bar.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_download_bytes(
    name: *const c_char,
    out: *mut u64,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_model_download_bytes",
        KjarniErrorCode::Panic,
        || {
            if out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            let name = match unsafe { model_name(name) } {
                Ok(n) => n,
                Err(code) => return code,
            };
            match kjarni::registry::model_download_bytes(name) {
                Ok(bytes) => {
                    unsafe { *out = bytes };
                    KjarniErrorCode::Ok
                }
                Err(e) => unknown(e),
            }
        },
    )
}

/// A caller's `user_data`, passed back to its callback on the calling thread.
#[derive(Clone, Copy)]
struct UserData(*mut c_void);
// SAFETY: the callback is called with it on the calling thread, for the
// length of the call, as the C API documents; it is not kept.
unsafe impl Send for UserData {}
unsafe impl Sync for UserData {}

/// Downloads the model `name` into the model cache, unless it is there,
/// resuming any download that was interrupted or cancelled. Returns
/// `KJARNI_ERROR_CANCELLED` once `cancel_token` is cancelled, from any
/// thread; what arrived stays for the next call to resume from.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `progress`, if not null, must be safe to call with `user_data` for the
///   length of the call.
/// - `cancel_token` must be null, or a live handle from
///   `kjarni_cancel_token_new` that is not freed during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_download(
    name: *const c_char,
    progress: KjarniDownloadProgressFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_download", KjarniErrorCode::Panic, || {
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        if let Err(e) = kjarni::registry::model_download_bytes(name) {
            return unknown(e);
        }
        let user_data = UserData(user_data);
        let watch = Arc::new(DownloadWatch::new(
            move |p: DownloadProgress<'_>| {
                if let Some(callback) = progress {
                    let user_data = user_data;
                    let file = CString::new(p.file).unwrap_or_default();
                    callback(
                        file.as_ptr(),
                        p.file_done,
                        p.file_total.unwrap_or(0),
                        p.done,
                        user_data.0,
                    );
                }
            },
            unsafe { cancel_token.as_ref() }.map(|t| t.inner.clone()),
        ));
        let result =
            get_runtime().block_on(kjarni::registry::download_model_watched(name, false, watch));
        match result {
            Ok(()) => KjarniErrorCode::Ok,
            Err(e) if e.is::<DownloadCancelled>() => {
                set_last_error("the download was cancelled".to_string());
                KjarniErrorCode::Cancelled
            }
            Err(e) => {
                set_last_error(format!("{e:#}"));
                KjarniErrorCode::LoadFailed
            }
        }
    })
}

/// A path as a C string the caller frees with `kjarni_string_free`.
fn path_out(path: &std::path::Path, out: *mut *mut c_char) -> KjarniErrorCode {
    match CString::new(path.to_string_lossy().into_owned()) {
        Ok(s) => {
            unsafe { *out = s.into_raw() };
            KjarniErrorCode::Ok
        }
        Err(_) => {
            set_last_error("the path holds a nul byte".to_string());
            KjarniErrorCode::InvalidUtf8
        }
    }
}

/// The model cache folder in use: the one `kjarni_models_set_cache_dir` set,
/// else `KJARNI_CACHE_DIR`, else the platform's cache folder.
///
/// # Safety
///
/// `out` must be a valid, writable pointer; it receives a string the caller
/// frees with `kjarni_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_models_cache_dir(out: *mut *mut c_char) -> KjarniErrorCode {
    crate::panic::guard("kjarni_models_cache_dir", KjarniErrorCode::Panic, || {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        path_out(&kjarni::registry::cache_dir(), out)
    })
}

/// Makes `dir` the model cache for this process, ahead of `KJARNI_CACHE_DIR`;
/// null goes back to `KJARNI_CACHE_DIR` and the platform's cache folder. For a
/// host whose environment variables do not reach native code, such as .NET on
/// Linux and macOS. Affects models created afterwards.
///
/// # Safety
///
/// `dir` must be null or a nul-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_models_set_cache_dir(dir: *const c_char) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_models_set_cache_dir",
        KjarniErrorCode::Panic,
        || {
            if dir.is_null() {
                kjarni::registry::set_cache_dir(None);
                return KjarniErrorCode::Ok;
            }
            match unsafe { CStr::from_ptr(dir) }.to_str() {
                Ok(d) => {
                    kjarni::registry::set_cache_dir(Some(d.into()));
                    KjarniErrorCode::Ok
                }
                Err(_) => KjarniErrorCode::InvalidUtf8,
            }
        },
    )
}

/// Whether creating a model downloads it when it is missing (1, the default),
/// or fails at once with `KJARNI_ERROR_CODE_MODEL_NOT_DOWNLOADED` (0), for an
/// app that downloads up front with `kjarni_model_download` and its progress.
/// `kjarni_model_download` downloads either way.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_models_set_auto_download(on: i32) {
    kjarni::registry::set_auto_download(on != 0);
}

/// See `kjarni_models_set_auto_download`: 1 or 0.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_models_auto_download() -> i32 {
    i32::from(kjarni::registry::auto_download())
}

/// The model's folder in the cache, whether or not it is there.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `out` must be a valid, writable pointer; it receives a string the caller
///   frees with `kjarni_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_folder(
    name: *const c_char,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_folder", KjarniErrorCode::Panic, || {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        match kjarni::registry::model_path(name) {
            Ok(path) => path_out(&path, out),
            Err(e) => unknown(e),
        }
    })
}

/// The bytes in the model's folder, a partial download included; 0 when it
/// has none.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_bytes_on_disk(
    name: *const c_char,
    out: *mut u64,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_bytes_on_disk", KjarniErrorCode::Panic, || {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        match kjarni::registry::model_bytes_on_disk(name) {
            Ok(bytes) => {
                unsafe { *out = bytes };
                KjarniErrorCode::Ok
            }
            Err(e) => unknown(e),
        }
    })
}

/// Whether the model's folder holds an interrupted download, which the next
/// `kjarni_model_download` resumes: 1 or 0.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_is_partial(
    name: *const c_char,
    out: *mut i32,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_is_partial", KjarniErrorCode::Panic, || {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        match kjarni::registry::is_model_partial(name) {
            Ok(yes) => {
                unsafe { *out = i32::from(yes) };
                KjarniErrorCode::Ok
            }
            Err(e) => unknown(e),
        }
    })
}

/// Deletes the model's folder from the cache, a partial download included.
/// `deleted`, if not null, receives 1 if there was one and 0 if not. Fails
/// with `KJARNI_ERROR_CODE_MODEL_IN_USE` while the model is loaded in this
/// process.
///
/// # Safety
///
/// - `name` must be a nul-terminated string.
/// - `deleted` must be null or a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_delete(
    name: *const c_char,
    deleted: *mut i32,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_delete", KjarniErrorCode::Panic, || {
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        match kjarni::registry::is_model_in_use(name) {
            Err(e) => return unknown(e),
            Ok(true) => {
                set_last_error(format!("{name} is loaded in this process; free it first"));
                return KjarniErrorCode::ModelInUse;
            }
            Ok(false) => {}
        }
        match kjarni::registry::delete_model(name) {
            Ok(yes) => {
                if !deleted.is_null() {
                    unsafe { *deleted = i32::from(yes) };
                }
                KjarniErrorCode::Ok
            }
            Err(e) => {
                set_last_error(format!("{e:#}"));
                KjarniErrorCode::Unknown
            }
        }
    })
}

/// Copies the model from `folder` into the cache, for a machine with no
/// connection: `folder` holds what a download leaves (config.json, the
/// tokenizer, and model.safetensors or a sharded index with every shard).
/// Replaces what the cache had. Fails with `KJARNI_ERROR_CODE_INVALID_CONFIG`
/// when files are missing, and `KJARNI_ERROR_CODE_MODEL_IN_USE` while the
/// model is loaded in this process.
///
/// # Safety
///
/// `name` and `folder` must be nul-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_model_import(
    name: *const c_char,
    folder: *const c_char,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_model_import", KjarniErrorCode::Panic, || {
        let name = match unsafe { model_name(name) } {
            Ok(n) => n,
            Err(code) => return code,
        };
        let folder = match unsafe { model_name(folder) } {
            Ok(f) => std::path::Path::new(f),
            Err(code) => return code,
        };
        match kjarni::registry::is_model_in_use(name) {
            Err(e) => return unknown(e),
            Ok(true) => {
                set_last_error(format!("{name} is loaded in this process; free it first"));
                return KjarniErrorCode::ModelInUse;
            }
            Ok(false) => {}
        }
        match kjarni::registry::folder_holds_model(name, folder) {
            Err(e) => return unknown(e),
            Ok(true) => {}
            Ok(false) => {
                set_last_error(format!(
                    "{} does not hold {name}: it needs config.json, the tokenizer and the weights",
                    folder.display()
                ));
                return KjarniErrorCode::InvalidConfig;
            }
        }
        match kjarni::registry::import_model(name, folder) {
            Ok(()) => KjarniErrorCode::Ok,
            Err(e) => {
                set_last_error(format!("{e:#}"));
                KjarniErrorCode::Unknown
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn unknown_models_and_null_arguments_are_errors() {
        unsafe {
            let mut yes = -1;
            assert_eq!(
                kjarni_model_is_downloaded(c"no-such-model".as_ptr(), &mut yes),
                KjarniErrorCode::ModelNotFound
            );
            assert_eq!(yes, -1);
            assert_eq!(
                kjarni_model_is_downloaded(ptr::null(), &mut yes),
                KjarniErrorCode::NullPointer
            );
            assert_eq!(
                kjarni_model_is_downloaded(c"whisper-small".as_ptr(), ptr::null_mut()),
                KjarniErrorCode::NullPointer
            );
            let mut bytes = 0;
            assert_eq!(
                kjarni_model_download_bytes(c"no-such-model".as_ptr(), &mut bytes),
                KjarniErrorCode::ModelNotFound
            );
            assert_eq!(
                kjarni_model_download(
                    c"no-such-model".as_ptr(),
                    None,
                    ptr::null_mut(),
                    ptr::null()
                ),
                KjarniErrorCode::ModelNotFound
            );
        }
    }

    #[test]
    fn the_registry_gives_a_model_s_size() {
        unsafe {
            let mut bytes = 0;
            assert_eq!(
                kjarni_model_download_bytes(c"nemotron-diarization".as_ptr(), &mut bytes),
                KjarniErrorCode::Ok
            );
            assert_eq!(bytes, 397_000_000);
        }
    }

    /// A model already in the cache downloads nothing and reports nothing.
    #[test]
    #[ignore = "downloads whisper-small"]
    fn a_downloaded_model_is_not_fetched_again() {
        crate::test_models::ensure("whisper-small", false);
        unsafe {
            let mut yes = 0;
            assert_eq!(
                kjarni_model_is_downloaded(c"whisper-small".as_ptr(), &mut yes),
                KjarniErrorCode::Ok
            );
            assert_eq!(yes, 1, "whisper-small was just downloaded");
            extern "C" fn count(_: *const c_char, _: u64, _: u64, _: u64, user_data: *mut c_void) {
                unsafe { *(user_data as *mut usize) += 1 };
            }
            let mut reports = 0usize;
            assert_eq!(
                kjarni_model_download(
                    c"whisper-small".as_ptr(),
                    Some(count),
                    &mut reports as *mut usize as *mut c_void,
                    ptr::null()
                ),
                KjarniErrorCode::Ok
            );
            assert_eq!(reports, 0);
        }
    }
}
