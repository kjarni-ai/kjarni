//! The C API for the model cache: folder, bytes on disk, partial downloads,
//! delete, import, and creating a model without downloading it. Needs no
//! network. Its own test binary, since it points the process at a temporary
//! cache.

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;

use kjarni_ffi::*;

fn string(s: *mut c_char) -> String {
    let out = unsafe { CStr::from_ptr(s) }.to_str().unwrap().to_string();
    unsafe { kjarni_string_free(s) };
    out
}

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn last_error() -> String {
    let p = kjarni_last_error_message();
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// What a download of minilm-l6-v2 leaves, in `dir`: config, tokenizer, and
/// the smallest safetensors file.
fn model_files(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(header);
    weights.extend_from_slice(&1f32.to_le_bytes());
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
    std::fs::write(dir.join("model.safetensors"), weights).unwrap();
}

#[test]
fn the_cache_is_managed_through_the_c_api() {
    let cache = tempfile::tempdir().unwrap();
    let name = c("minilm-l6-v2");
    unsafe {
        let dir = c(cache.path().to_str().unwrap());
        assert_eq!(
            kjarni_models_set_cache_dir(dir.as_ptr()),
            KjarniErrorCode::Ok
        );
        let mut out = ptr::null_mut();
        assert_eq!(kjarni_models_cache_dir(&mut out), KjarniErrorCode::Ok);
        assert_eq!(string(out), cache.path().to_str().unwrap());

        let mut out = ptr::null_mut();
        assert_eq!(
            kjarni_model_folder(name.as_ptr(), &mut out),
            KjarniErrorCode::Ok
        );
        let folder = string(out);
        assert!(
            folder.starts_with(cache.path().to_str().unwrap()),
            "{folder}"
        );

        // A partial download.
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(Path::new(&folder).join("model.safetensors.part"), [0u8; 10]).unwrap();
        let (mut partial, mut bytes) = (0, 0u64);
        assert_eq!(
            kjarni_model_is_partial(name.as_ptr(), &mut partial),
            KjarniErrorCode::Ok
        );
        assert_eq!(
            kjarni_model_bytes_on_disk(name.as_ptr(), &mut bytes),
            KjarniErrorCode::Ok
        );
        assert_eq!((partial, bytes), (1, 10));
        let mut deleted = -1;
        assert_eq!(
            kjarni_model_delete(name.as_ptr(), &mut deleted),
            KjarniErrorCode::Ok
        );
        assert_eq!(deleted, 1);
        assert_eq!(
            kjarni_model_delete(name.as_ptr(), &mut deleted),
            KjarniErrorCode::Ok
        );
        assert_eq!(deleted, 0);

        // With automatic downloads off, creating the model fails at once.
        assert_eq!(kjarni_models_auto_download(), 1);
        kjarni_models_set_auto_download(0);
        assert_eq!(kjarni_models_auto_download(), 0);
        let mut config = kjarni_embedder_config_default();
        config.model_name = name.as_ptr();
        config.quiet = 1;
        let mut embedder = ptr::null_mut();
        assert_eq!(
            kjarni_embedder_new(&config, &mut embedder),
            KjarniErrorCode::ModelNotDownloaded,
            "{}",
            last_error()
        );
        assert!(last_error().contains("not downloaded"), "{}", last_error());
        assert!(!Path::new(&folder).exists());
        kjarni_models_set_auto_download(1);

        // Import: a folder missing its weights is refused, a whole one taken.
        let source = tempfile::tempdir().unwrap();
        let src = c(source.path().to_str().unwrap());
        std::fs::write(source.path().join("config.json"), b"{}").unwrap();
        assert_eq!(
            kjarni_model_import(name.as_ptr(), src.as_ptr()),
            KjarniErrorCode::InvalidConfig
        );
        model_files(source.path());
        assert_eq!(
            kjarni_model_import(name.as_ptr(), src.as_ptr()),
            KjarniErrorCode::Ok
        );
        let mut downloaded = 0;
        assert_eq!(
            kjarni_model_is_downloaded(name.as_ptr(), &mut downloaded),
            KjarniErrorCode::Ok
        );
        assert_eq!(downloaded, 1);
        assert_eq!(
            kjarni_model_is_partial(name.as_ptr(), &mut partial),
            KjarniErrorCode::Ok
        );
        assert_eq!(partial, 0);

        // Loaded weights hold the model: delete and import refuse.
        let weights = kjarni_transformers::weights::ModelWeights::new(Path::new(&folder)).unwrap();
        assert_eq!(
            kjarni_model_delete(name.as_ptr(), &mut deleted),
            KjarniErrorCode::ModelInUse
        );
        assert_eq!(
            kjarni_model_import(name.as_ptr(), src.as_ptr()),
            KjarniErrorCode::ModelInUse
        );
        drop(weights);
        assert_eq!(
            kjarni_model_delete(name.as_ptr(), &mut deleted),
            KjarniErrorCode::Ok
        );
        assert_eq!(deleted, 1);

        // Unknown names and null arguments.
        let unknown = c("no-such-model");
        assert_eq!(
            kjarni_model_bytes_on_disk(unknown.as_ptr(), &mut bytes),
            KjarniErrorCode::ModelNotFound
        );
        assert_eq!(
            kjarni_model_delete(unknown.as_ptr(), ptr::null_mut()),
            KjarniErrorCode::ModelNotFound
        );
        assert_eq!(
            kjarni_models_cache_dir(ptr::null_mut()),
            KjarniErrorCode::NullPointer
        );
        assert_eq!(
            kjarni_model_import(name.as_ptr(), ptr::null()),
            KjarniErrorCode::NullPointer
        );

        assert_eq!(
            kjarni_models_set_cache_dir(ptr::null()),
            KjarniErrorCode::Ok
        );
        let mut out = ptr::null_mut();
        assert_eq!(kjarni_models_cache_dir(&mut out), KjarniErrorCode::Ok);
        assert_ne!(string(out), cache.path().to_str().unwrap());
    }
}
