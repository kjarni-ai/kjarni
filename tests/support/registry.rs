//! Registry models for tests: [`ensure`] downloads a model into the normal
//! Kjarni cache unless it is already there, and returns its folder. A download
//! that fails fails the test; there is no skip.
//!
//! Include it from a test crate with:
//!
//! ```ignore
//! #[path = "../../../tests/support/registry.rs"]
//! mod registry;
//! ```
#![allow(dead_code)]

use std::path::PathBuf;

use kjarni_transformers::models::registry::{
    ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};

/// The folder of `model`, downloaded in full precision (safetensors).
pub fn ensure(model: ModelType) -> PathBuf {
    fetch(model, WeightsFormat::SafeTensors);
    model.cache_dir(&get_default_cache_dir())
}

/// The registry model whose cache folder is `folder` (such as
/// `sentence-transformers_all-MiniLM-L6-v2`), downloaded; its folder.
pub fn ensure_folder(folder: &str) -> PathBuf {
    let model = ModelType::all()
        .find(|m| m.cache_folder() == folder)
        .unwrap_or_else(|| panic!("no registry model has the cache folder {folder}"));
    ensure(model)
}

/// The GGUF file of the registry model whose cache folder is `folder`, downloaded.
pub fn ensure_gguf_folder(folder: &str) -> PathBuf {
    let model = ModelType::all()
        .find(|m| m.cache_folder() == folder)
        .unwrap_or_else(|| panic!("no registry model has the cache folder {folder}"));
    ensure_gguf(model)
}

/// The path of `model`'s GGUF file, downloaded.
pub fn ensure_gguf(model: ModelType) -> PathBuf {
    fetch(model, WeightsFormat::GGUF)
}

/// What `download_model_files` returns. Runs on a thread of its own, so it
/// works from sync and async tests alike.
fn fetch(model: ModelType, format: WeightsFormat) -> PathBuf {
    std::thread::spawn(move || {
        let dir = model.cache_dir(&get_default_cache_dir());
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(download_model_files(
                &dir,
                &model.info().paths,
                format,
                true,
            ))
            .unwrap_or_else(|e| panic!("downloading {}: {e}", model.cli_name()))
    })
    .join()
    .unwrap()
}
