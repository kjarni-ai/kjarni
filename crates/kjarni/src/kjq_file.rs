//! A `.kjq` file given where a model folder goes.
//!
//! `.kjq` holds a model's config, tokenizer and int8 weights in one file. The
//! native loaders read folders, so a `.kjq` is unpacked once into a folder in
//! the cache (`config.json`, `tokenizer.json` and f32 `model.safetensors`) and
//! that folder is loaded. The folder is named after the file and its size and
//! modification time, so a changed file is unpacked again.

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use kjarni_transformers::weights::kjq::{self, KjqEncoding};

/// Whether `path` names a `.kjq` file.
pub fn is_kjq(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("kjq"))
}

/// The folder `path` unpacks to under `cache`, unpacked unless it is there.
pub fn unpacked_folder(path: &Path, cache: &Path) -> Result<PathBuf> {
    let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::fs::canonicalize(path)?.hash(&mut hasher);
    meta.len().hash(&mut hasher);
    meta.modified().ok().hash(&mut hasher);
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    let dir = cache
        .join("kjq")
        .join(format!("{stem}-{:016x}", hasher.finish()));
    if dir.join(".complete").exists() {
        return Ok(dir);
    }

    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let unpacked = kjq::unpack(&data).with_context(|| format!("unpacking {}", path.display()))?;
    if unpacked.encoding == KjqEncoding::Kjq8 {
        bail!(
            "{} is a block-quantised .kjq (KJQ8), which only the browser build loads; \
             native builds load KJQ1 files",
            path.display()
        );
    }

    // Written beside the final folder and renamed into place, so a reader never
    // sees half a folder.
    let partial = dir.with_extension(format!("partial-{}", std::process::id()));
    if partial.exists() {
        std::fs::remove_dir_all(&partial)?;
    }
    std::fs::create_dir_all(&partial)?;
    std::fs::write(partial.join("config.json"), &unpacked.config_json)?;
    std::fs::write(partial.join("tokenizer.json"), &unpacked.tokenizer_json)?;
    std::fs::write(partial.join("model.safetensors"), &unpacked.safetensors)?;
    std::fs::write(partial.join(".complete"), b"")?;
    match std::fs::rename(&partial, &dir) {
        Ok(()) => Ok(dir),
        // Another process unpacked the same file first.
        Err(_) if dir.join(".complete").exists() => {
            let _ = std::fs::remove_dir_all(&partial);
            Ok(dir)
        }
        Err(e) => Err(e).with_context(|| format!("moving the unpacked model to {}", dir.display())),
    }
}
