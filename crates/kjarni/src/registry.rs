//! Model registry and management

use anyhow::{Result, anyhow};
use kjarni_transformers::models::watch_downloads;
pub use kjarni_transformers::models::{
    DownloadCancelled, DownloadProgress, DownloadWatch, NotDownloaded, auto_download,
    set_auto_download, set_cache_dir,
};
use kjarni_transformers::models::{
    ModelArchitecture, ModelType, WeightsBuild, download_model_files, format_params, format_size,
    get_default_cache_dir, registry::WeightsFormat,
};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Information about a model for display purposes
#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub model_type: ModelType,
    pub cli_name: String,
    pub architecture: ModelArchitecture,
    pub description: String,
    pub size: String,
    pub params: String,
    pub downloaded: bool,
    pub has_gguf: bool,
}

/// List all available models with their download status
pub fn list_models() -> Vec<ModelEntry> {
    let cache_dir = get_default_cache_dir();

    ModelType::all()
        .filter(|model_type| !model_type.cli_name().is_empty())
        .map(|model_type| {
            let info = model_type.info();
            ModelEntry {
                model_type,
                cli_name: model_type.cli_name().to_string(),
                architecture: info.architecture,
                description: info.description.to_string(),
                size: format_size(info.size_mb),
                params: format_params(info.params_millions),
                downloaded: model_type.is_downloaded(&cache_dir),
                has_gguf: info.paths.gguf_url.is_some(),
            }
        })
        .collect()
}

/// List models filtered by architecture
pub fn list_models_by_architecture(arch: ModelArchitecture) -> Vec<ModelEntry> {
    list_models()
        .into_iter()
        .filter(|m| m.architecture == arch)
        .collect()
}

/// Get detailed info about a specific model
pub fn get_model_info(name: &str) -> Result<ModelEntry> {
    let model_type = ModelType::from_cli_name(name).ok_or_else(|| {
        anyhow!(
            "Unknown model: '{}'. Run 'kjarni model list' to see available models.",
            name
        )
    })?;

    let cache_dir = get_default_cache_dir();
    let info = model_type.info();

    Ok(ModelEntry {
        model_type,
        cli_name: model_type.cli_name().to_string(),
        architecture: info.architecture,
        description: info.description.to_string(),
        size: format_size(info.size_mb),
        params: format_params(info.params_millions),
        downloaded: model_type.is_downloaded(&cache_dir),
        has_gguf: info.paths.gguf_url.is_some(),
    })
}

/// The model and build `name` picks, with `prefer_gguf` standing for a
/// `-gguf` ending when the name has none, resolved against what is on disk.
pub fn resolve_model_build(name: &str, prefer_gguf: bool) -> Result<(ModelType, WeightsBuild)> {
    let (model_type, named) = ModelType::parse_name(name).ok_or_else(|| {
        anyhow!(
            "Unknown model: '{}'. Run 'kjarni model list' to see available models.",
            name
        )
    })?;
    let choice = match named {
        WeightsBuild::Auto if prefer_gguf => WeightsBuild::Gguf,
        named => named,
    };
    let dir = model_type.cache_dir(&get_default_cache_dir());
    Ok((model_type, model_type.resolve_build(&dir, choice)))
}

/// Download a model by name. A plain name downloads the build Kjarni would
/// load (the GGUF, for a model that has one, unless another build is already
/// on disk); `-gguf` or `-full` at the end of the name picks one, as does
/// `prefer_gguf` for the GGUF.
pub async fn download_model(name: &str, prefer_gguf: bool, quiet: bool) -> Result<()> {
    let (model_type, build) = resolve_model_build(name, prefer_gguf)?;

    let cache_dir = get_default_cache_dir();
    let model_dir = model_type.cache_dir(&cache_dir);
    let info = model_type.info();

    let gguf_available = model_type.gguf().is_some();
    let format = if build == WeightsBuild::Gguf {
        WeightsFormat::GGUF
    } else {
        WeightsFormat::SafeTensors
    };

    let banner = download_banner(
        model_type,
        &format,
        prefer_gguf && !gguf_available,
        &model_dir,
        model_type.build_download_bytes(build),
    );
    announce(&mut std::io::stderr(), quiet, &banner)?;

    kjarni_transformers::models::allow_downloads(download_model_files(
        &model_dir,
        &info.paths,
        format,
        quiet,
    ))
    .await?;

    announce(&mut std::io::stderr(), quiet, "\n✓ Download complete!\n")?;

    Ok(())
}

/// The lines printed before a model download starts.
fn download_banner(
    model_type: ModelType,
    format: &WeightsFormat,
    gguf_missing: bool,
    model_dir: &Path,
    bytes: u64,
) -> String {
    let mut text = String::new();
    if gguf_missing {
        text.push_str(
            "! GGUF requested but not available for this model. Downloading SafeTensors.\n",
        );
    }
    let format = if matches!(format, WeightsFormat::GGUF) {
        "GGUF (Optimized)"
    } else {
        "SafeTensors (Standard)"
    };
    text.push_str(&format!(
        "Downloading {}...\n  Repository: {}\n  Format:     {}\n  Size:       ~{}\n  Destination: {}\n\n",
        model_type.cli_name(),
        model_type.repo_id(),
        format,
        format_size((bytes / 1_000_000) as usize),
        model_dir.display()
    ));
    text
}

/// Writes download progress text to `out` unless `quiet` is set. Callers pass stderr,
/// so that stdout carries only a command's result and `kjarni similarity -q` prints a
/// bare number even on the run that downloads the model.
fn announce(out: &mut impl Write, quiet: bool, text: &str) -> std::io::Result<()> {
    if quiet {
        return Ok(());
    }
    out.write_all(text.as_bytes())
}

/// Whether the build `name` picks is downloaded: for a plain name, any build
/// of the model, which it then loads without downloading.
pub fn is_model_downloaded(name: &str) -> Result<bool> {
    let (model_type, build) = resolve_model_build(name, false)?;
    let dir = model_type.cache_dir(&get_default_cache_dir());
    Ok(model_type.has_build(&dir, build))
}

/// About how many bytes downloading the build `name` picks is, from the
/// registry: for a plain name, the build it would download.
pub fn model_download_bytes(name: &str) -> Result<u64> {
    let (model_type, build) = resolve_model_build(name, false)?;
    Ok(model_type.build_download_bytes(build))
}

/// [`download_model`], reporting to and stopped by `watch`. A cancelled
/// download fails with [`DownloadCancelled`]; what arrived stays, and the next
/// download resumes from it.
pub async fn download_model_watched(
    name: &str,
    prefer_gguf: bool,
    watch: std::sync::Arc<DownloadWatch>,
) -> Result<()> {
    watch_downloads(watch, download_model(name, prefer_gguf, true)).await
}

/// Get the cache directory for all models
pub fn cache_dir() -> PathBuf {
    get_default_cache_dir()
}

/// Get the path where a specific model would be stored
pub fn model_path(name: &str) -> Result<PathBuf> {
    let model_type =
        ModelType::from_cli_name(name).ok_or_else(|| anyhow!("Unknown model: '{}'", name))?;

    let cache_dir = get_default_cache_dir();
    Ok(model_type.cache_dir(&cache_dir))
}

fn model_type(name: &str) -> Result<ModelType> {
    ModelType::from_cli_name(name).ok_or_else(|| anyhow!("Unknown model: '{}'", name))
}

/// The bytes in the model's folder, a partial download included; 0 when it
/// has none.
pub fn model_bytes_on_disk(name: &str) -> Result<u64> {
    fn walk(dir: &Path) -> u64 {
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| match e.file_type() {
                Ok(t) if t.is_dir() => walk(&e.path()),
                Ok(_) => e.metadata().map_or(0, |m| m.len()),
                Err(_) => 0,
            })
            .sum()
    }
    Ok(walk(&model_path(name)?))
}

/// Whether the model's folder holds an interrupted download: files, but not
/// all that the build `name` picks loads from. The next download resumes it.
pub fn is_model_partial(name: &str) -> Result<bool> {
    let dir = model_path(name)?;
    let has_any = std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_some());
    Ok(has_any && !is_model_downloaded(name)?)
}

/// Whether the model is loaded in this process.
pub fn is_model_in_use(name: &str) -> Result<bool> {
    Ok(kjarni_transformers::weights::folder_in_use(&model_path(
        name,
    )?))
}

/// Deletes the model's folder, a partial download included, or, for a name
/// that picks a build (`-gguf`, `-full`), only that build's weights. Returns
/// whether there was anything to delete. Refuses while the model is loaded in
/// this process.
pub fn delete_model(name: &str) -> Result<bool> {
    let dir = model_path(name)?;
    if is_model_in_use(name)? {
        anyhow::bail!("{name} is loaded in this process; free it before deleting it");
    }
    if !dir.exists() {
        return Ok(false);
    }
    let (_, named) =
        ModelType::parse_name(name).ok_or_else(|| anyhow!("Unknown model: '{name}'"))?;
    if named == WeightsBuild::Auto {
        std::fs::remove_dir_all(&dir)?;
        return Ok(true);
    }
    // One build's weights; the config and tokenizer stay for the other.
    let mut deleted = false;
    for entry in std::fs::read_dir(&dir)?.flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let is_gguf = file.starts_with(kjarni_transformers::models::GGUF_FILE);
        let is_full = file.starts_with("model.safetensors")
            || file.starts_with("model-") && file.contains(".safetensors");
        if (named == WeightsBuild::Gguf && is_gguf) || (named == WeightsBuild::Full && is_full) {
            std::fs::remove_file(entry.path())?;
            deleted = true;
        }
    }
    Ok(deleted)
}

/// Whether `folder` holds everything the model loads from, as a download
/// leaves it; what [`import_model`] needs.
pub fn folder_holds_model(name: &str, folder: &Path) -> Result<bool> {
    Ok(model_type(name)?.has_files(folder))
}

/// Copies a model from `folder`, such as one copied from another machine's
/// cache, into the cache, for a machine with no connection. `folder` must hold
/// everything the model loads from, as a download would leave it; the files
/// are copied beside the cache and moved into place once all have arrived,
/// replacing what was there. Refuses while the model is loaded.
pub fn import_model(name: &str, folder: &Path) -> Result<()> {
    let model = model_type(name)?;
    if !model.has_files(folder) {
        anyhow::bail!(
            "{} does not hold {name}: it needs config.json, the tokenizer and the weights \
             (model.safetensors, or model.safetensors.index.json and every shard it lists)",
            folder.display()
        );
    }
    if is_model_in_use(name)? {
        anyhow::bail!("{name} is loaded in this process; free it before replacing it");
    }
    let dir = model_path(name)?;
    let parent = dir.parent().ok_or_else(|| anyhow!("no cache folder"))?;
    std::fs::create_dir_all(parent)?;
    let staging = parent.join(format!(".{}.import", model.cache_folder()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                copy(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), target)?;
            }
        }
        Ok(())
    }
    if let Err(e) = copy(folder, &staging) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e.into());
    }
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::rename(&staging, &dir)?;
    Ok(())
}

/// Validate a model name without loading it
pub fn validate_model_name(name: &str) -> bool {
    ModelType::from_cli_name(name).is_some()
}

/// Get all available model names
pub fn all_model_names() -> Vec<String> {
    ModelType::all()
        .filter(|m| !m.cli_name().is_empty())
        .map(|m| m.cli_name().to_string())
        .collect()
}

/// Get models by task group
pub fn list_models_by_group(group: &str) -> Vec<ModelEntry> {
    list_models()
        .into_iter()
        .filter(|m| m.model_type.display_group() == group)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn announce_writes_nothing_when_quiet() {
        let mut out = Vec::new();
        announce(&mut out, true, "Downloading minilm-l6-v2...\n").unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn announce_writes_the_text_when_not_quiet() {
        let mut out = Vec::new();
        announce(&mut out, false, "Downloading minilm-l6-v2...\n").unwrap();
        assert_eq!(out, b"Downloading minilm-l6-v2...\n");
    }

    #[test]
    fn download_banner_for_minilm() {
        let model_type = ModelType::from_cli_name("minilm-l6-v2").unwrap();
        let banner = download_banner(
            model_type,
            &WeightsFormat::SafeTensors,
            true,
            Path::new("/cache/minilm"),
            90_000_000,
        );
        assert_eq!(
            banner,
            "! GGUF requested but not available for this model. Downloading SafeTensors.\n\
             Downloading minilm-l6-v2...\n  \
             Repository: kjarni-ai/all-MiniLM-L6-v2\n  \
             Format:     SafeTensors (Standard)\n  \
             Size:       ~90 MB\n  \
             Destination: /cache/minilm\n\n"
        );
    }

    #[test]
    fn test_list_models_returns_entries() {
        let models = list_models();
        assert!(!models.is_empty(), "Should return at least one model");
    }
    #[test]
    fn test_list_models_all_have_cli_names() {
        let models = list_models();
        for model in &models {
            assert!(
                !model.cli_name.is_empty(),
                "All models should have CLI names"
            );
        }
    }
    #[test]
    fn test_list_models_all_have_descriptions() {
        let models = list_models();
        for model in &models {
            assert!(
                !model.description.is_empty(),
                "Model {} should have a description",
                model.cli_name
            );
        }
    }
    #[test]
    fn test_list_models_all_have_size() {
        let models = list_models();
        for model in &models {
            assert!(
                !model.size.is_empty(),
                "Model {} should have size info",
                model.cli_name
            );
            assert!(
                model.size.contains("MB") || model.size.contains("GB"),
                "Model {} size should be in MB or GB: {}",
                model.cli_name,
                model.size
            );
        }
    }
    #[test]
    fn test_list_models_all_have_params() {
        let models = list_models();
        for model in &models {
            assert!(
                !model.params.is_empty(),
                "Model {} should have params info",
                model.cli_name
            );
            assert!(
                model.params.contains('M') || model.params.contains('B'),
                "Model {} params should be in M or B: {}",
                model.cli_name,
                model.params
            );
        }
    }
    #[test]
    fn test_list_models_contains_known_models() {
        let models = list_models();
        let names: Vec<&str> = models.iter().map(|m| m.cli_name.as_str()).collect();

        assert!(
            names.contains(&"minilm-l6-v2"),
            "Should contain minilm-l6-v2"
        );
        assert!(
            names.contains(&"distilbert-sentiment"),
            "Should contain distilbert-sentiment"
        );
    }
    #[test]
    fn test_list_models_unique_cli_names() {
        let models = list_models();
        let mut names: Vec<&str> = models.iter().map(|m| m.cli_name.as_str()).collect();
        let original_len = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), original_len, "All CLI names should be unique");
    }
    #[test]
    fn test_list_models_by_architecture_bert() {
        let models = list_models_by_architecture(ModelArchitecture::Bert);
        assert!(!models.is_empty(), "Should have BERT models");
        for model in &models {
            assert_eq!(
                model.architecture,
                ModelArchitecture::Bert,
                "All models should be BERT architecture"
            );
        }
    }
    #[test]
    fn test_list_models_by_architecture_llama() {
        let models = list_models_by_architecture(ModelArchitecture::Llama);
        for model in &models {
            assert_eq!(
                model.architecture,
                ModelArchitecture::Llama,
                "All models should be Llama architecture"
            );
        }
    }
    #[test]
    fn test_list_models_by_architecture_t5() {
        let models = list_models_by_architecture(ModelArchitecture::T5);
        for model in &models {
            assert_eq!(
                model.architecture,
                ModelArchitecture::T5,
                "All models should be T5 architecture"
            );
        }
    }
    #[test]
    fn test_list_models_by_architecture_bart() {
        let models = list_models_by_architecture(ModelArchitecture::Bart);
        for model in &models {
            assert_eq!(
                model.architecture,
                ModelArchitecture::Bart,
                "All models should be BART architecture"
            );
        }
    }
    #[test]
    fn test_list_models_by_architecture_filters_correctly() {
        let all_models = list_models();
        let bert_models = list_models_by_architecture(ModelArchitecture::Bert);
        assert!(bert_models.len() <= all_models.len());
        let manual_count = all_models
            .iter()
            .filter(|m| m.architecture == ModelArchitecture::Bert)
            .count();
        assert_eq!(bert_models.len(), manual_count);
    }
    #[test]
    fn test_list_models_by_group_embedding() {
        let models = list_models_by_group("Embedding");
        assert!(!models.is_empty(), "Should have embedding models");
        for model in &models {
            assert_eq!(
                model.model_type.display_group(),
                "Embedding",
                "All models should be in Embedding group"
            );
        }
    }
    #[test]
    fn test_list_models_by_group_classifier() {
        let models = list_models_by_group("Classifier");
        for model in &models {
            assert_eq!(
                model.model_type.display_group(),
                "Classifier",
                "All models should be in Classifier group"
            );
        }
    }
    #[test]
    fn test_list_models_by_group_llm() {
        let models = list_models_by_group("LLM (Decoder)");
        for model in &models {
            assert_eq!(
                model.model_type.display_group(),
                "LLM (Decoder)",
                "All models should be in LLM (Decoder) group"
            );
        }
    }

    #[test]
    fn test_list_models_by_group_unknown() {
        let models = list_models_by_group("NonexistentGroup");
        assert!(models.is_empty(), "Unknown group should return empty list");
    }
    #[test]
    fn test_get_model_info_valid_model() {
        let info = get_model_info("minilm-l6-v2").unwrap();

        assert_eq!(info.cli_name, "minilm-l6-v2");
        assert_eq!(info.architecture, ModelArchitecture::Bert);
        assert!(!info.description.is_empty());
        assert!(!info.size.is_empty());
        assert!(!info.params.is_empty());
    }
    #[test]
    fn test_get_model_info_distilbert() {
        let info = get_model_info("distilbert-sentiment").unwrap();
        assert_eq!(info.cli_name, "distilbert-sentiment");
        assert_eq!(info.architecture, ModelArchitecture::Bert);
    }
    #[test]
    fn test_get_model_info_llama() {
        let info = get_model_info("llama3.2-1b-instruct").unwrap();
        assert_eq!(info.cli_name, "llama3.2-1b-instruct");
        assert_eq!(info.architecture, ModelArchitecture::Llama);
        assert!(info.has_gguf, "Llama models should have GGUF available");
    }
    #[test]
    fn test_get_model_info_unknown_model() {
        let result = get_model_info("nonexistent-model");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Unknown model"));
        assert!(err.contains("nonexistent-model"));
    }
    #[test]
    fn test_get_model_info_empty_name() {
        let result = get_model_info("");
        assert!(result.is_err());
    }
    #[test]
    fn test_get_model_info_case_insensitive() {
        let result_lower = get_model_info("minilm-l6-v2");
        let result_mixed = get_model_info("MiniLM-L6-V2");
        let result_upper = get_model_info("MINILM-L6-V2");
        assert!(result_lower.is_ok());
        assert!(
            result_mixed.is_ok(),
            "Model lookup should be case-insensitive"
        );
        assert!(
            result_upper.is_ok(),
            "Model lookup should be case-insensitive"
        );
        assert_eq!(
            result_lower.unwrap().cli_name,
            result_mixed.unwrap().cli_name
        );
    }

    #[test]
    fn test_validate_model_name_case_insensitive() {
        assert!(validate_model_name("minilm-l6-v2"));
        assert!(validate_model_name("MiniLM-L6-V2"));
        assert!(validate_model_name("MINILM-L6-V2"));
        assert!(!validate_model_name("nonexistent-model"));
        assert!(!validate_model_name(""));
    }
    #[test]
    fn test_validate_model_name_valid() {
        assert!(validate_model_name("minilm-l6-v2"));
        assert!(validate_model_name("distilbert-sentiment"));
        assert!(validate_model_name("llama3.2-1b-instruct"));
    }
    #[test]
    fn test_validate_model_name_invalid() {
        assert!(!validate_model_name("nonexistent-model"));
        assert!(!validate_model_name(""));
        assert!(!validate_model_name("random-string-123"));
    }
    #[test]
    fn test_all_model_names_not_empty() {
        let names = all_model_names();
        assert!(!names.is_empty());
    }
    #[test]
    fn test_all_model_names_no_empty_strings() {
        let names = all_model_names();
        for name in &names {
            assert!(!name.is_empty(), "No empty model names should be returned");
        }
    }

    #[test]
    fn test_all_model_names_unique() {
        let mut names = all_model_names();
        let original_len = names.len();
        names.sort();
        names.dedup();
        assert_eq!(
            names.len(),
            original_len,
            "All model names should be unique"
        );
    }

    #[test]
    fn test_all_model_names_matches_list_models() {
        let names = all_model_names();
        let models = list_models();

        assert_eq!(names.len(), models.len());

        for name in &names {
            assert!(
                models.iter().any(|m| &m.cli_name == name),
                "Name '{}' should be in list_models",
                name
            );
        }
    }

    #[test]
    fn test_is_model_downloaded_valid_name() {
        let result = is_model_downloaded("minilm-l6-v2");
        assert!(result.is_ok());
    }

    #[test]
    fn test_is_model_downloaded_invalid_name() {
        let result = is_model_downloaded("nonexistent-model");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unknown model"));
    }

    #[test]
    fn test_is_model_downloaded_empty_name() {
        let result = is_model_downloaded("");
        assert!(result.is_err());
    }

    #[test]
    fn test_cache_dir_returns_path() {
        let dir = cache_dir();
        assert!(!dir.as_os_str().is_empty());
    }

    #[test]
    fn test_cache_dir_contains_kjarni() {
        let dir = cache_dir();
        let path_str = dir.to_string_lossy();
        assert!(
            path_str.contains("kjarni"),
            "Cache dir should contain 'kjarni': {}",
            path_str
        );
    }

    #[test]
    fn test_cache_dir_is_absolute_or_relative_to_home() {
        let dir = cache_dir();
        assert!(
            dir.components().count() > 1,
            "Cache dir should have multiple components"
        );
    }
    #[test]
    fn test_model_path_valid_model() {
        let path = model_path("minilm-l6-v2").unwrap();

        let cache = cache_dir();
        assert!(
            path.starts_with(&cache),
            "Model path should be under cache dir"
        );

        let path_str = path.to_string_lossy();
        assert!(
            path_str.contains("sentence-transformers") || path_str.contains("MiniLM"),
            "Path should reference the model: {}",
            path_str
        );
    }

    #[test]
    fn test_model_path_invalid_model() {
        let result = model_path("nonexistent-model");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unknown model"));
    }

    #[test]
    fn test_model_path_different_models_different_paths() {
        let path1 = model_path("minilm-l6-v2").unwrap();
        let path2 = model_path("distilbert-sentiment").unwrap();

        assert_ne!(path1, path2, "Different models should have different paths");
    }

    #[test]
    fn test_model_path_consistent() {
        let path1 = model_path("minilm-l6-v2").unwrap();
        let path2 = model_path("minilm-l6-v2").unwrap();

        assert_eq!(path1, path2, "Same model should return consistent path");
    }

    #[test]
    fn test_model_entry_debug() {
        let info = get_model_info("minilm-l6-v2").unwrap();
        let debug_str = format!("{:?}", info);
        assert!(debug_str.contains("minilm-l6-v2"));
        assert!(debug_str.contains("ModelEntry"));
    }

    #[test]
    fn test_model_entry_clone() {
        let info = get_model_info("minilm-l6-v2").unwrap();
        let cloned = info.clone();

        assert_eq!(info.cli_name, cloned.cli_name);
        assert_eq!(info.description, cloned.description);
        assert_eq!(info.size, cloned.size);
        assert_eq!(info.params, cloned.params);
    }

    #[test]
    fn test_llm_models_have_gguf() {
        let llama = get_model_info("llama3.2-1b-instruct").unwrap();
        assert!(llama.has_gguf, "Llama models should have GGUF");
    }

    #[test]
    fn test_embedding_models_no_gguf() {
        let minilm = get_model_info("minilm-l6-v2").unwrap();
        assert!(!minilm.has_gguf, "MiniLM should not have GGUF");
    }

    #[test]
    fn test_has_gguf_matches_info() {
        let models = list_models();

        for model in &models {
            let info = model.model_type.info();
            let expected_has_gguf = info.paths.gguf_url.is_some();
            assert_eq!(
                model.has_gguf, expected_has_gguf,
                "has_gguf mismatch for {}",
                model.cli_name
            );
        }
    }
    #[test]
    fn test_all_listed_models_can_get_info() {
        let models = list_models();

        for model in &models {
            let result = get_model_info(&model.cli_name);
            assert!(
                result.is_ok(),
                "Should be able to get info for listed model: {}",
                model.cli_name
            );
        }
    }

    #[test]
    fn test_all_listed_models_can_get_path() {
        let models = list_models();

        for model in &models {
            let result = model_path(&model.cli_name);
            assert!(
                result.is_ok(),
                "Should be able to get path for listed model: {}",
                model.cli_name
            );
        }
    }

    #[test]
    fn test_all_listed_models_can_check_downloaded() {
        let models = list_models();

        for model in &models {
            let result = is_model_downloaded(&model.cli_name);
            assert!(
                result.is_ok(),
                "Should be able to check download status for: {}",
                model.cli_name
            );
        }
    }

    #[test]
    fn test_model_groups_cover_all_models() {
        let all_models = list_models();
        let groups = ModelType::DISPLAY_GROUPS;

        for model in &all_models {
            let group = model.model_type.display_group();
            assert!(
                groups.contains(&group),
                "Model {} has unknown group: {}",
                model.cli_name,
                group
            );
        }
    }
    #[test]
    fn test_model_with_dots_in_name() {
        let result = get_model_info("llama3.2-1b-instruct");
        assert!(result.is_ok());
    }

    #[test]
    fn test_model_with_numbers() {
        let result = get_model_info("qwen2.5-0.5b-instruct");
        assert!(result.is_ok());
    }
    #[test]
    fn test_whitespace_in_model_name() {
        let result = get_model_info(" minilm-l6-v2 ");
        assert!(
            result.is_err(),
            "Should not accept whitespace in model names"
        );
    }
    #[test]
    fn test_special_characters_in_model_name() {
        let result = get_model_info("model/with/slashes");
        assert!(result.is_err());

        let result = get_model_info("model:with:colons");
        assert!(result.is_err());
    }
    #[test]
    fn test_minilm_model_details() {
        let info = get_model_info("minilm-l6-v2").unwrap();

        assert_eq!(info.architecture, ModelArchitecture::Bert);
        assert!(info.params.contains("22") || info.params.contains("M"));
        assert!(!info.has_gguf);
    }
    #[test]
    fn test_distilbart_model_details() {
        let info = get_model_info("distilbart-cnn").unwrap();

        assert_eq!(info.architecture, ModelArchitecture::Bart);
        assert!(!info.has_gguf);
    }
    #[test]
    fn test_flan_t5_model_details() {
        let info = get_model_info("flan-t5-base").unwrap();

        assert_eq!(info.architecture, ModelArchitecture::T5);
        assert!(!info.has_gguf);
    }

    #[test]
    fn test_whisper_model_details() {
        let info = get_model_info("whisper-small").unwrap();
        assert_eq!(info.architecture, ModelArchitecture::Whisper);
    }
    #[test]
    fn test_phi_model_details() {
        let info = get_model_info("phi3.5-mini").unwrap();
        assert_eq!(info.architecture, ModelArchitecture::Phi3);
        assert!(info.has_gguf, "Phi models should have GGUF");
    }
    #[test]
    fn test_qwen_model_details() {
        let info = get_model_info("qwen2.5-0.5b-instruct").unwrap();
        assert_eq!(info.architecture, ModelArchitecture::Qwen2);
        assert!(info.has_gguf, "Qwen models should have GGUF");
    }
    #[test]
    fn test_cross_encoder_model_details() {
        let info = get_model_info("minilm-l6-v2-cross-encoder").unwrap();
        assert_eq!(info.architecture, ModelArchitecture::Bert);
        assert_eq!(info.model_type.display_group(), "Re-Ranker");
    }
}
