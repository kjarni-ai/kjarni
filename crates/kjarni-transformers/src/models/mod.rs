pub mod base;
pub mod builds;
pub mod registry;

// Re-export commonly used items
pub use base::LanguageModel;
pub use builds::{GGUF_FILE, GgufBuild, WeightsBuild};

pub use registry::{
    ModelArchitecture, ModelInfo, ModelPaths, ModelTask, ModelType, format_params, format_size,
    get_default_cache_dir,
};

#[cfg(not(target_arch = "wasm32"))]
pub use registry::{
    DownloadCancelled, DownloadProgress, DownloadWatch, NotDownloaded, allow_downloads,
    auto_download, download_file, download_model_files, download_sharded_weights,
    set_auto_download, set_cache_dir, watch_downloads,
};

#[cfg(test)]
mod tests;
