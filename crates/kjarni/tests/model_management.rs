//! Managing the model cache: the folder in use, a model's bytes on disk, a
//! partial download, delete, import, and loading without downloading. Needs
//! no network. Runs as its own test binary, because it points the whole
//! process at a temporary cache.

use std::path::Path;

use kjarni::registry;
use kjarni_transformers::weights::ModelWeights;

/// The smallest safetensors file: one f32 tensor of one value.
fn safetensors() -> Vec<u8> {
    let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&1f32.to_le_bytes());
    bytes
}

/// What a download of minilm-l6-v2 leaves, in `dir`.
fn model_files(dir: &Path) -> u64 {
    std::fs::create_dir_all(dir).unwrap();
    let files: [(&str, Vec<u8>); 3] = [
        ("config.json", b"{}".to_vec()),
        ("tokenizer.json", b"{}".to_vec()),
        ("model.safetensors", safetensors()),
    ];
    files
        .iter()
        .map(|(name, bytes)| {
            std::fs::write(dir.join(name), bytes).unwrap();
            bytes.len() as u64
        })
        .sum()
}

/// One test, in order, since every step shares the process's cache folder.
#[tokio::test]
async fn the_cache_can_be_listed_imported_deleted_and_kept_offline() {
    let cache = tempfile::tempdir().unwrap();
    registry::set_cache_dir(Some(cache.path().to_path_buf()));
    assert_eq!(registry::cache_dir(), cache.path());

    const NAME: &str = "minilm-l6-v2";
    let folder = registry::model_path(NAME).unwrap();
    assert!(folder.starts_with(cache.path()));

    // Nothing there.
    assert!(!registry::is_model_downloaded(NAME).unwrap());
    assert!(!registry::is_model_partial(NAME).unwrap());
    assert_eq!(registry::model_bytes_on_disk(NAME).unwrap(), 0);
    assert!(!registry::delete_model(NAME).unwrap());

    // An interrupted download: a .part file and no weights.
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("config.json"), b"{}").unwrap();
    std::fs::write(folder.join("model.safetensors.part"), [0u8; 1000]).unwrap();
    assert!(registry::is_model_partial(NAME).unwrap());
    assert!(!registry::is_model_downloaded(NAME).unwrap());
    assert_eq!(registry::model_bytes_on_disk(NAME).unwrap(), 1002);
    assert!(registry::delete_model(NAME).unwrap());
    assert!(!folder.exists());

    // Loading with automatic downloads off fails at once, without fetching.
    registry::set_auto_download(false);
    let err = kjarni::embedder::Embedder::builder(NAME)
        .quiet(true)
        .build()
        .await
        .err()
        .expect("nothing to load");
    assert!(format!("{err:#}").contains("not downloaded"), "{err:#}");
    assert!(!registry::is_model_partial(NAME).unwrap());
    registry::set_auto_download(true);

    // Import refuses a folder without the weights, and leaves nothing.
    let source = tempfile::tempdir().unwrap();
    model_files(source.path());
    std::fs::remove_file(source.path().join("model.safetensors")).unwrap();
    let err = registry::import_model(NAME, source.path()).unwrap_err();
    assert!(
        err.to_string().contains("does not hold minilm-l6-v2"),
        "{err}"
    );
    assert!(!folder.exists());

    // A whole folder imports, and is then the downloaded model.
    let bytes = model_files(source.path());
    registry::import_model(NAME, source.path()).unwrap();
    assert!(registry::is_model_downloaded(NAME).unwrap());
    assert!(!registry::is_model_partial(NAME).unwrap());
    assert_eq!(registry::model_bytes_on_disk(NAME).unwrap(), bytes);

    // Loaded, it cannot be deleted or replaced; freed, it can.
    let weights = ModelWeights::new(&folder).unwrap();
    assert!(registry::is_model_in_use(NAME).unwrap());
    let err = registry::delete_model(NAME).unwrap_err();
    assert!(err.to_string().contains("loaded in this process"), "{err}");
    assert!(registry::import_model(NAME, source.path()).is_err());
    let clone = weights.clone();
    drop(weights);
    assert!(
        registry::is_model_in_use(NAME).unwrap(),
        "a clone still holds it"
    );
    drop(clone);
    assert!(!registry::is_model_in_use(NAME).unwrap());
    assert!(registry::delete_model(NAME).unwrap());
    assert!(!folder.exists());

    // A sharded checkpoint counts as downloaded only with every shard.
    let sharded = tempfile::tempdir().unwrap();
    model_files(sharded.path());
    std::fs::remove_file(sharded.path().join("model.safetensors")).unwrap();
    std::fs::write(
        sharded.path().join("model.safetensors.index.json"),
        br#"{"weight_map":{"a":"model-1.safetensors","b":"model-2.safetensors"}}"#,
    )
    .unwrap();
    std::fs::write(sharded.path().join("model-1.safetensors"), safetensors()).unwrap();
    assert!(registry::import_model(NAME, sharded.path()).is_err());
    std::fs::write(sharded.path().join("model-2.safetensors"), safetensors()).unwrap();
    registry::import_model(NAME, sharded.path()).unwrap();
    assert!(registry::is_model_downloaded(NAME).unwrap());

    // An unknown name is an error everywhere.
    assert!(registry::model_bytes_on_disk("no-such-model").is_err());
    assert!(registry::delete_model("no-such-model").is_err());

    registry::set_cache_dir(None);
    assert_ne!(registry::cache_dir(), cache.path());
}
