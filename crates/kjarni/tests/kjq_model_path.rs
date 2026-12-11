//! A `.kjq` file loads wherever a model folder does.
//!
//! The tiny fixtures are packed into `.kjq` here, with the format's writer
//! written out from its specification (`kjarni_transformers::weights::kjq`),
//! so the test needs no model download and no Python.

use std::path::{Path, PathBuf};

use kjarni::{Classifier, Embedder};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/tests/tiny")
        .join(name)
}

/// A fresh, empty folder for one test's cache.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kjarni-kjq-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The f32 tensors of a safetensors file, by name, in file order.
fn read_safetensors(path: &Path) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut out: Vec<_> = header
        .into_iter()
        .filter(|(k, _)| k != "__metadata__")
        .map(|(name, v)| {
            assert_eq!(v["dtype"], "F32", "{name}");
            let shape = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            let [a, b] = [0, 1].map(|i| v["data_offsets"][i].as_u64().unwrap() as usize);
            let values = data[a..b]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            (a, (name, shape, values))
        })
        .collect();
    out.sort_by_key(|(a, _)| *a);
    out.into_iter().map(|(_, t)| t).collect()
}

/// `folder` packed as a KJQ1 file; 2-D tensors as int8 when `int8` is set.
fn pack(folder: &Path, int8: bool, out: &Path) {
    let mut f = Vec::new();
    let put_str = |f: &mut Vec<u8>, s: &[u8]| {
        f.extend((s.len() as u32).to_le_bytes());
        f.extend(s);
    };
    f.extend(b"KJQ1");
    put_str(&mut f, &std::fs::read(folder.join("config.json")).unwrap());
    put_str(
        &mut f,
        &std::fs::read(folder.join("tokenizer.json")).unwrap(),
    );
    let tensors = read_safetensors(&folder.join("model.safetensors"));
    f.extend((tensors.len() as u32).to_le_bytes());
    for (name, shape, values) in tensors {
        put_str(&mut f, name.as_bytes());
        f.extend((shape.len() as u32).to_le_bytes());
        for d in &shape {
            f.extend((*d as u32).to_le_bytes());
        }
        if int8 && shape.len() == 2 {
            f.push(1);
            let max = values.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
            f.extend(scale.to_le_bytes());
            f.extend(
                values
                    .iter()
                    .map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8 as u8),
            );
        } else {
            f.push(0);
            for v in values {
                f.extend(v.to_le_bytes());
            }
        }
    }
    std::fs::write(out, f).unwrap();
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

async fn embed(path: &Path, cache: &Path) -> Vec<f32> {
    let e = Embedder::from_path(path)
        .cpu()
        .cache_dir(cache)
        .quiet(true)
        .build()
        .await
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    e.embed("A small model in one file.").await.unwrap()
}

/// Stored as f32, the `.kjq` is the folder's model exactly; stored as int8,
/// within the error int8 brings.
#[tokio::test]
async fn an_embedder_loads_from_a_kjq_file() {
    let cache = scratch("embedder");
    let folder = fixture("bert");
    let want = embed(&folder, &cache).await;

    let f32_file = cache.join("bert-f32.kjq");
    pack(&folder, false, &f32_file);
    assert_eq!(worst(&embed(&f32_file, &cache).await, &want), 0.0);

    let int8_file = cache.join("bert-int8.kjq");
    pack(&folder, true, &int8_file);
    let got = embed(&int8_file, &cache).await;
    let d = worst(&got, &want);
    assert!(d > 0.0 && d < 0.05, "int8 differs from f32 by {d}");

    // Loaded again, the unpacked folder is reused, not written a second time.
    let unpacked: Vec<_> = std::fs::read_dir(cache.join("kjq")).unwrap().collect();
    assert_eq!(unpacked.len(), 2, "{unpacked:?}");
    assert_eq!(embed(&int8_file, &cache).await, got);
    assert_eq!(std::fs::read_dir(cache.join("kjq")).unwrap().count(), 2);
    let _ = std::fs::remove_dir_all(&cache);
}

#[tokio::test]
async fn a_classifier_loads_from_a_kjq_file() {
    let cache = scratch("classifier");
    let folder = fixture("distilbert-classifier");
    let load = |path: PathBuf| {
        let cache = cache.clone();
        async move {
            Classifier::from_path(&path)
                .cpu()
                .cache_dir(&cache)
                .quiet(true)
                .build()
                .await
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }
    };
    let text = "Arrived late but works well.";
    let want = load(folder.clone()).await.classify(text).await.unwrap();
    let file = cache.join("classifier.kjq");
    pack(&folder, false, &file);
    let got = load(file).await.classify(text).await.unwrap();
    assert_eq!(got.all_scores, want.all_scores);
    let _ = std::fs::remove_dir_all(&cache);
}

/// A block-quantised file, which only the browser build reads, says so.
#[tokio::test]
async fn a_kjq8_file_is_refused_with_a_reason() {
    let cache = scratch("kjq8");
    let file = cache.join("decoder.kjq");
    let mut f = b"KJQ8".to_vec();
    for s in [b"{}".as_slice(), b"{}".as_slice()] {
        f.extend((s.len() as u32).to_le_bytes());
        f.extend(s);
    }
    f.extend(0u32.to_le_bytes());
    std::fs::write(&file, f).unwrap();
    let err = Embedder::from_path(&file)
        .cache_dir(&cache)
        .quiet(true)
        .build()
        .await
        .err()
        .expect("a KJQ8 file must not load");
    let err = format!("{err:?}");
    assert!(
        err.contains("KJQ8") || err.contains("block-quantised"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&cache);
}
