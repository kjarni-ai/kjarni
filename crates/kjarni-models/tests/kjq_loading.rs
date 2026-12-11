//! Loading a `.kjq` model through the shared engine.
//!
//! `.kjq` is the single-file container the browser demos download: config,
//! tokenizer and int8 tensors in one request, 23 MB instead of 88 MB. Until now only
//! `kjarni-wasm` could read it, using its own copy of the encoder stack. These tests
//! cover the engine reading the same file, which is what lets that duplicate go.
//!
//! The files are the published ones, pinned in `tests/golden/kjq.json` and
//! downloaded once; a missing file fails the test.

#[path = "../../../tests/support/golden.rs"]
mod golden;

#[path = "../../../tests/support/registry.rs"]
mod registry;

use kjarni_models::SentenceEncoder;
use kjarni_transformers::models::ModelType;
use kjarni_transformers::pipeline::EncoderLoader;
use kjarni_transformers::traits::Device;
use kjarni_transformers::weights::kjq;

/// A published `.kjq` file, pinned in `tests/golden/kjq.json`, downloaded once.
fn published_kjq(name: &str) -> Vec<u8> {
    let path = golden::path(&golden::load("kjq")[name]);
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

const TEXTS: [&str; 4] = [
    "Hello world",
    "The cat sat on the mat",
    "Reykjavik is the capital of Iceland",
    "What is your refund policy?",
];

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn kjq_bytes() -> Vec<u8> {
    published_kjq("all-MiniLM-L6-v2-q8")
}

fn load_from_kjq(bytes: &[u8]) -> SentenceEncoder {
    let unpacked = kjq::unpack(bytes).expect("unpack .kjq");
    EncoderLoader::load_from_bytes(
        &unpacked.safetensors,
        &unpacked.config_json,
        unpacked.tokenizer_json.as_bytes(),
        Device::Cpu,
        None,
        None,
    )
    .expect("engine loads the unpacked .kjq")
}

#[tokio::test]
async fn engine_loads_a_kjq_model_and_encodes() {
    let bytes = kjq_bytes();

    let encoder = load_from_kjq(&bytes);
    let v = encoder.encode("Hello world").await.expect("encode");

    assert_eq!(v.len(), 384, "MiniLM-L6-v2 produces 384 dimensions");
    assert!(
        v.iter().any(|x| *x != 0.0),
        "embedding is all zeros, so the weights did not arrive"
    );

    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-3,
        "encode() should return a normalized vector, got norm {norm}"
    );
}

#[tokio::test]
async fn kjq_preserves_semantic_ranking() {
    // What the demos depend on is the ordering, not the exact floats.
    let bytes = kjq_bytes();
    let encoder = load_from_kjq(&bytes);

    let query = encoder.encode("How do I get my money back?").await.unwrap();
    let relevant = encoder.encode("What is your refund policy?").await.unwrap();
    let irrelevant = encoder
        .encode("The weather in Reykjavik is unpredictable.")
        .await
        .unwrap();

    let hit = cosine(&query, &relevant);
    let miss = cosine(&query, &irrelevant);

    assert!(
        hit > miss + 0.2,
        "ranking collapsed: relevant={hit:.4}, irrelevant={miss:.4}"
    );
}

#[tokio::test]
async fn int8_quantization_stays_within_a_known_bound() {
    // Same inference code both times; only the weights differ. That isolates the
    // cost of the int8 container from anything the loader might be doing wrong.
    //
    // The bound is deliberately tight around what was measured (0.948 worst case)
    // rather than a comfortable round number: if a change to the exporter or to
    // dequantization makes this worse, that should show up as a failure here rather
    // than as vaguely worse search results in the browser.
    let bytes = kjq_bytes();
    let cache = registry::ensure(ModelType::MiniLML6V2);

    let quantized = load_from_kjq(&bytes);
    let full = SentenceEncoder::from_pretrained(&cache, Device::Cpu, None, None, None)
        .expect("load full-precision model");

    let mut worst = 1.0f32;
    for text in TEXTS {
        let a = quantized.encode(text).await.unwrap();
        let b = full.encode(text).await.unwrap();
        let cos = cosine(&a, &b);
        worst = worst.min(cos);
        assert!(
            cos > 0.94,
            "int8 .kjq drifted from f32 on {text:?}: cosine {cos:.6}"
        );
    }
    eprintln!("worst cosine against full precision: {worst:.6}");
}

// ─── Decoder loading ─────────────────────────────────────────────

#[tokio::test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
async fn decoder_loads_from_kjq_bytes_and_generates() {
    // The browser has no filesystem, so the file-backed loaders cannot be used.
    // `load_from_kjq` is the call it makes: a KJQ8 container keeps its weights in
    // `blocks` rather than in `safetensors`, so `load_from_bytes` cannot see them
    // and fails with a bare "tensor not found".
    use kjarni_transformers::pipeline::DecoderLoader;

    let bytes = published_kjq("qwen05b-q8");

    let unpacked = kjq::unpack(&bytes).expect("unpack .kjq");

    let model: kjarni_models::models::qwen::QwenModel = DecoderLoader::load_from_kjq(
        &unpacked,
        None,
        Some(kjarni_transformers::models::ModelType::Qwen2_5_0_5B_Instruct),
    )
    .expect("decoder loads from .kjq");

    // Loading is only half of it: a model that loads but cannot generate would pass
    // a construction-only assertion.
    use kjarni_transformers::decoder::generator::DecoderGenerator;
    let generator = DecoderGenerator::new(std::sync::Arc::new(model)).expect("generator");

    let config = kjarni_transformers::common::GenerationConfig {
        max_new_tokens: Some(12),
        strategy: kjarni_transformers::common::DecodingStrategy::Greedy,
        ..Default::default()
    };

    // A question puts the answer first. Completing "The capital of Iceland is"
    // instead, PyTorch's own greedy output does not name the city within 12
    // tokens, so that prompt cannot tell a working model from a broken one.
    let out = generator
        .generate("Q: What is the capital of Iceland?\nA:", &config, None)
        .await
        .expect("generation succeeds");

    assert!(
        out.to_lowercase().contains("reykjav"),
        "expected the model to name Reykjavik, got {out:?}"
    );
}
