//! Behaviour tests for the browser bindings.
//!
//! The bindings only export to JavaScript on wasm32, but the crate builds natively,
//! so what they do is checked here on every `cargo test`.
//!
//! The `.kjq` files are the published ones, pinned in `tests/golden/kjq.json`
//! and downloaded once; a missing file fails the test.
//!
//! Only success paths are exercised here. Every binding reports failure as a
//! `JsValue`, and constructing one panics outside wasm32, so an assertion like
//! "rejects a file that is not .kjq" cannot run on the host. That behaviour is
//! covered a layer down instead, in `kjarni_transformers::weights::kjq`, which is
//! plain Rust and has its own tests for bad magic bytes and truncation.

#[path = "../../../tests/support/golden.rs"]
mod golden;

use kjarni_wasm::{WasmClassifier, WasmModel, WasmReranker};

const EMBED_KJQ: &str = "all-MiniLM-L6-v2-q8";
const RERANK_KJQ: &str = "ms-marco-MiniLM-L-6-v2-q8";
const CLASSIFY_KJQ: &str = "distilbert-sentiment-q8";

/// A published `.kjq` file by its name in `tests/golden/kjq.json`.
fn model_bytes(name: &str) -> Vec<u8> {
    let path = golden::path(&golden::load("kjq")[name]);
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// `encode` returns every vector concatenated, so callers slice by dimension.
fn split(flat: &[f32], count: usize) -> Vec<&[f32]> {
    let dim = flat.len() / count;
    (0..count).map(|i| &flat[i * dim..(i + 1) * dim]).collect()
}

// ─── WasmModel ───────────────────────────────────────────────────

#[test]
fn model_loads_from_kjq_and_encodes() {
    let bytes = model_bytes(EMBED_KJQ);
    let model = WasmModel::from_quantized(&bytes).expect("load .kjq");

    let flat = model
        .encode(vec!["Hello world".into()], true)
        .expect("encode");

    assert_eq!(flat.len(), 384, "MiniLM-L6-v2 produces 384 dimensions");
    assert!(flat.iter().any(|v| *v != 0.0), "all zeros: weights missing");
}

#[test]
fn model_flattens_a_batch_in_input_order() {
    // The demo relies on this: it slices the flat array back into per-sentence
    // vectors by index, so order is part of the contract.
    let bytes = model_bytes(EMBED_KJQ);
    let model = WasmModel::from_quantized(&bytes).unwrap();

    let texts: Vec<String> = vec!["cat".into(), "dog".into(), "quantum physics".into()];
    let flat = model.encode(texts.clone(), true).unwrap();
    assert_eq!(flat.len(), 384 * 3);

    let batched = split(&flat, 3);
    for (i, text) in texts.iter().enumerate() {
        let alone = model.encode(vec![text.clone()], true).unwrap();
        let cos = cosine(batched[i], &alone);
        assert!(
            cos > 0.999,
            "batch position {i} does not match encoding {text:?} alone: cosine {cos:.5}"
        );
    }
}

#[test]
fn model_normalization_flag_is_honoured() {
    let bytes = model_bytes(EMBED_KJQ);
    let model = WasmModel::from_quantized(&bytes).unwrap();

    let normalized = model.encode(vec!["Hello world".into()], true).unwrap();
    let raw = model.encode(vec!["Hello world".into()], false).unwrap();

    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm(&normalized) - 1.0).abs() < 1e-3,
        "normalize=true should give unit length"
    );
    assert!(
        (norm(&raw) - 1.0).abs() > 1e-3,
        "normalize=false should not be unit length"
    );
}

#[test]
fn model_ranks_by_meaning_not_shared_words() {
    let bytes = model_bytes(EMBED_KJQ);
    let model = WasmModel::from_quantized(&bytes).unwrap();

    let flat = model
        .encode(
            vec![
                "How do I get my money back?".into(),
                "What is your refund policy?".into(),
                "The weather in Reykjavik is unpredictable.".into(),
            ],
            true,
        )
        .unwrap();
    let v = split(&flat, 3);

    assert!(
        cosine(v[0], v[1]) > cosine(v[0], v[2]) + 0.2,
        "the refund sentence should rank far above the weather one"
    );
}

// ─── WasmReranker ────────────────────────────────────────────────

#[test]
fn reranker_puts_the_paraphrase_above_the_keyword_decoy() {
    // This is the example the demo ships and the blog post describes: the winner
    // contains neither "cancel" nor "subscription", and the decoy contains both.
    let bytes = model_bytes(RERANK_KJQ);
    let reranker = WasmReranker::load(&bytes).expect("load cross-encoder");

    let paraphrase = reranker
        .score(
            "how do I cancel my subscription",
            "To end your plan, go to Settings and choose Close account.",
        )
        .unwrap();
    let decoy = reranker
        .score(
            "how do I cancel my subscription",
            "Cancellation of orders is handled by the warehouse team.",
        )
        .unwrap();

    assert!(
        paraphrase > decoy,
        "keyword decoy outranked the paraphrase: {paraphrase:.3} vs {decoy:.3}"
    );
}

#[test]
fn reranker_scores_are_deterministic() {
    let bytes = model_bytes(RERANK_KJQ);
    let reranker = WasmReranker::load(&bytes).unwrap();

    let a = reranker
        .score("capital of Iceland", "Reykjavik is the capital.")
        .unwrap();
    let b = reranker
        .score("capital of Iceland", "Reykjavik is the capital.")
        .unwrap();
    assert_eq!(a, b);
}

// ─── WasmClassifier ──────────────────────────────────────────────

fn classifier() -> WasmClassifier {
    let bytes = model_bytes(CLASSIFY_KJQ);
    WasmClassifier::load_core(&bytes).expect("load classifier")
}

#[test]
fn classifier_reports_its_labels() {
    let clf = classifier();
    assert_eq!(clf.num_labels(), 2);
    assert_eq!(
        clf.labels(),
        vec!["NEGATIVE".to_string(), "POSITIVE".to_string()]
    );
}

#[test]
fn classifier_separates_positive_from_negative() {
    let clf = classifier();

    let positive = clf
        .classify_core("I love this, it is absolutely wonderful.")
        .unwrap();
    let negative = clf
        .classify_core("This is terrible and I want my money back.")
        .unwrap();

    assert_eq!(positive[0].label, "POSITIVE", "got {positive:?}");
    assert_eq!(negative[0].label, "NEGATIVE", "got {negative:?}");
    assert!(
        positive[0].score > 0.9,
        "weak confidence: {:?}",
        positive[0]
    );
    assert!(
        negative[0].score > 0.9,
        "weak confidence: {:?}",
        negative[0]
    );
}

#[test]
fn classifier_returns_every_label_highest_first() {
    let clf = classifier();
    let results = clf.classify_core("The film was fine.").unwrap();

    assert_eq!(results.len(), 2, "both labels should be present");
    assert!(
        results[0].score >= results[1].score,
        "results are not sorted: {results:?}"
    );

    let total: f32 = results.iter().map(|r| r.score).sum();
    assert!(
        (total - 1.0).abs() < 0.01,
        "softmax scores should sum to 1, got {total}"
    );
}

#[test]
fn classifier_index_points_into_labels() {
    // The demo will map index back onto labels(), so they have to agree.
    let clf = classifier();
    let labels = clf.labels();

    for r in clf.classify_core("Wonderful experience.").unwrap() {
        assert_eq!(
            labels[r.index], r.label,
            "index {} does not name {}",
            r.index, r.label
        );
    }
}

#[test]
fn classifier_batch_returns_one_result_per_input_in_order() {
    let clf = classifier();

    let texts = vec![
        "Absolutely fantastic, exceeded expectations.".to_string(),
        "Worst purchase of my life.".to_string(),
        "I am delighted with it.".to_string(),
    ];
    let out = clf.classify_batch_core(&texts).unwrap();

    assert_eq!(out.len(), texts.len(), "one result per input");
    assert_eq!(out[0].label, "POSITIVE");
    assert_eq!(out[1].label, "NEGATIVE");
    assert_eq!(out[2].label, "POSITIVE");
}

#[test]
fn classifier_batch_matches_classifying_one_at_a_time() {
    // Batching must not change the answer.
    let clf = classifier();

    let texts = vec![
        "A genuinely great product.".to_string(),
        "Completely useless.".to_string(),
    ];
    let batched = clf.classify_batch_core(&texts).unwrap();

    for (i, text) in texts.iter().enumerate() {
        let alone = clf.classify_core(text).unwrap();
        assert_eq!(
            batched[i].label, alone[0].label,
            "batch disagrees on {text:?}"
        );
        assert!(
            (batched[i].score - alone[0].score).abs() < 1e-4,
            "batch score drifted on {text:?}"
        );
    }
}

#[test]
fn classifier_rejects_an_embedding_model() {
    // A sentence encoder has no classification head; loading one must fail rather
    // than silently produce meaningless labels.
    let bytes = model_bytes(EMBED_KJQ);
    assert!(
        WasmClassifier::load_core(&bytes).is_err(),
        "an embedding model must not load as a classifier"
    );
}

// ─── WasmChat ────────────────────────────────────────────────────

const CHAT_KJQ: &str = "qwen05b-q8";

/// The chat model, loaded once for the whole binary.
///
/// Loading it per test would mean reading 500MB from disk and dequantising half a
/// billion int8 weights to f32 each time, several times over in parallel: a few
/// gigabytes of resident memory and most of the runtime.
/// Generation is not re-entrant either, so the mutex is doing real work rather than
/// just satisfying `Sync`.
fn chat() -> std::sync::MutexGuard<'static, kjarni_wasm::WasmChat> {
    use std::sync::{Mutex, OnceLock};
    static CHAT: OnceLock<Mutex<kjarni_wasm::WasmChat>> = OnceLock::new();

    CHAT.get_or_init(|| {
        let bytes = model_bytes(CHAT_KJQ);
        Mutex::new(
            kjarni_wasm::WasmChat::load_core(&bytes, Some("qwen2.5-0.5b-instruct"))
                .expect("load chat"),
        )
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_loads_and_reports_its_context_window() {
    let chat = chat();
    assert_eq!(chat.context_size(), 32768, "Qwen2.5 has a 32K window");
}

#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_generates_a_factual_completion() {
    // Greedy, so this is deterministic. A weaker assertion than it looks: what it
    // really catches is the decode loop producing garbage, which is the failure mode
    // a broken KV cache or sampler actually gives.
    let chat = chat();

    // A question puts the answer first; a bare "The capital of Iceland is" makes
    // even PyTorch continue as a quiz before naming the city.
    let out = chat
        .generate_core("Q: What is the capital of Iceland?\nA:", 16, 0.0)
        .unwrap();
    assert!(
        out.to_lowercase().contains("reykjav"),
        "expected the model to name Reykjavik, got {out:?}"
    );
}

#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_is_deterministic_at_temperature_zero() {
    let chat = chat();

    let a = chat.generate_core("Count: one, two,", 12, 0.0).unwrap();
    let b = chat.generate_core("Count: one, two,", 12, 0.0).unwrap();
    assert_eq!(a, b, "greedy decoding should not vary between calls");
}

#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_respects_max_new_tokens() {
    let chat = chat();

    let short = chat
        .generate_core("Tell me about Iceland.", 8, 0.0)
        .unwrap();
    let long = chat
        .generate_core("Tell me about Iceland.", 48, 0.0)
        .unwrap();
    assert!(
        long.len() > short.len(),
        "a larger budget should produce more text: {} vs {}",
        short.len(),
        long.len()
    );
}

#[test]
fn chat_rejects_an_encoder_model() {
    // MiniLM has no decoder; loading it as a chat model must fail rather than
    // produce nonsense.
    let bytes = model_bytes(EMBED_KJQ);
    assert!(kjarni_wasm::WasmChat::load_core(&bytes, None).is_err());
}

/// Generation must hand tokens out as they are decoded, not in one lump.
///
/// Counting callbacks is what checks this. Asserting only on the returned text
/// would pass just as happily if `generate_core` drained the channel after the
/// whole loop, when a caller could show nothing until the reply was finished.
#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_streams_tokens_as_they_are_generated() {
    let chat = chat();

    let mut pieces: Vec<String> = Vec::new();
    let text = chat
        .generate_stream_core("Count: one, two,", 12, 0.0, |piece| {
            pieces.push(piece.to_string())
        })
        .expect("generation succeeds");

    assert!(
        pieces.len() > 1,
        "expected several streamed pieces, got {}: {pieces:?}",
        pieces.len()
    );
    assert_eq!(
        pieces.concat(),
        text,
        "the streamed pieces must reconstruct exactly what was returned"
    );
}

/// Streaming and non-streaming must produce identical text.
#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn streaming_and_batched_generation_agree() {
    let chat = chat();

    let batched = chat
        .generate_core("The capital of Iceland is", 12, 0.0)
        .unwrap();
    let streamed = chat
        .generate_stream_core("The capital of Iceland is", 12, 0.0, |_| {})
        .unwrap();

    assert_eq!(
        batched, streamed,
        "greedy decoding must not vary by call path"
    );
}

/// Prefix reuse in the browser path.
///
/// `WasmChat` calls `run_generation_loop` directly rather than going through
/// `DecoderGenerator::stream`, because wasm has no blocking pool for
/// `spawn_blocking`, so the native wiring did not reach it and this needed its own.
/// A tab is one conversation, which is the shape the cache serves.
///
/// Loads its own instance rather than sharing `chat()`: enabling the cache needs
/// `&mut`, and it would otherwise leak into every other test in this binary.
#[test]
#[ignore = "downloads qwen05b-q8.kjq (530 MB)"]
fn chat_prefix_cache_is_off_by_default_and_does_not_change_output() {
    let bytes = model_bytes(CHAT_KJQ);

    // A long shared head, so the second call has something worth skipping.
    let shared = "Reference: Paris is the capital of France. Berlin is the capital \
                  of Germany. Rome is the capital of Italy. "
        .repeat(8);
    let prompt = format!("{shared}\nThe capital of Iceland is");

    let plain = kjarni_wasm::WasmChat::load_core(&bytes, Some("qwen2.5-0.5b-instruct"))
        .expect("load plain chat");
    assert!(
        !plain.has_prefix_cache(),
        "prefix reuse must be off until asked for"
    );
    let expected = plain.generate_core(&prompt, 16, 0.0).unwrap();

    let mut cached = kjarni_wasm::WasmChat::load_core(&bytes, Some("qwen2.5-0.5b-instruct"))
        .expect("load cached chat");
    cached.enable_prefix_cache(0).expect("enable prefix cache");
    assert!(cached.has_prefix_cache(), "prefix reuse should be on");

    let first = cached.generate_core(&prompt, 16, 0.0).unwrap();
    assert_eq!(
        expected, first,
        "a cold prefix cache changed the browser path's output"
    );

    // Same head, different tail: this is the call that should reuse.
    let second_prompt = format!("{shared}\nThe capital of Norway is");
    let reference = plain.generate_core(&second_prompt, 16, 0.0).unwrap();
    let warm = cached.generate_core(&second_prompt, 16, 0.0).unwrap();
    assert_eq!(
        reference, warm,
        "reusing a prefix changed the browser path's answer"
    );
}

// ─── Transcriber ─────────────────────────────────────────────────

/// whisper-tiny as an f32 `.kjq`, the model exactly as trained. Built here from
/// the pinned safetensors in the layout `quantize_model.py --format f32` writes:
/// `KJQ1`, the config and tokenizer as length-prefixed strings, then each tensor
/// by name as its name, shape, a zero "quantised" flag and its f32 values.
fn whisper_tiny_kjq() -> Vec<u8> {
    let dir = golden::model(
        "openai/whisper-tiny",
        "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        &["config.json", "tokenizer.json", "model.safetensors"],
    );
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let put = |out: &mut Vec<u8>, bytes: &[u8]| {
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    };
    let weights = read("model.safetensors");
    let tensors = safetensors::SafeTensors::deserialize(&weights).unwrap();
    let mut names = tensors.names();
    names.sort();

    let mut out = b"KJQ1".to_vec();
    put(&mut out, &read("config.json"));
    put(&mut out, &read("tokenizer.json"));
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    for name in names {
        let t = tensors.tensor(name).unwrap();
        assert_eq!(t.dtype(), safetensors::Dtype::F32, "{name}");
        put(&mut out, name.as_bytes());
        out.extend_from_slice(&(t.shape().len() as u32).to_le_bytes());
        for d in t.shape() {
            out.extend_from_slice(&(*d as u32).to_le_bytes());
        }
        out.push(0);
        out.extend_from_slice(t.data());
    }
    out
}

fn transcriber() -> kjarni_wasm::WasmTranscriber {
    kjarni_wasm::WasmTranscriber::load_core(&whisper_tiny_kjq()).expect("load whisper .kjq")
}

fn fixture_audio(name: &str) -> Vec<f32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni/tests/fixtures")
        .join(name);
    let bytes = std::fs::read(&path).expect("audio fixture");
    let format = path
        .extension()
        .and_then(|e| e.to_str())
        .expect("extension");
    kjarni_wasm::decode_audio(&bytes, format).expect("decode audio")
}

/// The transcripts are what native `WhisperModel::from_pretrained` writes for
/// openai/whisper-tiny on the same audio.
#[test]
#[ignore = "downloads whisper-tiny"]
fn transcriber_matches_native_whisper_tiny() {
    let t = transcriber();
    assert!(t.is_multilingual());
    let out = t
        .transcribe_core(
            &fixture_audio("speech.wav"),
            None,
            false,
            false,
            |_, _, _| {},
        )
        .unwrap();
    assert_eq!(
        out.text,
        "And so my fellow Americans ask not what your country can do for you, \
         ask what you can do for your country."
    );
    assert_eq!(out.language, "en");
    assert_eq!(out.segments.len(), 1);
}

#[test]
#[ignore = "downloads whisper-tiny"]
fn transcriber_reads_a_whole_file_past_thirty_seconds() {
    let t = transcriber();
    let samples = fixture_audio("gettysburg_40s.mp3");
    assert_eq!(samples.len() / 16_000, 40);
    let mut stages = Vec::new();
    let out = t
        .transcribe_core(
            &samples,
            Some("en".into()),
            false,
            true,
            |stage, done, total| stages.push((stage.to_string(), done, total)),
        )
        .unwrap();
    assert!(
        out.text.ends_with(
            "a new nation conceived in liberty and dedicated to the proposition \
             that all men are created equal. Now we are in"
        ),
        "{}",
        out.text
    );
    let names: Vec<(&str, usize, usize)> = stages
        .iter()
        .map(|(s, d, t)| (s.as_str(), *d, *t))
        .collect();
    assert_eq!(
        names,
        [("encoding", 0, 2), ("encoding", 1, 2), ("decoding", 0, 2)]
    );
    assert!(out.segments.len() > 2, "timestamps give timed segments");
    for pair in out.segments.windows(2) {
        assert!(pair[0].start <= pair[1].start);
    }
    assert!(
        out.segments
            .iter()
            .all(|s| s.end <= 40.0 && s.start < s.end)
    );
}

#[test]
fn transcriber_rejects_a_model_that_is_not_whisper() {
    let bytes = model_bytes(CLASSIFY_KJQ);
    let err = kjarni_wasm::WasmTranscriber::load_core(&bytes)
        .err()
        .expect("a classifier is not Whisper");
    assert!(err.to_string().contains("not Whisper"), "{err}");
}
