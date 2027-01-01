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

use kjarni_wasm::{
    WasmClassifier, WasmClip, WasmModel, WasmReranker, WasmTranslator, cluster_core,
    marian_tokenizer_json_core,
};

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

/// whisper-tiny as an f32 `.kjq`, the model exactly as trained.
fn whisper_tiny_kjq() -> Vec<u8> {
    f32_kjq(
        "openai/whisper-tiny",
        "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
    )
}

/// A pinned checkpoint as an f32 `.kjq`, in the layout `quantize_model.py
/// --format f32` writes: `KJQ1`, the config and tokenizer as length-prefixed
/// strings, then each tensor by name as its name, shape, a zero "quantised"
/// flag and its f32 values.
fn f32_kjq(repo: &str, revision: &str) -> Vec<u8> {
    let dir = golden::model(
        repo,
        revision,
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
        // Integer buffers such as `position_ids` go in as f32, as the script
        // writes them.
        let values: std::borrow::Cow<[u8]> = match t.dtype() {
            safetensors::Dtype::F32 => t.data().into(),
            safetensors::Dtype::I64 => t
                .data()
                .chunks_exact(8)
                .flat_map(|b| (i64::from_le_bytes(b.try_into().unwrap()) as f32).to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
            other => panic!("{name} is {other:?}"),
        };
        put(&mut out, name.as_bytes());
        out.extend_from_slice(&(t.shape().len() as u32).to_le_bytes());
        for d in t.shape() {
            out.extend_from_slice(&(*d as u32).to_le_bytes());
        }
        out.push(0);
        out.extend_from_slice(&values);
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

// ─── WasmSpeaker ─────────────────────────────────────────────────

/// Kokoro's safetensors folder (config.json, model.safetensors,
/// voices.safetensors, lexicon_en.json): `KJARNI_KOKORO_DIR`, or the cache.
fn kokoro_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("KJARNI_KOKORO_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".cache/kjarni/kjarni-ai_Kokoro-82M"))
        })?;
    dir.join("lexicon_en.json").exists().then_some(dir)
}

fn load_speaker() -> Option<kjarni_wasm::WasmSpeaker> {
    let dir = kokoro_dir()?;
    let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
    let config = String::from_utf8(read("config.json")).unwrap();
    let mut speaker = kjarni_wasm::WasmSpeaker::load_core(
        &config,
        &read("model.safetensors"),
        &read("voices.safetensors"),
    )
    .expect("load speaker");
    let lexicon = String::from_utf8(read("lexicon_en.json")).unwrap();
    speaker
        .load_lexicon_core(&lexicon, false)
        .expect("load lexicon");
    Some(speaker)
}

#[test]
fn speaker_phonemizes_from_a_lexicon_string() {
    let Some(speaker) = load_speaker() else {
        return;
    };
    let p = speaker
        .phonemize_core("I never said she stole the money.")
        .unwrap();
    assert_eq!(p, "ˌI nˈɛvəɹ sˈɛd ʃi stˈOl ðə mˈʌni.");
}

/// With spaCy's tagger loaded, a heteronym is read by its part of speech,
/// as misaki reads it: "close" here is the adjective, not the verb.
#[test]
fn speaker_reads_heteronyms_once_the_tagger_is_loaded() {
    let Some(mut speaker) = load_speaker() else {
        return;
    };
    let Ok(tagger) = std::fs::read(kokoro_dir().unwrap().join("tagger_en.safetensors")) else {
        return;
    };
    let text = "Keep your friends close.";
    assert_eq!(
        speaker.phonemize_core(text).unwrap(),
        "kˈip jʊɹ fɹˈɛndz klˈOz."
    );
    speaker.load_tagger_core(&tagger).unwrap();
    assert_eq!(
        speaker.phonemize_core(text).unwrap(),
        "kˈip jʊɹ fɹˈɛndz klˈOs."
    );
}

/// byt5-g2p-tiny's three files from the cache, where `kjarni model
/// download byt5-g2p-tiny` puts them.
fn byt5_tiny() -> Option<(Vec<u8>, String, String)> {
    let dir = std::path::PathBuf::from(std::env::var_os("HOME")?)
        .join(".cache/kjarni/kjarni-ai_g2p_multilingual_byT5_tiny_8_layers_100");
    let read = |f: &str| std::fs::read(dir.join(f)).ok();
    Some((
        read("model.safetensors")?,
        String::from_utf8(read("config.json")?).ok()?,
        String::from_utf8(read("tokenizer_config.json")?).ok()?,
    ))
}

/// Words the dictionaries lack are listed, so a page downloads byt5-g2p
/// only when it needs it; with it loaded they are read, as natively.
#[test]
fn speaker_reads_missing_words_once_the_fallback_is_loaded() {
    let (Some(mut speaker), Some((weights, config, tokenizer))) = (load_speaker(), byt5_tiny())
    else {
        return;
    };
    let text = "I asked Kjarni about Zyxtronics.";
    assert!(
        speaker
            .missing_words_core("I never said she stole the money.")
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        speaker.missing_words_core(text).unwrap(),
        ["Kjarni", "Zyxtronics"]
    );
    let without = speaker.phonemize_core(text).unwrap();
    assert_eq!(without, "ˌI ˈæskt  əbˈWt .");

    speaker
        .load_fallback_core(&weights, &config, &tokenizer)
        .unwrap();
    // transformers gives ˈkjɑɹni and ˌzɪkˈstɹɑnɪks for these words with the
    // authors' prompt; the G2P maps them onto Kokoro's symbols.
    let with = speaker.phonemize_core(text).unwrap();
    assert_eq!(with, "ˌI ˈæskt kjˈɑɹni əbˈWt zˌɪkstɹˈɑnɪks.");
    // Loading the fallback does not change what is missing.
    assert_eq!(
        speaker.missing_words_core(text).unwrap(),
        ["Kjarni", "Zyxtronics"]
    );
}

#[test]
fn speaker_predict_then_decode_is_speak() {
    let Some(speaker) = load_speaker() else {
        return;
    };
    let p = speaker
        .phonemize_core("I never said she stole the money.")
        .unwrap();
    let direct = speaker.speak_phonemes_core(&p, "af_heart", 1.0, 7).unwrap();
    let prosody = speaker.predict_core(&p, "af_heart", 1.0).unwrap();
    let split = speaker.decode_core(&prosody, 7).unwrap();
    assert_eq!(direct, split, "predict + decode must equal speak_phonemes");
}

#[test]
fn speaker_edits_change_the_audio_and_durations_stay_consistent() {
    let Some(speaker) = load_speaker() else {
        return;
    };
    let p = speaker.phonemize_core("I never said.").unwrap();
    let mut prosody = speaker.predict_core(&p, "af_heart", 1.0).unwrap();
    let before = speaker.decode_core(&prosody, 7).unwrap();
    assert_eq!(prosody.symbols_core().len(), prosody.durations_core().len());

    // Same durations through the resampler: nothing changes.
    let same = prosody.durations_core();
    prosody.set_durations_core(&same).unwrap();
    assert_eq!(speaker.decode_core(&prosody, 7).unwrap(), before);

    // Longer tokens: longer audio, and the arrays still decode.
    let longer: Vec<u32> = same.iter().map(|d| d * 2).collect();
    prosody.set_durations_core(&longer).unwrap();
    assert_eq!(
        prosody.f0_core().len(),
        2 * longer.iter().sum::<u32>() as usize
    );
    let after = speaker.decode_core(&prosody, 7).unwrap();
    assert!(after.len() > before.len() * 3 / 2);
}

/// Kokoro from a `.kjq` (the tiny one in kjarni-models' testdata), with a
/// voice added after loading, as the speech demo does it.
#[test]
fn speaker_loads_a_kjq_and_adds_voices() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/models/kokoro/testdata");
    let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
    let voices = read("voices.safetensors");
    let mut speaker =
        kjarni_wasm::WasmSpeaker::load_core("", &read("model.kjq"), &voices).expect("load .kjq");
    assert_eq!(speaker.voices(), ["tiny_a"]);

    let st = safetensors::SafeTensors::deserialize(&voices).unwrap();
    let pack = st.tensor("tiny_a").unwrap();
    let view =
        safetensors::tensor::TensorView::new(pack.dtype(), pack.shape().to_vec(), pack.data())
            .unwrap();
    let file = safetensors::serialize([("tiny_c", view)], None).unwrap();
    speaker.add_voices_core(&file).unwrap();
    assert_eq!(speaker.voices(), ["tiny_a", "tiny_c"]);

    let a = speaker
        .speak_phonemes_core("həlˈO wˈɜɹld.", "tiny_a", 1.0, 3)
        .unwrap();
    let c = speaker
        .speak_phonemes_core("həlˈO wˈɜɹld.", "tiny_c", 1.0, 3)
        .unwrap();
    assert!(!a.is_empty() && a.iter().all(|x| x.is_finite()));
    assert_eq!(a, c);
}

// ─── Diarizer ────────────────────────────────────────────────────

/// kjarni-ai/Nemotron-3-Diarization, NVIDIA's checkpoint unchanged.
fn diarizer() -> kjarni_wasm::WasmDiarizer {
    let dir = golden::model(
        "kjarni-ai/Nemotron-3-Diarization",
        "909e3bf5e30bdad58344bfc9e3cfec37ee3cb392",
        &["config.json", "model.safetensors"],
    );
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let weights = std::fs::read(dir.join("model.safetensors")).unwrap();
    kjarni_wasm::WasmDiarizer::load_core(&config, &weights).expect("load the diarizer")
}

/// The turns transformers' `processor.extract_speaker_dict` gives on
/// `two_speakers.flac` (Kennedy, a LibriVox reader, Kennedy again), and its
/// probabilities at three frames: the references the native diarizer test
/// holds to.
#[test]
#[ignore = "downloads Nemotron 3 Diarization (397 MB)"]
fn diarizer_matches_transformers() {
    let d = diarizer();
    assert_eq!(d.max_speakers(), 8);
    let audio = fixture_audio("two_speakers.flac");

    let mut chunks = Vec::new();
    let turns = d
        .diarize_core(&audio, |done, total| chunks.push((done, total)))
        .unwrap();
    assert_eq!(chunks, [(0, 2), (1, 2)]);
    let want = [
        (0, 0.32, 2.35),
        (0, 3.28, 4.77),
        (0, 5.36, 10.64),
        (1, 11.75, 13.40),
        (1, 15.34, 29.00),
        (0, 29.81, 31.84),
        (0, 32.79, 34.16),
        (0, 34.88, 35.00),
    ];
    let mut got: Vec<_> = turns.iter().map(|t| (t.speaker, t.start, t.end)).collect();
    got.sort_by(|a, b| a.1.total_cmp(&b.1));
    assert_eq!(got.len(), want.len(), "{got:?}");
    for ((speaker, start, end), (ws, wstart, wend)) in got.into_iter().zip(want) {
        assert_eq!(speaker, ws);
        assert!((start - wstart).abs() < 0.015, "start {start} vs {wstart}");
        assert!((end - wend).abs() < 0.015, "end {end} vs {wend}");
    }

    let probs = d.speaker_probabilities_core(&audio).unwrap();
    assert_eq!((probs.frames, probs.speakers), (3500, 8));
    let at = |frame: usize, speaker: usize| probs.values[frame * probs.speakers + speaker];
    for (frame, want) in [
        (50, [0.99022, 0.00135, 0.00081]),
        (1300, [0.00026, 0.99839, 0.00063]),
        (3499, [0.84791, 0.01852, 0.00849]),
    ] {
        for (speaker, w) in want.into_iter().enumerate() {
            let got = at(frame, speaker);
            assert!(
                (got - w).abs() < 2e-3,
                "frame {frame}, speaker {speaker}: {got}, not {w}"
            );
        }
    }
}

fn turn(speaker: usize, start: f32, end: f32) -> kjarni_wasm::SpeakerTurn {
    kjarni_wasm::SpeakerTurn {
        start,
        end,
        speaker,
    }
}

#[test]
fn a_segment_takes_the_speaker_it_overlaps_longest() {
    let turns = [turn(0, 0.0, 4.0), turn(1, 3.0, 10.0), turn(0, 10.5, 11.0)];
    // 1 s with speaker 0, 4 s with speaker 1.
    assert_eq!(kjarni_wasm::speakers_of(&[(3.0, 8.0)], &turns), [Some(1)]);
    // Both of speaker 0's turns count: 1 s and 0.5 s against speaker 1's 1 s.
    let turns = [turn(0, 0.0, 1.0), turn(1, 1.0, 2.0), turn(0, 2.0, 2.5)];
    assert_eq!(kjarni_wasm::speakers_of(&[(0.0, 3.0)], &turns), [Some(0)]);
}

#[test]
fn a_segment_no_turn_overlaps_has_no_speaker() {
    let turns = [turn(0, 0.0, 1.0), turn(2, 5.0, 6.0)];
    assert_eq!(
        kjarni_wasm::speakers_of(&[(1.0, 5.0), (5.5, 7.0)], &turns),
        [None, Some(2)]
    );
}

#[test]
fn a_tie_goes_to_the_lower_numbered_speaker() {
    let turns = [turn(1, 0.0, 1.0), turn(0, 1.0, 2.0)];
    assert_eq!(kjarni_wasm::speakers_of(&[(0.0, 2.0)], &turns), [Some(0)]);
}

// ─── Translation ─────────────────────────────────────────────────

/// The `translate` cases of `model` in tests/golden/seq2seq.json: transformers
/// 4.57 in float32 on the CPU, under the model's generation config and greedy.
fn seq2seq_cases(repo: &str) -> Vec<serde_json::Value> {
    let g = golden::load("seq2seq");
    g["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["repo"] == repo && m["kind"] == "translate")
        .unwrap_or_else(|| panic!("{repo} is not in seq2seq.json"))["cases"]
        .as_array()
        .unwrap()
        .clone()
}

fn translator(dir: &std::path::Path, tokenizer_json: &str) -> WasmTranslator {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    WasmTranslator::load_core(
        &read("config.json"),
        &read("generation_config.json"),
        &std::fs::read(dir.join("model.safetensors")).unwrap(),
        tokenizer_json,
    )
    .unwrap()
}

/// The model's own search and greedy both give transformers' translation,
/// for each case's prompt with the prefix taken off.
fn check_translations(t: &WasmTranslator, cases: &[serde_json::Value], prefix: &str) {
    let mut failures = Vec::new();
    for case in cases {
        let prompt = case["prompt"].as_str().unwrap();
        let text = prompt.strip_prefix(prefix).unwrap();
        for (greedy, mode) in [(false, "default"), (true, "greedy")] {
            let got = t.translate_core(text, prefix, greedy).unwrap();
            let want = case[mode].as_str().unwrap();
            if got.trim() != want.trim() {
                failures.push(format!(
                    "{mode} {text:?}\n  kjarni: {got:?}\n  hf:     {want:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Opus-MT en-de, the registry's safetensors copy, against transformers'
/// translations with Helsinki-NLP's original.
#[test]
#[ignore = "downloads opus-mt-en-de (298 MB)"]
fn marian_translates_as_transformers_does() {
    let dir = golden::model(
        "kjarni-ai/opus-mt-en-de",
        "aac4d03a6cccbf649576bcdab2fefe11e74e1760",
        &[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
        ],
    );
    let t = translator(
        &dir,
        &std::fs::read_to_string(dir.join("tokenizer.json")).unwrap(),
    );
    check_translations(&t, &seq2seq_cases("Helsinki-NLP/opus-mt-en-de"), "");
    // Two sentences are translated one at a time, the space between them kept.
    let two = t
        .translate_core("Where is the train station? Ich bin hier.\nThe committee postponed its decision until next spring.", "", false)
        .unwrap();
    assert!(two.starts_with("Wo ist der Bahnhof? "), "{two:?}");
    assert!(
        two.ends_with(
            "\nDer Ausschuss hat seine Entscheidung auf das nächste Frühjahr verschoben."
        ),
        "{two:?}"
    );
}

/// flan-t5-base, with T5's "translate English to German: " in front.
#[test]
#[ignore = "downloads flan-t5-base (990 MB)"]
fn t5_translates_as_transformers_does() {
    let dir = golden::model(
        "google/flan-t5-base",
        "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
        &[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
        ],
    );
    let t = translator(
        &dir,
        &std::fs::read_to_string(dir.join("tokenizer.json")).unwrap(),
    );
    for case in seq2seq_cases("google/flan-t5-base") {
        let prompt = case["prompt"].as_str().unwrap();
        let (prefix, _) = prompt.split_at(prompt.find(": ").unwrap() + 2);
        check_translations(&t, std::slice::from_ref(&case), prefix);
    }
}

/// A Helsinki-NLP repo's source.spm and vocab.json make the tokenizer
/// transformers' MarianTokenizer is: the same ids for every golden prompt, in
/// five language pairs.
#[test]
#[ignore = "downloads Opus-MT tokenizer files"]
fn marian_tokenizer_json_gives_marians_ids() {
    let g = golden::load("seq2seq");
    for m in g["models"].as_array().unwrap() {
        let repo = m["repo"].as_str().unwrap();
        if !repo.starts_with("Helsinki-NLP/") {
            continue;
        }
        let rev = m["dir"]["folder"][0]["revision"].as_str().unwrap();
        let dir = golden::model(repo, rev, &["source.spm", "vocab.json"]);
        let json = marian_tokenizer_json_core(
            &std::fs::read(dir.join("source.spm")).unwrap(),
            &std::fs::read_to_string(dir.join("vocab.json")).unwrap(),
        )
        .unwrap();
        let tokenizer = kjarni_models::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        for case in m["cases"].as_array().unwrap() {
            let prompt = case["prompt"].as_str().unwrap();
            let ids = tokenizer.encode(prompt, true).unwrap().get_ids().to_vec();
            let want: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
            assert_eq!(ids, want, "{repo}: {prompt:?}");
        }
    }
}

// ─── Clustering ──────────────────────────────────────────────────

/// scikit-learn 1.10's clusters in tests/golden/cluster.json, from
/// scripts/references/cluster.py, through the browser build's entry point.
#[test]
fn cluster_matches_scikit_learn() {
    let g = golden::load("cluster");
    let rows: Vec<Vec<f32>> = g["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let dim = rows[0].len();
    let flat = rows.concat();
    let want = |clusters: &serde_json::Value| -> Vec<(Vec<usize>, usize)> {
        clusters
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c["members"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|m| m.as_u64().unwrap() as usize)
                        .collect(),
                    c["representative"].as_u64().unwrap() as usize,
                )
            })
            .collect()
    };
    let got = |distance: f32, count: usize| -> Vec<(Vec<usize>, usize)> {
        cluster_core(&flat, dim, distance, count)
            .unwrap()
            .into_iter()
            .map(|c| (c.members, c.representative))
            .collect()
    };
    for case in g["by_threshold"].as_array().unwrap() {
        let t = case["threshold"].as_f64().unwrap() as f32;
        assert_eq!(got(t, 0), want(&case["clusters"]), "distance {t}");
    }
    for case in g["by_count"].as_array().unwrap() {
        let k = case["count"].as_u64().unwrap() as usize;
        assert_eq!(got(0.0, k), want(&case["clusters"]), "count {k}");
    }
    let err = cluster_core(&[1.0, 0.0, 0.0], 2, 0.3, 0).unwrap_err();
    assert!(err.contains("expected 2"), "{err}");
}

// ─── Zero-shot ───────────────────────────────────────────────────

/// Scores from transformers 4.57 `pipeline("zero-shot-classification")` with
/// cross-encoder/nli-MiniLM2-L6-H768 in float32 on the CPU, as the `kjarni`
/// classifier's zero-shot tests hold to.
#[test]
#[ignore = "downloads nli-MiniLM2-L6-H768 (328 MB)"]
fn zero_shot_matches_transformers() {
    let c = WasmClassifier::load_core(&f32_kjq(
        "kjarni-ai/nli-MiniLM2-L6-H768",
        "ed76960dbcaf7a44627c23df32511b745d37ed60",
    ))
    .unwrap();
    let ranked = |text: &str, labels: &[&str], template: Option<&str>, multi: bool| {
        let labels: Vec<String> = labels.iter().map(|l| l.to_string()).collect();
        c.zero_shot_core(text, &labels, template, multi)
            .unwrap()
            .into_iter()
            .map(|r| (r.label, r.score, r.index))
            .collect::<Vec<_>>()
    };
    let check = |got: Vec<(String, f32, usize)>, want: &[(&str, f32, usize)]| {
        assert_eq!(got.len(), want.len(), "{got:?}");
        for ((gl, gs, gi), (wl, ws, wi)) in got.iter().zip(want) {
            assert_eq!((gl.as_str(), *gi), (*wl, *wi), "{got:?}");
            assert!((gs - ws).abs() < 1e-4, "{gl}: {gs} vs {ws}");
        }
    };
    check(
        ranked(
            "Arrived two weeks late and the box was crushed.",
            &["sizing", "shipping", "price", "quality"],
            None,
            false,
        ),
        &[
            ("shipping", 0.496644, 1),
            ("price", 0.215547, 2),
            ("quality", 0.178925, 3),
            ("sizing", 0.108884, 0),
        ],
    );
    let reviews = ["sizing", "shipping", "price", "quality", "customer service"];
    let text = "I emailed support three times and nobody answered.";
    check(
        ranked(text, &reviews, None, true),
        &[
            ("customer service", 0.844133, 4),
            ("quality", 0.693499, 3),
            ("price", 0.257746, 2),
            ("sizing", 0.158574, 0),
            ("shipping", 0.146039, 1),
        ],
    );
    check(
        ranked(text, &reviews, Some("This review is about {}."), true),
        &[
            ("customer service", 0.870215, 4),
            ("price", 0.171758, 2),
            ("quality", 0.112427, 3),
            ("sizing", 0.028049, 0),
            ("shipping", 0.01264, 1),
        ],
    );
}

/// A sentiment model has no entailment label, so zero-shot is refused with a
/// reason rather than scored with the wrong logit.
#[test]
fn zero_shot_needs_an_nli_model() {
    let c = WasmClassifier::load_core(&model_bytes(CLASSIFY_KJQ)).unwrap();
    let err = c
        .zero_shot_core("great", &["good".into(), "bad".into()], None, false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("entailment"), "{err}");
}

// ─── CLIP ────────────────────────────────────────────────────────

/// The CLIP fixtures: transformers' vectors for a fixed image and three
/// captions, from `bench/clip_reference.py`.
fn clip_fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clip")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

fn clip_f32(name: &str) -> Vec<f32> {
    clip_fixture(name)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// CLIP ViT-B/32 from the bytes of its files, as a page loads it, gives
/// transformers' vectors: the image from its raw pixels, preprocessing
/// included, as RGB and as RGBA, and each caption from its text.
#[test]
#[ignore = "downloads CLIP-ViT-B-32 (605 MB)"]
fn clip_matches_transformers() {
    let dir = golden::model(
        "kjarni-ai/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "62a0d1dc58d80853cc6d589bde7b5cdd5962ea26",
        &[
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
        ],
    );
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let clip = WasmClip::load_core(
        &read("config.json"),
        &read("preprocessor_config.json"),
        &std::fs::read(dir.join("model.safetensors")).unwrap(),
        &read("tokenizer.json"),
    )
    .unwrap();
    assert_eq!(clip.dimension(), 512);

    let (w, h) = (320, 240);
    let rgb = clip_fixture("fixture.rgb8");
    assert_eq!(rgb.len(), w * h * 3);
    let image = clip.embed_image_core(&rgb, w, h).unwrap();
    let want = clip_f32("image_embeds.f32");
    let cos = dot(&image, &want);
    assert!(cos > 0.9995, "image: cosine to transformers {cos}");
    assert!((dot(&image, &image) - 1.0).abs() < 1e-5);

    let rgba: Vec<u8> = rgb
        .chunks_exact(3)
        .flat_map(|p| [p[0], p[1], p[2], 7])
        .collect();
    assert_eq!(clip.embed_image_core(&rgba, w, h).unwrap(), image);

    let captions: serde_json::Value =
        serde_json::from_slice(&clip_fixture("text_reference.json")).unwrap();
    for (i, caption) in captions.as_array().unwrap().iter().enumerate() {
        let text = caption["text"].as_str().unwrap();
        let got = clip.embed_text_core(text).unwrap();
        let cos = dot(&got, &clip_f32(&format!("text_{i}.f32")));
        assert!(cos > 0.9999, "{text:?}: cosine to transformers {cos}");
    }

    let err = clip.embed_image_core(&rgb[..100], w, h).unwrap_err();
    assert!(err.to_string().contains("neither RGB nor RGBA"), "{err}");
}
