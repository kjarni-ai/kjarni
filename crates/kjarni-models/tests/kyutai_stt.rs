//! Kyutai STT against references built from Kyutai's `moshi` 0.2.13, f32 on
//! the CPU, greedy:
//!
//! - Kyutai's `stt-1b-en_fr` and `stt-2.6b-en`, which read Mimi's codes, run
//!   through moshi's `LMGen` on the Kennedy clip in
//!   `crates/kjarni/tests/fixtures`, as the 24 kHz samples Kjarni's loader
//!   gives for it.
//! - Miðeind's `kyutai-stt-1b-is-en`, which reads Mimi's continuous latent
//!   (`_encode_to_unquantized_latent`) through the input Miðeind's server
//!   defines, on the sample recording in Miðeind's repo. It is not in the
//!   registry, so these tests fetch its folder themselves.

use std::path::PathBuf;

use kjarni_models::models::kyutai_stt::{
    KyutaiFiles, KyutaiModel, KyutaiOptions, KyutaiStream, KyutaiStt, KyutaiWord,
    lm::{AudioFrame, KyutaiLm},
    mimi::{MimiEncoder, MimiQuantizer},
};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::{ModelType, download_file, get_default_cache_dir};
use kjarni_transformers::tensor::DType;
use kjarni_transformers::weights::ModelWeights;

fn load_24k(path: impl AsRef<std::path::Path>) -> Vec<f32> {
    let config = AudioLoaderConfig {
        target_sample_rate: 24_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(path, &config).unwrap().samples
}

fn text(words: &[KyutaiWord]) -> String {
    words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

// ── Kyutai's stt-1b-en_fr ────────────────────────────────────────────────

const KENNEDY: &str = "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";

fn kennedy() -> Vec<f32> {
    load_24k(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures/speech.wav"),
    )
}

async fn en_fr(options: KyutaiOptions) -> KyutaiStt {
    KyutaiStt::from_registry(ModelType::KyutaiStt1bEnFr, None, &options, true)
        .await
        .expect("load kyutai-stt-1b-en-fr")
}

fn en_fr_folder() -> PathBuf {
    ModelType::KyutaiStt1bEnFr.cache_dir(&get_default_cache_dir())
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB)"]
async fn en_fr_transcribes_the_reference_words_and_times() {
    let mut stt = en_fr(KyutaiOptions::default()).await;
    assert_eq!(stt.languages(), ["en", "fr"]);
    let words = stt.transcribe(&kennedy()).unwrap();
    assert_eq!(text(&words), KENNEDY);
    // moshi's first word token is at step 13, six steps (0.5 s) of delay
    // after the audio it heard.
    assert_eq!(words[0].text, "And");
    assert!((words[0].start - 0.56).abs() < 1e-9, "{words:?}");
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB)"]
async fn en_fr_first_step_matches_the_reference() {
    en_fr(KyutaiOptions::default()).await; // downloads
    let files = KyutaiFiles::find(&en_fr_folder()).unwrap();
    let weights = ModelWeights::new(&files.lm).unwrap();
    let gpu = WgpuContext::new().await.expect("a GPU");
    for device in [None, Some(&gpu)] {
        let lm = KyutaiLm::load(&weights, files.model.clone(), None, device, 1).unwrap();
        assert!(lm.reads_codes());
        // Every codebook's start token and the text start token.
        let mut stream = lm.stream().unwrap();
        let logits = lm
            .step(&mut stream, lm.text_start_token(), AudioFrame::Start)
            .unwrap();
        let want = [
            1.436_248_7,
            -18.922_617,
            -18.923_286,
            10.958_462,
            -18.923_037,
        ];
        for (i, w) in want.iter().enumerate() {
            assert!(
                (logits[i] - w).abs() < 2e-2,
                "gpu {}: logit {i} is {} not {w}",
                device.is_some(),
                logits[i]
            );
        }
    }
}

// ── Kyutai's stt-2.6b-en ─────────────────────────────────────────────────

async fn en_2_6b(options: KyutaiOptions) -> KyutaiStt {
    KyutaiStt::from_registry(ModelType::KyutaiStt2_6bEn, None, &options, true)
        .await
        .expect("load kyutai-stt-2.6b-en")
}

/// moshi's words, each starting at its first token's step less the 31 steps
/// of delay and the second of silence before the audio. "fellow" follows a
/// lone `▁` token, with no pad between it and "my".
const KENNEDY_2_6B: [(&str, f64); 22] = [
    ("and", 0.28),
    ("so,", 0.52),
    ("my", 1.16),
    ("fellow", 1.24),
    ("americans", 1.64),
    ("ask", 3.4),
    ("not", 3.8),
    ("what", 4.44),
    ("your", 5.56),
    ("country", 5.88),
    ("can", 6.36),
    ("do", 6.6),
    ("for", 6.84),
    ("you", 7.16),
    ("ask", 8.12),
    ("what", 8.52),
    ("you", 8.76),
    ("can", 9.08),
    ("do", 9.32),
    ("for", 9.56),
    ("your", 9.8),
    ("country.", 9.96),
];

fn assert_kennedy_2_6b(words: &[KyutaiWord]) {
    let got: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    let want: Vec<&str> = KENNEDY_2_6B.iter().map(|w| w.0).collect();
    assert_eq!(got, want);
    for (w, (_, start)) in words.iter().zip(KENNEDY_2_6B) {
        assert!((w.start - start).abs() < 1e-9, "{words:?}");
    }
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-2.6b-en (5.6 GB)"]
async fn en_2_6b_transcribes_the_reference_words_and_times() {
    let mut stt = en_2_6b(KyutaiOptions::default()).await;
    assert_eq!(stt.languages(), ["en"]);
    assert!((stt.delay_secs() - 2.48).abs() < 1e-9);
    assert_kennedy_2_6b(&stt.transcribe(&kennedy()).unwrap());
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-2.6b-en (5.6 GB) and needs a GPU"]
async fn en_2_6b_first_step_and_words_match_the_reference_on_the_gpu() {
    en_2_6b(KyutaiOptions::default()).await; // downloads
    let folder = ModelType::KyutaiStt2_6bEn.cache_dir(&get_default_cache_dir());
    let files = KyutaiFiles::find(&folder).unwrap();
    let weights = ModelWeights::new(&files.lm).unwrap();
    let gpu = WgpuContext::new().await.expect("a GPU");
    for device in [None, Some(&gpu)] {
        let lm = KyutaiLm::load(&weights, files.model.clone(), None, device, 1).unwrap();
        let mut stream = lm.stream().unwrap();
        let logits = lm
            .step(&mut stream, lm.text_start_token(), AudioFrame::Start)
            .unwrap();
        let want = [
            -2.274_231,
            -10.547_913,
            -10.548_489,
            10.178_083,
            -10.547_409,
        ];
        for (i, w) in want.iter().enumerate() {
            assert!(
                (logits[i] - w).abs() < 2e-2,
                "gpu {}: logit {i} is {} not {w}",
                device.is_some(),
                logits[i]
            );
        }
    }
    drop(weights);
    let options = KyutaiOptions {
        gpu: Some(gpu),
        ..KyutaiOptions::default()
    };
    assert_kennedy_2_6b(&en_2_6b(options).await.transcribe(&kennedy()).unwrap());
}

/// moshi's codes for the clip's second frame, and its semantic codebook for
/// every frame matched; a few acoustic codes differ from near-ties.
#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB)"]
async fn en_fr_mimi_codes_match_the_reference() {
    en_fr(KyutaiOptions::default()).await; // downloads
    let files = KyutaiFiles::find(&en_fr_folder()).unwrap();
    let weights = ModelWeights::new(&files.mimi).unwrap();
    let mimi = MimiEncoder::load(&weights).unwrap();
    let quantizer = MimiQuantizer::load(&weights, 32).unwrap();
    let latents = mimi.push(&mut mimi.stream(), &kennedy()).unwrap();
    let codes = quantizer.encode(latents.row(1));
    assert_eq!(codes.len(), 32);
    assert_eq!(codes[..8], [127, 342, 1742, 25, 1542, 1851, 574, 57]);
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB) and needs a GPU"]
async fn en_fr_streams_the_same_words_on_each_device() {
    let pcm = kennedy();
    let whole = en_fr(KyutaiOptions::default())
        .await
        .transcribe(&pcm)
        .unwrap();
    for options in [
        KyutaiOptions {
            lm_dtype: Some(DType::Q8_0),
            ..Default::default()
        },
        KyutaiOptions {
            gpu: Some(WgpuContext::new().await.expect("a GPU")),
            ..Default::default()
        },
    ] {
        let mut stt = en_fr(options).await;
        assert_eq!(text(&stt.transcribe(&pcm).unwrap()), KENNEDY);
        stt.reset().unwrap();
        let mut streamed = Vec::new();
        for piece in pcm.chunks(1_000) {
            streamed.extend(stt.push(piece).unwrap());
        }
        streamed.extend(stt.finish().unwrap());
        assert_eq!(text(&streamed), text(&whole));
    }
}

/// Gettysburg, the other test clip, 24 kHz mono.
fn gettysburg() -> Vec<f32> {
    load_24k(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures/gettysburg_40s.mp3"),
    )
}

/// Each clip transcribed alone, start to finish, on `model`.
fn alone(model: &KyutaiModel, clips: &[Vec<f32>]) -> Vec<Vec<KyutaiWord>> {
    clips
        .iter()
        .map(|pcm| {
            let mut stream = model.stream().unwrap();
            let mut words = model.push(&mut stream, pcm).unwrap();
            words.extend(model.finish(&mut stream).unwrap());
            words
        })
        .collect()
}

/// The clips as live streams on one model: each joins `stagger` pieces after
/// the one before it, pieces that do not line up with frames are pushed for
/// all the streams that have audio left in one batch, and each stream
/// finishes when its audio ends.
fn together(model: &KyutaiModel, clips: &[Vec<f32>], stagger: usize) -> Vec<Vec<KyutaiWord>> {
    const PIECE: usize = 1_000;
    let mut streams: Vec<Option<KyutaiStream>> = clips.iter().map(|_| None).collect();
    let mut words: Vec<Vec<KyutaiWord>> = vec![Vec::new(); clips.len()];
    let mut offsets = vec![0usize; clips.len()];
    let mut done = vec![false; clips.len()];
    let mut tick = 0;
    while done.iter().any(|d| !d) {
        for (i, stream) in streams.iter_mut().enumerate() {
            if stream.is_none() && !done[i] && tick >= i * stagger {
                *stream = Some(model.stream().unwrap());
            }
        }
        let mut batch: Vec<(usize, &mut KyutaiStream, &[f32])> = Vec::new();
        for (i, stream) in streams.iter_mut().enumerate() {
            if let Some(stream) = stream {
                let end = (offsets[i] + PIECE).min(clips[i].len());
                batch.push((i, stream, &clips[i][offsets[i]..end]));
                offsets[i] = end;
            }
        }
        let ids: Vec<usize> = batch.iter().map(|b| b.0).collect();
        let mut items: Vec<(&mut KyutaiStream, &[f32])> =
            batch.into_iter().map(|(_, s, p)| (s, p)).collect();
        for (i, w) in ids.iter().zip(model.push_batch(&mut items).unwrap()) {
            words[*i].extend(w);
        }
        for i in ids {
            if offsets[i] == clips[i].len() {
                let mut stream = streams[i].take().unwrap();
                words[i].extend(model.finish(&mut stream).unwrap());
                done[i] = true;
            }
        }
        tick += 1;
    }
    words
}

/// Streams stepped together, joining at different times, get the words and
/// times each gets alone: on the CPU, and on the GPU, where the batch shares
/// one pass over the weights.
#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB) and needs a GPU"]
async fn en_fr_streams_together_match_each_alone() {
    en_fr(KyutaiOptions::default()).await; // downloads
    // More than four, so the GPU steps them with its wider product kernel.
    let clips = vec![
        kennedy(),
        gettysburg(),
        kennedy()[24_000..].to_vec(),
        gettysburg()[48_000..].to_vec(),
        kennedy()[12_000..].to_vec(),
        gettysburg()[240_000..].to_vec(),
    ];
    for options in [
        KyutaiOptions {
            lm_dtype: Some(DType::Q8_0),
            ..Default::default()
        },
        KyutaiOptions {
            gpu: Some(WgpuContext::new().await.expect("a GPU")),
            max_streams: 6,
            ..Default::default()
        },
    ] {
        let gpu = options.gpu.is_some();
        let model = KyutaiModel::from_folder_with(&en_fr_folder(), &options).unwrap();
        let want = alone(&model, &clips);
        assert_eq!(text(&want[0]), KENNEDY);
        let got = together(&model, &clips, 7);
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "gpu {gpu}, stream {i}");
        }
    }
}

/// The GPU keeps room for `max_streams`; a stream gives its room back when
/// dropped.
#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB) and needs a GPU"]
async fn en_fr_gpu_streams_are_limited_and_given_back() {
    en_fr(KyutaiOptions::default()).await; // downloads
    let options = KyutaiOptions {
        gpu: Some(WgpuContext::new().await.expect("a GPU")),
        max_streams: 2,
        ..Default::default()
    };
    let model = KyutaiModel::from_folder_with(&en_fr_folder(), &options).unwrap();
    let a = model.stream().unwrap();
    let b = model.stream().unwrap();
    let err = model.stream().err().expect("a third stream");
    assert!(err.to_string().contains("in use"), "{err}");
    drop(a);
    let mut c = model.stream().unwrap();
    drop(b);
    let mut words = model.push(&mut c, &kennedy()).unwrap();
    words.extend(model.finish(&mut c).unwrap());
    assert_eq!(text(&words), KENNEDY);
}

// ── Miðeind's kyutai-stt-1b-is-en, from a folder ─────────────────────────

const SAMPLE_TEXT: &str = "Therefore she often sees icons with her eyes on a plate.";
const MIDEIND: &str = "https://huggingface.co/mideind/kyutai-stt-1b-is-en/resolve/main/";

/// Miðeind's repo as its server reads it, and its sample recording.
async fn mideind_folder() -> PathBuf {
    let dir = get_default_cache_dir().join("mideind_kyutai-stt-1b-is-en");
    std::fs::create_dir_all(dir.join("model")).unwrap();
    for file in [
        "model/config-moshi-server.toml",
        "model/model-moshi-server.safetensors",
        "model/mimi.safetensors",
        "model/tokenizer.model",
        "sample.wav",
    ] {
        download_file(&dir, file, &format!("{MIDEIND}{file}"), true)
            .await
            .unwrap();
    }
    dir
}

async fn model(lm_dtype: Option<DType>) -> KyutaiStt {
    with(KyutaiOptions {
        lm_dtype,
        ..Default::default()
    })
    .await
}

async fn gpu_model(lm_dtype: Option<DType>) -> KyutaiStt {
    with(KyutaiOptions {
        lm_dtype,
        gpu: Some(WgpuContext::new().await.expect("a GPU")),
        ..Default::default()
    })
    .await
}

async fn with(options: KyutaiOptions) -> KyutaiStt {
    KyutaiStt::from_folder_with(&mideind_folder().await, &options).expect("load Miðeind's model")
}

/// The repo's 4.6 s Icelandic sample, 24 kHz mono.
async fn mideind_sample() -> Vec<f32> {
    load_24k(mideind_folder().await.join("sample.wav"))
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB)"]
async fn mideind_sample_matches_the_reference() {
    let mut stt = model(None).await;
    let words = stt.transcribe(&mideind_sample().await).unwrap();
    assert_eq!(text(&words), SAMPLE_TEXT);
    // Start times are those of the reference's token stream.
    assert_eq!(words[0].text, "Therefore");
    assert!((words[0].start - 0.68).abs() < 1e-9, "{words:?}");
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB)"]
async fn mideind_first_step_matches_the_reference() {
    let dir = mideind_folder().await;
    let files = KyutaiFiles::find(&dir).unwrap();
    let weights = ModelWeights::new(&files.lm).unwrap();
    let gpu = WgpuContext::new().await.expect("a GPU");
    for device in [None, Some(&gpu)] {
        let lm = KyutaiLm::load(&weights, files.model.clone(), None, device, 1).unwrap();
        // `audio_initial` and the start token, before any audio.
        let mut stream = lm.stream().unwrap();
        let logits = lm
            .step(&mut stream, lm.text_start_token(), AudioFrame::Start)
            .unwrap();
        let want = [
            6.518_952_4,
            -8.396_234_5,
            -8.357_639,
            21.063_629,
            -8.335_428,
        ];
        for (i, w) in want.iter().enumerate() {
            assert!(
                (logits[i] - w).abs() < 2e-2,
                "gpu {}: logit {i} is {} not {w}",
                device.is_some(),
                logits[i]
            );
        }
    }
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB)"]
async fn mideind_streams_in_80_ms_pieces() {
    let mut stt = model(None).await;
    let pcm = mideind_sample().await;
    let whole = stt.transcribe(&pcm).unwrap();

    stt.reset().unwrap();
    let mut streamed = Vec::new();
    // Pieces that do not line up with frames.
    for piece in pcm.chunks(1_000) {
        streamed.extend(stt.push(piece).unwrap());
    }
    streamed.extend(stt.finish().unwrap());
    assert_eq!(streamed, whole);
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB)"]
async fn mideind_q8_weights_give_the_same_text() {
    let mut stt = model(Some(DType::Q8_0)).await;
    assert_eq!(
        text(&stt.transcribe(&mideind_sample().await).unwrap()),
        SAMPLE_TEXT
    );
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB) and needs a GPU"]
async fn mideind_gpu_gives_the_reference_words_and_times() {
    let pcm = mideind_sample().await;
    let cpu = model(None).await.transcribe(&pcm).unwrap();
    let gpu = gpu_model(None).await.transcribe(&pcm).unwrap();
    assert_eq!(text(&gpu), SAMPLE_TEXT);
    assert_eq!(gpu, cpu);
}

#[tokio::test]
#[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB) and needs a GPU"]
async fn mideind_gpu_streams_and_resets() {
    let mut stt = gpu_model(Some(DType::Q8_0)).await;
    let pcm = mideind_sample().await;
    let first = stt.transcribe(&pcm).unwrap();
    assert_eq!(text(&first), SAMPLE_TEXT);
    stt.reset().unwrap();
    let mut streamed = Vec::new();
    for piece in pcm.chunks(1_000) {
        streamed.extend(stt.push(piece).unwrap());
    }
    streamed.extend(stt.finish().unwrap());
    assert_eq!(streamed, first);
}
