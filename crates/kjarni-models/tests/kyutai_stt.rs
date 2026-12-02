//! Miðeind's `kyutai-stt-1b-is-en` against a reference built from Kyutai's
//! `moshi` 0.2.13 (Mimi's `_encode_to_unquantized_latent` and its
//! `StreamingTransformer`, f32 on the CPU) with the model's continuous audio
//! input as Miðeind's server defines it, greedy, on the sample recording in
//! the model's repo.

use std::path::PathBuf;

use kjarni_models::models::kyutai_stt::{KyutaiFiles, KyutaiOptions, KyutaiStt, lm::KyutaiLm};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::{ModelType, download_file, get_default_cache_dir};
use kjarni_transformers::tensor::DType;
use kjarni_transformers::weights::ModelWeights;

const SAMPLE_TEXT: &str = "Therefore she often sees icons with her eyes on a plate.";

fn folder() -> PathBuf {
    ModelType::KyutaiSttIsEn.cache_dir(&get_default_cache_dir())
}

async fn model(lm_dtype: Option<DType>) -> KyutaiStt {
    with(KyutaiOptions {
        lm_dtype,
        gpu: None,
    })
    .await
}

async fn gpu_model(lm_dtype: Option<DType>) -> KyutaiStt {
    with(KyutaiOptions {
        lm_dtype,
        gpu: Some(WgpuContext::new().await.expect("a GPU")),
    })
    .await
}

async fn with(options: KyutaiOptions) -> KyutaiStt {
    KyutaiStt::from_registry(ModelType::KyutaiSttIsEn, None, &options, true)
        .await
        .expect("load kyutai-stt-is-en")
}

/// The repo's 4.6 s Icelandic sample, 24 kHz mono.
async fn sample() -> Vec<f32> {
    let dir = folder();
    std::fs::create_dir_all(&dir).unwrap();
    download_file(
        &dir,
        "sample.wav",
        "https://huggingface.co/mideind/kyutai-stt-1b-is-en/resolve/main/sample.wav",
        true,
    )
    .await
    .unwrap();
    let config = AudioLoaderConfig {
        target_sample_rate: 24_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(dir.join("sample.wav"), &config).unwrap().samples
}

fn text(words: &[kjarni_models::models::kyutai_stt::KyutaiWord]) -> String {
    words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB)"]
async fn the_sample_matches_the_reference() {
    let mut stt = model(None).await;
    let words = stt.transcribe(&sample().await).unwrap();
    assert_eq!(text(&words), SAMPLE_TEXT);
    // Start times are those of the reference's token stream.
    assert_eq!(words[0].text, "Therefore");
    assert!((words[0].start - 0.68).abs() < 1e-9, "{words:?}");
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB)"]
async fn the_first_step_matches_the_reference() {
    model(None).await; // downloads
    let dir = folder();
    let files = KyutaiFiles::read(&dir.join("model/config-moshi-server.toml"), &dir).unwrap();
    let weights = ModelWeights::new(&files.lm).unwrap();
    let gpu = WgpuContext::new().await.expect("a GPU");
    for device in [None, Some(&gpu)] {
        let mut lm = KyutaiLm::load(&weights, files.model.clone(), None, device).unwrap();
        // `audio_initial` and the start token, before any audio.
        let logits = lm.step(lm.text_start_token(), None).unwrap();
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
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB)"]
async fn streaming_in_80_ms_pieces_gives_the_same_words() {
    let mut stt = model(None).await;
    let pcm = sample().await;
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
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB)"]
async fn q8_weights_give_the_same_text() {
    let mut stt = model(Some(DType::Q8_0)).await;
    assert_eq!(text(&stt.transcribe(&sample().await).unwrap()), SAMPLE_TEXT);
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB) and needs a GPU"]
async fn the_gpu_gives_the_reference_words_and_times() {
    let pcm = sample().await;
    let cpu = model(None).await.transcribe(&pcm).unwrap();
    let gpu = gpu_model(None).await.transcribe(&pcm).unwrap();
    assert_eq!(text(&gpu), SAMPLE_TEXT);
    assert_eq!(gpu, cpu);
}

#[tokio::test]
#[ignore = "downloads kyutai-stt-1b-is-en (2 GB) and needs a GPU"]
async fn the_gpu_streams_and_resets() {
    let mut stt = gpu_model(Some(DType::Q8_0)).await;
    let pcm = sample().await;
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
