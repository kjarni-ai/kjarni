//! ECAPA-TDNN against SpeechBrain's own (`speechbrain/spkrec-ecapa-voxceleb`
//! through `EncoderClassifier.encode_batch`, speechbrain 1.0.3, torch 2.9,
//! one thread). `ecapa_reference.py` beside this file prints the values and
//! checks that the safetensors weights Kjarni loads are the checkpoint's.
//!
//! Embeddings are around 300 long with entries up to about 80, so values are
//! pinned to 1e-2 and cosines to 1e-4: float32 against SpeechBrain's float32.

use std::path::Path;

use kjarni_models::models::ecapa::{EMBEDDING_DIM, MIN_SAMPLES, SpeakerEncoder, cosine_similarity};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};

fn fixture(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni/tests/fixtures")
        .join(name);
    let config = AudioLoaderConfig {
        target_sample_rate: 16_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(path, &config).unwrap().samples
}

async fn encoder() -> SpeakerEncoder {
    SpeakerEncoder::from_registry(None, true)
        .await
        .expect("ECAPA loads")
}

fn norm(e: &[f32]) -> f32 {
    e.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// `first` are entries 0 to 3, then entries 100 and 191.
fn check(name: &str, e: &[f32], want_norm: f32, first: [f32; 4], e100: f32, e191: f32) {
    assert_eq!(e.len(), EMBEDDING_DIM);
    let picks = [
        (0, first[0]),
        (1, first[1]),
        (2, first[2]),
        (3, first[3]),
        (100, e100),
        (191, e191),
    ];
    for (i, want) in picks {
        assert!(
            (e[i] - want).abs() < 1e-2,
            "{name}[{i}]: {} against {want}",
            e[i]
        );
    }
    assert!(
        (norm(e) - want_norm).abs() < 1e-2,
        "{name} norm {} against {want_norm}",
        norm(e)
    );
}

struct Clips {
    speech: Vec<f32>,
    first: Vec<f32>,
    later: Vec<f32>,
    min: Vec<f32>,
}

fn clips() -> Clips {
    let speech = fixture("speech.wav");
    let two = fixture("two_speakers.flac");
    Clips {
        min: speech[16_000..16_000 + MIN_SAMPLES].to_vec(),
        speech,
        first: two[..4 * 16_000].to_vec(),
        later: two[20 * 16_000..24 * 16_000].to_vec(),
    }
}

#[tokio::test]
async fn embeddings_match_speechbrain() {
    let m = encoder().await;
    let c = clips();
    check(
        "speech",
        &m.embed(&c.speech).unwrap(),
        300.7367,
        [-5.9381, -28.2331, -12.4784, 14.7127],
        -23.4809,
        -8.4744,
    );
    check(
        "two_0_4",
        &m.embed(&c.first).unwrap(),
        336.7764,
        [22.5952, -28.4003, -3.8322, 11.9377],
        -31.0195,
        -32.0025,
    );
    check(
        "two_20_24",
        &m.embed(&c.later).unwrap(),
        280.0479,
        [-26.2167, -3.4016, -4.827, -26.4456],
        1.3346,
        -7.9602,
    );
    check(
        "min",
        &m.embed(&c.min).unwrap(),
        496.5245,
        [-2.2605, -76.633, -59.3103, -45.2656],
        32.4539,
        -67.5030,
    );
}

/// `speech.wav` and the first seconds of `two_speakers.flac` are one voice;
/// twenty seconds in, the other speaker talks.
#[tokio::test]
async fn the_same_voice_is_closer_than_another() {
    let m = encoder().await;
    let c = clips();
    let (speech, first, later) = (
        m.embed(&c.speech).unwrap(),
        m.embed(&c.first).unwrap(),
        m.embed(&c.later).unwrap(),
    );
    for (a, b, got, want) in [
        (
            "speech",
            "two_0_4",
            cosine_similarity(&speech, &first),
            0.8306,
        ),
        (
            "speech",
            "two_20_24",
            cosine_similarity(&speech, &later),
            0.0506,
        ),
        (
            "two_0_4",
            "two_20_24",
            cosine_similarity(&first, &later),
            0.1330,
        ),
    ] {
        assert!(
            (got - want).abs() < 1e-4,
            "cosine {a} {b}: {got} against {want}"
        );
    }
}

#[tokio::test]
async fn too_short_a_clip_is_an_error() {
    let err = encoder()
        .await
        .embed(&vec![0.0; MIN_SAMPLES - 1])
        .expect_err("an error");
    assert!(err.to_string().contains("at least"), "{err}");
}

#[test]
fn cosine_of_a_zero_vector_is_zero() {
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    assert!((cosine_similarity(&[1.0, 2.0], &[2.0, 4.0]) - 1.0).abs() < 1e-6);
}
