//! Parakeet TDT 0.6B v3 against transformers' `ParakeetForTDT`, float32 on
//! the CPU: features, encoder output, every decoding step and the text, on
//! the lossless fixtures. Reference: `scripts/references/parakeet.py`.

#[path = "../../../tests/support/golden.rs"]
mod golden;

use kjarni_models::models::parakeet::{Parakeet, Step};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use ndarray::ArrayView2;
use serde_json::Value;

/// Normalized log-mel features: measured within 5.3e-5 of transformers' (its
/// STFT against Kjarni's DFT); a wrong window or normalization is off by 0.1
/// or more.
const FEATURE_TOLERANCE: f32 = 5e-4;
/// Projected encoder output after 24 blocks of float32: measured within
/// 3.3e-6. Swapping the two attention biases moves it by more than 0.1.
const ENCODER_TOLERANCE: f32 = 1e-4;
/// Relative difference of each encoder frame's norm: measured within 5.9e-5.
const NORM_TOLERANCE: f32 = 5e-4;

fn audio(clip: &Value) -> Vec<f32> {
    let path = golden::path(&clip["audio"]);
    load_audio(
        &path,
        &AudioLoaderConfig {
            target_sample_rate: 16_000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        },
    )
    .unwrap()
    .samples
}

/// The largest difference between the pinned rows and `m`'s; rows count from
/// the end when negative.
fn rows_diff(m: &ArrayView2<f32>, rows: &Value) -> f32 {
    let mut worst = 0f32;
    for (key, want) in rows.as_object().unwrap() {
        let r: isize = key.parse().unwrap();
        let r = if r < 0 { m.nrows() as isize + r } else { r } as usize;
        for (i, w) in want.as_array().unwrap().iter().enumerate() {
            worst = worst.max((m[[r, i]] - w.as_f64().unwrap() as f32).abs());
        }
    }
    worst
}

fn shape(v: &Value) -> (usize, usize) {
    let s = v.as_array().unwrap();
    (
        s[0].as_u64().unwrap() as usize,
        s[1].as_u64().unwrap() as usize,
    )
}

#[test]
#[ignore = "downloads nvidia/parakeet-tdt-0.6b-v3"]
fn matches_transformers_on_the_fixtures() {
    let reference = golden::load("parakeet");
    let model = Parakeet::from_pretrained(&golden::path(&reference["dir"])).unwrap();
    for (name, clip) in reference["clips"].as_object().unwrap() {
        let samples = audio(clip);
        assert_eq!(
            samples.len() as u64,
            clip["samples"].as_u64().unwrap(),
            "{name}"
        );

        let features = model.features(&samples).unwrap();
        assert_eq!(features.dim(), shape(&clip["features"]["shape"]), "{name}");
        let diff = rows_diff(&features.view(), &clip["features"]["rows"]);
        eprintln!("{name}: features within {diff:e}");
        assert!(diff < FEATURE_TOLERANCE, "{name}: features off by {diff}");

        let encoded = model.encode(&features.view()).unwrap();
        let projected = model.project(&encoded.view());
        assert_eq!(projected.dim(), shape(&clip["encoder"]["shape"]), "{name}");
        let diff = rows_diff(&projected.view(), &clip["encoder"]["rows"]);
        let norms: Vec<f32> = projected
            .rows()
            .into_iter()
            .map(|r| r.dot(&r).sqrt())
            .collect();
        let norm_diff = norms
            .iter()
            .zip(clip["encoder"]["norms"].as_array().unwrap())
            .map(|(got, want)| {
                let want = want.as_f64().unwrap() as f32;
                (got - want).abs() / want
            })
            .fold(0f32, f32::max);
        eprintln!("{name}: encoder within {diff:e}, norms within {norm_diff:e} relative");
        assert!(diff < ENCODER_TOLERANCE, "{name}: encoder off by {diff}");
        assert!(
            norm_diff < NORM_TOLERANCE,
            "{name}: encoder norms off by {norm_diff}"
        );

        let decoding = model.decode(&projected.view());
        let want: Vec<Step> = clip["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Step {
                token: s[0].as_u64().unwrap() as usize,
                duration: s[1].as_u64().unwrap() as usize,
            })
            .collect();
        assert_eq!(decoding.steps, want, "{name}: decoding steps");
        let frames: Vec<[usize; 2]> = decoding.tokens.iter().map(|t| [t.token, t.frame]).collect();
        let want_frames: Vec<[usize; 2]> = clip["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                [
                    t[0].as_u64().unwrap() as usize,
                    t[1].as_u64().unwrap() as usize,
                ]
            })
            .collect();
        assert_eq!(frames, want_frames, "{name}: token frames");
        let text = model.text(&decoding.tokens).unwrap();
        assert_eq!(text, clip["text"].as_str().unwrap(), "{name}");
        eprintln!("{name}: {text}");
    }
}

/// Words take their times from their tokens' frames, 80 ms each.
#[test]
#[ignore = "downloads nvidia/parakeet-tdt-0.6b-v3"]
fn words_are_timed_from_their_frames() {
    let reference = golden::load("parakeet");
    let model = Parakeet::from_pretrained(&golden::path(&reference["dir"])).unwrap();
    let clip = &reference["clips"]["speech.wav"];
    let decoding = model.transcribe(&audio(clip)).unwrap();
    let words = model.words(&decoding.tokens).unwrap();
    let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(texts.join(" "), clip["text"].as_str().unwrap());
    // "And" is the first token, emitted at frame 3.
    assert_eq!(words[0].text, "And");
    assert!((words[0].start - 0.24).abs() < 1e-6, "{:?}", words[0]);
    for pair in words.windows(2) {
        assert!(pair[0].start <= pair[1].start, "{pair:?}");
        assert!(pair[0].start < pair[0].end, "{pair:?}");
    }
}
