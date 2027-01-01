//! Stem Fission v1-Small against facebookresearch/stem-fission itself
//! (`stem_fission_reference.py`) on the first 6 s of a 22,050 Hz
//! drum-and-chords loop: the first chunk's encoder features and masks, and
//! the stems of the whole clip, separated in two chunks and resampled both
//! ways.

use std::sync::OnceLock;

use kjarni_models::models::stem_fission::{Quality, StemFission};
use kjarni_transformers::models::registry::ModelType;
use serde_json::Value;
use std::path::Path;

fn reference() -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stem_fission.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn clip(samples: usize) -> Vec<f32> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../kjarni/tests/fixtures/drums_120bpm.wav");
    let bytes = std::fs::read(p).unwrap();
    // A plain 44-byte header, then 16-bit mono PCM.
    bytes[44..]
        .chunks_exact(2)
        .take(samples)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// Signal-to-error ratio in dB of `got` against `want`.
fn snr(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut signal, mut error) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        signal += (*w as f64).powi(2);
        error += (*g as f64 - *w as f64).powi(2);
    }
    10.0 * (signal / error.max(1e-30)).log10()
}

fn model() -> &'static StemFission {
    static MODEL: OnceLock<StemFission> = OnceLock::new();
    MODEL.get_or_init(|| {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(StemFission::from_registry(
                ModelType::StemFissionSmall,
                None,
                true,
            ))
            .unwrap()
    })
}

#[test]
#[ignore = "downloads kjarni-ai/stem-fission-small (1.8 GB)"]
fn first_chunk_matches_the_original() {
    let want = reference();
    let sr = want["sample_rate"].as_u64().unwrap() as u32;
    let m = model();
    let mono = m.to_model_rate(&clip(want["samples"].as_u64().unwrap() as usize), sr);

    let features = m.chunk_features(&mono, &mono);
    let f = &want["features"];
    let shape: Vec<usize> = f["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(features.shape(), shape.as_slice());
    let (mut got, mut exp) = (Vec::new(), Vec::new());
    for (fi, frame) in f["frames"].as_array().unwrap().iter().enumerate() {
        for (li, layer) in f["layers"].as_array().unwrap().iter().enumerate() {
            let (frame, layer) = (
                frame.as_u64().unwrap() as usize,
                layer.as_u64().unwrap() as usize,
            );
            got.extend(features.slice(ndarray::s![frame, layer, ..32]).iter());
            exp.extend(floats(&f["values"][fi][li]));
        }
    }
    let s = snr(&got, &exp);
    assert!(s > 40.0, "encoder features: {s:.1} dB");

    let masks = m.chunk_masks(&mono, &mono);
    let k = &want["masks"];
    let channels = k["shape"][0].as_u64().unwrap() as usize;
    let bins = k["shape"][2].as_u64().unwrap() as usize;
    assert_eq!(masks.ncols(), channels);
    let (mut got, mut exp) = (Vec::new(), Vec::new());
    for (ti, t) in k["frames"].as_array().unwrap().iter().enumerate() {
        for (bi, b) in k["bins"].as_array().unwrap().iter().enumerate() {
            let row = t.as_u64().unwrap() as usize * bins + b.as_u64().unwrap() as usize;
            got.extend(masks.row(row).iter());
            exp.extend(floats(&k["values"][ti][bi]));
        }
    }
    let s = snr(&got, &exp);
    assert!(s > 80.0, "masks: {s:.1} dB");
}

#[test]
#[ignore = "downloads kjarni-ai/stem-fission-small (1.8 GB)"]
fn stems_match_the_original() {
    let want = reference();
    let sr = want["sample_rate"].as_u64().unwrap() as u32;
    let samples = want["samples"].as_u64().unwrap() as usize;
    let m = model();
    assert_eq!(m.stems(), ["vocals", "drums", "bass", "other"]);
    assert_eq!(m.default_quality(), Quality::Medium);
    let mut chunks = Vec::new();
    let stems = m
        .separate(&[clip(samples)], sr, None, &mut |done, total| {
            chunks.push((done, total));
            true
        })
        .unwrap();
    assert_eq!(chunks, [(1, 2), (2, 2)]);

    let window = want["window"].as_u64().unwrap() as usize;
    let offsets: Vec<usize> = want["offsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let block = want["block"].as_u64().unwrap() as usize;
    for stem in &stems {
        let expected = &want["stems"][&stem.name];
        for (c, channel) in stem.channels.iter().enumerate() {
            assert_eq!(
                channel.len(),
                samples,
                "{} keeps the clip's length",
                stem.name
            );
            let rms: Vec<f32> = channel
                .chunks_exact(block)
                .map(|b| (b.iter().map(|v| v * v).sum::<f32>() / block as f32).sqrt())
                .collect();
            let s = snr(&rms, &floats(&expected[c]["rms"]));
            assert!(s > 45.0, "{} channel {c} loudness: {s:.1} dB", stem.name);
            let got: Vec<f32> = offsets
                .iter()
                .flat_map(|&o| channel[o..o + window].iter().copied())
                .collect();
            let exp: Vec<f32> = expected[c]["samples"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(floats)
                .collect();
            let s = snr(&got, &exp);
            assert!(s > 40.0, "{} channel {c} samples: {s:.1} dB", stem.name);
        }
    }
}
