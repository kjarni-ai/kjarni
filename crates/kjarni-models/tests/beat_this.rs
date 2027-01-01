//! Beat This! against beat_this 1.1.0 itself (`beat_this_reference.py`) on
//! a 12 s drum-and-chords loop at 120 bpm, once and three times over, so a
//! recording of two 30 s chunks is stitched as the original does.

use kjarni_models::models::beat_this::{self, BeatFrames, BeatThis};
use kjarni_transformers::models::registry::ModelType;
use serde_json::Value;
use std::path::Path;

fn reference() -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/beat_this.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn drums() -> Vec<f32> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../kjarni/tests/fixtures/drums_120bpm.wav");
    let bytes = std::fs::read(p).unwrap();
    // A plain 44-byte header, then 16-bit mono PCM.
    bytes[44..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn max_diff(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - w).abs())
        .fold(0.0, f64::max)
}

async fn model(m: ModelType) -> BeatThis {
    BeatThis::from_registry(m, None, true).await.unwrap()
}

fn check(model: &BeatThis, audio: &[f32], want: &Value, name: &str) -> BeatFrames {
    let frames = model.frames(audio);
    let beat = max_diff(&frames.beat, &floats(&want["beat"]));
    let downbeat = max_diff(&frames.downbeat, &floats(&want["downbeat"]));
    assert!(
        beat < 2e-3 && downbeat < 2e-3,
        "{name}: logits off by {beat}, {downbeat}"
    );
    let b = beat_this::beats(&frames);
    assert_eq!(b.beats, floats(&want["beats"]), "{name} beats");
    assert_eq!(b.downbeats, floats(&want["downbeats"]), "{name} downbeats");
    frames
}

#[test]
fn the_spectrogram_is_beat_this_s_own() {
    let model = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(model(ModelType::BeatThisSmall));
    let want = &reference()["once"];
    let spect = model.spectrogram(&drums());
    assert_eq!(spect.nrows() as u64, want["frames"].as_u64().unwrap());
    let mut worst = 0f64;
    for (row, values) in want["spect_rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(want["spect"].as_array().unwrap())
    {
        let got = spect.row(row.as_u64().unwrap() as usize).to_vec();
        worst = worst.max(max_diff(&got, &floats(values)));
    }
    assert!(worst < 1e-3, "spectrogram off by {worst}");
}

#[tokio::test]
async fn the_small_model_gives_the_reference_beats() {
    let model = model(ModelType::BeatThisSmall).await;
    let reference = reference();
    let audio = drums();
    let frames = check(&model, &audio, &reference["once"]["small0"], "once");
    assert_eq!(frames.len(), 601);
    let b = beat_this::beats(&frames);
    assert_eq!(b.beats.len(), 24);
    assert_eq!(b.downbeats, vec![0.26, 2.26, 4.26, 6.26, 8.26, 10.26]);
}

#[tokio::test]
async fn a_recording_longer_than_a_chunk_is_stitched_as_the_original() {
    let model = model(ModelType::BeatThisSmall).await;
    let audio: Vec<f32> = drums().repeat(3);
    check(&model, &audio, &reference()["thrice"]["small0"], "thrice");
}

#[tokio::test]
async fn the_full_model_gives_the_reference_beats() {
    let model = model(ModelType::BeatThis).await;
    let reference = reference();
    let audio = drums();
    check(&model, &audio, &reference["once"]["final0"], "once");
    check(
        &model,
        &audio.repeat(3),
        &reference["thrice"]["final0"],
        "thrice",
    );
}

#[test]
fn silence_and_tiny_input_have_no_beats() {
    let model = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(model(ModelType::BeatThisSmall));
    assert!(model.frames(&[]).is_empty());
    assert!(model.frames(&[0.1; 300]).is_empty());
    let quiet = model.beats(&vec![0.0; 22_050 * 3]);
    assert!(
        quiet.beats.is_empty() && quiet.downbeats.is_empty(),
        "{quiet:?}"
    );
}
