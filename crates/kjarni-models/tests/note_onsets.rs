//! The onset network against PyTorch, on a tiny random checkpoint written by
//! `note_onsets_reference.py` beside this file: whole recordings, live, and
//! live through to the end.

use std::path::{Path, PathBuf};

use kjarni_models::models::note_onsets::{HOP, NoteOnsets, OnsetStream};
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array2, Axis};

/// What `note_onsets_reference.py` streams with.
const STEP: usize = 4;
const AHEAD: usize = 3;
/// How many times over it plays the audio for its long recording.
const LONG: usize = 5;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tiny/note-onsets")
}

fn model() -> NoteOnsets {
    NoteOnsets::from_pretrained(&folder()).unwrap()
}

fn expected() -> ModelWeights {
    let bytes = std::fs::read(folder().join("expected.safetensors")).unwrap();
    ModelWeights::from_safetensors_bytes(&bytes, "{}").unwrap()
}

fn audio() -> Vec<f32> {
    expected().get_array1("audio").unwrap().to_vec()
}

fn assert_close(got: &Array2<f32>, want: &Array2<f32>) {
    assert_eq!(got.dim(), want.dim());
    for ((at, g), w) in got.indexed_iter().zip(want) {
        assert!((g - w).abs() < 1e-4, "{at:?}: {g} against {w}");
    }
}

/// Everything a stream returns for `audio` pushed `size` samples at a time.
fn stream(model: &NoteOnsets, audio: &[f32], size: usize) -> Array2<f32> {
    let mut stream = OnsetStream::with_ahead(model, STEP, AHEAD);
    let mut all = Array2::zeros((0, model.keys()));
    for chunk in audio.chunks(size) {
        assert_eq!(stream.frames(), all.nrows());
        if let Some(ready) = stream.push(model, chunk) {
            all.append(Axis(0), ready.view()).unwrap();
        }
    }
    all
}

#[test]
fn a_whole_recording_matches_pytorch() {
    let got = model().onsets(&audio()).unwrap();
    assert_close(&got, &expected().get_array2("whole").unwrap());
}

/// Kjarni multiplies matrices of 512 rows and more with another kernel.
#[test]
fn a_long_recording_matches_pytorch() {
    let got = model().onsets(&audio().repeat(LONG)).unwrap();
    assert!(got.nrows() > 512);
    assert_close(&got, &expected().get_array2("long").unwrap());
}

#[test]
fn live_matches_pytorch() {
    let got = stream(&model(), &audio(), 1024);
    assert_close(&got, &expected().get_array2("live").unwrap());
}

#[test]
fn live_does_not_depend_on_the_size_of_a_push() {
    let (model, audio) = (model(), audio());
    let want = stream(&model, &audio, audio.len());
    for size in [77, 160, 640, 5000] {
        assert_close(&stream(&model, &audio, size), &want);
    }
}

/// A stream of `audio` pushed `size` samples at a time, then finished.
fn finished(model: &NoteOnsets, audio: &[f32], size: usize) -> Array2<f32> {
    let mut stream = OnsetStream::with_ahead(model, STEP, AHEAD);
    let mut all = Array2::zeros((0, model.keys()));
    for chunk in audio.chunks(size) {
        if let Some(ready) = stream.push(model, chunk) {
            all.append(Axis(0), ready.view()).unwrap();
        }
    }
    assert_eq!(stream.frames(), all.nrows());
    let rest = stream.finish(model).unwrap();
    all.append(Axis(0), rest.view()).unwrap();
    assert_eq!(stream.frames(), 0, "a finished stream starts again");
    all
}

#[test]
fn finishing_matches_pytorch() {
    let (model, audio) = (model(), audio());
    let want = expected().get_array2("finished").unwrap();
    assert_eq!(want.nrows(), audio.len() / HOP + 1);
    for size in [77, 1024, audio.len()] {
        assert_close(&finished(&model, &audio, size), &want);
    }
}

#[test]
fn a_finished_stream_starts_again() {
    let (model, audio) = (model(), audio());
    let mut stream = OnsetStream::with_ahead(&model, STEP, AHEAD);
    assert!(
        stream.finish(&model).is_none(),
        "nothing pushed, nothing to give"
    );
    stream.push(&model, &audio[..5000]);
    stream.finish(&model).unwrap();
    let mut again = Array2::zeros((0, model.keys()));
    for chunk in audio.chunks(1024) {
        if let Some(ready) = stream.push(&model, chunk) {
            again.append(Axis(0), ready.view()).unwrap();
        }
    }
    assert_close(&again, &expected().get_array2("live").unwrap());
}

#[test]
fn a_step_is_ready_after_its_delay() {
    let model = model();
    let mut stream = OnsetStream::with_ahead(&model, STEP, AHEAD);
    let samples = (STEP - 1) * HOP + stream.delay(&model);
    assert!(stream.push(&model, &vec![0.0; samples - 1]).is_none());
    assert_eq!(stream.push(&model, &[0.0]).unwrap().nrows(), STEP);
    assert_eq!(stream.frames(), STEP);
}

#[test]
fn unusable_input_is_an_error() {
    assert!(NoteOnsets::from_bytes(b"not safetensors").is_err());
    assert!(model().onsets(&[0.0; 100]).is_err());
}
