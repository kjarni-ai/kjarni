//! `WasmPitchStream`, the page's live Basic Pitch, gives what
//! `kjarni_models`' `PitchStream` gives, in the flat layout a page reads.

use std::path::Path;

use kjarni_models::models::basic_pitch::{BasicPitch, KEYS, PitchStream};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::ModelType;
use kjarni_wasm::WasmPitchStream;

fn weights() -> Vec<u8> {
    let url = ModelType::BasicPitch.info().paths.weights_url;
    let response = reqwest::blocking::get(url)
        .expect("download")
        .error_for_status()
        .expect("found");
    response.bytes().expect("body").to_vec()
}

fn fixture() -> Vec<f32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../kjarni/tests/fixtures/piano_synth.wav");
    let config = AudioLoaderConfig {
        target_sample_rate: 22_050,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(path, &config).unwrap().samples
}

#[test]
fn wasm_stream_matches_the_model_stream() {
    let bytes = weights();
    let model = BasicPitch::from_bytes(&bytes).unwrap();
    let mut wasm = WasmPitchStream::load_core(&bytes, 4).unwrap();
    let mut direct = PitchStream::with_lag(4);
    let mut frames = 0;
    for chunk in fixture().chunks(1024) {
        let n = wasm.push_core(chunk).unwrap();
        let want = direct.push(&model, chunk).unwrap();
        assert_eq!(n, want.as_ref().map_or(0, |p| p.note.nrows()));
        assert_eq!(wasm.onsets_core().len(), n * KEYS);
        assert_eq!(wasm.notes_core().len(), n * KEYS);
        if let Some(p) = want {
            assert_eq!(wasm.onsets_core(), p.onset.as_slice().unwrap());
            assert_eq!(wasm.notes_core(), p.note.as_slice().unwrap());
        }
        frames += n;
    }
    assert_eq!(frames, 55_125 / 256 - 4);
}

#[test]
fn bad_weights_are_an_error() {
    assert!(WasmPitchStream::load_core(b"not safetensors", 4).is_err());
}
