//! `WasmOnsetStream`, the page's live note onsets, gives what
//! `kjarni_models`' `OnsetStream` gives, in the flat layout a page reads.

use std::path::Path;

use kjarni_models::models::note_onsets::{DEFAULT_STEP, NoteOnsets, OnsetStream};
use kjarni_transformers::weights::ModelWeights;
use kjarni_wasm::WasmOnsetStream;

fn read(name: &str) -> Vec<u8> {
    let folder =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../kjarni-models/tests/tiny/note-onsets");
    std::fs::read(folder.join(name)).unwrap()
}

#[test]
fn wasm_stream_matches_the_model_stream() {
    let bytes = read("model.safetensors");
    let expected =
        ModelWeights::from_safetensors_bytes(&read("expected.safetensors"), "{}").unwrap();
    let audio = expected.get_array1("audio").unwrap().to_vec();
    let model = NoteOnsets::from_bytes(&bytes).unwrap();
    let mut wasm = WasmOnsetStream::load_core(&bytes, 3).unwrap();
    let mut direct = OnsetStream::with_ahead(&model, DEFAULT_STEP, 3);
    let mut frames = 0;
    for chunk in audio.chunks(1024) {
        let n = wasm.push_core(chunk);
        let want = direct.push(&model, chunk);
        assert_eq!(n, want.as_ref().map_or(0, |o| o.nrows()));
        assert_eq!(wasm.first_frame() as usize, frames);
        assert_eq!(
            wasm.onsets_core(),
            want.as_ref().map_or(&[][..], |o| o.as_slice().unwrap())
        );
        frames += n;
    }
    assert_eq!(frames, expected.get_array2("live").unwrap().nrows());

    let n = wasm.finish_core();
    let want = direct.finish(&model).unwrap();
    assert_eq!(n, want.nrows());
    assert_eq!(wasm.first_frame() as usize, frames);
    assert_eq!(wasm.onsets_core(), want.as_slice().unwrap());
    assert_eq!(frames + n, expected.get_array2("finished").unwrap().nrows());
}

#[test]
fn bad_weights_are_an_error() {
    assert!(WasmOnsetStream::load_core(b"not safetensors", 6).is_err());
}
