//! Whisper's prompt and word probabilities against transformers 5.25.1
//! (whisper-small, f32 on the CPU, greedy `generate` with
//! `return_timestamps=True` and `prompt_ids` from `get_prompt_ids`) on the
//! first 30 seconds of `gettysburg_40s.mp3`, decoded as one window. A word's
//! probability is the mean of its tokens' softmax probabilities, from one
//! decoder pass over the prompt, the start tokens and the tokens generated.

use std::path::{Path, PathBuf};

use kjarni_models::models::whisper::{
    AudioChunk, WhisperModel, WhisperTranscriberConfig, WhisperWord,
};
use kjarni_transformers::audio::{AudioLoaderConfig, compute_mel_spectrogram, load_audio};
use kjarni_transformers::models::registry::ModelType;
use kjarni_transformers::traits::Device;

fn first_window() -> AudioChunk {
    let path: PathBuf =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../kjarni/tests/fixtures/gettysburg_40s.mp3");
    let config = AudioLoaderConfig {
        target_sample_rate: 16_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    let mut samples = load_audio(path, &config).unwrap().samples;
    samples.truncate(30 * 16_000);
    AudioChunk {
        samples,
        start_secs: 0.0,
        duration_secs: 30.0,
    }
}

async fn words(prompt: Option<&str>, device: Device) -> (String, Vec<WhisperWord>) {
    let model = WhisperModel::from_registry(ModelType::WhisperSmall, None, device, None, None)
        .await
        .unwrap();
    let chunk = first_window();
    let mel = compute_mel_spectrogram(&chunk.samples, &model.expected_mel_config()).unwrap();
    let encoded = model.encode_mel(&mel).unwrap();
    let config = WhisperTranscriberConfig {
        language: Some("en".into()),
        timestamps: true,
        word_timestamps: true,
        prompt: prompt.map(str::to_string),
        ..Default::default()
    };
    let result = model.decode_chunk(&encoded, &config, &chunk, None).unwrap();
    let words = result.segments.into_iter().flat_map(|s| s.words).collect();
    (result.text, words)
}

fn check(words: &[WhisperWord], want: &[(usize, &str, f32)]) {
    for &(i, text, probability) in want {
        let word = &words[i];
        assert_eq!(word.text, text, "word {i}");
        let got = word.probability.expect("a decoded word has a probability");
        assert!(
            (got - probability).abs() < 1e-3,
            "{text}: {got} against transformers' {probability}"
        );
    }
}

/// Without a prompt, whisper-small writes "LibriVox"; each word's
/// probability is transformers' to 1e-3.
#[tokio::test]
#[ignore = "requires model weights"]
async fn word_probabilities_match_transformers() {
    let (text, words) = words(None, Device::Cpu).await;
    assert!(
        text.starts_with(" This is a LibriVox recording. All LibriVox recordings"),
        "{text}"
    );
    // (0.885167 + 0.891365 + 0.912570 + 0.991255) / 4 for " LibriVox",
    // (0.889456 + 0.727601) / 2 for " recording.". A "." that opens a token
    // starts a word, as in OpenAI's transcribe, so "LibriVox.org." is two.
    check(
        &words,
        &[
            (0, " This", 0.260786),
            (3, " LibriVox", 0.920089),
            (4, " recording.", 0.808529),
            (11, " public", 0.860554),
            (18, " volunteer,", 0.837075),
            (21, " LibriVox", 0.920048),
            (22, ".org.", 0.941504),
        ],
    );
}

/// A prompt that spells it "LibreVox" changes how whisper-small spells it,
/// as it does in transformers, and the probabilities follow it.
#[tokio::test]
#[ignore = "requires model weights"]
async fn a_prompt_steers_the_spelling_as_in_transformers() {
    a_prompt_steers_the_spelling_on(Device::Cpu).await;
}

/// The GPU's decoder takes the prompt one token at a time.
#[tokio::test]
#[ignore = "needs a GPU and model weights"]
async fn a_prompt_steers_the_spelling_on_the_gpu() {
    a_prompt_steers_the_spelling_on(Device::Wgpu).await;
}

async fn a_prompt_steers_the_spelling_on(device: Device) {
    let (text, words) = words(Some("Read by Jon for LibreVox."), device).await;
    assert!(
        text.starts_with(
            " This is a LibreVox recording. All LibreVox recordings are in the public domain."
        ),
        "{text}"
    );
    check(
        &words,
        &[
            (0, " This", 0.230787),
            (3, " LibreVox", 0.987612),
            (4, " recording.", 0.797817),
            (11, " public", 0.906412),
        ],
    );
}
