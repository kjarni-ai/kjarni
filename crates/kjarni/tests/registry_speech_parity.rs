//! Every speech model in the registry against its reference.
//!
//! Whisper and Qwen3-ASR are compared, through [`Transcriber`] as every
//! binding calls it, with what transformers 5.25.1 transcribes from the same
//! kjarni-ai repository: `parity/speech.py` writes `parity/<model>.json`. Each
//! clip is at most 30 seconds, so both decode it as one window, and the text
//! must be the same. Whisper is compared with a language given and timed
//! segments, and with the language detected and one segment; Kjarni decodes
//! both with timestamps, as transformers' reference does. Kyutai STT, Parakeet and Nemotron Diarization have references from
//! their own libraries, checked by the tests [`ELSEWHERE`] names, as do the
//! text-to-speech models.
//!
//! The comparisons are `#[ignore]`d: they download every model, so they run in
//! `./test-everything.sh`. `KJARNI_PARITY_MODELS=whisper-small` limits them to
//! the named models.

use std::path::{Path, PathBuf};

use kjarni::transcriber::Transcriber;
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::{ModelTask, ModelType};
use serde_json::Value;

/// Speech models whose reference comes from another library, and the test
/// that checks it.
const ELSEWHERE: [(&str, &str); 5] = [
    (
        "kyutai-stt-1b-en-fr",
        "crates/kjarni-models/tests/kyutai_stt.rs, against Kyutai's moshi, on the CPU and the GPU",
    ),
    (
        "kyutai-stt-2.6b-en",
        "crates/kjarni-models/tests/kyutai_stt.rs, against Kyutai's moshi, on the CPU and the GPU",
    ),
    (
        "nemotron-diarization",
        "crates/kjarni-models/tests/nemotron_diarization.rs, against transformers, on the CPU and the GPU",
    ),
    (
        "parakeet-tdt-0.6b-v3",
        "crates/kjarni-models/tests/parakeet.rs, against transformers' ParakeetForTDT, on the CPU",
    ),
    (
        "kokoro-82m",
        "crates/kjarni-models/tests/kokoro.rs, against Kokoro's PyTorch code (parity/tts.py), on the CPU (it has no GPU path yet)",
    ),
];

fn parity_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity")
}

fn is_speech(model: &ModelType) -> bool {
    matches!(
        model.info().task,
        ModelTask::SpeechToText | ModelTask::SpeakerDiarization
    )
}

#[test]
fn every_registry_speech_model_has_a_reference() {
    let missing: Vec<_> = ModelType::all()
        .filter(|m| is_speech(m) || m.info().task == ModelTask::TextToSpeech)
        .map(|m| m.cli_name())
        .filter(|name| {
            !parity_dir().join(format!("{name}.json")).exists()
                && !ELSEWHERE.iter().any(|(n, _)| n == name)
        })
        .collect();
    assert!(
        missing.is_empty(),
        "speech models without a reference: {missing:?}; add them to MODELS in \
         crates/kjarni/tests/parity/speech.py and run it"
    );
}

/// The clip's 16 kHz samples, as the reference cut them.
fn clip(clip: &Value) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(clip["file"].as_str().unwrap());
    let config = AudioLoaderConfig {
        target_sample_rate: 16_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    let samples = load_audio(&path, &config).unwrap().samples;
    let at = |key: &str| clip[key].as_u64().unwrap() as usize * 16_000;
    samples[at("start")..at("end").min(samples.len())].to_vec()
}

/// The settings each reference case used, as a builder.
fn transcriber(name: &str, case: &str, gpu: bool) -> kjarni::transcriber::TranscriberBuilder {
    let builder = Transcriber::builder(name).quiet();
    let builder = if gpu { builder.gpu() } else { builder.cpu() };
    match case {
        "en" => builder.language("en").timestamps(true),
        "detected" => builder.timestamps(false),
        other => panic!("{name}: unknown case {other}"),
    }
}

async fn check_all(gpu: bool) {
    let only = std::env::var("KJARNI_PARITY_MODELS").ok();
    let device = if gpu { "GPU" } else { "CPU" };
    let mut failures = Vec::new();
    for model in ModelType::all().filter(is_speech) {
        let name = model.cli_name();
        if let Some(only) = &only
            && !only.split(',').any(|n| n.trim() == name)
        {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(parity_dir().join(format!("{name}.json"))) else {
            let (_, test) = ELSEWHERE.iter().find(|(n, _)| *n == name).unwrap();
            eprintln!("  {name:<24} checked in {test}");
            continue;
        };
        let reference: Value = serde_json::from_str(&text).unwrap();
        let clips = &reference["clips"];
        let mut cases: Vec<(String, String, Value)> = Vec::new();
        for (clip_name, by_case) in reference["transcripts"].as_object().unwrap() {
            for (case, want) in by_case.as_object().unwrap() {
                if case == "language" {
                    continue;
                }
                cases.push((clip_name.clone(), case.clone(), want.clone()));
            }
        }
        // One transcriber per setting, shared by the clips.
        let mut settings: Vec<&str> = cases.iter().map(|(_, c, _)| c.as_str()).collect();
        settings.sort();
        settings.dedup();
        let mut wrong = 0;
        for setting in &settings {
            let t = transcriber(name, setting, gpu)
                .build()
                .await
                .unwrap_or_else(|e| panic!("{name} on the {device}: {e}"));
            for (clip_name, c, want) in &cases {
                if c != setting {
                    continue;
                }
                let clip_info = &clips[clip_name];
                let got = t
                    .transcribe_audio(&clip(clip_info), 16_000)
                    .unwrap_or_else(|e| panic!("{name} {clip_name} {c}: {e}"))
                    .text;
                let got = got.trim();
                let text = want["text"].as_str().unwrap();
                // Whisper ended its window before the audio did: transformers
                // stops there, Kjarni decodes the rest, so transformers' text
                // must be where Kjarni's begins. The clip cut mid-sentence
                // counts from any point before its end: a word starts in its
                // last second, and distil-large-v3 closes its window at 29.0
                // of 30 s, before it.
                let length = (clip_info["end"].as_u64().unwrap()
                    - clip_info["start"].as_u64().unwrap()) as f64;
                let cut_mid_sentence = clip_name == "two-speakers-30s";
                let ended_early = want["reached"]
                    .as_f64()
                    .is_some_and(|r| r < length - 1.0 || (cut_mid_sentence && r < length));
                let same = if ended_early {
                    got.starts_with(text)
                } else {
                    got == text
                };
                if !same {
                    wrong += 1;
                    failures.push(format!(
                        "{name} on the {device}, {clip_name}, {c}:\n    kjarni: {got}\n    torch:  {text}"
                    ));
                } else if ended_early && got != text {
                    eprintln!(
                        "  note: {name} {clip_name} {c}: Whisper ended its window at {:.1} s of {length} s; \
                         transformers stops there, Kjarni transcribed the rest",
                        want["reached"].as_f64().unwrap()
                    );
                }
            }
        }
        eprintln!(
            "  {name:<24} {:<6} {} transcripts",
            if wrong == 0 { "ok" } else { "FAILED" },
            cases.len()
        );
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[tokio::test]
#[ignore = "downloads every registry speech model"]
async fn registry_speech_models_match_transformers_on_the_cpu() {
    check_all(false).await;
}

#[tokio::test]
#[ignore = "downloads every registry speech model; needs a GPU"]
async fn registry_speech_models_match_transformers_on_the_gpu() {
    check_all(true).await;
}
