//! Qwen3-ASR against transformers 5.24.1 (`Qwen3ASRForConditionalGeneration`,
//! f32 on the CPU, greedy): the same prompt, the same projected audio and the
//! same transcripts, on clips that end on a whole second, mid-second, and
//! span several attention windows.

use std::path::{Path, PathBuf};

use kjarni_models::models::qwen3_asr::{AsrOptions, AsrOutput, Qwen3AsrModel};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::ModelType;
use kjarni_transformers::{Device, WgpuContext};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni/tests/fixtures")
        .join(name)
}

/// 16 kHz mono, as recorded: not padded to Whisper's 30 seconds.
fn samples(name: &str) -> Vec<f32> {
    let config = AudioLoaderConfig {
        target_sample_rate: 16_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(fixture(name), &config).unwrap().samples
}

async fn model() -> Qwen3AsrModel {
    load(ModelType::Qwen3Asr0_6B, Device::Cpu).await
}

async fn load(model: ModelType, device: Device) -> Qwen3AsrModel {
    let context = match device {
        Device::Wgpu => Some(WgpuContext::new().await.expect("a GPU")),
        _ => None,
    };
    Qwen3AsrModel::from_registry(model, None, device, context, None)
        .await
        .expect("load qwen3-asr")
}

fn english(text: &str) -> AsrOutput {
    AsrOutput {
        language: Some("English".into()),
        text: text.into(),
    }
}

const KENNEDY: &str = "And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.";

#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b"]
async fn prompt_and_audio_match_transformers() {
    let model = model().await;
    audio_matches_transformers(&model, 1e-5);

    let (ids, start) = model.prompt(143, &AsrOptions::default()).unwrap();
    assert_eq!(ids.len(), 158);
    assert_eq!(start, 9);
    assert_eq!(
        ids[..10],
        [
            151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151676
        ]
    );
    assert_eq!(
        ids[ids.len() - 7..],
        [151676, 151670, 151645, 198, 151644, 77091, 198]
    );
    assert!(ids[start..start + 143].iter().all(|&id| id == 151676));

    // A forced language opens the reply with its header.
    let forced = AsrOptions {
        language: Some("en".into()),
        ..Default::default()
    };
    let (ids, _) = model.prompt(143, &forced).unwrap();
    assert_eq!(ids.len(), 161);
    assert_eq!(ids[ids.len() - 3..], [11528, 6364, 151704]);
}

/// The projected audio for speech.wav, within `tolerance` of transformers'.
fn audio_matches_transformers(model: &Qwen3AsrModel, tolerance: f32) {
    let audio = model.encode(&samples("speech.wav")).unwrap();
    // 11 s of audio: 1100 mel frames, 143 positions.
    assert_eq!(audio.dim(), (143, 1024));
    let head = [
        [
            0.043_424_82,
            -0.015_493_775,
            -0.032_911_81,
            0.023_787_787,
            -0.001_013_773_7,
        ],
        [
            0.005_759_754_7,
            -0.019_762_877,
            -0.035_420_913,
            0.002_798_173_8,
            -0.004_175_512_6,
        ],
    ];
    for (r, row) in head.iter().enumerate() {
        for (c, want) in row.iter().enumerate() {
            let got = audio[[r, c]];
            assert!(
                (got - want).abs() < tolerance,
                "[{r}, {c}] = {got}, not {want}"
            );
        }
    }
    let sum: f64 = audio.iter().map(|&x| x as f64).sum();
    assert!((sum - 106.635_25).abs() < 1e-2, "sum {sum}");
}

/// The encoder on the GPU: convolutions as patch products, the windows as a
/// batch with the last one padded.
#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b; needs a GPU"]
async fn audio_on_the_gpu_matches_transformers() {
    let model = load(ModelType::Qwen3Asr0_6B, Device::Wgpu).await;
    audio_matches_transformers(&model, 1e-4);
    // Under a second, and 7.3 s: one window, its rows short of a whole chunk.
    for len in [12_000, 116_800] {
        let speech = &samples("speech.wav")[..len];
        let cpu = model_cpu_encode(speech).await;
        let gpu = model.encode(speech).unwrap();
        assert_eq!(gpu.dim(), cpu.dim());
        let worst = (&gpu - &cpu).iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(worst < 1e-4, "{len} samples: off by {worst}");
    }
}

async fn model_cpu_encode(samples: &[f32]) -> ndarray::Array2<f32> {
    model().await.encode(samples).unwrap()
}

#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b"]
async fn transcripts_match_transformers() {
    the_0_6b_transcripts(&model().await);
}

/// The decoder on the GPU gives the CPU's transcripts. Four of them in one
/// tokio task: more GPU lock takes than the task's cooperative budget holds.
#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b; needs a GPU"]
async fn transcripts_on_the_gpu_match_transformers() {
    the_0_6b_transcripts(&load(ModelType::Qwen3Asr0_6B, Device::Wgpu).await);
}

fn the_0_6b_transcripts(model: &Qwen3AsrModel) {
    let speech = samples("speech.wav");
    let auto = AsrOptions::default();

    assert_eq!(model.transcribe(&speech, &auto).unwrap(), english(KENNEDY));
    // 7.3 s: the last chunk is part of a second.
    assert_eq!(
        model.transcribe(&speech[..116_800], &auto).unwrap(),
        english("And so, my fellow Americans, ask not what your country can do for you.")
    );
    let forced = AsrOptions {
        language: Some("English".into()),
        ..Default::default()
    };
    assert_eq!(
        model.transcribe(&speech, &forced).unwrap(),
        english(KENNEDY)
    );
    // 40 s: five attention windows of 8 s.
    assert_eq!(
        model
            .transcribe(&samples("gettysburg_40s.mp3"), &auto)
            .unwrap(),
        english(
            "This is a Librevox recording. All Librevox recordings are in the public domain. \
             For more information or to volunteer, please visit librevox.org. The Gettysburg \
             Address by Abraham Lincoln, November nineteenth, eighteen sixty-three. Four score \
             and seven years ago, our fathers brought forth on this continent a new nation, \
             conceived in liberty, and dedicated to the proposition that all men are created \
             equal. Now we are in."
        )
    );
}

#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b"]
async fn streamed_text_is_the_transcript() {
    let model = model().await;
    let mut streamed = String::new();
    let out = model
        .transcribe_with(&samples("speech.wav"), &AsrOptions::default(), |piece| {
            streamed.push_str(piece);
            true
        })
        .unwrap();
    // The `language English<asr_text>` header is not part of the stream.
    assert_eq!(streamed.trim(), out.text);
    assert_eq!(out.text, KENNEDY);

    // Returning false stops it.
    let mut pieces = 0;
    let cut = model
        .transcribe_with(&samples("speech.wav"), &AsrOptions::default(), |_| {
            pieces += 1;
            pieces < 3
        })
        .unwrap();
    assert_eq!(pieces, 3);
    assert!(cut.text.len() < KENNEDY.len() / 2, "{cut:?}");
}

#[tokio::test]
#[ignore = "downloads qwen3-asr-0.6b"]
async fn silence_gives_no_text() {
    let model = model().await;
    let out = model
        .transcribe(&vec![0.0; 32_000], &AsrOptions::default())
        .unwrap();
    assert_eq!(out.text, "", "{out:?}");
}

#[tokio::test]
#[ignore = "downloads qwen3-asr-1.7b (4 GB)"]
async fn the_1_7b_matches_transformers() {
    the_1_7b_transcripts(&load(ModelType::Qwen3Asr1_7B, Device::Cpu).await);
}

#[tokio::test]
#[ignore = "downloads qwen3-asr-1.7b (4 GB); needs a GPU"]
async fn the_1_7b_on_the_gpu_matches_transformers() {
    the_1_7b_transcripts(&load(ModelType::Qwen3Asr1_7B, Device::Wgpu).await);
}

fn the_1_7b_transcripts(model: &Qwen3AsrModel) {
    let auto = AsrOptions::default();
    assert_eq!(
        model.transcribe(&samples("speech.wav"), &auto).unwrap(),
        english(
            "And so, my fellow Americans, ask not what your country can do for you. \
             Ask what you can do for your country."
        )
    );
    assert_eq!(
        model
            .transcribe(&samples("gettysburg_40s.mp3"), &auto)
            .unwrap(),
        english(
            "This is a LibriVox recording. All LibriVox recordings are in the public domain. \
             For more information or to volunteer, please visit LibriVox.org. The Gettysburg \
             Address by Abraham Lincoln, November 19, 1863. Four score and seven years ago, \
             our fathers brought forth on this continent a new nation, conceived in liberty, \
             and dedicated to the proposition that all men are created equal. Now we are in"
        )
    );
}
