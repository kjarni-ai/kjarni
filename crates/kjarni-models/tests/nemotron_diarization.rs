//! Nemotron 3 Diarization against transformers 5.25.1
//! (`Nemotron3DiarizationForAudioFrameClassification`, f32 on the CPU,
//! offline mode) on `two_speakers.flac`: Kennedy, then a LibriVox reader, then
//! Kennedy again. The 35 seconds span two chunks, so the speaker cache is
//! filled, compressed and read back.

use std::path::{Path, PathBuf};

use kjarni_models::models::nemotron_diarization::NemotronDiarizer;
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::ModelType;

fn samples(name: &str) -> Vec<f32> {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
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

/// The model, loaded once for every test here. Tests run in parallel, and
/// each loading it would download it into the same folder at once.
async fn model() -> &'static NemotronDiarizer {
    static MODEL: tokio::sync::OnceCell<NemotronDiarizer> = tokio::sync::OnceCell::const_new();
    MODEL
        .get_or_init(|| async {
            NemotronDiarizer::from_registry(ModelType::NemotronDiarization, None, true)
                .await
                .expect("Nemotron 3 Diarization loads")
        })
        .await
}

#[tokio::test]
async fn speaker_probabilities_match_transformers() {
    let diarizer = model().await;
    let probs = diarizer
        .speaker_probabilities(&samples("two_speakers.flac"))
        .unwrap();
    assert_eq!(probs.dim(), (3500, 8));

    // `model(**processor(audio)).logits.sigmoid()` at these frames, speakers 0 to 2.
    let reference: [(usize, [f32; 3]); 9] = [
        (50, [0.99022, 0.00135, 0.00081]),
        (400, [0.99206, 0.00222, 0.00087]),
        (1000, [0.99101, 0.00299, 0.00103]),
        (1300, [0.00026, 0.99839, 0.00063]),
        (2000, [0.00026, 0.99841, 0.00061]),
        (2700, [0.0001, 0.8911, 0.00044]),
        (3050, [0.98385, 0.0143, 0.00354]),
        (3300, [0.98331, 0.01308, 0.00322]),
        (3499, [0.84791, 0.01852, 0.00849]),
    ];
    for (frame, want) in reference {
        for (speaker, w) in want.into_iter().enumerate() {
            let got = probs[[frame, speaker]];
            assert!(
                (got - w).abs() < 2e-3,
                "frame {frame}, speaker {speaker}: {got}, not {w}"
            );
        }
    }
    let sum = |s: usize| probs.column(s).sum();
    assert!((sum(0) - 1251.24).abs() < 1.0, "speaker 0 total {}", sum(0));
    assert!((sum(1) - 1512.46).abs() < 1.0, "speaker 1 total {}", sum(1));
}

#[tokio::test]
async fn kennedy_keeps_his_label_when_he_speaks_again() {
    let diarizer = model().await;
    let segments = diarizer.diarize(&samples("two_speakers.flac")).unwrap();
    let got: Vec<(usize, f32, f32)> = segments
        .iter()
        .map(|s| (s.speaker, s.start, s.end))
        .collect();
    // `processor.extract_speaker_dict(logits, attention_mask)`.
    let want = [
        (0, 0.32, 2.35),
        (0, 3.28, 4.77),
        (0, 5.36, 10.64),
        (1, 11.75, 13.40),
        (1, 15.34, 29.00),
        (0, 29.81, 31.84),
        (0, 32.79, 34.16),
        (0, 34.88, 35.00),
    ];
    assert_eq!(got.len(), want.len(), "{got:?}");
    for ((speaker, start, end), (ws, wstart, wend)) in got.into_iter().zip(want) {
        assert_eq!(speaker, ws);
        assert!((start - wstart).abs() < 0.015, "start {start} vs {wstart}");
        assert!((end - wend).abs() < 0.015, "end {end} vs {wend}");
    }
}
