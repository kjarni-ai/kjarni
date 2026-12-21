//! Silero VAD against the official implementation (`silero-vad` 6.3, its
//! TorchScript model, torch 2.8, one thread). `silero_vad_reference.py` beside
//! this file prints the values and checks that the safetensors weights Kjarni
//! loads are the official ones.
//!
//! The fixtures: `speech.wav` with one second of silence before and two after,
//! and `two_speakers.flac`, 35 seconds of two speakers with pauses.

use std::path::Path;

use kjarni_models::models::silero_vad::{
    FRAME_SAMPLES, SileroVad, SpeechSegment, VadOptions, VadStream,
};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};

fn fixture(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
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

/// One second of silence, `speech.wav`, then two seconds of silence.
fn speech_with_silence() -> Vec<f32> {
    let mut audio = vec![0.0; 16_000];
    audio.extend(fixture("speech.wav"));
    audio.extend(vec![0.0; 32_000]);
    audio
}

async fn vad() -> SileroVad {
    SileroVad::from_registry(None, true)
        .await
        .expect("Silero VAD loads")
}

fn check_probabilities(got: &[f32], frames: usize, picks: &[(usize, f32)], mean: f32) {
    assert_eq!(got.len(), frames);
    for &(i, want) in picks {
        assert!(
            (got[i] - want).abs() < 1e-4,
            "frame {i}: {} against {want}",
            got[i]
        );
    }
    let got_mean = got.iter().sum::<f32>() / got.len() as f32;
    assert!(
        (got_mean - mean).abs() < 1e-5,
        "mean {got_mean} against {mean}"
    );
}

#[tokio::test]
async fn probabilities_match_the_official_model() {
    let vad = vad().await;
    check_probabilities(
        &vad.probabilities(&speech_with_silence()),
        438,
        &[
            (0, 0.01082),
            (39, 0.04269),
            (79, 0.99905),
            (119, 0.00295),
            (158, 0.99408),
            (198, 0.00721),
            (238, 0.99897),
            (278, 0.00381),
            (317, 0.99545),
            (357, 0.92785),
            (397, 0.0017),
            (437, 0.00098),
        ],
        0.513074,
    );
    check_probabilities(
        &vad.probabilities(&fixture("two_speakers.flac")),
        1094,
        &[
            (0, 0.01082),
            (99, 0.004),
            (198, 0.99922),
            (298, 0.99962),
            (397, 0.9686),
            (496, 0.92381),
            (596, 0.99904),
            (695, 0.51118),
            (794, 0.99995),
            (894, 0.99969),
            (993, 0.07552),
            (1093, 0.99732),
        ],
        0.670584,
    );
}

fn segments(list: &[(usize, usize)]) -> Vec<SpeechSegment> {
    list.iter()
        .map(|&(start, end)| SpeechSegment { start, end })
        .collect()
}

/// `get_speech_timestamps` with its defaults and three variations.
#[tokio::test]
async fn segments_match_the_official_implementation() {
    let vad = vad().await;
    let max_3s = VadOptions {
        max_speech_secs: 3.0,
        ..Default::default()
    };
    let max_3s_last = VadOptions {
        split_at_longest_silence: false,
        ..max_3s
    };
    let strict = VadOptions {
        threshold: 0.7,
        min_silence_ms: 500,
        speech_pad_ms: 100,
        ..Default::default()
    };

    let speech = speech_with_silence();
    let speech_defaults = segments(&[
        (21024, 51680),
        (68640, 77280),
        (79392, 86496),
        (102432, 137696),
        (146976, 184288),
    ]);
    assert_eq!(
        vad.speech_segments(&speech, &VadOptions::default()),
        speech_defaults
    );
    assert_eq!(vad.speech_segments(&speech, &max_3s), speech_defaults);
    assert_eq!(vad.speech_segments(&speech, &max_3s_last), speech_defaults);
    assert_eq!(
        vad.speech_segments(&speech, &strict),
        segments(&[
            (19904, 52800),
            (67520, 87104),
            (101312, 138816),
            (145856, 185408)
        ])
    );

    let two = fixture("two_speakers.flac");
    let before_split = [
        (4640, 35296),
        (52256, 61408),
        (63520, 70112),
        (86048, 121824),
        (130592, 168416),
        (187936, 213984),
    ];
    let after_split = [
        (363552, 387552),
        (393248, 429536),
        (434720, 465376),
        (476704, 507872),
        (524320, 533472),
        (535584, 542688),
    ];
    let with = |middle: &[(usize, usize)]| {
        segments(&[&before_split[..], middle, &after_split[..]].concat())
    };
    assert_eq!(
        vad.speech_segments(&two, &VadOptions::default()),
        with(&[(247328, 356832)])
    );
    // The 6.8 s turn is split twice at the 3 s limit.
    let split = with(&[(247328, 294400), (294400, 340992), (340992, 356832)]);
    assert_eq!(vad.speech_segments(&two, &max_3s), split);
    assert_eq!(vad.speech_segments(&two, &max_3s_last), split);
    assert_eq!(
        vad.speech_segments(&two, &strict),
        segments(&[
            (3520, 36416),
            (51136, 71232),
            (84928, 122944),
            (129472, 169536),
            (186816, 215104),
            (246208, 508480),
            (523200, 543296),
        ])
    );
}

/// A stream fed in uneven pieces gives the same probabilities as the whole
/// recording at once.
#[tokio::test]
async fn a_stream_in_any_pieces_matches_the_whole_recording() {
    let vad = vad().await;
    let audio = fixture("two_speakers.flac");
    let whole = vad.probabilities(&audio);

    let mut stream = VadStream::new();
    let mut got = Vec::new();
    let sizes = [1, 511, 512, 513, 160, 3000, 7];
    let mut at = 0;
    for size in sizes.iter().cycle() {
        if at >= audio.len() {
            break;
        }
        let end = (at + size).min(audio.len());
        got.extend(stream.push(&vad, &audio[at..end]));
        at = end;
    }
    got.extend(stream.finish(&vad));
    assert_eq!(stream.frames(), audio.len().div_ceil(FRAME_SAMPLES));
    assert_eq!(got, whole);
}
