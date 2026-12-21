//! Basic Pitch against its original ONNX model (spotify/basic-pitch's
//! nmp.onnx, kept unchanged in kjarni-ai/basic-pitch) run with onnxruntime.
//! `basic_pitch_reference.py` beside this file prints the values, and checks
//! that the safetensors weights Kjarni loads are the ONNX ones.
//!
//! The fixture, `piano_synth.wav`, is synthetic: decaying harmonics for a C
//! major chord (C4 E4 G4) at 0.1 s, then C5 D5 E5 F5 G5 a quarter second
//! apart from 1.1 s; 2.5 s at 22,050 Hz.

use std::path::Path;

use kjarni_models::models::basic_pitch::{
    BasicPitch, CONTOUR_BINS, DEFAULT_LAG, FRAME_CENTRE, HOP, KEYS, LOWEST_MIDI,
    MIN_WINDOW_SAMPLES, PitchStream, Pitches, WINDOW_SAMPLES,
};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use ndarray::Array2;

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

async fn model() -> BasicPitch {
    BasicPitch::from_registry(None, true)
        .await
        .expect("Basic Pitch loads")
}

/// `(frame, key or bin, value)` picks and the mean, from the reference.
fn check(
    name: &str,
    got: &Array2<f32>,
    shape: (usize, usize),
    picks: &[(usize, usize, f32)],
    mean: f32,
) {
    assert_eq!(got.dim(), shape, "{name} shape");
    for &(t, k, want) in picks {
        let v = got[[t, k]];
        assert!(
            (v - want).abs() < 1e-3,
            "{name}[{t}, {k}]: {v} against {want}"
        );
    }
    let m = got.mean().unwrap();
    assert!((m - mean).abs() < 1e-4, "{name} mean {m} against {mean}");
}

fn held(p: &Pitches, frame: usize) -> Vec<usize> {
    (0..KEYS)
        .filter(|&k| p.note[[frame, k]] > 0.5)
        .map(|k| k + LOWEST_MIDI as usize)
        .collect()
}

#[tokio::test]
async fn full_window_matches_onnxruntime() {
    let audio = fixture();
    let p = model().await.window(&audio[..WINDOW_SAMPLES]).unwrap();
    check(
        "contour",
        &p.contour,
        (172, CONTOUR_BINS),
        &[(33, 130, 0.869799), (86, 88, 0.094341), (5, 40, 0.094067)],
        0.1056292,
    );
    check(
        "note",
        &p.note,
        (172, KEYS),
        &[(12, 43, 0.897959), (86, 29, 0.099774), (5, 40, 0.089006)],
        0.1179086,
    );
    check(
        "onset",
        &p.onset,
        (172, KEYS),
        &[(137, 55, 0.972252), (86, 29, 0.063798), (5, 40, 0.073081)],
        0.0959695,
    );
    assert_eq!(held(&p, 40), [60, 64, 67], "the C major chord");
    assert_eq!(held(&p, 150), [76], "E5");
}

/// A shorter window than the model was exported for, against the numpy
/// version of the network (which matches onnxruntime on full windows).
#[tokio::test]
async fn short_window_matches_the_reference() {
    let audio = fixture();
    let p = model()
        .await
        .window(&audio[11_025..11_025 + MIN_WINDOW_SAMPLES])
        .unwrap();
    check(
        "contour",
        &p.contour,
        (130, CONTOUR_BINS),
        &[(77, 160, 0.8572), (65, 88, 0.105556), (5, 40, 0.108556)],
        0.1050977,
    );
    check(
        "note",
        &p.note,
        (130, KEYS),
        &[(3, 43, 0.888285), (65, 29, 0.101934), (5, 40, 0.094403)],
        0.1166188,
    );
    check(
        "onset",
        &p.onset,
        (130, KEYS),
        &[(94, 55, 0.979274), (65, 29, 0.07147), (5, 40, 0.088754)],
        0.0962061,
    );
}

#[tokio::test]
async fn too_short_a_window_is_an_error() {
    let err = model()
        .await
        .window(&vec![0.0; MIN_WINDOW_SAMPLES - 1])
        .expect_err("an error");
    assert!(err.to_string().contains("at least"), "{err}");
}

/// The live path: the last frames of a window, from the heads run on those
/// frames and their context alone, are the full window's.
#[tokio::test]
async fn tail_is_the_end_of_the_window() {
    let audio = fixture();
    let m = model().await;
    let full = m.window(&audio[..WINDOW_SAMPLES]).unwrap();
    for frames in [1, 4, 30] {
        let tail = m.tail(&audio[..WINDOW_SAMPLES], frames).unwrap();
        for (name, got, want) in [
            ("contour", &tail.contour, &full.contour),
            ("note", &tail.note, &full.note),
            ("onset", &tail.onset, &full.onset),
        ] {
            let want = want.slice(ndarray::s![want.nrows() - frames.., ..]);
            assert_eq!(got.dim(), want.dim(), "{name}, {frames} frames");
            let diff = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(diff < 1e-6, "{name}, {frames} frames: off by {diff}");
        }
    }
}

/// With no lag, audio pushed a frame at a time gives, for each frame, the
/// last frame of the window ending there, with silence before the stream.
#[tokio::test]
async fn stream_frames_are_the_ends_of_their_windows() {
    let audio = fixture();
    let m = model().await;
    let mut stream = PitchStream::with_lag(0);
    let mut padded = vec![0.0; WINDOW_SAMPLES];
    for (i, chunk) in audio.chunks(HOP).take(120).enumerate() {
        padded.extend_from_slice(chunk);
        let got = stream.push(&m, chunk).unwrap().expect("a frame");
        assert_eq!(stream.frames(), i + 1);
        if i % 20 == 0 {
            let want = m.tail(&padded[padded.len() - WINDOW_SAMPLES..], 1).unwrap();
            let diff = got
                .onset
                .iter()
                .chain(got.note.iter())
                .zip(want.onset.iter().chain(want.note.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(diff < 1e-6, "frame {i}: off by {diff}");
        }
    }
}

/// Listening as a browser would, 1,024 samples at a time, with the default
/// lag: the chord and each melody note start on their own keys, near when
/// they were played. The fixture's overtones are strong, and the original
/// model also hears onsets an octave and an octave and a fifth above a note
/// (its 2nd and 3rd harmonics) and re-strikes of a held key; anything else
/// fails.
#[tokio::test]
async fn stream_hears_the_notes_start() {
    let audio = fixture();
    let m = model().await;
    let mut stream = PitchStream::new();
    let mut onsets: Vec<(f32, usize)> = Vec::new();
    let mut previous = vec![0.0f32; KEYS];
    for chunk in audio.chunks(1024) {
        let first = stream.frames();
        let Some(p) = stream.push(&m, chunk).unwrap() else {
            continue;
        };
        for (j, row) in p.onset.rows().into_iter().enumerate() {
            let at = ((first + j) * HOP + FRAME_CENTRE) as f32 / 22_050.0;
            for k in 0..KEYS {
                // A key starts when its onset first rises past one half.
                if row[k] > 0.5 && previous[k] <= 0.5 {
                    onsets.push((at, k + LOWEST_MIDI as usize));
                }
                previous[k] = row[k];
            }
        }
    }
    // (start, end, key) as the fixture plays them.
    let played = [
        (0.10, 1.00, 60),
        (0.10, 1.00, 64),
        (0.10, 1.00, 67),
        (1.10, 1.50, 72),
        (1.35, 1.75, 74),
        (1.60, 2.00, 76),
        (1.85, 2.25, 77),
        (2.10, 2.50, 79),
    ];
    for (t, _, key) in played {
        assert!(
            onsets
                .iter()
                .any(|&(at, k)| k == key && (at - t).abs() < 0.03),
            "key {key} at {t} s not heard; heard {onsets:?}"
        );
    }
    let explained = |at: f32, k: usize| {
        played.iter().any(|&(t, end, key)| {
            let sounding = at > t - 0.03 && at < end;
            let harmonic = [-12, 12, 19].iter().any(|&d| key as i32 + d == k as i32);
            sounding && (k == key || harmonic)
        })
    };
    let stray: Vec<_> = onsets
        .iter()
        .filter(|&&(at, k)| !explained(at, k))
        .collect();
    assert!(stray.is_empty(), "onsets that were not played: {stray:?}");
}

/// Frames come out `lag` frames after they complete, and every frame comes
/// out once, in order, whatever the chunk sizes.
#[tokio::test]
async fn stream_returns_each_frame_once() {
    let audio = fixture();
    let m = model().await;
    for lag in [0, 2, DEFAULT_LAG] {
        let mut stream = PitchStream::with_lag(lag);
        let mut total = 0;
        let mut pushed = 0;
        for (i, chunk) in audio[..30_000].chunks(700).enumerate() {
            let chunk = &chunk[..chunk.len() - (i % 3) * 100];
            pushed += chunk.len();
            assert_eq!(stream.frames(), total);
            if let Some(p) = stream.push(&m, chunk).unwrap() {
                assert!(p.note.nrows() > 0);
                total += p.note.nrows();
            }
            assert_eq!(total, (pushed / HOP).saturating_sub(lag), "lag {lag}");
        }
    }
}
