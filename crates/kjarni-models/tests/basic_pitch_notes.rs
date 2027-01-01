//! Basic Pitch's notes against Spotify's basic-pitch 0.4.0, from
//! `basic_pitch_notes_reference.py` (`fixtures/basic_pitch_notes.json`):
//!
//! - made-up frames, exact in float32 and built the same way on both sides,
//!   give exactly the reference's notes and pitch bends;
//! - `piano_synth.wav`, and it played twice in a row (four windows), give the
//!   reference's stitched frames and its notes, as `predict` makes them with
//!   its defaults.

use std::path::Path;

use kjarni_models::models::basic_pitch::notes::{
    self, NoteOptions, frame_notes, frame_time, pitch_bends,
};
use kjarni_models::models::basic_pitch::{BasicPitch, CONTOUR_BINS, KEYS, LOWEST_MIDI};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use ndarray::Array2;
use serde_json::Value;

fn fixture() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/basic_pitch_notes.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn piano() -> Vec<f32> {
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

/// The frames `made_up_frames` in the reference script builds.
fn made_up_frames() -> (Array2<f32>, Array2<f32>, Array2<f32>) {
    let t = 240;
    let mut note = Array2::<f32>::zeros((t, KEYS));
    let mut onset = Array2::<f32>::zeros((t, KEYS));
    let mut contour = Array2::<f32>::zeros((t, CONTOUR_BINS));
    let notes = [
        (10, 60, 39, 12, true),
        (30, 90, 43, 10, true),
        (35, 80, 44, 6, true),
        (100, 104, 50, 14, true),
        (120, 200, 27, 9, false),
        (150, 239, 60, 11, true),
        (205, 230, 39, 13, true),
    ];
    for (s, e, k, lvl, has_onset) in notes {
        for i in s..e {
            let mid = (s + e) / 2;
            let dip = e - s > 40 && mid <= i && i < mid + 3;
            note[[i, k]] = if dip { 0.0625 } else { lvl as f32 / 16.0 };
            let c = 3 * k + ((i - s) / 8) % 3 - 1;
            contour[[i, c]] = lvl as f32 / 16.0;
        }
        if has_onset {
            onset[[s, k]] = 0.875;
            onset[[s + 1, k]] = 0.5;
            if s > 0 {
                onset[[s - 1, k]] = 0.25;
            }
        }
    }
    (note, onset, contour)
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn bends(v: &Value) -> Vec<i32> {
    v.as_array()
        .map(|b| b.iter().map(|x| x.as_i64().unwrap() as i32).collect())
        .unwrap_or_default()
}

/// Notes in seconds against reference events `[start, end, pitch, amplitude,
/// bends]`, the same notes in the same order.
fn same_notes(got: &[notes::Note], want: &Value, amplitude_tol: f32, name: &str) {
    let mut want: Vec<&Value> = want.as_array().unwrap().iter().collect();
    want.sort_by(|a, b| {
        (f(&a[0]), f(&a[1]), f(&a[2]))
            .partial_cmp(&(f(&b[0]), f(&b[1]), f(&b[2])))
            .unwrap()
    });
    let mut got: Vec<_> = got.iter().collect();
    got.sort_by(|a, b| {
        (a.start, a.end, a.pitch)
            .partial_cmp(&(b.start, b.end, b.pitch))
            .unwrap()
    });
    let show = |n: &notes::Note| format!("{:.4}-{:.4} {}", n.start, n.end, n.pitch);
    assert_eq!(
        got.len(),
        want.len(),
        "{name}: {} notes against {}: {:?}",
        got.len(),
        want.len(),
        got.iter().map(|n| show(n)).collect::<Vec<_>>()
    );
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g.start - f(&w[0])).abs() < 1e-9,
            "{name} note {i} start: {}",
            show(g)
        );
        assert!(
            (g.end - f(&w[1])).abs() < 1e-9,
            "{name} note {i} end: {}",
            show(g)
        );
        assert_eq!(
            g.pitch as i64,
            w[2].as_i64().unwrap(),
            "{name} note {i} pitch"
        );
        assert!(
            (g.amplitude - f(&w[3]) as f32).abs() < amplitude_tol,
            "{name} note {i} amplitude {} against {}",
            g.amplitude,
            w[3]
        );
        assert_eq!(g.bends, bends(&w[4]), "{name} note {i} bends");
    }
}

#[test]
fn made_up_frames_give_the_reference_notes() {
    let g = &fixture()["made_up"];
    let (note, onset, contour) = made_up_frames();
    let found = frame_notes(note.view(), onset.view(), &NoteOptions::default());
    let want = g["frames"].as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{found:?}");
    for (n, w) in found.iter().zip(want) {
        assert_eq!(
            (n.start, n.end, n.key + LOWEST_MIDI as usize),
            (
                w[0].as_u64().unwrap() as usize,
                w[1].as_u64().unwrap() as usize,
                w[2].as_u64().unwrap() as usize
            )
        );
        assert!((n.amplitude - f(&w[3]) as f32).abs() < 1e-6, "{n:?}");
    }
    for (n, w) in found.iter().zip(g["bends"].as_array().unwrap()) {
        assert_eq!(pitch_bends(contour.view(), n), bends(w), "{n:?}");
    }
    let pitches = kjarni_models::models::basic_pitch::Pitches {
        contour,
        note,
        onset,
    };
    same_notes(
        &notes::notes(&pitches, &NoteOptions::default()),
        &g["events"],
        1e-6,
        "made up",
    );
}

#[test]
fn without_melodia_or_inferred_onsets_only_onset_peaks_start_notes() {
    let (note, onset, _) = made_up_frames();
    let options = NoteOptions {
        melodia: false,
        infer_onsets: false,
        ..Default::default()
    };
    let found = frame_notes(note.view(), onset.view(), &options);
    // The note with no onset (key 27) is found only by the melodia pass, and
    // the 4-frame one (key 50) is too short either way.
    assert!(
        found.iter().all(|n| n.key != 27 && n.key != 50),
        "{found:?}"
    );
    assert!(
        found.iter().any(|n| n.key == 39 && n.start == 10),
        "{found:?}"
    );
}

#[test]
fn frequency_limits_drop_the_keys_outside_them() {
    let (note, onset, _) = made_up_frames();
    // A4 (440 Hz, key 48) and up are dropped; so is everything below C3.
    let options = NoteOptions {
        max_frequency: Some(440.0),
        min_frequency: Some(130.81),
        ..Default::default()
    };
    let found = frame_notes(note.view(), onset.view(), &options);
    assert!(!found.is_empty());
    assert!(found.iter().all(|n| (27..48).contains(&n.key)), "{found:?}");
}

async fn model() -> BasicPitch {
    BasicPitch::from_registry(None, true)
        .await
        .expect("Basic Pitch loads")
}

async fn check_song(audio: &[f32], g: &Value, name: &str) {
    let p = model().await.recording(audio).unwrap();
    let frames = g["frames"].as_u64().unwrap() as usize;
    assert_eq!(p.note.nrows(), frames, "{name} frames");
    for (i, row) in g["rows"].as_array().unwrap().iter().enumerate() {
        let t = row.as_u64().unwrap() as usize;
        for (key, got) in [
            ("note", &p.note),
            ("onset", &p.onset),
            ("contour", &p.contour),
        ] {
            for (j, w) in g[key][i].as_array().unwrap().iter().enumerate() {
                let (v, w) = (got[[t, j]], f(w) as f32);
                assert!(
                    (v - w).abs() < 1e-3,
                    "{name} {key}[{t}, {j}]: {v} against {w}"
                );
            }
        }
    }
    same_notes(
        &notes::notes(&p, &NoteOptions::default()),
        &g["events"],
        1e-4,
        name,
    );
}

#[tokio::test]
async fn a_recording_gives_the_reference_notes() {
    check_song(&piano(), &fixture()["piano"], "piano").await;
}

#[tokio::test]
async fn windows_are_stitched_as_the_reference_does() {
    let once = piano();
    let twice = [once.as_slice(), once.as_slice()].concat();
    check_song(&twice, &fixture()["piano_twice"], "piano twice").await;
}

#[test]
fn the_last_frame_of_a_window_is_timed_before_the_next() {
    assert!(frame_time(171) < frame_time(172));
}
