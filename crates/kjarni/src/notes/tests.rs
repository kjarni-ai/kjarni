use std::path::PathBuf;

use super::*;

fn piano() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/piano_synth.wav")
}

/// basic-pitch 0.4.0's notes for the piano, from
/// kjarni-models/tests/basic_pitch_notes_reference.py.
fn reference() -> Vec<(f64, f64, u8)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/tests/fixtures/basic_pitch_notes.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut out: Vec<_> = doc["piano"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e[0].as_f64().unwrap(),
                e[1].as_f64().unwrap(),
                e[2].as_u64().unwrap() as u8,
            )
        })
        .collect();
    out.sort_by(|a, b| (a.0, a.2).partial_cmp(&(b.0, b.2)).unwrap());
    out
}

fn load_samples() -> Vec<f32> {
    load(&piano()).unwrap()
}

async fn transcriber() -> NoteTranscriber {
    NoteTranscriber::builder()
        .quiet()
        .build()
        .await
        .expect("Basic Pitch loads")
}

#[tokio::test]
async fn a_file_gives_basic_pitchs_notes() {
    let found = transcriber().await.transcribe_file(piano()).unwrap();
    let got: Vec<_> = found
        .notes
        .iter()
        .map(|n| (n.start, n.end, n.pitch))
        .collect();
    let want = reference();
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g.0 - w.0).abs() < 1e-9 && (g.1 - w.1).abs() < 1e-9 && g.2 == w.2,
            "{g:?} against {w:?}"
        );
    }
    assert!((found.duration_secs - 2.5).abs() < 1e-9);
}

#[tokio::test]
async fn samples_at_another_rate_are_resampled() {
    let t = transcriber().await;
    let at_22k = t.transcribe_file(piano()).unwrap();
    // Each sample twice: 44.1 kHz audio of the same notes.
    let mono = t.frames_file(piano()).unwrap();
    assert_eq!(mono.note.ncols(), 88);
    let samples = load_samples();
    let doubled: Vec<f32> = samples.iter().flat_map(|&s| [s, s]).collect();
    let at_44k = t.transcribe(&doubled, 44_100).unwrap();
    let pitches = |n: &NoteTranscription| {
        let mut p: Vec<u8> = n.notes.iter().map(|n| n.pitch).collect();
        p.sort();
        p.dedup();
        p
    };
    assert_eq!(pitches(&at_44k), pitches(&at_22k));
}

#[tokio::test]
async fn silence_has_no_notes() {
    let t = transcriber().await;
    assert!(
        t.transcribe(&vec![0.0; 22_050], 22_050)
            .unwrap()
            .notes
            .is_empty()
    );
    assert!(t.transcribe(&[], 22_050).unwrap().notes.is_empty());
}

#[tokio::test]
async fn a_stream_gives_frames_in_order() {
    let t = transcriber().await;
    let samples = load_samples();
    let mut stream = t.stream(NOTES_SAMPLE_RATE).unwrap();
    let mut frames = 0;
    for chunk in samples.chunks(1000) {
        let first = stream.frames();
        if let Some(p) = stream.push(chunk).unwrap() {
            assert_eq!(first, frames, "frames come in order, none twice");
            frames += p.note.nrows();
        }
    }
    assert!(frames > 150, "{frames} frames from 2.5 s");
    assert!(t.stream(0).is_err());
}

#[tokio::test]
async fn out_of_range_settings_are_refused() {
    for b in [
        NoteTranscriber::builder().onset_threshold(1.5),
        NoteTranscriber::builder().frame_threshold(-0.1),
        NoteTranscriber::builder().min_frequency(0.0),
        NoteTranscriber::builder().max_frequency(f32::NAN),
    ] {
        assert!(matches!(
            b.quiet().build().await,
            Err(TranscriberError::InvalidConfig(_))
        ));
    }
}

/// `(tick, status, data1, data2)` of the note track, and the ticks a beat.
fn read_midi(bytes: &[u8]) -> (u16, Vec<(u64, u8, u8, u8)>) {
    assert_eq!(&bytes[..4], b"MThd");
    assert_eq!(u16::from_be_bytes([bytes[8], bytes[9]]), 1, "format 1");
    assert_eq!(u16::from_be_bytes([bytes[10], bytes[11]]), 2, "two tracks");
    let division = u16::from_be_bytes([bytes[12], bytes[13]]);
    let mut at = 14;
    let mut tracks = Vec::new();
    for _ in 0..2 {
        assert_eq!(&bytes[at..at + 4], b"MTrk");
        let len = u32::from_be_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        tracks.push(&bytes[at + 8..at + 8 + len]);
        at += 8 + len;
    }
    assert_eq!(at, bytes.len());
    assert_eq!(
        &tracks[0][1..7],
        &[0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20],
        "120 bpm"
    );
    let t = tracks[1];
    let (mut i, mut tick, mut out) = (0, 0u64, Vec::new());
    while i < t.len() {
        let mut d = 0u64;
        loop {
            d = (d << 7) | (t[i] & 0x7F) as u64;
            i += 1;
            if t[i - 1] & 0x80 == 0 {
                break;
            }
        }
        tick += d;
        match t[i] {
            0xFF => {
                assert_eq!(&t[i..i + 3], &[0xFF, 0x2F, 0x00]);
                i += 3;
            }
            0xC0 => {
                out.push((tick, 0xC0, t[i + 1], 0));
                i += 2;
            }
            s => {
                out.push((tick, s, t[i + 1], t[i + 2]));
                i += 3;
            }
        }
    }
    (division, out)
}

fn note(start: f64, end: f64, pitch: u8, amplitude: f32, bends: Vec<i32>) -> Note {
    Note {
        start,
        end,
        pitch,
        amplitude,
        bends,
    }
}

#[test]
fn midi_holds_the_notes_as_basic_pitch_writes_them() {
    let notes = [
        note(0.5, 1.0, 60, 0.5, vec![0, 3, -3]),
        note(0.75, 1.25, 64, 1.0, vec![1, 1]),
        note(2.0, 2.5, 67, 0.2, vec![0, 6]),
    ];
    let (division, ev) = read_midi(&notes_to_midi(&notes));
    assert_eq!(division, 220);
    assert_eq!(ev[0], (0, 0xC0, 4, 0), "Electric Piano 1");
    let on = |p: u8| {
        ev.iter()
            .find(|e| e.1 == 0x90 && e.2 == p)
            .copied()
            .unwrap()
    };
    let off = |p: u8| {
        ev.iter()
            .find(|e| e.1 == 0x80 && e.2 == p)
            .copied()
            .unwrap()
    };
    // 440 ticks a second; velocity round(127 * amplitude).
    assert_eq!(on(60), (220, 0x90, 60, 64));
    assert_eq!(off(60), (440, 0x80, 60, 0));
    assert_eq!(on(64), (330, 0x90, 64, 127));
    assert_eq!(on(67), (880, 0x90, 67, 25));
    // The overlapping notes keep no bends; the last has two, spread over it,
    // a bend of 6 (two semitones) at MIDI's top.
    let bends: Vec<_> = ev.iter().filter(|e| e.1 == 0xE0).collect();
    assert_eq!(bends.len(), 2, "{bends:?}");
    let value = |e: &(u64, u8, u8, u8)| ((e.3 as i32) << 7 | e.2 as i32) - 8192;
    assert_eq!((bends[0].0, value(bends[0])), (880, 0));
    assert_eq!((bends[1].0, value(bends[1])), (1100, 8191));
}

#[test]
fn a_note_may_end_and_start_again_on_one_tick() {
    let notes = [
        note(0.0, 0.5, 60, 0.5, vec![]),
        note(0.5, 1.0, 60, 0.5, vec![]),
    ];
    let (_, ev) = read_midi(&notes_to_midi(&notes));
    let at_half: Vec<u8> = ev.iter().filter(|e| e.0 == 220).map(|e| e.1).collect();
    assert_eq!(at_half, vec![0x80, 0x90]);
}
