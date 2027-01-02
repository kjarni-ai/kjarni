//! The Anticipatory Music Transformer against github.com/jthickstun/anticipation
//! running stanford-crfm/music-small-800k in transformers.
//! `music_transformer_reference.py` beside this file writes
//! `fixtures/music_transformer.json`: eight bars of piano and drums, and for
//! four fills of it the tokens the reference builds, its logits after them
//! and at every 64th position along them, and the tokens its sampler writes
//! with top_p close to zero, which keeps only the likeliest token at every
//! step. The last fill comes after 80 s of music, more than the model reads
//! at once, so its window moves on with every note.

use std::path::Path;

use kjarni_models::models::music_transformer::tokens::{
    self, CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, Triple,
};
use kjarni_models::models::music_transformer::{Fill, MusicTransformer, Note};
use kjarni_transformers::models::ModelType;
use kjarni_transformers::prelude::Device;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    notes: Vec<(f64, f64, u8, u32)>,
    cases: std::collections::BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    /// The notes the fill was given, as (time, duration, note) steps.
    given: Vec<[u32; 3]>,
    /// The notes of other parts, given as controls.
    given_controls: Vec<[u32; 3]>,
    start: f64,
    end: f64,
    z: u32,
    tokens: Vec<u32>,
    controls: Vec<u32>,
    model_input: Vec<u32>,
    logits: Vec<(usize, f32)>,
    argmax: usize,
    /// `(position, likeliest token, [(token, logit)])`.
    positions: Vec<(usize, usize, Vec<(usize, f32)>)>,
    /// The tokens written, rests included.
    written: Vec<u32>,
}

fn fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/music_transformer.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn triples(flat: &[u32]) -> Vec<Triple> {
    flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
}

fn events(given: &[[u32; 3]]) -> Vec<Triple> {
    given
        .iter()
        .map(|&[t, d, n]| [t, DUR_OFFSET + d, NOTE_OFFSET + n])
        .collect()
}

fn note(&[t, d, n]: &[u32; 3]) -> Note {
    let instrument = n / 128;
    Note {
        start: t as f64 / 100.0,
        duration: d as f64 / 100.0,
        pitch: (n % 128) as u8,
        program: if instrument == 128 {
            0
        } else {
            instrument as u8
        },
        drums: instrument == 128,
    }
}

#[test]
fn the_tokens_before_sampling_match_the_reference() {
    for (name, case) in fixture().cases {
        let controls: Vec<Triple> = events(&case.given_controls)
            .into_iter()
            .map(|t| t.map(|x| x + CONTROL_OFFSET))
            .collect();
        let p = tokens::prepare(&events(&case.given), &controls, case.start, case.end);
        assert_eq!(p.z, case.z, "{name}: first token");
        assert_eq!(p.tokens, triples(&case.tokens), "{name}: tokens");
        assert_eq!(p.controls, triples(&case.controls), "{name}: controls");
        assert_eq!(
            tokens::window(p.z, &p.tokens).0,
            case.model_input,
            "{name}: model input"
        );
    }
}

#[test]
fn notes_in_seconds_become_the_reference_tokens() {
    let f = fixture();
    let fill = Fill {
        notes: f
            .notes
            .iter()
            .map(|&(start, duration, pitch, program)| Note {
                start,
                duration,
                pitch,
                program: if program == 128 { 0 } else { program as u8 },
                drums: program == 128,
            })
            .collect(),
        start: 4.0,
        end: 6.0,
        ..Fill::default()
    };
    let (p, shift) = MusicTransformer::prepare(&fill).unwrap();
    let case = &f.cases["infill"];
    assert_eq!(shift, 0);
    assert_eq!(p.tokens, triples(&case.tokens));
    assert_eq!(p.controls, triples(&case.controls));
}

async fn model(device: Device) -> MusicTransformer {
    MusicTransformer::from_registry(ModelType::MusicSmall800k, None, device, None, true)
        .await
        .expect("the music transformer loads")
}

async fn check_logits(device: Device, tolerance: f32) {
    let m = model(device).await;
    for (name, case) in fixture().cases {
        let logits = m.logits(&case.model_input).await.unwrap();
        for &(id, want) in &case.logits {
            let got = logits[id];
            assert!(
                (got - want).abs() < tolerance,
                "{name}: logit {id} is {got}, the reference {want}"
            );
        }
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(argmax, case.argmax, "{name}: likeliest token");

        let every = m.logits_at_every_position(&case.model_input).await.unwrap();
        for (p, top, picks) in &case.positions {
            for &(id, want) in picks {
                let got = every[[*p, id]];
                assert!(
                    (got - want).abs() < tolerance,
                    "{name}: logit {id} at {p} is {got}, the reference {want}"
                );
            }
            let row = every.row(*p);
            let argmax = (0..row.len())
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap();
            assert_eq!(argmax, *top, "{name}: likeliest token at {p}");
        }
    }
}

async fn check_greedy(device: Device, names: &[&str]) {
    let m = model(device).await;
    let f = fixture();
    let greedy = Fill {
        top_p: 1e-9,
        ..Fill::default()
    };
    for &name in names {
        let case = &f.cases[name];
        let got: Vec<u32> = if case.given_controls.is_empty() {
            // Through the notes-in-seconds API.
            let fill = Fill {
                notes: case.given.iter().map(note).collect(),
                start: case.start,
                end: case.end,
                ..greedy.clone()
            };
            let (written, shift) = m.fill_tokens(&fill).await.unwrap();
            assert_eq!(shift, 0);
            written[0].iter().flatten().copied().collect()
        } else {
            let controls: Vec<Triple> = events(&case.given_controls)
                .into_iter()
                .map(|t| t.map(|x| x + CONTROL_OFFSET))
                .collect();
            let p = tokens::prepare(&events(&case.given), &controls, case.start, case.end);
            let mut rng = StdRng::seed_from_u64(0);
            m.write_tokens(&p, &greedy, &mut rng)
                .await
                .unwrap()
                .iter()
                .flatten()
                .copied()
                .collect()
        };
        assert_eq!(got, case.written, "{name}: the tokens written");
    }
}

#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB)"]
async fn logits_match_the_reference_on_cpu() {
    check_logits(Device::Cpu, 2e-3).await;
}

#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB)"]
async fn greedy_fills_match_the_reference_on_cpu() {
    check_greedy(
        Device::Cpu,
        &["continue", "infill", "from_zero", "long", "accompany"],
    )
    .await;
}

#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB) and needs a GPU"]
async fn logits_match_the_reference_on_gpu() {
    check_logits(Device::Wgpu, 2e-3).await;
}

#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB) and needs a GPU"]
async fn greedy_fills_match_the_reference_on_gpu() {
    check_greedy(
        Device::Wgpu,
        &["continue", "infill", "from_zero", "long", "accompany"],
    )
    .await;
}

#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB)"]
async fn a_fill_writes_only_what_it_is_asked_for() {
    let m = model(Device::Cpu).await;
    let f = fixture();
    let mut notes: Vec<Note> = f
        .notes
        .iter()
        .map(|&(start, duration, pitch, program)| Note {
            start,
            duration,
            pitch,
            program: if program == 128 { 0 } else { program as u8 },
            drums: program == 128,
        })
        .collect();
    // Two bars of bass to go on from.
    for (k, pitch) in [36, 36, 43, 48, 41, 41, 48, 53].into_iter().enumerate() {
        notes.push(Note {
            start: k as f64 * 0.5,
            duration: 0.45,
            pitch,
            program: 33,
            drums: false,
        });
    }
    let fill = Fill {
        notes: notes.clone(),
        start: 4.0,
        end: 6.0,
        instruments: Some(vec![33]),
        pitches: Some((28..=55).collect()),
        temperature: 1.2,
        top_p: 1.0,
        seed: 7,
        count: 2,
    };
    let suggestions = m.fill(&fill).await.unwrap();
    assert_eq!(suggestions.len(), 2);
    assert!(
        suggestions.iter().any(|s| !s.is_empty()),
        "no bass was written"
    );
    for s in &suggestions {
        for n in s {
            assert_eq!((n.program, n.drums), (33, false), "{n:?}");
            assert!((28..=55).contains(&n.pitch), "{n:?}");
            assert!(n.start >= 4.0 && n.start < 6.0, "{n:?}");
            assert!(!notes.contains(n), "a given note came back: {n:?}");
        }
    }
    // The same seed writes the same notes.
    assert_eq!(m.fill(&fill).await.unwrap(), suggestions);
}

/// The melody of #568: 16 piano notes over 8 s.
const MELODY: [(f64, f64, u8); 16] = [
    (0.0, 0.5, 64),
    (0.5, 0.5, 64),
    (1.0, 0.5, 65),
    (1.5, 0.5, 67),
    (2.0, 0.5, 67),
    (2.5, 0.5, 65),
    (3.0, 0.5, 64),
    (3.5, 0.5, 62),
    (4.0, 0.5, 60),
    (4.5, 0.5, 60),
    (5.0, 0.5, 62),
    (5.5, 0.5, 64),
    (6.0, 0.5, 64),
    (6.5, 0.5, 62),
    (7.0, 1.0, 62),
    (8.0, 0.5, 64),
];

/// A bass line under the melody from 0 s to 8 s, and the melody's own gap
/// from 4 s to 8 s, 16 seeds each, against `music_transformer_rates.py`'s
/// counts from the reference sampler in `fixtures/music_transformer_rates.json`.
///
/// Under the melody the reference leaves more than half its takes empty:
/// the model writes a part of rests. Kjarni writes a take again when it has
/// no notes, so few come back empty. A part the model means for chords is,
/// asked for a bass, no longer doubled over and over: seed 6 gave 303 notes
/// in 8 s. The busiest take allowed is 12 notes a second, a sixteenth-note
/// line at 120 bpm with its root an octave down.
#[tokio::test]
#[ignore = "downloads kjarni-ai/music-small-800k (489 MB)"]
async fn takes_have_notes_and_no_runaway() {
    #[derive(Deserialize)]
    struct Rates {
        bass: Vec<usize>,
        gap: Vec<usize>,
    }
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/music_transformer_rates.json");
    let reference: Rates = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let empty =
        |counts: &[usize]| counts.iter().filter(|&&n| n == 0).count() as f64 / counts.len() as f64;
    assert!(
        empty(&reference.bass) > 0.5,
        "the reference leaves most bass takes empty"
    );
    assert_eq!(empty(&reference.gap), 0.0);

    let m = model(Device::Cpu).await;
    let melody = |keep: &dyn Fn(f64) -> bool| -> Vec<Note> {
        MELODY
            .iter()
            .filter(|n| keep(n.0))
            .map(|&(start, duration, pitch)| Note {
                start,
                duration,
                pitch,
                program: 0,
                drums: false,
            })
            .collect()
    };
    for (name, fill, program) in [
        (
            "bass",
            Fill {
                notes: melody(&|_| true),
                start: 0.0,
                end: 8.0,
                instruments: Some(vec![33]),
                seed: 1,
                count: 16,
                ..Fill::default()
            },
            33,
        ),
        (
            "gap",
            Fill {
                notes: melody(&|t| !(4.0..8.0).contains(&t)),
                start: 4.0,
                end: 8.0,
                instruments: Some(vec![0]),
                seed: 1,
                count: 16,
                ..Fill::default()
            },
            0,
        ),
    ] {
        let takes = m.fill(&fill).await.unwrap();
        let counts: Vec<usize> = takes.iter().map(Vec::len).collect();
        eprintln!("  {name}: {counts:?}");
        assert!(
            empty(&counts) <= 0.125,
            "{name}: too many empty takes: {counts:?}"
        );
        let most = (12.0 * (fill.end - fill.start)) as usize;
        assert!(
            counts.iter().all(|&n| n <= most),
            "{name}: a take ran away: {counts:?}"
        );
        for take in &takes {
            for (i, a) in take.iter().enumerate() {
                assert_eq!((a.program, a.drums), (program, false), "{name}: {a:?}");
                assert!(
                    !take[i + 1..]
                        .iter()
                        .any(|b| b.start == a.start && b.pitch == a.pitch),
                    "{name}: a note written twice: {a:?}"
                );
            }
        }
    }
}
