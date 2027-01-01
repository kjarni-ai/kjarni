//! Notes as a standard MIDI file, as basic-pitch's `note_events_to_midi`
//! writes them: 120 bpm at 220 ticks a beat, one Electric Piano 1 track on
//! channel 0, velocity `round(127 * amplitude)`, and each note's pitch bends
//! spread evenly over it (a bend of 3 is a semitone; MIDI's range is two).
//! Notes that overlap another keep no bends, since a channel's bend moves
//! every note on it.

use super::Note;

const TICKS_PER_BEAT: u16 = 220;
/// 120 bpm.
const MICROS_PER_BEAT: u32 = 500_000;
const TICKS_PER_SEC: f64 = TICKS_PER_BEAT as f64 * 2.0;
const ELECTRIC_PIANO_1: u8 = 4;

/// A standard MIDI file (format 1: a tempo track and a note track).
pub fn notes_to_midi(notes: &[Note]) -> Vec<u8> {
    let mut sorted: Vec<&Note> = notes.iter().collect();
    sorted.sort_by(|a, b| {
        (a.start, a.end, a.pitch)
            .partial_cmp(&(b.start, b.end, b.pitch))
            .unwrap()
    });
    let mut bent = vec![true; sorted.len()];
    for i in 0..sorted.len() {
        for j in i + 1..sorted.len() {
            if sorted[j].start >= sorted[i].end {
                break;
            }
            bent[i] = false;
            bent[j] = false;
        }
    }

    // (tick, order at the same tick, bytes): note-offs, then bends, then
    // note-ons, so a note can end and start again on one tick.
    let mut events: Vec<(u64, u8, Vec<u8>)> = Vec::new();
    let tick = |t: f64| (t.max(0.0) * TICKS_PER_SEC).round_ties_even() as u64;
    for (n, bent) in sorted.iter().zip(bent) {
        let velocity = ((127.0 * n.amplitude as f64).round_ties_even() as i64).clamp(1, 127) as u8;
        events.push((tick(n.start), 2, vec![0x90, n.pitch, velocity]));
        events.push((tick(n.end), 0, vec![0x80, n.pitch, 0]));
        if bent && !n.bends.is_empty() {
            let steps = n.bends.len();
            for (i, &b) in n.bends.iter().enumerate() {
                let t = if steps == 1 {
                    n.start
                } else {
                    n.start + (n.end - n.start) * i as f64 / (steps - 1) as f64
                };
                let value = ((b as f64 * 4096.0 / 3.0).round_ties_even() as i32).clamp(-8192, 8191);
                let raw = (value + 8192) as u16;
                events.push((tick(t), 1, vec![0xE0, (raw & 0x7F) as u8, (raw >> 7) as u8]));
            }
        }
    }
    events.sort_by_key(|(t, order, _)| (*t, *order));

    let mut notes_track = vec![0x00, 0xC0, ELECTRIC_PIANO_1];
    let mut last = 0;
    for (t, _, bytes) in events {
        delta(&mut notes_track, t - last);
        notes_track.extend(bytes);
        last = t;
    }
    notes_track.extend([0x00, 0xFF, 0x2F, 0x00]);

    let tempo = MICROS_PER_BEAT.to_be_bytes();
    let tempo_track = vec![
        0x00, 0xFF, 0x51, 0x03, tempo[1], tempo[2], tempo[3], 0x00, 0xFF, 0x2F, 0x00,
    ];

    let mut out = b"MThd".to_vec();
    out.extend(6u32.to_be_bytes());
    out.extend(1u16.to_be_bytes());
    out.extend(2u16.to_be_bytes());
    out.extend(TICKS_PER_BEAT.to_be_bytes());
    for track in [tempo_track, notes_track] {
        out.extend(b"MTrk");
        out.extend((track.len() as u32).to_be_bytes());
        out.extend(track);
    }
    out
}

/// A MIDI variable-length quantity.
fn delta(out: &mut Vec<u8>, mut v: u64) {
    let mut bytes = vec![(v & 0x7F) as u8];
    v >>= 7;
    while v > 0 {
        bytes.push(0x80 | (v & 0x7F) as u8);
        v >>= 7;
    }
    out.extend(bytes.into_iter().rev());
}
