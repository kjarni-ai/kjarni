//! The Anticipatory Music Transformer's arrival-time tokens.
//!
//! Every note is three tokens: when it starts, how long it lasts, and which
//! instrument plays which pitch, in 10 ms steps. Notes the model is to write
//! around (*controls*) use a second copy of the same three ranges, and are
//! placed in the sequence a few seconds before they sound, so the model sees
//! them coming. This follows `anticipation/vocab.py` and `anticipation/ops.py`
//! in github.com/jthickstun/anticipation.

/// Time steps per second.
pub const TIME_RESOLUTION: i64 = 100;
/// Times run from 0 to 100 s.
pub const MAX_TIME: u32 = 10_000;
/// Durations run from 0 to 10 s.
pub const MAX_DUR: u32 = 1_000;
pub const MAX_PITCH: u32 = 128;
/// 128 General MIDI programs, then drums.
pub const MAX_INSTR: u32 = 129;
pub const DRUMS: u32 = 128;
pub const MAX_NOTE: u32 = MAX_PITCH * MAX_INSTR;

pub const TIME_OFFSET: u32 = 0;
pub const DUR_OFFSET: u32 = TIME_OFFSET + MAX_TIME;
pub const NOTE_OFFSET: u32 = DUR_OFFSET + MAX_DUR;
/// A note that plays nothing, written to keep at least one note a second.
pub const REST: u32 = NOTE_OFFSET + MAX_NOTE;

pub const CONTROL_OFFSET: u32 = REST + 1;
pub const ATIME_OFFSET: u32 = CONTROL_OFFSET;
pub const ADUR_OFFSET: u32 = ATIME_OFFSET + MAX_TIME;
pub const ANOTE_OFFSET: u32 = ADUR_OFFSET + MAX_DUR;

pub const SPECIAL_OFFSET: u32 = ANOTE_OFFSET + MAX_NOTE;
pub const SEPARATOR: u32 = SPECIAL_OFFSET;
/// First token of a sequence with no notes to anticipate.
pub const AUTOREGRESS: u32 = SPECIAL_OFFSET + 1;
/// First token of a sequence with notes to anticipate.
pub const ANTICIPATE: u32 = SPECIAL_OFFSET + 2;
pub const VOCAB_SIZE: u32 = ANTICIPATE + 1;

/// How far ahead of its time a control is placed: 5 s.
pub const DELTA: i64 = 5 * TIME_RESOLUTION;
/// The model reads its first token and the last 1017 (339 notes) of the
/// sequence: 1024 positions with room for the note being written.
pub const WINDOW_NOTES: usize = 339;

/// One note or control: time, duration and note tokens.
pub type Triple = [u32; 3];

pub fn is_control(t: &Triple) -> bool {
    t[2] >= CONTROL_OFFSET
}

/// The note's start in time steps.
pub fn time_of(t: &Triple) -> i64 {
    if t[2] < CONTROL_OFFSET {
        (t[0] - TIME_OFFSET) as i64
    } else {
        (t[0] - ATIME_OFFSET) as i64
    }
}

/// Notes from `start` to `end` steps, both included.
pub fn clip(tokens: &[Triple], start: i64, end: i64) -> Vec<Triple> {
    tokens
        .iter()
        .filter(|t| {
            let at = time_of(t);
            start <= at && at <= end
        })
        .copied()
        .collect()
}

/// Sorts notes or controls (not a mix) by time, keeping the order of notes at
/// the same time.
pub fn sort(tokens: &mut [Triple]) {
    tokens.sort_by_key(|t| t[0]);
}

/// The latest start, 0 for none.
pub fn max_time(tokens: &[Triple]) -> i64 {
    tokens
        .iter()
        .filter(|t| t[2] != SEPARATOR)
        .map(time_of)
        .fold(0, i64::max)
}

/// The earliest start before any separator, 0 for none.
pub fn min_time(tokens: &[Triple]) -> i64 {
    let mut least: Option<i64> = None;
    for t in tokens {
        if t[2] == SEPARATOR {
            break;
        }
        let at = time_of(t);
        least = Some(least.map_or(at, |m| m.min(at)));
    }
    least.unwrap_or(0)
}

/// Adds rests so that no second passes without a note, up to `end_time`
/// steps; `0` means up to the last note, as in the reference.
pub fn pad(events: &[Triple], end_time: i64) -> Vec<Triple> {
    let end = TIME_OFFSET as i64
        + if end_time != 0 {
            end_time
        } else {
            max_time(events)
        };
    let density = TIME_RESOLUTION;
    let mut out = Vec::with_capacity(events.len());
    let mut previous = TIME_OFFSET as i64;
    for t in events {
        debug_assert!(!is_control(t), "pad runs before anticipation");
        let at = t[0] as i64;
        while at > previous + density {
            out.push([(previous + density) as u32, DUR_OFFSET, REST]);
            previous += density;
        }
        out.push(*t);
        previous = at;
    }
    while end > previous + density {
        out.push([(previous + density) as u32, DUR_OFFSET, REST]);
        previous += density;
    }
    out
}

/// Interleaves `controls` into `events`, each placed after the last event
/// that starts at least [`DELTA`] before it. Returns the sequence and the
/// controls still due after the last event.
pub fn anticipate(events: &[Triple], controls: &[Triple]) -> (Vec<Triple>, Vec<Triple>) {
    if controls.is_empty() {
        return (events.to_vec(), Vec::new());
    }
    let mut out = Vec::with_capacity(events.len() + controls.len());
    let mut next = 0;
    let control_time = |i: usize| controls.get(i).map_or(i64::MAX, time_of);
    let mut event_time = 0;
    for t in events {
        while next < controls.len() && event_time >= control_time(next) - DELTA {
            out.push(controls[next]);
            next += 1;
        }
        event_time = time_of(t);
        out.push(*t);
    }
    (out, controls[next..].to_vec())
}

/// The instruments in `tokens`, counting rests as one more, as the reference
/// does when it limits a song to 16.
pub fn instrument_count(tokens: &[Triple]) -> usize {
    let mut seen = [false; MAX_INSTR as usize + 1];
    for t in tokens {
        if t[2] >= SPECIAL_OFFSET {
            continue;
        }
        let note = if t[2] < CONTROL_OFFSET {
            t[2] - NOTE_OFFSET
        } else {
            t[2] - ANOTE_OFFSET
        };
        seen[(note / MAX_PITCH) as usize] = true;
    }
    seen.iter().filter(|&&s| s).count()
}

/// Whether instrument `instrument` plays in `tokens`.
pub fn has_instrument(tokens: &[Triple], instrument: u32) -> bool {
    tokens.iter().any(|t| {
        t[2] < SPECIAL_OFFSET && {
            let note = if t[2] < CONTROL_OFFSET {
                t[2] - NOTE_OFFSET
            } else {
                t[2] - ANOTE_OFFSET
            };
            note / MAX_PITCH == instrument
        }
    })
}

/// What the model is given before it writes its first note.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    /// [`ANTICIPATE`] when there are later notes to write around, else
    /// [`AUTOREGRESS`].
    pub z: u32,
    /// The notes up to the start, padded with rests, with the later notes due
    /// by then placed among them.
    pub tokens: Vec<Triple>,
    /// Later notes not placed yet, in time order.
    pub controls: Vec<Triple>,
    /// Where writing starts, in steps.
    pub start: i64,
    /// Where writing stops, in steps.
    pub end: i64,
    /// The latest note given up to the start, in steps.
    pub current: i64,
}

/// Sets up a fill from `start` to `end` seconds, as the reference's
/// `generate(inputs=..., controls=...)` does before it samples. `inputs` are
/// notes of the parts being written (sorted by start): those up to `start`
/// are the prompt, later ones are kept and written around. `controls` are
/// the other parts, already moved to the control range: the model sees each
/// a few seconds before it sounds.
pub fn prepare(
    inputs: &[Triple],
    controls: &[Triple],
    start_seconds: f64,
    end_seconds: f64,
) -> Prepared {
    // `int()` in the reference: truncation toward zero.
    let start = (TIME_RESOLUTION as f64 * start_seconds) as i64;
    let end = (TIME_RESOLUTION as f64 * end_seconds) as i64;
    let prompt = pad(&clip(inputs, 0, start), start);
    let future = clip(inputs, start + 1, max_time(inputs));
    // The reference clips controls from its DELTA of 5 read as steps, so
    // controls in the first 0.05 s are left out.
    let controls = clip(controls, 5, max_time(controls));
    let z = if future.is_empty() && controls.is_empty() {
        AUTOREGRESS
    } else {
        ANTICIPATE
    };
    let mut ahead: Vec<Triple> = controls;
    ahead.extend(future.iter().map(|t| t.map(|x| x + CONTROL_OFFSET)));
    sort(&mut ahead);
    let (mut tokens, mut controls) = anticipate(&prompt, &ahead);
    let current = max_time(&prompt);
    let due = controls
        .iter()
        .take_while(|c| current >= time_of(c) - DELTA)
        .count();
    tokens.extend(controls.drain(..due));
    Prepared {
        z,
        tokens,
        controls,
        start,
        end,
        current,
    }
}

/// The model's input for the next note: the first token, then the last
/// [`WINDOW_NOTES`] of `tokens` with times counted from the earliest of
/// them. Returns the input and that earliest time.
pub fn window(z: u32, tokens: &[Triple]) -> (Vec<u32>, i64) {
    let history = &tokens[tokens.len().saturating_sub(WINDOW_NOTES)..];
    let offset = min_time(history);
    let mut seq = Vec::with_capacity(1 + 3 * history.len() + 2);
    seq.push(z);
    for t in history {
        seq.push((t[0] as i64 - offset) as u32);
        seq.push(t[1]);
        seq.push(t[2]);
    }
    (seq, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(time: u32, dur: u32, instrument: u32, pitch: u32) -> Triple {
        [
            TIME_OFFSET + time,
            DUR_OFFSET + dur,
            NOTE_OFFSET + MAX_PITCH * instrument + pitch,
        ]
    }

    #[test]
    fn the_vocabulary_matches_the_reference() {
        assert_eq!(REST, 27_512);
        assert_eq!(CONTROL_OFFSET, 27_513);
        assert_eq!(SEPARATOR, 55_025);
        assert_eq!(AUTOREGRESS, 55_026);
        assert_eq!(ANTICIPATE, 55_027);
        assert_eq!(VOCAB_SIZE, 55_028);
    }

    #[test]
    fn padding_keeps_a_note_every_second() {
        let padded = pad(&[note(0, 50, 0, 60), note(350, 50, 0, 62)], 600);
        let times: Vec<u32> = padded.iter().map(|t| t[0]).collect();
        assert_eq!(times, [0, 100, 200, 300, 350, 450, 550]);
        assert!(padded[1..4].iter().all(|t| t[2] == REST));
    }

    #[test]
    fn a_control_follows_the_last_note_five_seconds_before_it() {
        let events = [
            note(0, 10, 0, 60),
            note(100, 10, 0, 60),
            note(200, 10, 0, 60),
        ];
        let control = note(650, 10, 0, 64).map(|x| x + CONTROL_OFFSET);
        let (tokens, left) = anticipate(&events, &[control]);
        // The last note, at 2 s, is more than 5 s before 6.5 s, so the
        // control is still waiting.
        assert_eq!(tokens.len(), 3);
        assert_eq!(left, [control]);
        let (tokens, left) = anticipate(
            &[note(0, 10, 0, 60), note(200, 10, 0, 60)],
            &[note(150, 10, 0, 64).map(|x| x + CONTROL_OFFSET)],
        );
        assert!(left.is_empty());
        assert!(is_control(&tokens[0]), "1.5 s is within 5 s of the start");
    }

    #[test]
    fn rests_count_as_an_instrument() {
        assert_eq!(
            instrument_count(&[note(0, 10, 0, 60), note(0, 10, 32, 40)]),
            2
        );
        assert_eq!(
            instrument_count(&[note(0, 10, 0, 60), [100, DUR_OFFSET, REST]]),
            2
        );
    }

    #[test]
    fn the_window_counts_time_from_its_earliest_note() {
        let tokens: Vec<Triple> = (0..400).map(|i| note(i * 10, 5, 0, 60)).collect();
        let (seq, offset) = window(AUTOREGRESS, &tokens);
        assert_eq!(seq.len(), 1 + 3 * WINDOW_NOTES);
        assert_eq!(offset, 610);
        assert_eq!(seq[1], 0);
        assert_eq!(seq[4], 10);
    }
}
