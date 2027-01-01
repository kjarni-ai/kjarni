use super::*;

const SECOND: usize = SAMPLE_RATE as usize;

/// Two chunks cover each sample: a long song is padded by 4 s and chunks
/// start every 4 s up to its end; an 8 s song is not padded.
#[test]
fn chunks_start_as_the_original_cuts_them() {
    assert_eq!(chunk_starts(6 * SECOND, 2, true), (vec![0, 4 * SECOND], 0));
    assert_eq!(chunk_starts(8 * SECOND, 2, true), (vec![0, 4 * SECOND], 0));
    let (starts, padding) = chunk_starts(10 * SECOND, 2, true);
    assert_eq!(padding, 4 * SECOND);
    assert_eq!(starts, [0, 4, 8, 12].map(|s| s * SECOND));
    // With four chunks per sample a song pads by 6 s only past 12 s.
    assert_eq!(
        chunk_starts(10 * SECOND, 4, true),
        ([0, 2, 4, 6, 8].map(|s| s * SECOND).to_vec(), 0)
    );
    let (starts, padding) = chunk_starts(13 * SECOND, 4, true);
    assert_eq!(padding, 6 * SECOND);
    assert_eq!(starts.len(), 10);
    // Without extended edges the last chunk ends with the song.
    assert_eq!(
        chunk_starts(10 * SECOND, 2, false),
        (vec![0, 2 * SECOND], 0)
    );
    assert_eq!(chunk_starts(3 * SECOND, 2, false), (vec![0], 0));
}

/// Chunks fade over 0.8 s except at the song's ends, and not at all with
/// one chunk per sample.
#[test]
fn windows_fade_between_chunks() {
    let fade = CHUNK_LENGTH / 10;
    let w = window(CHUNK_LENGTH, 2, false, false);
    assert_eq!(w[0], 0.0);
    assert_eq!(w[fade - 1], 1.0);
    assert_eq!(w[fade], 1.0);
    assert_eq!(w[CHUNK_LENGTH - fade], 1.0);
    assert_eq!(w[CHUNK_LENGTH - 1], 0.0);
    let first = window(CHUNK_LENGTH, 2, true, false);
    assert_eq!(first[0], 1.0);
    // A short last chunk fades in over what it has.
    let last = window(fade / 2, 2, false, true);
    assert_eq!(last.len(), fade / 2);
    assert_eq!(last[0], 0.0);
    assert!(last[fade / 2 - 1] < 0.51);
    assert!(
        window(CHUNK_LENGTH, 1, false, false)
            .iter()
            .all(|&v| v == 1.0)
    );
}

#[test]
fn padding_reflects_or_fills_with_zeros() {
    assert_eq!(
        reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2),
        [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]
    );
    assert_eq!(pad_to(&[1.0, 2.0, 3.0], 5, true), [1.0, 2.0, 3.0, 2.0, 1.0]);
    assert_eq!(
        pad_to(&[1.0, 2.0, 3.0], 5, false),
        [1.0, 2.0, 3.0, 0.0, 0.0]
    );
}

#[test]
fn qualities_parse() {
    assert_eq!(Quality::parse("medium"), Some(Quality::Medium));
    assert_eq!(Quality::parse("highest"), Some(Quality::Highest));
    assert_eq!(Quality::parse("best"), None);
    assert_eq!(Quality::High.settings(), (3, 2));
}
