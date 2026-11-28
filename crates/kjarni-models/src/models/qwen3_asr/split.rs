//! Long recordings are transcribed in pieces, cut where the audio is
//! quietest so that a cut rarely falls inside a word.

use std::ops::Range;

/// The stretch whose loudness decides a cut: 100 ms at 16 kHz.
const WINDOW: usize = 1600;
/// How far apart the stretches compared are: 10 ms.
const STEP: usize = 160;

/// Splits `samples` into consecutive ranges of at most `max` samples. Each
/// cut is made in the middle of the quietest `WINDOW` among the last
/// `search` samples before the limit.
pub fn split_at_pauses(samples: &[f32], max: usize, search: usize) -> Vec<Range<usize>> {
    assert!(max > WINDOW, "pieces must be longer than the window");
    let search = search.clamp(WINDOW, max);
    // Running sums of squares, so any stretch's energy is one subtraction.
    let mut energy = Vec::with_capacity(samples.len() + 1);
    energy.push(0f64);
    for &x in samples {
        energy.push(energy.last().unwrap() + (x as f64) * (x as f64));
    }
    let loudness = |start: usize| energy[start + WINDOW] - energy[start];

    let mut pieces = Vec::new();
    let mut start = 0;
    while samples.len() - start > max {
        let limit = start + max;
        let mut best = (limit - WINDOW, f64::INFINITY);
        let mut w = limit - search;
        while w + WINDOW <= limit {
            let e = loudness(w);
            if e < best.1 {
                best = (w, e);
            }
            w += STEP;
        }
        let cut = best.0 + WINDOW / 2;
        pieces.push(start..cut);
        start = cut;
    }
    pieces.push(start..samples.len());
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_audio_is_one_piece() {
        assert_eq!(
            split_at_pauses(&[0.5; 10_000], 16_000, 4_000),
            vec![0..10_000]
        );
    }

    #[test]
    fn cuts_fall_in_the_silences() {
        // Tone with a 200 ms silence at 5.5 s and another at 11 s.
        let mut audio: Vec<f32> = (0..16_000 * 15)
            .map(|i| (i as f32 * 0.05).sin() * 0.5)
            .collect();
        for gap in [88_000..91_200, 176_000..179_200] {
            audio[gap].fill(0.0);
        }
        let pieces = split_at_pauses(&audio, 16_000 * 6, 16_000 * 2);
        assert_eq!(pieces.len(), 3, "{pieces:?}");
        assert!((88_000..91_200).contains(&pieces[0].end), "{pieces:?}");
        assert!((176_000..179_200).contains(&pieces[1].end), "{pieces:?}");
        assert_eq!(pieces[2].end, audio.len());
        for p in &pieces {
            assert!(p.len() <= 16_000 * 6);
        }
    }

    #[test]
    fn without_a_pause_pieces_still_fit() {
        let audio = vec![0.3f32; 16_000 * 20];
        let pieces = split_at_pauses(&audio, 16_000 * 6, 16_000 * 2);
        assert!(pieces.iter().all(|p| p.len() <= 16_000 * 6), "{pieces:?}");
        assert_eq!(pieces.iter().map(|p| p.len()).sum::<usize>(), audio.len());
    }
}
