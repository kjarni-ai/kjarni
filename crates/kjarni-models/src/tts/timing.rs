//! When each token of synthesised speech is spoken, from the frames Kokoro's
//! duration predictor gives each phoneme.
//!
//! This is Kokoro's pipeline's rule (`KPipeline.join_timestamps` in kokoro
//! 0.9.4), counted in half-frames:
//!
//! - the first token starts at the boundary token's frames less 3;
//! - a token lasts its phonemes' frames;
//! - the space after a token is split between it and the next, so tokens
//!   follow each other with no gap.
//!
//! A token with no phonemes takes no time, and its space is split like any
//! other.

/// What one token is to the duration predictor: how many ids its phonemes
/// became, and how many the space after it became (characters outside
/// Kokoro's vocabulary become none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenIds {
    pub phonemes: usize,
    pub space: usize,
}

/// When a token is spoken, in seconds from the start of its audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

/// Each token's span, or `None` for a token with no phonemes or one past
/// the end of `durations`. `durations` are the frames of every id, the
/// boundary token at each end included; `frames_per_second` is the sample
/// rate over the samples per frame (40 for Kokoro-82M).
pub fn token_spans(
    tokens: &[TokenIds],
    durations: &[usize],
    frames_per_second: f64,
) -> Vec<Option<Span>> {
    let mut out = vec![None; tokens.len()];
    if tokens.is_empty() || durations.len() < 3 {
        return out;
    }
    let half_frames = 2.0 * frames_per_second;
    let seconds = |half: usize| half as f64 / half_frames;
    let frames = |from: usize, to: usize| -> usize { durations[from..to].iter().sum() };

    let mut left = 2 * durations[0].saturating_sub(3);
    let mut right = left;
    let mut i = 1;
    for (n, t) in tokens.iter().enumerate() {
        if i >= durations.len() - 1 {
            break;
        }
        if t.phonemes == 0 {
            let end = (i + t.space).min(durations.len() - 1);
            let space = frames(i, end);
            left = right + space;
            right = left + space;
            i = end;
            continue;
        }
        let j = i + t.phonemes;
        if j >= durations.len() {
            break;
        }
        let start = left;
        let space_end = (j + t.space).min(durations.len());
        let space = frames(j, space_end);
        left = right + 2 * frames(i, j) + space;
        out[n] = Some(Span {
            start: seconds(start),
            end: seconds(left),
        });
        right = left + space;
        i = space_end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(phonemes: usize, space: usize) -> TokenIds {
        TokenIds { phonemes, space }
    }

    /// "Hello world." as Kokoro reads it: `həlˈO wˈɜɹld.`, three tokens.
    #[test]
    fn spaces_are_split_between_the_words_either_side() {
        // <bos> h ə l ˈ O ␠ w ˈ ɜ ɹ l d . <eos>
        let durations = [13, 2, 2, 3, 2, 6, 4, 3, 2, 5, 2, 3, 3, 7, 1];
        let spans = token_spans(&[ids(5, 1), ids(6, 0), ids(1, 0)], &durations, 40.0);
        let spans: Vec<(f64, f64)> = spans
            .iter()
            .map(|s| s.map(|s| (s.start, s.end)).unwrap())
            .collect();
        // Start: 2 × (13 − 3) = 20 half-frames. "Hello" is 15 frames (30
        // half-frames) plus half its 4-frame space: 20 + 30 + 4 = 54.
        // "world" starts there, takes the space's other half and its own
        // 18 frames: 54 + 4 + 36 = 94. "." follows with 7 frames: 108.
        assert_eq!(spans, [(0.25, 0.675), (0.675, 1.175), (1.175, 1.35)]);
    }

    #[test]
    fn a_token_without_phonemes_takes_no_time() {
        let durations = [3, 4, 2, 6, 5, 1];
        let spans = token_spans(&[ids(1, 1), ids(0, 1), ids(1, 0)], &durations, 40.0);
        assert!(spans[1].is_none());
        let (a, c) = (spans[0].unwrap(), spans[2].unwrap());
        // The first word ends halfway into its space, and the last starts
        // halfway into the space after the empty token.
        assert_eq!(a.end, (2 * 4 + 2) as f64 / 80.0);
        assert_eq!(c.start, (2 * 4 + 2 + 2 + 6) as f64 / 80.0);
    }

    #[test]
    fn short_or_empty_input_gives_no_times() {
        assert!(token_spans(&[], &[1, 2, 3], 40.0).is_empty());
        assert_eq!(token_spans(&[ids(1, 0)], &[1, 2], 40.0), [None]);
        // More tokens than durations: the rest have no times.
        let spans = token_spans(&[ids(1, 0), ids(5, 0)], &[3, 2, 1], 40.0);
        assert!(spans[0].is_some() && spans[1].is_none());
    }
}
