//! The clean-up Qwen3-ASR's reference implementation applies to a transcript:
//! greedy decoding can loop on long or noisy audio, writing one character or
//! one short phrase over and over, and the loop is collapsed to one copy.
//! A port of `_detect_and_fix_repetitions` in transformers'
//! `processing_qwen3_asr.py`, itself from Qwen's `qwen_asr/inference/utils.py`,
//! with the same thresholds. It works on characters, as Python strings do.

/// Repeats past which a loop is collapsed, as in the reference.
pub const REPEAT_THRESHOLD: usize = 20;
/// The longest repeated phrase looked for, in characters.
const MAX_PATTERN: usize = 20;

/// `text` with every character repeated more than `REPEAT_THRESHOLD` times in
/// a row, and every phrase of up to 20 characters repeated `REPEAT_THRESHOLD`
/// times or more in a row, kept once.
pub fn fix_repetitions(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let chars = fix_char_repeats(&chars, REPEAT_THRESHOLD);
    fix_pattern_repeats(&chars, REPEAT_THRESHOLD, MAX_PATTERN)
        .into_iter()
        .collect()
}

/// A run of more than `thresh` equal characters becomes one.
fn fix_char_repeats(s: &[char], thresh: usize) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let mut count = 1;
        while i + count < s.len() && s[i + count] == s[i] {
            count += 1;
        }
        if count > thresh {
            out.push(s[i]);
        } else {
            out.extend_from_slice(&s[i..i + count]);
        }
        i += count;
    }
    out
}

/// From the left, the first phrase of 1 to `max_len` characters that repeats
/// at least `thresh` times in a row is kept once with all its repeats dropped,
/// and the rest of the text is cleaned the same way.
fn fix_pattern_repeats(s: &[char], thresh: usize, max_len: usize) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut s = s;
    'text: loop {
        let n = s.len();
        if n < thresh * 2 {
            out.extend_from_slice(s);
            return out;
        }
        let mut i = 0;
        while i + thresh * 2 <= n {
            for k in 1..=max_len {
                if i + k * thresh > n {
                    break;
                }
                let pattern = &s[i..i + k];
                let repeats = (1..thresh).all(|rep| &s[i + rep * k..i + rep * k + k] == pattern);
                if repeats {
                    let mut end = i + thresh * k;
                    while end + k <= n && &s[end..end + k] == pattern {
                        end += k;
                    }
                    out.extend_from_slice(pattern);
                    s = &s[end..];
                    continue 'text;
                }
            }
            out.push(s[i]);
            i += 1;
        }
        out.extend_from_slice(&s[i..]);
        return out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inputs and what transformers 5.24.1's `_detect_and_fix_repetitions`
    /// returns for them.
    const REFERENCE: &[(&str, &str, &str)] = &[
        (
            "plain",
            "The ferry leaves the harbour at nine.",
            "The ferry leaves the harbour at nine.",
        ),
        ("char_20", "aaaaaaaaaaaaaaaaaaaab", "aaaaaaaaaaaaaaaaaaaab"),
        ("char_21", "xaaaaaaaaaaaaaaaaaaaaab", "xab"),
        (
            "char_cjk",
            "你好啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊。",
            "你好啊。",
        ),
        (
            "word_loop",
            "Thanks for watching. thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you thank you bye",
            "Thanks for watching. thank you bye",
        ),
        (
            "word_19",
            "ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok done",
            "ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok done",
        ),
        (
            "tail_loop",
            "language English<asr_text>We need to go now. go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now go now ",
            "language English<asr_text>We need to go now. go now ",
        ),
        (
            "two_loops",
            "hahahahahahahahahahahahahahahahahahahahahahahahahahahahahaha and then la la la la la la la la la la la la la la la la la la la la la la end",
            "ha and then la end",
        ),
        (
            "long_pattern_21",
            "abcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstu!",
            "abcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstuabcdefghijklmnopqrstu!",
        ),
        (
            "pattern_20_chars",
            "abcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrstabcdefghijklmnopqrst",
            "abcdefghijklmnopqrst",
        ),
        ("short", "aaaa", "aaaa"),
        ("empty", "", ""),
        (
            "spaces",
            "word                                        word",
            "word word",
        ),
        (
            "icelandic",
            "Já já já já já já já já já já já já já já já já já já já já já já já já já já já já já já já já takk",
            "Já já takk",
        ),
    ];

    #[test]
    fn matches_transformers() {
        for (name, input, expected) in REFERENCE {
            assert_eq!(fix_repetitions(input), *expected, "{name}");
        }
    }

    #[test]
    fn leaves_ordinary_text_alone() {
        let text = "Hello, hello. The meeting starts at nine, nine thirty at the latest.";
        assert_eq!(fix_repetitions(text), text);
    }
}
