//! Phonemes split into the pieces Kokoro speaks at once.

/// The most phonemes Kokoro reads at once: 512 positions less the boundary
/// token at each end.
pub const MAX_PHONEMES: usize = 510;

/// Phonemes packed into one piece where they fit. hexgrad's notes put
/// Kokoro at its best between about 100 and 200 tokens, and weak below 20.
const TARGET_PHONEMES: usize = 300;

fn len(s: &str) -> usize {
    s.chars().count()
}

/// Sentences: the text up to and including `.`, `!`, `?` or `…` and the
/// spaces after them.
fn sentences(phonemes: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = phonemes.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?' | '…') {
            // Closing quotes and brackets stay with their sentence.
            let mut end = i + c.len_utf8();
            while let Some(&(j, n)) = chars.peek() {
                if matches!(n, '.' | '!' | '?' | '…' | '”' | '"' | ')') {
                    end = j + n.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            if chars.peek().is_none_or(|&(_, n)| n.is_whitespace()) {
                out.push(phonemes[start..end].trim());
                start = end;
            }
        }
    }
    if start < phonemes.len() {
        out.push(phonemes[start..].trim());
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

/// A piece longer than Kokoro reads, cut where it pauses: after `:` or `;`,
/// then after `,` or `—`, then at a space, as Kokoro's pipeline cuts.
fn cut(mut s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    while len(s) > MAX_PHONEMES {
        let limit = s
            .char_indices()
            .nth(MAX_PHONEMES)
            .map_or(s.len(), |(i, _)| i);
        let head = &s[..limit];
        let at = [":;", ",—", " "]
            .iter()
            .find_map(|marks| head.rfind(|c: char| marks.contains(c)))
            .filter(|&i| i > 0)
            .map(|i| i + head[i..].chars().next().map_or(1, char::len_utf8))
            .unwrap_or(limit);
        out.push(s[..at].trim());
        s = s[at..].trim_start();
    }
    if !s.is_empty() {
        out.push(s);
    }
    out
}

/// Phonemes in pieces Kokoro can speak: sentences, packed together up to
/// [`TARGET_PHONEMES`] and cut where one is longer than [`MAX_PHONEMES`].
pub fn pieces(phonemes: &str) -> Vec<String> {
    pieces_at(phonemes).into_iter().map(|p| p.text).collect()
}

/// A piece of [`pieces_at`] and where its text came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub text: String,
    /// The stretches of the phonemes it holds, in order, joined in `text`
    /// by single spaces: (byte offset in the phonemes, byte offset in
    /// `text`, length in bytes).
    pub parts: Vec<(usize, usize, usize)>,
}

impl Piece {
    /// Where byte `at` of the phonemes is in `text`, if this piece holds it.
    pub fn position(&self, at: usize) -> Option<usize> {
        self.parts
            .iter()
            .find(|&&(from, _, len)| (from..from + len).contains(&at))
            .map(|&(from, to, _)| to + at - from)
    }
}

/// [`pieces`], each with where its text is in `phonemes`.
pub fn pieces_at(phonemes: &str) -> Vec<Piece> {
    let base = phonemes.as_ptr() as usize;
    let mut out: Vec<Piece> = Vec::new();
    let mut current = Piece {
        text: String::new(),
        parts: Vec::new(),
    };
    for sentence in sentences(phonemes).into_iter().flat_map(cut) {
        if !current.text.is_empty() && len(&current.text) + 1 + len(sentence) > TARGET_PHONEMES {
            out.push(std::mem::replace(
                &mut current,
                Piece {
                    text: String::new(),
                    parts: Vec::new(),
                },
            ));
        }
        if !current.text.is_empty() {
            current.text.push(' ');
        }
        // Every sentence is a slice of `phonemes`, so its address says where.
        let from = sentence.as_ptr() as usize - base;
        current
            .parts
            .push((from, current.text.len(), sentence.len()));
        current.text.push_str(sentence);
    }
    if !current.text.is_empty() {
        out.push(current);
    }
    out
}

/// `next` appended to `audio`, the two overlapping by `overlap` samples
/// faded one into the other, so a join makes no click.
pub fn crossfade(audio: &mut Vec<f32>, next: &[f32], overlap: usize) {
    let overlap = overlap.min(audio.len()).min(next.len());
    let start = audio.len() - overlap;
    for i in 0..overlap {
        let t = (i + 1) as f32 / (overlap + 1) as f32;
        audio[start + i] = audio[start + i] * (1.0 - t) + next[i] * t;
    }
    audio.extend_from_slice(&next[overlap..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_split_after_their_stop() {
        assert_eq!(
            sentences("həlˈO. hˌW ɑɹ ju? “ɡˈʊd!” fˈIn…"),
            ["həlˈO.", "hˌW ɑɹ ju?", "“ɡˈʊd!”", "fˈIn…"]
        );
        // A stop inside a word, as in a decimal, is no sentence end.
        assert_eq!(sentences("θɹˈi.fˈIv ɪt"), ["θɹˈi.fˈIv ɪt"]);
    }

    #[test]
    fn short_sentences_pack_and_long_ones_cut() {
        let short = "ɐ. ".repeat(10);
        assert_eq!(pieces(&short).len(), 1);

        let clause = format!("{}, ", "wˈʌn tˈu θɹˈi".repeat(10));
        let long = format!("{}.", clause.repeat(6));
        let parts = pieces(&long);
        assert!(parts.len() > 1);
        for p in &parts {
            assert!(len(p) <= MAX_PHONEMES, "{}", len(p));
            assert!(p.ends_with(',') || p.ends_with('.'), "{p}");
        }
        assert_eq!(
            parts.join(" ").replace(' ', ""),
            long.replace(' ', ""),
            "nothing lost"
        );
    }

    #[test]
    fn each_piece_knows_where_its_text_came_from() {
        let phonemes = format!("{}  ɐ. bˈi!", "wˈʌn tˈu, ".repeat(40).trim_end());
        let pieces = pieces_at(&phonemes);
        assert!(pieces.len() > 1);
        for piece in &pieces {
            for &(from, to, n) in &piece.parts {
                assert_eq!(&phonemes[from..from + n], &piece.text[to..to + n]);
            }
        }
        let last = pieces.last().unwrap();
        let at = phonemes.rfind("bˈi").unwrap();
        let pos = last.position(at).unwrap();
        assert_eq!(&last.text[pos..pos + "bˈi".len()], "bˈi");
        assert_eq!(pieces[0].position(at), None);
    }

    #[test]
    fn a_crossfade_overlaps_and_keeps_the_ends() {
        let mut a = vec![1.0; 10];
        crossfade(&mut a, &[0.0; 10], 4);
        assert_eq!(a.len(), 16);
        assert_eq!(a[5], 1.0);
        assert!(a[6] < 1.0 && a[9] > 0.0);
        assert_eq!(a[10], 0.0);
    }
}
