//! Cutting a text the model cannot read at once into parts it can.

/// `text` cut into parts of at most `budget` tokens as `count` measures them,
/// at paragraph breaks where it can, then at sentence ends, then between words.
pub(crate) fn split_for_model(
    text: &str,
    budget: usize,
    count: impl Fn(&str) -> usize,
) -> Vec<String> {
    fn pieces(
        text: &str,
        budget: usize,
        count: &dyn Fn(&str) -> usize,
        level: usize,
    ) -> Vec<String> {
        if count(text) <= budget || level == 3 {
            return vec![text.to_string()];
        }
        let units: Vec<String> = match level {
            0 => text.split("\n\n").map(str::to_string).collect(),
            1 => text
                .split_inclusive(['.', '!', '?', '\n'])
                .map(str::to_string)
                .collect(),
            _ => text.split_inclusive(' ').map(str::to_string).collect(),
        };
        let units: Vec<String> = units
            .into_iter()
            .flat_map(|u| pieces(&u, budget, count, level + 1))
            .collect();
        let joiner = if level == 0 { "\n\n" } else { "" };
        let mut out: Vec<String> = Vec::new();
        for unit in units {
            if unit.trim().is_empty() {
                continue;
            }
            if let Some(last) = out.last_mut() {
                let joined = format!("{last}{joiner}{unit}");
                if count(&joined) <= budget {
                    *last = joined;
                    continue;
                }
            }
            out.push(unit);
        }
        out
    }
    pieces(text, budget, &count, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(t: &str) -> usize {
        t.split_whitespace().count()
    }

    #[test]
    fn short_text_is_one_part() {
        assert_eq!(
            split_for_model("one two three", 10, words),
            ["one two three"]
        );
    }

    #[test]
    fn long_text_splits_at_paragraphs_first() {
        let text = "a b c d\n\ne f g\n\nh i j k l";
        let parts = split_for_model(text, 7, words);
        assert_eq!(parts, ["a b c d\n\ne f g", "h i j k l"]);
    }

    #[test]
    fn a_long_paragraph_splits_at_sentences_then_words() {
        let text = "One two three. Four five six. Seven eight nine ten eleven twelve thirteen.";
        let parts = split_for_model(text, 6, words);
        assert!(parts.iter().all(|p| words(p) <= 6), "{parts:?}");
        assert_eq!(parts[0], "One two three. Four five six.");
        // Nothing is lost or reordered.
        assert_eq!(parts.iter().map(|p| words(p)).sum::<usize>(), words(text));
        assert_eq!(parts.last().unwrap().trim(), "thirteen.");
    }
}
