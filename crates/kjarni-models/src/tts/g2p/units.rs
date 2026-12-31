//! Units written after a number, such as `2,5 kg` and `10 km`, which each
//! language's rules read as words.

/// A unit a number can be written with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measure {
    Kilogram,
    Gram,
    Kilometre,
    Metre,
    Centimetre,
    Millimetre,
    Litre,
    Millilitre,
    Hour,
    Minute,
}

const SYMBOLS: &[(&str, Measure)] = &[
    ("kg", Measure::Kilogram),
    ("g", Measure::Gram),
    ("km", Measure::Kilometre),
    ("m", Measure::Metre),
    ("cm", Measure::Centimetre),
    ("mm", Measure::Millimetre),
    ("l", Measure::Litre),
    ("L", Measure::Litre),
    ("ml", Measure::Millilitre),
    ("mL", Measure::Millilitre),
    ("h", Measure::Hour),
    ("min", Measure::Minute),
];

/// The unit written at `cs[at]`, after at most one space, and how many
/// characters it takes with that space. The symbol must end there: `5 km`
/// and `5km.` are units, `5 kmh`, `5 mais` and `2 l'eau` are not.
pub fn unit_at(cs: &[char], at: usize) -> Option<(usize, Measure)> {
    let space = usize::from(matches!(cs.get(at), Some(' ' | '\u{a0}' | '\u{202f}')));
    let start = at + space;
    let len = cs[start.min(cs.len())..]
        .iter()
        .take_while(|c| c.is_ascii_alphabetic())
        .count();
    let ends = cs
        .get(start + len)
        .is_none_or(|&c| !c.is_alphanumeric() && !matches!(c, '\'' | '’'));
    if len == 0 || !ends {
        return None;
    }
    let symbol: String = cs[start..start + len].iter().collect();
    SYMBOLS
        .iter()
        .find(|(s, _)| *s == symbol)
        .map(|&(_, unit)| (space + len, unit))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> Option<(usize, Measure)> {
        let cs: Vec<char> = text.chars().collect();
        unit_at(&cs, 0)
    }

    #[test]
    fn a_unit_symbol_after_a_number_is_found() {
        assert_eq!(at(" kg de café"), Some((3, Measure::Kilogram)));
        assert_eq!(at("km."), Some((2, Measure::Kilometre)));
        assert_eq!(at("\u{a0}min"), Some((4, Measure::Minute)));
        assert_eq!(at(" L"), Some((2, Measure::Litre)));
    }

    #[test]
    fn a_word_that_starts_like_a_unit_is_not_one() {
        assert_eq!(at(" mais"), None);
        assert_eq!(at(" kmh"), None);
        assert_eq!(at("  kg"), None);
        assert_eq!(at(" KG"), None);
        assert_eq!(at(" l'eau"), None);
        assert_eq!(at(""), None);
    }
}
