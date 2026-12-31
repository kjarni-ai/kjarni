//! Brazilian Portuguese text to the phonemes Kokoro's Brazilian voices
//! (`pf_dora`, `pm_alex`, `pm_santa`) read.
//!
//! Kokoro's pipeline reads Portuguese with espeak-ng (`pt-br`) and maps its
//! symbols to Kokoro's (misaki's `EspeakG2P("pt-br")`). These are Kjarni's
//! own rules for the same symbols.
//!
//! - **Letters:** `ch` and `x` are `ʃ`, `lh` `lj`, `nh` `ɲ`, `j` and `g`
//!   before e/i `ʒ`, `c` before e/i and `ç` `s`, `qu` and `gu` before e/i
//!   `k` and `ɡ`, `sh` `ʃ`, and `h` is silent. `t` and `d` before an `i` sound are
//!   `ʧ` and `ʤ`. `r` at the start of a word, doubled or after n, l and s is
//!   `x`; between vowels a tap (`ɾ`), and before a consonant `ɾə`. `s` is
//!   `z` between vowels. An `l` that ends a syllable is a glide (`W` after
//!   a, `ʊ` after e and i).
//! - **Vowels:** a vowel before `m` or `n` and a consonant is nasal (`ɐ̃ŋ`,
//!   `Aŋ`, `iŋ`, `oŋ`, `ũŋ`, the tilde a combining one as Kokoro reads it); `ão` is `ɐ̃ʊ̃`, a final `-am` too, and a final
//!   `-em` `Aŋ`. The diphthongs `ei`, `ai`, `au`, `ou`, `oi` and `eu` are
//!   `A`, `I`, `W`, `ow`, `oɪ` and `eʊ`. An unstressed final `a` is `æ`, `e`
//!   `y` and `o` `ʊ`.
//! - **Stress:** a written accent or tilde marks it; otherwise the second
//!   to last syllable of a word ending in a, e, o, am, em or ens (and an s
//!   after them), the last of any other. Syllables before the stress take
//!   secondary stress every other one from the first. Articles, most
//!   prepositions, `que`, `se`, `me` and a few short words are unstressed.
//! - **Between words:** a final unstressed `e` or `o` is a glide (`j`, `w`)
//!   before a vowel, a final `s` is `z` before a vowel or voiced consonant,
//!   and a final `r` is `ɾ` before a vowel.
//! - **Numbers** are read as Portuguese words: `1985` is "mil novecentos e
//!   oitenta e cinco". Times (`18:30`), dates (`24/12/2026`), amounts in
//!   reais, euros and dollars (`R$ 3,50`, "três reais e cinquenta
//!   centavos"), decimals, percentages, `1º` and common abbreviations
//!   (`Sr.`, `Dra.`, `etc.`) are read as words.

use std::collections::HashMap;

use super::PhonemeToken;
use super::units::{Measure, unit_at};

/// Words read with no stress.
const UNSTRESSED: &[&str] = &[
    "o", "a", "os", "as", "de", "do", "da", "dos", "das", "no", "na", "nos", "nas", "um", "num",
    "numa", "e", "que", "com", "por", "se", "me", "te", "lhe", "mas", "eu", "meu", "meus", "tem",
    "vou", "foi", "são", "ao", "aos", "às", "é",
];

/// Words with secondary stress before another word.
const BEFORE_A_WORD: &[&str] = &[
    "está", "estão", "estou", "para", "você", "onde", "ela", "ele", "elas", "eles", "esta", "este",
    "estas", "estes", "essa", "esse", "sempre", "tenho", "vamos", "pode", "minha", "nosso",
    "nossa", "nossos", "nossas", "uma", "até", "não", "à",
];

/// Stressed `o` that is closed (`o`) where the rules would open it.
const CLOSED_O: &[&str] = &[
    "hoje", "show", "todo", "toda", "todos", "todas", "jogo", "cachorro", "porque", "novo", "povo",
    "fogo", "voo", "bolo", "ontem", "isso", "isto", "boca", "sopa", "doce",
];

/// Stressed `e` that is open (`ɛ`) where the rules would close it.
const OPEN_E: &[&str] = &[
    "ela", "elas", "esta", "estas", "essa", "essas", "festa", "terra", "pedra", "sete", "dez",
    "pé", "café", "era", "eram", "velho", "velha", "mulher",
];

/// Words read as these phonemes, ahead of the rules.
const RESPELLED: &[(&str, &str)] = &[
    ("muito", "mwˈiŋtʊ"),
    ("muita", "mwˈiŋtæ"),
    ("muitos", "mwˈiŋtʊS"),
    ("muitas", "mwˈiŋtæS"),
    ("ao", "W"),
    ("aos", "WS"),
    ("à", "ˌaː"),
    ("às", "aːS"),
    ("são", "sɐ̃ʊ̃"),
    ("e", "i"),
];

/// Kokoro's symbols for the context-dependent sounds at a word's end, as
/// placeholders until the next word is known.
const FINAL_E: char = 'Y';
const FINAL_O: char = 'U';
const FINAL_S: char = 'S';
const FINAL_R: char = 'R';

fn is_vowel_letter(c: char) -> bool {
    "aeiouáàâãéêíóôõúü".contains(c)
}

fn plain(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ã' => 'a',
        'é' | 'ê' => 'e',
        'í' => 'i',
        'ó' | 'ô' | 'õ' => 'o',
        'ú' | 'ü' => 'u',
        c => c,
    }
}

fn accented(c: char) -> bool {
    "áàâãéêíóôõú".contains(c)
}

fn is_front(c: Option<char>) -> bool {
    c.is_some_and(|c| matches!(plain(c), 'e' | 'i'))
}

fn voiced(c: char) -> bool {
    matches!(c, 'b' | 'd' | 'g' | 'j' | 'l' | 'm' | 'n' | 'r' | 'v' | 'z')
}

/// A syllable's vowel: the letters from `start`, `len` of them (two for a
/// diphthong).
#[derive(Clone, Copy, Debug)]
struct Nucleus {
    start: usize,
    len: usize,
}

/// The word's vowels, with `u` silent or a glide after `q` and `g` left
/// out, and falling diphthongs as one.
fn nuclei(cs: &[char]) -> Vec<Nucleus> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if !is_vowel_letter(c) {
            i += 1;
            continue;
        }
        // The u of qu and gu before a vowel.
        if c == 'u'
            && i > 0
            && matches!(cs[i - 1], 'q' | 'g')
            && cs.get(i + 1).is_some_and(|&n| is_vowel_letter(n))
        {
            i += 1;
            continue;
        }
        let next = cs.get(i + 1).copied();
        let after = cs.get(i + 2).copied();
        let falling = match (plain(c), next) {
            (_, Some(n)) if accented(n) => false,
            ('a' | 'e' | 'o' | 'u', Some('i')) if after.is_some_and(is_vowel_letter) => true,
            ('a' | 'e' | 'o', Some('i' | 'u')) => {
                // Not before nh (rainha) or another vowel.
                (after != Some('n') || cs.get(i + 3) != Some(&'h'))
                    && !after.is_some_and(is_vowel_letter)
            }
            ('i', Some('u')) | ('u', Some('i')) => {
                !after.is_some_and(|a| is_vowel_letter(a) || a == 'm' || a == 'n') && !accented(c)
            }
            _ => false,
        } || matches!((c, next), ('ã', Some('o' | 'e')) | ('õ', Some('e')));
        let len = if falling { 2 } else { 1 };
        out.push(Nucleus { start: i, len });
        i += len;
    }
    out
}

/// Which nucleus is stressed.
fn stressed(cs: &[char], ns: &[Nucleus]) -> usize {
    if ns.is_empty() {
        return 0;
    }
    let acute = ns.iter().position(|n| {
        cs[n.start..n.start + n.len]
            .iter()
            .any(|&c| accented(c) && c != 'ã' && c != 'õ')
    });
    if let Some(k) = acute {
        return k;
    }
    if let Some(k) = ns.iter().position(|n| matches!(cs[n.start], 'ã' | 'õ')) {
        return k;
    }
    let n = ns.len();
    if n == 1 {
        return 0;
    }
    let word: String = cs.iter().collect();
    let base = word.strip_suffix('s').unwrap_or(&word);
    let penult = base.ends_with('a')
        || base.ends_with('e')
        || base.ends_with('o')
        || word.ends_with("am")
        || word.ends_with("em")
        || word.ends_with("ens");
    if penult { n - 2 } else { n - 1 }
}

/// The phonemes of a word, with placeholders for its context-dependent
/// final sounds. `stress` is `None` for an unstressed word and its mark
/// otherwise.
fn read_word(word: &str, stress: Option<char>) -> String {
    if let Some((_, s)) = RESPELLED.iter().find(|(w, _)| *w == word) {
        return match stress {
            Some('ˌ') => s.replacen('ˈ', "ˌ", 1),
            _ => s.to_string(),
        };
    }
    let cs: Vec<char> = word.chars().collect();
    let ns = nuclei(&cs);
    let st = stressed(&cs, &ns);
    // Secondary stress on every other syllable from the first before the
    // stress, in words of three syllables or more; past the first, not on
    // the syllable right before the stress.
    let secondary = |k: usize| {
        stress.is_some() && ns.len() >= 3 && k < st && k.is_multiple_of(2) && (k == 0 || k + 1 < st)
    };
    let nucleus_at: HashMap<usize, usize> =
        ns.iter().enumerate().map(|(k, n)| (n.start, k)).collect();
    let at = |k: usize| cs.get(k).copied();
    let vowel_at = |k: usize| at(k).is_some_and(is_vowel_letter);
    let last_nucleus = ns.len().saturating_sub(1);
    // Whether the letters from `k` on are the word's end, but for an s.
    let ends_at = |k: usize| k >= cs.len() || (k + 1 == cs.len() && cs[k] == 's');
    // Whether an i sound follows a t or d at `k`: an i, or an unstressed
    // final e.
    let i_sound = |k: usize| match at(k) {
        Some('i' | 'í') => true,
        Some('e') => {
            ends_at(k + 1)
                && nucleus_at
                    .get(&k)
                    .is_some_and(|&n| n != st || stress.is_none())
        }
        _ => false,
    };

    let mut s = String::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if let Some(&k) = nucleus_at.get(&i) {
            let n = ns[k];
            let here = k == st && stress.is_some();
            if here {
                s.push(stress.unwrap_or('ˈ'));
            } else if secondary(k) {
                s.push('ˌ');
            }
            let first = plain(cs[n.start]);
            let end = n.start + n.len;
            // A nasal: a vowel before m or n and a consonant or the end.
            let nasal_m = n.len == 1
                && matches!(at(end), Some('m' | 'n'))
                && !vowel_at(end + 1)
                && at(end + 1) != Some('h');
            if n.len == 2 {
                let pair: String = cs[n.start..end].iter().map(|&c| plain(c)).collect();
                let tilde = matches!(cs[n.start], 'ã' | 'õ');
                s.push_str(match (pair.as_str(), tilde) {
                    ("ao", true) => "ɐ̃ʊ̃",
                    ("ae", true) => "ɐ̃y",
                    ("oe", true) => "o\u{303}j",
                    ("ai", _) => "I",
                    ("ei", _) => "A",
                    ("au", _) => "W",
                    ("ou", _) => "ow",
                    ("oi", _) => "oɪ",
                    ("eu", _) => "eʊ",
                    ("iu", _) => "iʊ",
                    ("ui", _) => "ui",
                    _ => "",
                });
                i = end;
                continue;
            }
            if nasal_m {
                let before_lip = matches!(at(end + 1), Some('p' | 'b'));
                let word_end = ends_at(end + 1);
                let v = match first {
                    'a' if word_end && at(end) == Some('m') && !here => "ɐ̃ʊ̃",
                    'a' => "ɐ̃",
                    'e' => "A",
                    'i' => "i",
                    'o' => "o",
                    _ => "u\u{303}",
                };
                s.push_str(v);
                if v != "ɐ̃ʊ̃" {
                    s.push_str(if before_lip { "m" } else { "ŋ" });
                }
                i = end + 1;
                continue;
            }
            // An unstressed word's only vowel is reduced too, but for a.
            let final_vowel =
                k == last_nucleus && ends_at(end) && !here && (k > 0 || stress.is_none());
            let before_nasal = matches!(at(end), Some('m' | 'n')) && vowel_at(end + 1)
                || (at(end) == Some('n') && at(end + 1) == Some('h'));
            let after_stress = k > st;
            let v: String = match (cs[n.start], here) {
                ('á', _) => "a".into(),
                ('à', _) => "a".into(),
                ('â' | 'ã', _) => "ɐ̃".into(),
                ('é', _) => "ɛ".into(),
                ('ê', _) => "e".into(),
                ('í', _) => "i".into(),
                ('ó', _) => "ɔ".into(),
                ('ô', _) => "o".into(),
                ('õ', _) => "o\u{303}".into(),
                ('ú', _) => "u".into(),
                ('a', _) if final_vowel && k > 0 => "æ".into(),
                ('e', _) if final_vowel => FINAL_E.to_string(),
                ('o', _) if final_vowel => FINAL_O.to_string(),
                ('a', true) if before_nasal => "ɐ̃".into(),
                ('a', true) => "a".into(),
                ('a', false) if at(end) == Some('n') && at(end + 1) == Some('h') => "ɐ̃".into(),
                ('a', false) if after_stress && at(end) == Some('r') && ends_at(end + 1) => {
                    "a".into()
                }
                ('a', false) if before_nasal || after_stress => "æ".into(),
                ('e', true) => {
                    let open = OPEN_E.contains(&word)
                        || at(end) == Some('l') && ends_at(end + 1)
                        || (matches!(at(end), Some('r'))
                            && at(end + 1).is_some_and(|c| !is_vowel_letter(c)))
                        || (at(end) == Some('r') && at(end + 1) == Some('r'));
                    if open { "ɛ".into() } else { "e".into() }
                }
                ('o', true) => {
                    let closed = CLOSED_O.contains(&word)
                        || vowel_at(end)
                        || matches!(at(end), Some('m' | 'n'))
                        || (at(end) == Some('r') && ends_at(end + 1))
                        || word.ends_with("ores")
                        || word.ends_with("oso")
                        || word.ends_with("osos");
                    if closed { "o".into() } else { "ɔ".into() }
                }
                // An i after the stress before a vowel is a glide.
                ('i', false) if after_stress && vowel_at(end) => "j".into(),
                (v, _) => plain(v).to_string(),
            };
            s.push_str(&v);
            i = end;
            continue;
        }
        let next = at(i + 1);
        let prev_vowel = i > 0 && vowel_at(i - 1);
        let syllable_end = !next.is_some_and(is_vowel_letter);
        match c {
            'u' => i += 1, // the u of qu and gu
            'h' => i += 1,
            'c' if next == Some('h') => {
                s.push('ʃ');
                i += 2;
            }
            'c' if is_front(next) => {
                s.push('s');
                i += 1;
            }
            'ç' => {
                s.push('s');
                i += 1;
            }
            'c' | 'k' => {
                s.push('k');
                i += 1;
            }
            'q' => {
                s.push('k');
                // qu before a and o is kw; before e and i the u is silent.
                if next == Some('u') && vowel_at(i + 2) {
                    if !is_front(at(i + 2)) {
                        s.push('w');
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            'g' if is_front(next) => {
                s.push('ʒ');
                i += 1;
            }
            'g' => {
                s.push('ɡ');
                if next == Some('u') && vowel_at(i + 2) {
                    // gu before e and i is ɡ, before a and o ɡw; pinguim
                    // keeps its w.
                    if !is_front(at(i + 2)) || word.ends_with("guim") {
                        s.push('w');
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            'j' => {
                s.push('ʒ');
                i += 1;
            }
            't' | 'd' => {
                let affricate = i_sound(i + 1);
                s.push_str(match (c, affricate) {
                    ('t', true) => "ʧ",
                    ('t', false) => "t",
                    (_, true) => "ʤ",
                    _ => "d",
                });
                i += 1;
            }
            'l' if next == Some('h') => {
                s.push_str("lj");
                i += 2;
            }
            'l' if syllable_end && prev_vowel => {
                // An l that ends a syllable is a glide; after a, a + l is W.
                let before = plain(cs[i - 1]);
                if before == 'a' && s.ends_with('a') {
                    s.pop();
                    s.push('W');
                } else {
                    s.push(match before {
                        'u' => 'w',
                        'o' => 'w',
                        _ => 'ʊ',
                    });
                }
                i += 1;
            }
            'n' if next == Some('h') => {
                s.push('ɲ');
                i += 2;
            }
            'r' => {
                let double = next == Some('r');
                let initial = i == 0 || (i > 0 && matches!(cs[i - 1], 'n' | 'l' | 's'));
                if double || initial {
                    s.push('x');
                    i += if double { 2 } else { 1 };
                } else if next.is_none() {
                    s.push(FINAL_R);
                    i += 1;
                } else if prev_vowel && !next.is_some_and(is_vowel_letter) {
                    s.push_str("ɾə");
                    i += 1;
                } else if prev_vowel {
                    s.push('ɾ');
                    i += 1;
                } else {
                    s.push('r');
                    i += 1;
                }
            }
            's' => {
                if next == Some('h') {
                    s.push('ʃ');
                    i += 2;
                } else if next == Some('s') || (next == Some('c') && is_front(at(i + 2))) {
                    s.push('s');
                    i += 2;
                } else if next.is_none() {
                    s.push(FINAL_S);
                    i += 1;
                } else if (prev_vowel && next.is_some_and(is_vowel_letter))
                    || (i > 0 && next.is_some_and(voiced))
                {
                    s.push('z');
                    i += 1;
                } else {
                    s.push('s');
                    i += 1;
                }
            }
            'z' if next.is_none() => {
                s.push(FINAL_S);
                i += 1;
            }
            'x' => {
                if next.is_none() || word == "táxi" || word == "táxis" {
                    s.push_str("ks");
                } else if i > 0 && plain(cs[i - 1]) == 'e' && i == 1 {
                    s.push(if next.is_some_and(is_vowel_letter) {
                        'z'
                    } else {
                        's'
                    });
                } else {
                    s.push('ʃ');
                }
                i += 1;
            }
            'y' => {
                s.push('i');
                i += 1;
            }
            c => {
                s.push(c);
                i += 1;
            }
        }
    }
    s
}

const UNITS: [&str; 20] = [
    "zero",
    "um",
    "dois",
    "três",
    "quatro",
    "cinco",
    "seis",
    "sete",
    "oito",
    "nove",
    "dez",
    "onze",
    "doze",
    "treze",
    "catorze",
    "quinze",
    "dezesseis",
    "dezessete",
    "dezoito",
    "dezenove",
];

const TENS: [&str; 10] = [
    "",
    "",
    "vinte",
    "trinta",
    "quarenta",
    "cinquenta",
    "sessenta",
    "setenta",
    "oitenta",
    "noventa",
];

const HUNDREDS: [&str; 10] = [
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
];

/// Under a thousand as words joined by `e`: `cento e vinte e cinco`.
fn under_thousand(n: u64) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let (h, rest) = (n / 100, n % 100);
    if n == 100 {
        return vec!["cem".into()];
    }
    if h > 0 {
        parts.push(HUNDREDS[h as usize].into());
    }
    if rest > 0 {
        if rest < 20 {
            parts.push(UNITS[rest as usize].into());
        } else {
            parts.push(TENS[(rest / 10) as usize].into());
            if rest % 10 > 0 {
                parts.push(UNITS[(rest % 10) as usize].into());
            }
        }
    }
    let mut out = Vec::new();
    for (k, p) in parts.into_iter().enumerate() {
        if k > 0 {
            out.push("e".into());
        }
        out.push(p);
    }
    out
}

/// A whole number as Portuguese words.
fn number_words(n: u64) -> Vec<String> {
    if n == 0 {
        return vec!["zero".into()];
    }
    let mut groups: Vec<Vec<String>> = Vec::new();
    let millions = (n / 1_000_000) % 1000;
    let billions = n / 1_000_000_000;
    let thousands = (n / 1000) % 1000;
    let rest = n % 1000;
    for (count, one, many) in [
        (billions, "bilhão", "bilhões"),
        (millions, "milhão", "milhões"),
    ] {
        if count == 1 {
            groups.push(vec!["um".into(), one.into()]);
        } else if count > 1 {
            let mut g = under_thousand(count);
            g.push(many.into());
            groups.push(g);
        }
    }
    if thousands == 1 {
        groups.push(vec!["mil".into()]);
    } else if thousands > 1 {
        let mut g = under_thousand(thousands);
        g.push("mil".into());
        groups.push(g);
    }
    if rest > 0 {
        groups.push(under_thousand(rest));
    }
    // `e` before the last group when it is under a hundred or a round
    // hundred: `dois mil e quinhentos`, `mil novecentos e oitenta`.
    let mut out = Vec::new();
    let last = groups.len().saturating_sub(1);
    for (k, g) in groups.into_iter().enumerate() {
        if k > 0 && k == last && (rest < 100 || rest.is_multiple_of(100)) && rest > 0 {
            out.push("e".into());
        }
        out.extend(g);
    }
    out
}

fn read_number(digits: &str) -> Vec<String> {
    let whole: String = digits.chars().filter(char::is_ascii_digit).collect();
    match whole.parse::<u64>() {
        Ok(n) => number_words(n),
        Err(_) => whole
            .chars()
            .map(|d| UNITS[d.to_digit(10).unwrap_or(0) as usize].to_string())
            .collect(),
    }
}

/// Abbreviations read in full, as written before their stop.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("Sr", "senhor"),
    ("Sra", "senhora"),
    ("Srta", "senhorita"),
    ("Dr", "doutor"),
    ("Dra", "doutora"),
    ("Prof", "professor"),
    ("Profa", "professora"),
    ("Av", "avenida"),
    ("etc", "etcétera"),
    ("pág", "página"),
];

/// A currency, as written before the amount, and its name for one and
/// several.
const CURRENCIES: &[(&str, &str, &str)] = &[
    ("R$", "real", "reais"),
    ("US$", "dólar", "dólares"),
    ("€", "euro", "euros"),
    ("$", "dólar", "dólares"),
];

const MONTHS: [&str; 12] = [
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
];

fn take_digits(cs: &[char], i: &mut usize) -> String {
    let start = *i;
    while *i < cs.len() && cs[*i].is_ascii_digit() {
        *i += 1;
    }
    cs[start..*i].iter().collect()
}

/// The currency written at `cs[i..]`, and its length.
fn currency_at(cs: &[char], i: usize) -> Option<(usize, &'static str, &'static str)> {
    CURRENCIES.iter().find_map(|(sign, one, many)| {
        let n = sign.chars().count();
        (cs.get(i..i + n)? == sign.chars().collect::<Vec<_>>().as_slice())
            .then_some((n, *one, *many))
    })
}

/// A number and what it is written with, from `cs[*i]`, as words.
fn read_numeric(cs: &[char], i: &mut usize) -> Vec<String> {
    let words = |ws: &[&str]| ws.iter().map(|w| w.to_string()).collect::<Vec<_>>();
    let money_first = currency_at(cs, *i);
    if let Some((n, ..)) = money_first {
        *i += n;
        while cs.get(*i) == Some(&' ') {
            *i += 1;
        }
    }
    let start = *i;
    let n: u64 = take_digits(cs, i).parse().unwrap_or(u64::MAX);
    let two_digits_at = |k: usize| {
        cs.get(k..k + 2)
            .is_some_and(|d| d.iter().all(char::is_ascii_digit))
            && !cs.get(k + 2).is_some_and(char::is_ascii_digit)
    };
    if money_first.is_none() && cs.get(*i) == Some(&':') && two_digits_at(*i + 1) && n < 25 {
        *i += 1;
        let minutes: u64 = take_digits(cs, i).parse().unwrap_or(0);
        let mut out = number_words(n);
        if minutes > 0 {
            out.push("e".into());
            out.extend(number_words(minutes));
        }
        return out;
    }
    if money_first.is_none() && cs.get(*i) == Some(&'/') {
        let mut j = *i + 1;
        let month: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
        if (1..=31).contains(&n) && (1..=12).contains(&month) {
            let mut out = if n == 1 {
                words(&["primeiro"])
            } else {
                number_words(n)
            };
            out.extend(words(&["de", MONTHS[month as usize - 1]]));
            if cs.get(j) == Some(&'/') && cs.get(j + 1).is_some_and(char::is_ascii_digit) {
                j += 1;
                let year: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
                out.push("de".into());
                out.extend(number_words(year));
            }
            *i = j;
            return out;
        }
    }
    if money_first.is_none() && matches!(cs.get(*i), Some('º' | '°')) {
        *i += 1;
        return if n == 1 {
            words(&["primeiro"])
        } else {
            let mut out = number_words(n);
            out.push("graus".into());
            out
        };
    }
    while *i < cs.len()
        && matches!(cs[*i], '.' | ',')
        && cs.get(*i + 1).is_some_and(char::is_ascii_digit)
    {
        *i += 1;
        take_digits(cs, i);
    }
    let digits: String = cs[start..*i].iter().collect();
    let (whole, decimals) = match digits.split_once(',') {
        Some((w, d)) => (w.to_string(), Some(d.to_string())),
        None => (digits.clone(), None),
    };
    let money = money_first.or_else(|| {
        let at = *i + usize::from(cs.get(*i) == Some(&' '));
        let found = currency_at(cs, at);
        if let Some((n, ..)) = found {
            *i = at + n;
        }
        found
    });
    if let Some((_, one, many)) = money {
        let mut out = read_number(&whole);
        if out == ["um"] {
            out.push(one.into());
        } else {
            if matches!(out.last().map(String::as_str), Some("milhão" | "milhões")) {
                out.push("de".into());
            }
            out.push(many.into());
        }
        if let Some(c) = decimals
            .filter(|c| c.len() == 2)
            .and_then(|c| c.parse::<u64>().ok())
            .filter(|&c| c > 0)
        {
            out.push("e".into());
            out.extend(number_words(c));
            out.push(if c == 1 { "centavo" } else { "centavos" }.into());
        }
        return out;
    }
    let unit = unit_at(cs, *i);
    let mut out = read_number(&whole);
    if let Some((_, unit)) = unit
        && decimals.is_none()
    {
        if unit_word(unit).2
            && let Some(last) = out.last_mut()
        {
            // `uma hora`, `duas horas`, `vinte e uma horas`.
            match last.as_str() {
                "um" => *last = "uma".into(),
                "dois" => *last = "duas".into(),
                _ => {}
            }
        }
        if matches!(out.last().map(String::as_str), Some("milhão" | "milhões")) {
            out.push("de".into());
        }
    }
    let one = whole == "1" && decimals.is_none();
    if let Some(d) = decimals {
        out.push("vírgula".into());
        if d.starts_with('0') {
            out.extend(
                d.chars()
                    .map(|c| UNITS[c.to_digit(10).unwrap_or(0) as usize].to_string()),
            );
        } else {
            out.extend(read_number(&d));
        }
    }
    if cs.get(*i) == Some(&'%') {
        *i += 1;
        out.extend(words(&["por", "cento"]));
    } else if let Some((len, unit)) = unit {
        *i += len;
        let (singular, plural, _) = unit_word(unit);
        out.push(if one { singular } else { plural }.into());
    }
    out
}

/// The unit's word in the singular and plural, and whether it is feminine.
fn unit_word(unit: Measure) -> (&'static str, &'static str, bool) {
    match unit {
        Measure::Kilogram => ("quilo", "quilos", false),
        Measure::Gram => ("grama", "gramas", false),
        Measure::Kilometre => ("quilômetro", "quilômetros", false),
        Measure::Metre => ("metro", "metros", false),
        Measure::Centimetre => ("centímetro", "centímetros", false),
        Measure::Millimetre => ("milímetro", "milímetros", false),
        Measure::Litre => ("litro", "litros", false),
        Measure::Millilitre => ("mililitro", "mililitros", false),
        Measure::Hour => ("hora", "horas", true),
        Measure::Minute => ("minuto", "minutos", false),
    }
}

enum Piece {
    Words(Vec<String>),
    Punct(String),
    Silent,
}

struct Tok {
    text: String,
    piece: Piece,
    whitespace: String,
}

fn is_word_char(c: char) -> bool {
    c.is_alphabetic()
}

fn tokenize(text: &str) -> Vec<Tok> {
    let cs: Vec<char> = text.chars().collect();
    let mut out: Vec<Tok> = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            if let Some(last) = out.last_mut() {
                last.whitespace = " ".into();
            }
            while i < cs.len() && cs[i].is_whitespace() {
                i += 1;
            }
            continue;
        }
        let start = i;
        let money_ahead = currency_at(&cs, i).is_some_and(|(n, ..)| {
            cs[i + n..]
                .iter()
                .find(|c| **c != ' ')
                .is_some_and(char::is_ascii_digit)
        });
        let piece = if money_ahead || c.is_ascii_digit() {
            Piece::Words(read_numeric(&cs, &mut i))
        } else if is_word_char(c) {
            while i < cs.len() && is_word_char(cs[i]) {
                i += 1;
            }
            let spelled: String = cs[start..i].iter().collect();
            let abbreviation = (cs.get(i) == Some(&'.'))
                .then(|| ABBREVIATIONS.iter().find(|(a, _)| *a == spelled))
                .flatten();
            if let Some((_, expansion)) = abbreviation {
                if cs.get(i + 1).is_some_and(|c| c.is_whitespace()) {
                    i += 1;
                }
                Piece::Words(expansion.split(' ').map(String::from).collect())
            } else {
                Piece::Words(vec![spelled.to_lowercase()])
            }
        } else {
            i += 1;
            match c {
                '-' | '\'' | '’' => Piece::Silent,
                '«' => Piece::Punct("“".into()),
                '»' => Piece::Punct("”".into()),
                _ => Piece::Punct(c.to_string()),
            }
        };
        out.push(Tok {
            text: cs[start..i].iter().collect(),
            piece,
            whitespace: String::new(),
        });
    }
    if let Some(last) = out.last_mut() {
        last.whitespace.clear();
    }
    out
}

fn word_stress(word: &str, word_follows: bool) -> Option<char> {
    if UNSTRESSED.contains(&word) {
        None
    } else if BEFORE_A_WORD.contains(&word) && word_follows {
        Some('ˌ')
    } else {
        Some('ˈ')
    }
}

/// What starts the next word, for the sounds at a word's end.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    Pause,
    Vowel,
    /// A vowel written after an h, which no final e or o glides into.
    HVowel,
    Voiced,
    Voiceless,
}

fn next_of(phonemes: &str) -> Next {
    let first = phonemes.chars().find(|c| !matches!(c, 'ˈ' | 'ˌ'));
    match first {
        None => Next::Pause,
        Some(c) if "aeiouɐæɛɔAIOWUYõũɪʊ".contains(c) => Next::Vowel,
        Some(c) if "bdɡʒʤlmnɲrɾvzx".contains(c) => Next::Voiced,
        Some(_) => Next::Voiceless,
    }
}

/// A word's placeholders as the next word decides.
fn resolve(word: &str, next: Next) -> String {
    let mut out = String::new();
    let cs: Vec<char> = word.chars().collect();
    let secondary_only = word.contains('ˌ') && !word.contains('ˈ');
    let vowels = |c: char| "aeiouɐæɛɔAIOWõũɪʊ".contains(c);
    let multi = cs
        .iter()
        .filter(|&&c| vowels(c) || c == FINAL_E || c == FINAL_O)
        .count()
        > 1;
    let after_vowel = |k: usize| k > 0 && vowels(cs[k - 1]);
    for (k, &c) in cs.iter().enumerate() {
        let next_here = if k + 1 == cs.len() {
            next
        } else {
            Next::Voiced
        };
        match c {
            // Before a vowel a final e is a glide, but for words with only
            // secondary stress (ele) and que; a final o is one after a consonant in
            // words of more than one syllable.
            FINAL_E => out.push(
                if k + 1 == cs.len() && next == Next::Vowel && !secondary_only && word != "kY" {
                    'j'
                } else {
                    'y'
                },
            ),
            FINAL_O => out.push(
                if k + 1 == cs.len() && next == Next::Vowel && multi && !after_vowel(k) {
                    'w'
                } else {
                    'ʊ'
                },
            ),
            FINAL_S => out.push(match next_here {
                Next::Vowel | Next::HVowel | Next::Voiced => 'z',
                _ => 's',
            }),
            FINAL_R => out.push(if matches!(next, Next::Vowel | Next::HVowel) {
                'ɾ'
            } else {
                'r'
            }),
            c => out.push(c),
        }
    }
    out
}

/// Brazilian Portuguese text to Kokoro's phonemes.
#[derive(Default)]
pub struct PortugueseG2p {
    /// Words read as given, ahead of the rules, by their lowercase spelling.
    words: HashMap<String, String>,
}

impl PortugueseG2p {
    pub fn new() -> Self {
        Self::default()
    }

    /// Words read as given: `/phonemes/`, used as they are, or another
    /// spelling, read by the rules.
    pub fn add_words(
        &mut self,
        words: &[(String, super::overrides::Reading)],
    ) -> anyhow::Result<()> {
        use super::overrides::{BadPronunciation, Reading, check_phonemes};
        for (word, reading) in words {
            if word.is_empty() || word.contains(char::is_whitespace) {
                return Err(BadPronunciation(format!(
                    "\"{word}\" is not one word; a dictionary entry is a single word"
                ))
                .into());
            }
            let phones = match reading {
                Reading::Phonemes(ps) => {
                    check_phonemes(word, ps)?;
                    ps.clone()
                }
                Reading::Spelling(spelling) => {
                    let spelling = spelling.trim().to_lowercase();
                    let parts: Vec<&str> = spelling
                        .split(|c: char| !is_word_char(c))
                        .filter(|w| !w.is_empty())
                        .collect();
                    if parts.is_empty() {
                        return Err(BadPronunciation(format!(
                            "\"{spelling}\", given for \"{word}\", has no words to read"
                        ))
                        .into());
                    }
                    parts
                        .iter()
                        .map(|w| resolve(&read_word(w, Some('ˈ')), Next::Pause))
                        .collect()
                }
            };
            self.words.insert(word.to_lowercase(), phones);
        }
        Ok(())
    }

    /// Kokoro's phonemes for `text`.
    pub fn phonemize(&self, text: &str) -> String {
        self.tokens(text)
            .iter()
            .map(|t| format!("{}{}", t.phonemes, t.whitespace))
            .collect()
    }

    /// The tokens of `text` with the phonemes each is read as, as
    /// [`super::EnglishG2p::tokens`] gives them.
    pub fn tokens(&self, text: &str) -> Vec<PhonemeToken> {
        let tokens = tokenize(text);
        // Every word of the text in order, read with placeholders, and
        // whether a pause follows it.
        let mut read: Vec<Vec<String>> = Vec::with_capacity(tokens.len());
        for (t, tok) in tokens.iter().enumerate() {
            let Piece::Words(ws) = &tok.piece else {
                read.push(Vec::new());
                continue;
            };
            let next_is_word = tokens
                .get(t + 1)
                .is_some_and(|n| matches!(n.piece, Piece::Words(_)));
            read.push(
                ws.iter()
                    .enumerate()
                    .map(|(k, w)| {
                        if let Some(p) = self.words.get(w) {
                            return p.clone();
                        }
                        read_word(w, word_stress(w, k + 1 < ws.len() || next_is_word))
                    })
                    .collect(),
            );
        }
        let spelled = |t: usize, k: usize| match tokens.get(t).map(|n| &n.piece) {
            Some(Piece::Words(ws)) => ws.get(k).map(String::as_str),
            _ => None,
        };
        let start = |t: usize, k: usize| -> Next {
            let Some(w) = read.get(t).and_then(|r| r.get(k)) else {
                return Next::Pause;
            };
            match next_of(w) {
                Next::Vowel if spelled(t, k).is_some_and(|s| s.starts_with('h')) => Next::HVowel,
                n => n,
            }
        };
        let next_after = |t: usize, k: usize| -> Next {
            if k + 1 < read[t].len() {
                return start(t, k + 1);
            }
            match tokens.get(t + 1).map(|n| &n.piece) {
                Some(Piece::Words(_)) => start(t + 1, 0),
                Some(Piece::Silent) => start(t + 2, 0),
                _ => Next::Pause,
            }
        };
        tokens
            .iter()
            .enumerate()
            .map(|(t, tok)| {
                let phonemes = match &tok.piece {
                    Piece::Words(_) => read[t]
                        .iter()
                        .enumerate()
                        .map(|(k, w)| resolve(w, next_after(t, k)))
                        .collect::<Vec<_>>()
                        .join(" "),
                    Piece::Punct(p) => p.clone(),
                    Piece::Silent => String::new(),
                };
                PhonemeToken {
                    text: tok.text.clone(),
                    phonemes,
                    whitespace: tok.whitespace.clone(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
