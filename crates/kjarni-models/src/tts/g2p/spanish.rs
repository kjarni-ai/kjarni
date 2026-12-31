//! Spanish text to the phonemes Kokoro's Spanish voices (`ef_dora`,
//! `em_alex`, `em_santa`) read.
//!
//! Kokoro's pipeline reads Spanish with espeak-ng and maps its symbols to
//! Kokoro's (misaki's `EspeakG2P("es")`). These are Kjarni's own rules for
//! the same symbols: Spanish spelling says nearly everything about how a
//! word sounds, so no dictionary is needed.
//!
//! - **Letters:** `c` before e/i and `z` are `θ`, `j` and `g` before e/i
//!   `x`, `qu` and `gu` before e/i `k` and `g`, `gü` `gu`, `ll` `ʎ`, `ñ`
//!   `ɲ`, `ch` `ʧ`, `x` `ks`, `y` before a vowel `ʝ`, and `h` is silent. `r`
//!   is trilled (`r`) at the start of a word, doubled, or after n, l and s;
//!   otherwise it is a tap (`ɾ`).
//! - **Syllables and stress:** a written accent marks the stressed vowel;
//!   otherwise a word ending in a vowel, n or s is stressed on the second
//!   to last syllable, any other on the last. Two of a, e, o are separate
//!   syllables; i and u beside a vowel share its syllable, as glides (`j`,
//!   `w`), or with it as one sound after it (`ai` `I`, `ei` `A`, `au` `W`,
//!   `oi` `oɪ`, `eu` `eʊ`). In a stressed syllable after r, l, ll or a
//!   consonant with r or l, the i or u stays a vowel of its own
//!   (`kliˈɛnte`), as `ü` always does. Syllables before the stressed one
//!   take secondary stress every other one from the first, except the one
//!   just before it. Adverbs in `-mente` keep the adjective's stress too.
//! - **Words without stress:** articles, most prepositions and
//!   conjunctions, `que`, and the short pronouns and possessives; `para`,
//!   `pero`, `como` and other two-syllable ones take secondary stress.
//! - **Sounds that depend on their neighbours, within and across words:**
//!   `b`, `d` and `g` are stops after a pause or a nasal and fricatives
//!   (`β`, `ð`, `ɣ`) elsewhere; `g` before a nasal is a stop, and a final
//!   `d` is `ð` only before a vowel. `n` is `m` before b and p and `ŋ`
//!   before g and j. A stressed `e` before n and a consonant is `ɛ`.
//! - **Numbers** are read as cardinals: `1985` is "mil novecientos ochenta
//!   y cinco". Times (`3:30`, "tres y media"), dates (`24/12/2026`),
//!   amounts in euros, dollars and pounds (`3,50 €`, "tres euros con
//!   cincuenta"), percentages and common abbreviations (`Sr.`, `Dra.`,
//!   `EE. UU.`, `etc.`) are read as words.

use std::collections::HashMap;

use super::PhonemeToken;
use super::units::{Measure, unit_at};

/// Words with no stress of their own.
const UNSTRESSED: &[&str] = &[
    "el", "la", "lo", "los", "las", "le", "les", "me", "te", "se", "nos", "os", "mi", "mis", "tu",
    "tus", "su", "sus", "de", "del", "al", "a", "en", "con", "por", "sin", "tras", "y", "e", "o",
    "u", "que", "si", "quien", "mas",
];

/// Words of two or more syllables with no stress of their own, which
/// Kokoro's Spanish has with secondary stress.
const WEAKLY_STRESSED: &[&str] = &[
    "para", "pero", "porque", "aunque", "hasta", "como", "cuando", "donde", "sobre", "entre",
    "desde", "hacia", "mientras", "contra", "nuestro", "nuestra", "nuestros", "nuestras",
    "vuestro", "vuestra", "vuestros", "vuestras",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stress {
    None,
    Secondary,
    Primary,
}

/// A consonant as spelled; `B`, `D`, `G` and `N` sound as their neighbours
/// decide.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cons {
    Fixed(&'static str),
    B,
    D,
    G,
    N,
    /// `x` spelled `g`, before which n is `ŋ`.
    Xg,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Vowel {
    /// a, e, i, o or u.
    base: char,
    accent: bool,
    /// `ü`: always a vowel of its own.
    dieresis: bool,
    /// A `y` read as a vowel, as at the end of `hoy` and `muy`.
    from_y: bool,
    /// An `e` said open (`ɛ`) or closed whatever the rule says.
    open: Option<bool>,
}

impl Vowel {
    fn weak(&self) -> bool {
        matches!(self.base, 'i' | 'u') && !self.accent
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Unit {
    C(Cons),
    V(Vowel),
}

/// A sound of the output: a vowel (or glide), a consonant, one whose sound
/// its neighbours decide, or a stress mark.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Ph {
    V(String),
    C(&'static str),
    B,
    D,
    G,
    /// n, and whether it closes a stressed syllable.
    N(bool),
    Xg,
    Mark(char),
}

fn is_front(c: Option<char>) -> bool {
    matches!(c, Some('e' | 'i' | 'é' | 'í'))
}

fn is_vowel_letter(c: Option<char>) -> bool {
    matches!(
        c,
        Some('a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü')
    )
}

/// Letters other than Spanish's, as the nearest Spanish letter.
fn plain_letter(c: char) -> char {
    match c {
        'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
        'è' | 'ê' => 'e',
        'ì' | 'î' | 'ï' => 'i',
        'ò' | 'ô' | 'ö' | 'õ' => 'o',
        'ù' | 'û' => 'u',
        'ç' => 's',
        _ => c,
    }
}

fn vowel_of(base: char, accent: bool) -> Vowel {
    Vowel {
        base,
        accent,
        dieresis: false,
        from_y: false,
        open: None,
    }
}

/// A lowercase word's letters as the sounds they spell. `ɛ` and `ë` are an
/// `e` said open and closed, for [`RESPELLED`].
fn units(word: &str) -> Vec<Unit> {
    let cs: Vec<char> = word.chars().map(plain_letter).collect();
    let at = |k: usize| cs.get(k).copied();
    let mexican = word.starts_with("méxic") || word.starts_with("mexic");
    let mut out = Vec::with_capacity(cs.len());
    let vowel = |base, accent, dieresis| {
        Unit::V(Vowel {
            base,
            accent,
            dieresis,
            from_y: false,
            open: None,
        })
    };
    // México's stressed e is open.
    let mut open_e_first = mexican;
    let fixed = |s| Unit::C(Cons::Fixed(s));
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        let next = at(i + 1);
        match c {
            'a' | 'e' | 'i' | 'o' | 'u' => out.push(vowel(c, false, false)),
            'á' => out.push(vowel('a', true, false)),
            'é' if open_e_first => {
                open_e_first = false;
                out.push(Unit::V(Vowel {
                    open: Some(true),
                    ..vowel_of('e', true)
                }))
            }
            'é' => out.push(vowel('e', true, false)),
            'ɛ' => out.push(Unit::V(Vowel {
                open: Some(true),
                ..vowel_of('e', false)
            })),
            'ë' => out.push(Unit::V(Vowel {
                open: Some(false),
                ..vowel_of('e', false)
            })),
            'í' => out.push(vowel('i', true, false)),
            'ó' => out.push(vowel('o', true, false)),
            'ú' => out.push(vowel('u', true, false)),
            'ü' => out.push(vowel('u', false, true)),
            'b' | 'v' => out.push(Unit::C(Cons::B)),
            'c' if next == Some('h') => {
                out.push(fixed("ʧ"));
                i += 1;
            }
            'c' if is_front(next) => out.push(fixed("θ")),
            'c' | 'k' => out.push(fixed("k")),
            'd' => out.push(Unit::C(Cons::D)),
            'f' => out.push(fixed("f")),
            'g' if next == Some('u') && is_front(at(i + 2)) => {
                out.push(Unit::C(Cons::G));
                i += 1;
            }
            'g' if is_front(next) => out.push(Unit::C(Cons::Xg)),
            'g' => out.push(Unit::C(Cons::G)),
            'h' => {}
            'j' => out.push(fixed("x")),
            'l' if next == Some('l') => {
                out.push(fixed("ʎ"));
                i += 1;
            }
            'l' => out.push(fixed("l")),
            'm' => out.push(fixed("m")),
            'n' => out.push(Unit::C(Cons::N)),
            'ñ' => out.push(fixed("ɲ")),
            'p' => out.push(fixed("p")),
            'q' => {
                out.push(fixed("k"));
                if next == Some('u') {
                    i += 1;
                }
            }
            'r' if next == Some('r') => {
                out.push(fixed("r"));
                i += 1;
            }
            'r' if i == 0 || matches!(at(i.wrapping_sub(1)), Some('n' | 'l' | 's')) => {
                out.push(fixed("r"))
            }
            'r' => out.push(fixed("ɾ")),
            's' => out.push(fixed("s")),
            't' => out.push(fixed("t")),
            'w' => out.push(fixed("w")),
            'x' if mexican => out.push(fixed("x")),
            'x' => {
                out.push(fixed("k"));
                out.push(fixed("s"));
            }
            'y' if cs.len() > 1 && is_vowel_letter(next) => out.push(fixed("ʝ")),
            'y' => out.push(Unit::V(Vowel {
                from_y: cs.len() > 1,
                ..vowel_of('i', false)
            })),
            'z' => out.push(fixed("θ")),
            _ => {}
        }
        i += 1;
    }
    out
}

/// A syllable: the units it covers' vowels, and which one carries it.
#[derive(Clone, Debug)]
struct Syllable {
    /// Indices into the units of its vowels, in order.
    vowels: Vec<usize>,
    /// Which of them is its nucleus.
    nucleus: usize,
    stress: Stress,
}

fn nucleus_of(units: &[Unit], vowels: &[usize]) -> usize {
    let v = |k: usize| match units[vowels[k]] {
        Unit::V(v) => v,
        Unit::C(_) => unreachable!("vowels hold vowels"),
    };
    if let Some(k) = (0..vowels.len()).find(|&k| !v(k).weak()) {
        return k;
    }
    // Only i and u: the last carries it (`ruido`, `ciudad`), except a final
    // `y` (`muy`).
    let last = vowels.len() - 1;
    if last > 0 && v(last).from_y {
        last - 1
    } else {
        last
    }
}

/// The syllables of a word's units, stressed by the spelling rules.
fn syllables(units: &[Unit], word: &str) -> Vec<Syllable> {
    let vowel = |i: usize| match units[i] {
        Unit::V(v) => Some(v),
        Unit::C(_) => None,
    };
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..units.len() {
        let Some(v) = vowel(i) else { continue };
        let starts_new = match groups.last() {
            Some(last) if *last.last().unwrap() + 1 == i => {
                // Two strong vowels never share a syllable; nor does `ü`
                // with what follows it.
                let has_strong = last.iter().any(|&k| !vowel(k).unwrap().weak());
                let prev = vowel(*last.last().unwrap()).unwrap();
                (!v.weak() && has_strong) || prev.dieresis
            }
            _ => true,
        };
        if starts_new {
            groups.push(vec![i]);
        } else {
            groups.last_mut().unwrap().push(i);
        }
    }
    let mut sylls: Vec<Syllable> = groups
        .into_iter()
        .map(|vowels| Syllable {
            nucleus: nucleus_of(units, &vowels),
            vowels,
            stress: Stress::None,
        })
        .collect();
    if sylls.is_empty() {
        return sylls;
    }
    let accented = sylls
        .iter()
        .position(|s| s.vowels.iter().any(|&k| vowel(k).is_some_and(|v| v.accent)));
    let stressed = accented.unwrap_or_else(|| {
        let ends_open = word
            .chars()
            .last()
            .is_some_and(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'n' | 's'));
        if ends_open && sylls.len() > 1 {
            sylls.len() - 2
        } else {
            sylls.len() - 1
        }
    });
    sylls[stressed].stress = Stress::Primary;
    split_hiatus(units, &mut sylls);
    sylls
}

/// The i or u before a vowel as a syllable of its own after a trilled r,
/// ll, or l or r at the start of a word or after a consonant; a stressed u
/// also after l or r between vowels.
fn split_hiatus(units: &[Unit], sylls: &mut Vec<Syllable>) {
    let mut k = 0;
    while k < sylls.len() {
        let s = &sylls[k];
        if s.nucleus == 0 {
            k += 1;
            continue;
        }
        let first = s.vowels[0];
        let Unit::V(v) = units[first] else {
            unreachable!()
        };
        let before = |back: usize| first.checked_sub(back).map(|i| units[i]);
        // After a single r or l between vowels, only a stressed u stays a
        // vowel.
        let stays = match before(1) {
            Some(Unit::C(Cons::Fixed("r" | "ʎ"))) => true,
            Some(Unit::C(Cons::Fixed("l" | "ɾ"))) => {
                !matches!(before(2), Some(Unit::V(_)))
                    || (v.base == 'u' && s.stress == Stress::Primary)
            }
            _ => false,
        };
        if stays && s.nucleus == 1 {
            let rest = Syllable {
                vowels: s.vowels[1..].to_vec(),
                nucleus: s.nucleus - 1,
                stress: s.stress,
            };
            sylls[k] = Syllable {
                vowels: vec![first],
                nucleus: 0,
                stress: Stress::None,
            };
            sylls.insert(k + 1, rest);
            k += 2;
        } else {
            k += 1;
        }
    }
}

/// Secondary stress every other syllable from the first, before the
/// stressed one but not just before it.
fn add_secondary(sylls: &mut [Syllable]) {
    let Some(primary) = sylls.iter().position(|s| s.stress == Stress::Primary) else {
        return;
    };
    for k in (0..primary.saturating_sub(1)).step_by(2) {
        sylls[k].stress = Stress::Secondary;
    }
}

/// The two vowels of a falling diphthong as Kokoro's one symbol for them.
fn falling(nucleus: char, glide: Vowel) -> String {
    match (nucleus, glide.base) {
        ('a', 'i') => "I".into(),
        ('e', 'i') => "A".into(),
        ('o', 'i') => "oɪ".into(),
        ('a', 'u') => "W".into(),
        ('e', 'u') => "eʊ".into(),
        ('o', 'u') => "oʊ".into(),
        ('u', 'i') => "uj".into(),
        (n, g) => format!("{n}{g}"),
    }
}

/// Whether the `e` at `units[i]` is followed by n and a consonant.
fn open_e(units: &[Unit], i: usize) -> bool {
    matches!(units.get(i + 1), Some(Unit::C(Cons::N)))
        && matches!(units.get(i + 2), Some(Unit::C(_)))
}

/// A word's sounds, its stress given by `stress`: as the spelling says,
/// none, or the spelling's stress as secondary.
fn word_phones(word: &str, stress: WordStress) -> Vec<Ph> {
    word_phones_open(word, stress, true)
}

/// [`word_phones`], with `open_rule` whether a stressed e before n and a
/// consonant is `ɛ`.
fn word_phones_open(word: &str, stress: WordStress, open_rule: bool) -> Vec<Ph> {
    let units = units(word);
    let mut sylls = syllables(&units, word);
    match stress {
        WordStress::Spelled => add_secondary(&mut sylls),
        WordStress::None => sylls.iter_mut().for_each(|s| s.stress = Stress::None),
        WordStress::Weak => sylls.iter_mut().for_each(|s| {
            if s.stress == Stress::Primary {
                s.stress = Stress::Secondary
            }
        }),
    }
    // Each vowel's syllable and place in it.
    let mut role: HashMap<usize, (usize, usize)> = HashMap::new();
    for (k, s) in sylls.iter().enumerate() {
        for (j, &i) in s.vowels.iter().enumerate() {
            role.insert(i, (k, j));
        }
    }
    let mut out = Vec::with_capacity(units.len() + 2);
    let mut i = 0;
    while i < units.len() {
        match units[i] {
            Unit::C(Cons::Fixed(s)) => out.push(Ph::C(s)),
            Unit::C(Cons::B) => out.push(Ph::B),
            Unit::C(Cons::D) => out.push(Ph::D),
            Unit::C(Cons::G) => out.push(Ph::G),
            Unit::C(Cons::N) => {
                let stressed = out
                    .iter()
                    .rev()
                    .take_while(|p| !matches!(p, Ph::C(_) | Ph::B | Ph::D | Ph::G | Ph::N(_)))
                    .any(|p| matches!(p, Ph::Mark('ˈ')));
                out.push(Ph::N(stressed))
            }
            Unit::C(Cons::Xg) => out.push(Ph::Xg),
            Unit::V(v) => {
                let (k, j) = role[&i];
                let s = &sylls[k];
                if j < s.nucleus {
                    out.push(Ph::V(if v.base == 'i' { "j" } else { "w" }.into()));
                } else if j == s.nucleus {
                    match s.stress {
                        Stress::Primary => out.push(Ph::Mark('ˈ')),
                        Stress::Secondary => out.push(Ph::Mark('ˌ')),
                        Stress::None => {}
                    }
                    let glide = s.vowels.get(j + 1).map(|&g| match units[g] {
                        Unit::V(g) => g,
                        Unit::C(_) => unreachable!(),
                    });
                    match glide {
                        Some(g) => {
                            out.push(Ph::V(falling(v.base, g)));
                            i += 1;
                        }
                        None if v.base == 'e'
                            && v.open.unwrap_or(
                                open_rule && s.stress == Stress::Primary && open_e(&units, i),
                            ) =>
                        {
                            out.push(Ph::V("ɛ".into()))
                        }
                        None => out.push(Ph::V(v.base.to_string())),
                    }
                } else if v.base == 'e' && v.open == Some(true) {
                    out.push(Ph::V("ɛ".into()));
                } else {
                    // A second glide after the nucleus (`buey`).
                    out.push(Ph::V(v.base.to_string()));
                }
            }
        }
        i += 1;
    }
    out
}

/// Words whose `e`s Kokoro's Spanish says other than the rule: `ɛ` open,
/// `ë` closed.
const RESPELLED: &[(&str, &str)] = &[
    ("sesenta", "sɛsenta"),
    ("setenta", "sɛtenta"),
    ("doscientos", "dosciëntos"),
    ("trescientos", "tresciëntos"),
    ("cuatrocientos", "cuatrociëntos"),
    ("seiscientos", "seisciëntos"),
    ("ochocientos", "ochociëntos"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordStress {
    Spelled,
    None,
    Weak,
}

/// A word's sounds: function words with less stress, `-mente` adverbs with
/// both stresses.
fn read_word(word: &str) -> Vec<Ph> {
    let word = RESPELLED
        .iter()
        .find(|(w, _)| *w == word)
        .map_or(word, |(_, r)| r);
    if UNSTRESSED.contains(&word) {
        return word_phones(word, WordStress::None);
    }
    if WEAKLY_STRESSED.contains(&word) {
        return word_phones(word, WordStress::Weak);
    }
    if let Some(stem) = word.strip_suffix("mente")
        && stem.ends_with(['a', 'e', 'l', 'z', 's', 'n'])
        && syllables(&units(stem), stem).len() >= 2
    {
        let mut out = word_phones(stem, WordStress::Spelled);
        out.extend(word_phones_open("mente", WordStress::Spelled, false));
        return out;
    }
    word_phones(word, WordStress::Spelled)
}

const UNITS: [&str; 30] = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
];
/// The units after `veinti` and `dieci`, said as their own part.
const AFTER_VEINTI: [&str; 10] = [
    "", "uno", "dós", "trés", "cuatro", "cinco", "séis", "siete", "ocho", "nueve",
];
const TENS: [&str; 10] = [
    "",
    "",
    "",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
];
const HUNDREDS: [&str; 10] = [
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
];

/// A number's words, each word a list of parts said as one (`treinta`,
/// `y`, `uno`).
fn number_words(n: u64) -> Vec<Vec<&'static str>> {
    fn below_thousand(n: u64, out: &mut Vec<Vec<&'static str>>) {
        let (h, rest) = (n / 100, n % 100);
        if h > 0 {
            out.push(vec![if n == 100 {
                "cien"
            } else {
                HUNDREDS[h as usize]
            }]);
        }
        match rest {
            0 => {}
            21..30 => out.push(vec!["veinti", AFTER_VEINTI[(rest - 20) as usize]]),
            16..20 => out.push(vec!["diɛci", AFTER_VEINTI[(rest - 10) as usize]]),
            1..21 => out.push(vec![UNITS[rest as usize]]),
            _ if rest % 10 == 0 => out.push(vec![TENS[(rest / 10) as usize]]),
            _ => out.push(vec![
                TENS[(rest / 10) as usize],
                "y",
                UNITS[(rest % 10) as usize],
            ]),
        }
    }
    let mut out = Vec::new();
    if n == 0 {
        out.push(vec!["cero"]);
        return out;
    }
    let (millions, thousands, rest) = (n / 1_000_000, n / 1000 % 1000, n % 1000);
    match millions {
        0 => {}
        1 => {
            out.push(vec!["un"]);
            out.push(vec!["millón"]);
        }
        _ => {
            below_thousand(millions, &mut out);
            out.push(vec!["millones"]);
        }
    }
    if thousands > 1 {
        below_thousand(thousands, &mut out);
    }
    if thousands > 0 {
        out.push(vec!["mil"]);
    }
    below_thousand(rest, &mut out);
    out
}

/// The words of a number as written: digits with `.` between thousands
/// and `,` before decimals, which are read one digit at a time.
fn read_number(text: &str) -> Vec<Vec<&'static str>> {
    let (whole, decimals) = match text.split_once(',') {
        Some((w, d)) => (w, Some(d)),
        None => (text, None),
    };
    let digits: String = whole.chars().filter(char::is_ascii_digit).collect();
    let mut out = match digits.parse::<u64>() {
        Ok(n) if n < 1_000_000_000 => number_words(n),
        _ => digits
            .chars()
            .map(|d| vec![UNITS[d.to_digit(10).unwrap() as usize]])
            .collect(),
    };
    if let Some(d) = decimals {
        out.push(vec!["coma"]);
        out.extend(
            d.chars()
                .filter_map(|c| c.to_digit(10))
                .map(|d| vec![UNITS[d as usize]]),
        );
    }
    out
}

/// A number's sounds: its words with spaces between, the parts of each
/// said as one, all but the last with secondary stress.
fn number_phones(words: &[Vec<&str>]) -> Vec<Vec<Ph>> {
    words
        .iter()
        .map(|parts| {
            let mut word = Vec::new();
            for (k, part) in parts.iter().enumerate() {
                let mut ps = if *part == "y" {
                    vec![Ph::V("i".into())]
                } else {
                    read_word(part)
                };
                if k + 1 < parts.len() {
                    for p in &mut ps {
                        if *p == Ph::Mark('ˈ') {
                            *p = Ph::Mark('ˌ');
                        }
                    }
                }
                word.extend(ps);
            }
            // A number's last n stays n before the next word.
            if let Some(last @ Ph::N(_)) = word.last_mut() {
                *last = Ph::C("n");
            }
            word
        })
        .collect()
}

/// A piece of text: a word (or number) as sounds, or punctuation.
enum Piece {
    /// Sounds, in words; a number can be several.
    Words(Vec<Vec<Ph>>),
    Punct(String),
    /// Read as nothing, without a pause (`-`).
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

/// Abbreviations read in full, as written before their stop.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("Sr", "señor"),
    ("Sra", "señora"),
    ("Srta", "señorita"),
    ("Dr", "doctor"),
    ("Dra", "doctora"),
    ("Ud", "usted"),
    ("Uds", "ustedes"),
    ("Vd", "usted"),
    ("etc", "etcétera"),
    ("pág", "página"),
    ("núm", "número"),
    ("Avda", "avenida"),
];

/// Abbreviations of several words.
const PHRASES: &[(&str, &str)] = &[
    ("EE. UU.", "Estados Unidos"),
    ("EE.UU.", "Estados Unidos"),
    ("p. ej.", "por ejemplo"),
];

/// A currency's name, for one and for several.
fn currency(c: char) -> Option<(&'static str, &'static str)> {
    match c {
        '€' => Some(("euro", "euros")),
        '$' => Some(("dólar", "dólares")),
        '£' => Some(("libra", "libras")),
        _ => None,
    }
}

const MONTHS: [&str; 12] = [
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
];

/// The digits from `cs[*i]` on.
fn take_digits(cs: &[char], i: &mut usize) -> String {
    let start = *i;
    while *i < cs.len() && cs[*i].is_ascii_digit() {
        *i += 1;
    }
    cs[start..*i].iter().collect()
}

/// A number and what it is written with, from `cs[*i]`, as words: a time
/// (`3:30`), a date (`24/12/2026`), an amount (`15 €`, `$3,50`), a
/// percentage, or a number.
fn read_numeric(cs: &[char], i: &mut usize) -> Vec<Vec<&'static str>> {
    let money_first = currency(cs[*i]);
    if money_first.is_some() {
        *i += 1;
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
        match minutes {
            0 => {}
            15 => out.extend([vec!["y"], vec!["cuarto"]]),
            30 => out.extend([vec!["y"], vec!["media"]]),
            m => {
                out.push(vec!["y"]);
                out.extend(number_words(m));
            }
        }
        return out;
    }
    if money_first.is_none() && cs.get(*i) == Some(&'/') {
        let mut j = *i + 1;
        let month: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
        if (1..=31).contains(&n) && (1..=12).contains(&month) {
            let mut out = number_words(n);
            out.extend([vec!["de"], vec![MONTHS[month as usize - 1]]]);
            if cs.get(j) == Some(&'/') && cs.get(j + 1).is_some_and(char::is_ascii_digit) {
                j += 1;
                let year: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
                out.push(vec!["de"]);
                out.extend(number_words(year));
            }
            *i = j;
            return out;
        }
    }
    // Thousands after stops, decimals after a comma.
    while *i < cs.len()
        && matches!(cs[*i], '.' | ',')
        && cs.get(*i + 1).is_some_and(char::is_ascii_digit)
    {
        *i += 1;
        take_digits(cs, i);
    }
    let digits: String = cs[start..*i].iter().collect();
    if money_first.is_none() && cs.get(*i) == Some(&'%') {
        *i += 1;
        let mut out = read_number(&digits);
        out.extend([vec!["por"], vec!["ciento"]]);
        return out;
    }
    let money = money_first.or_else(|| {
        let at = *i + usize::from(cs.get(*i) == Some(&' '));
        let found = cs.get(at).and_then(|&c| currency(c));
        if found.is_some() {
            *i = at + 1;
        }
        found
    });
    if money.is_none()
        && let Some((len, unit)) = unit_at(cs, *i)
    {
        *i += len;
        let (one, many, feminine) = unit_word(unit);
        let mut out = read_number(&digits);
        if !digits.contains(',') {
            // `un kilo`, `veintiún kilos`, `una hora`, `veintiuna horas`.
            let alone = out.len() == 1 && out[0].len() == 1;
            if let Some(last) = out.last_mut().and_then(|w| w.last_mut())
                && *last == "uno"
            {
                *last = match (feminine, alone) {
                    (true, _) => "una",
                    (false, true) => "un",
                    (false, false) => "ún",
                };
            }
            if matches!(out.last().map(|w| w[0]), Some("millón" | "millones")) {
                out.push(vec!["de"]);
            }
        }
        out.push(vec![if digits == "1" { one } else { many }]);
        return out;
    }
    let Some((one, many)) = money else {
        return read_number(&digits);
    };
    // Cents after a comma: `tres euros con cincuenta`.
    let (units, cents) = match digits.split_once(',') {
        Some((u, c)) if c.len() == 2 => (u, c.parse::<u64>().ok()),
        _ => (digits.as_str(), None),
    };
    let mut out = read_number(units);
    if out == [vec!["uno"]] {
        out = vec![vec!["un"], vec![one]];
    } else {
        // `veintiún euros`, `un millón de euros`.
        if let Some(last) = out.last_mut().and_then(|w| w.last_mut())
            && *last == "uno"
        {
            *last = "ún";
        }
        if matches!(out.last().map(|w| w[0]), Some("millón" | "millones")) {
            out.push(vec!["de"]);
        }
        out.push(vec![many]);
    }
    if let Some(c) = cents.filter(|&c| c > 0) {
        out.push(vec!["con"]);
        out.extend(number_words(c));
    }
    out
}

/// The unit's word in the singular and plural, and whether it is feminine.
fn unit_word(unit: Measure) -> (&'static str, &'static str, bool) {
    match unit {
        Measure::Kilogram => ("kilo", "kilos", false),
        Measure::Gram => ("gramo", "gramos", false),
        Measure::Kilometre => ("kilómetro", "kilómetros", false),
        Measure::Metre => ("metro", "metros", false),
        Measure::Centimetre => ("centímetro", "centímetros", false),
        Measure::Millimetre => ("milímetro", "milímetros", false),
        Measure::Litre => ("litro", "litros", false),
        Measure::Millilitre => ("mililitro", "mililitros", false),
        Measure::Hour => ("hora", "horas", true),
        Measure::Minute => ("minuto", "minutos", false),
    }
}

/// The text's tokens, each with what follows it.
fn tokenize(text: &str, words: &HashMap<String, Vec<Ph>>) -> Vec<Tok> {
    let mut text = text.to_string();
    for (phrase, words) in PHRASES {
        text = text.replace(phrase, words);
    }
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
        let piece = if is_word_char(c) {
            while i < cs.len() && is_word_char(cs[i]) {
                i += 1;
            }
            let spelled: String = cs[start..i].iter().collect();
            let abbreviation = (cs.get(i) == Some(&'.'))
                .then(|| ABBREVIATIONS.iter().find(|(a, _)| *a == spelled))
                .flatten();
            if let Some((_, expansion)) = abbreviation {
                // A sentence's last word keeps its stop.
                if cs.get(i + 1).is_some_and(|c| c.is_whitespace()) {
                    i += 1;
                }
                Piece::Words(expansion.split(' ').map(read_word).collect())
            } else {
                let word = spelled.to_lowercase();
                Piece::Words(vec![
                    words
                        .get(&word)
                        .cloned()
                        .unwrap_or_else(|| read_word(&word)),
                ])
            }
        } else if c.is_ascii_digit()
            || (currency(c).is_some() && cs.get(i + 1).is_some_and(char::is_ascii_digit))
        {
            Piece::Words(number_phones(&read_numeric(&cs, &mut i)))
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

/// One sound of the whole text, with where it sits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx<'a> {
    Pause,
    Ph(&'a Ph),
}

fn is_nasal(p: Ctx) -> bool {
    matches!(p, Ctx::Ph(Ph::N(_) | Ph::C("m" | "ɲ")))
}

fn is_vowel(p: Ctx) -> bool {
    matches!(p, Ctx::Ph(Ph::V(_)))
}

/// Each `B`, `D`, `G` and `N` as its neighbours decide, and the text's
/// sounds as text.
fn render(tokens: &[Tok]) -> Vec<String> {
    // The text's sounds in order, a pause between words split by
    // punctuation, with the word each belongs to.
    let mut stream: Vec<(Ctx, usize)> = vec![(Ctx::Pause, usize::MAX)];
    let mut word = 0;
    for tok in tokens {
        match &tok.piece {
            Piece::Words(ws) => {
                for w in ws {
                    stream.extend(
                        w.iter()
                            .filter(|p| !matches!(p, Ph::Mark(_)))
                            .map(|p| (Ctx::Ph(p), word)),
                    );
                    word += 1;
                }
            }
            Piece::Punct(_) => stream.push((Ctx::Pause, usize::MAX)),
            Piece::Silent => {}
        }
    }
    stream.push((Ctx::Pause, usize::MAX));

    let mut at = 0; // stream index of the sound being rendered
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let ps = match &tok.piece {
            Piece::Words(ws) => {
                let mut s = String::new();
                for (k, w) in ws.iter().enumerate() {
                    if k > 0 {
                        s.push(' ');
                    }
                    for p in w {
                        if let Ph::Mark(m) = p {
                            s.push(*m);
                            continue;
                        }
                        at += 1;
                        let prev = stream[at - 1].0;
                        let (next, next_word) = stream[at + 1];
                        let last = next_word != stream[at].1;
                        s.push_str(&sound(p, prev, next, last));
                    }
                }
                s
            }
            Piece::Punct(p) => {
                at += 1;
                p.clone()
            }
            Piece::Silent => String::new(),
        };
        out.push(ps);
    }
    out
}

/// How a sound is said between `prev` and `next`; `last` when it ends its
/// word.
fn sound(p: &Ph, prev: Ctx, next: Ctx, last: bool) -> String {
    let after_stop = prev == Ctx::Pause || is_nasal(prev);
    match p {
        Ph::V(v) => v.clone(),
        Ph::C(c) => (*c).to_string(),
        Ph::B | Ph::D if last && prev != Ctx::Pause => {
            let fricative = is_vowel(next) && !is_nasal(prev);
            match (p, fricative) {
                (Ph::B, true) => "β",
                (Ph::B, false) => "b",
                (_, true) => "ð",
                (_, false) => "d",
            }
            .into()
        }
        Ph::B => if after_stop || is_nasal(next) {
            "b"
        } else {
            "β"
        }
        .into(),
        Ph::D => if after_stop || matches!(next, Ctx::Ph(Ph::V(v)) if v == "w") {
            "d"
        } else {
            "ð"
        }
        .into(),
        Ph::G => if after_stop || is_nasal(next) {
            "ɡ"
        } else {
            "ɣ"
        }
        .into(),
        Ph::N(stressed) => match next {
            Ctx::Ph(Ph::B | Ph::C("p")) => "m",
            Ctx::Ph(Ph::C("f")) if last && !stressed => "m",
            Ctx::Ph(Ph::G | Ph::Xg) => "ŋ",
            _ => "n",
        }
        .into(),
        Ph::Xg => "x".into(),
        Ph::Mark(m) => m.to_string(),
    }
}

/// Spanish text to Kokoro's phonemes.
#[derive(Default)]
pub struct SpanishG2p {
    /// Words read as given, ahead of the rules, by their lowercase spelling.
    words: HashMap<String, Vec<Ph>>,
}

impl SpanishG2p {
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
                    vec![Ph::V(ps.clone())]
                }
                Reading::Spelling(spelling) => {
                    let spelling = spelling.trim().to_lowercase();
                    if !spelling.chars().any(is_word_char) {
                        return Err(BadPronunciation(format!(
                            "\"{spelling}\", given for \"{word}\", has no words to read"
                        ))
                        .into());
                    }
                    // Several words of a spelling are said as one.
                    spelling
                        .split(|c: char| !is_word_char(c))
                        .filter(|w| !w.is_empty())
                        .flat_map(read_word)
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
        let tokens = tokenize(text, &self.words);
        let sounds = render(&tokens);
        tokens
            .into_iter()
            .zip(sounds)
            .map(|(t, phonemes)| PhonemeToken {
                text: t.text,
                phonemes,
                whitespace: t.whitespace,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
