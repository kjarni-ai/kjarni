//! Italian text to the phonemes Kokoro's Italian voices (`if_sara`,
//! `im_nicola`) read.
//!
//! Kokoro's pipeline reads Italian with espeak-ng and maps its symbols to
//! Kokoro's (misaki's `EspeakG2P("it")`). These are Kjarni's own rules for
//! the same symbols. Italian spelling gives the consonants and most of the
//! stress; what it leaves out is which stressed `e` and `o` are open (`ɛ`,
//! `ɔ`) and which syllable a word like *tavolo* is stressed on, and for
//! those the rules go by endings and a short list of common words.
//!
//! - **Letters:** `c` and `g` before e/i are `ʧ` and `ʤ`, an `i` after them
//!   before another vowel is silent, `ch` and `gh` are `k` and `ɡ`, `gli`
//!   `ʎ`, `gn` `ɲ` (`ɲɲ` between vowels), `sc` before e/i `ʃ`, `qu` `kw`,
//!   and `h` is silent. `s` is `z` between vowels and before a voiced
//!   consonant; `z` is `ʣ` at the start of a word and `ʦ` elsewhere.
//! - **Double consonants** are long (`tː`, `kː`, `ʧː`, `ʦː`); `ss` is `S`,
//!   `rr` `rɾ`, and `ll`, `nn`, `mm` and `ff` are written twice.
//! - **Vowels:** an unstressed `u` is `ʊ` and an unstressed `i` at the end
//!   of a word `ɪ`. `i` before a vowel is a glide (`j`) before the stress
//!   and a vowel after it; `u` after `q` and `g` is `w`.
//! - **Stress:** a written accent marks it (`città`, `perché`); otherwise
//!   the second to last syllable, or the third to last for endings such as
//!   `-issimo`, `-abile`, `-ico` and verbs in `-ono`. Articles, most
//!   prepositions, `che`, `non` and the short pronouns are unstressed;
//!   possessives, demonstratives and articulated prepositions before
//!   another word take secondary stress.
//! - **Elision:** `l'acqua` and `dov'è` are read as one word.
//! - **Numbers** are read as Italian writes them, as one word up to the
//!   thousands (`venticinque`, `duemilacinquecento`). Times (`18:30`,
//!   "diciotto e trenta"), dates (`24/12/2026`), amounts in euros, dollars
//!   and pounds (`3,50 €`, "tre euro e cinquanta"), decimals, percentages,
//!   `1°` and common abbreviations (`Sig.`, `Dott.ssa`, `ecc.`) are read as
//!   words.

use std::collections::HashMap;

use super::PhonemeToken;
use super::units::{Measure, unit_at};

/// Words read with no stress.
const UNSTRESSED: &[&str] = &[
    "il", "lo", "la", "i", "gli", "le", "un", "di", "da", "a", "ad", "in", "con", "su", "per",
    "tra", "fra", "del", "dal", "nel", "al", "ai", "sul", "col", "e", "ed", "o", "od", "ma", "se",
    "che", "non", "mi", "ti", "si", "ci", "vi", "ne", "me", "te", "ho", "ha", "hai", "è", "quel",
    "più",
];

/// Words with secondary stress before another word: articulated
/// prepositions, possessives, demonstratives and a few verbs and
/// conjunctions.
const BEFORE_A_WORD: &[&str] = &[
    "della", "delle", "dello", "degli", "dalla", "dalle", "dallo", "dagli", "alla", "alle", "allo",
    "agli", "sulla", "sulle", "sullo", "sugli", "sono", "hanno", "abbiamo", "come", "perché",
    "lei", "dei", "questo", "questa", "questi", "queste", "mio", "mia", "miei", "mie", "tuo",
    "tua", "tuoi", "tue", "suo", "sua", "suoi", "sue", "nostro", "nostra", "nostri", "nostre",
    "vostro", "vostra", "vostri", "vostre",
];

/// Common words stressed on the third to last syllable that no ending
/// rule finds.
const THIRD_TO_LAST: &[&str] = &[
    "abito",
    "abiti",
    "autobus",
    "camera",
    "giovane",
    "giovani",
    "macchina",
    "macchine",
    "ordine",
    "pagina",
    "sabato",
    "telefono",
    "utile",
    "utili",
    "facile",
    "difficile",
    "debole",
    "polvere",
    "immagine",
    "origine",
    "napoli",
    "genova",
    "padova",
    "mettiti",
    "subito",
    "piccolo",
    "piccola",
    "popolo",
    "angolo",
];

/// Words of the endings in [`third_to_last`] stressed on the second to last
/// syllable after all.
const SECOND_TO_LAST: &[&str] = &[
    "amico", "amica", "amici", "antico", "antica", "antichi", "nemico", "fatica", "formica",
    "parola", "parole", "avere", "vedere", "potere", "sapere", "dovere", "volere", "piacere",
    "tenere", "cadere", "parere", "sedere", "godere", "valere", "intero", "sincero", "severo",
    "impero", "sicuro", "milano", "piano", "mano", "domani",
];

/// Stressed `e` that is closed (`e`) where the rules would open it.
const CLOSED_E: &[&str] = &[
    "trenta", "questo", "questa", "questi", "queste", "della", "delle", "dello", "nella", "nelle",
    "nello", "tre", "cena", "sera", "mese", "quello", "quella", "quelli", "quelle", "stesso",
    "stessa", "vero", "nero", "pera", "bere", "mente", "fede", "rete", "sete", "verde", "lettera",
];

/// Stressed `e` that is open (`ɛ`) where the rules would close it.
const OPEN_E: &[&str] = &[
    "sette", "letto", "petto", "vecchio", "vecchia", "pezzo", "mezzo",
];

/// Stressed `o` that is open (`ɔ`) where the rules would close it.
const OPEN_O: &[&str] = &["rosa", "rose", "cosa", "cose", "storia", "storie", "gloria"];

/// Words stressed on the fourth to last syllable.
const FOURTH_TO_LAST: &[&str] = &["abitano", "ordinano", "desiderano", "telefonano"];

/// Stressed `o` that is closed (`o`) where the rules would open it.
const CLOSED_O: &[&str] = &[
    "sono", "sopra", "ora", "ore", "dopo", "solo", "sola", "sole", "nome", "voce", "volo", "roma",
    "sposa", "mondo", "giorno", "torre", "rotto", "rotta", "come", "molto", "dove", "ognuno",
    "pomodoro", "pomodori", "fiore", "fiori", "suona", "cuoce", "noi", "voi", "loro", "lungo",
    "bocca", "conto", "risposta",
];

/// Words read as these spellings.
const RESPELLED: &[(&str, &str)] = &[("più", "pjʊ"), ("cè", "ʧe"), ("è", "e"), ("dei", "dA")];

fn is_vowel_letter(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'à' | 'è' | 'é' | 'ì' | 'í' | 'ò' | 'ó' | 'ù' | 'ú'
    )
}

fn plain(c: char) -> char {
    match c {
        'à' => 'a',
        'è' | 'é' => 'e',
        'ì' | 'í' => 'i',
        'ò' | 'ó' => 'o',
        'ù' | 'ú' => 'u',
        c => c,
    }
}

fn is_front(c: Option<char>) -> bool {
    c.is_some_and(|c| matches!(plain(c), 'e' | 'i'))
}

#[derive(Clone, Debug, PartialEq)]
enum Unit {
    /// Consonant sounds, as written out.
    C(String),
    /// A vowel letter, its plain form and its accent, if written.
    V { base: char, accent: Option<char> },
    /// `i` before a vowel: a glide before the stress, a vowel after it.
    IGlide,
    /// `i` or `u` after a vowel before a consonant or the end: part of the
    /// vowel before it.
    Offglide(char),
    /// `u` after `q` or `g`, or at the start before a vowel.
    W,
}

fn voiced_consonant(c: Option<char>) -> bool {
    c.is_some_and(|c| matches!(c, 'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v'))
}

/// The word's letters as sounds and vowels.
fn units(word: &str) -> Vec<Unit> {
    let cs: Vec<char> = word.chars().collect();
    let at = |k: usize| cs.get(k).copied();
    let vowel_at = |k: usize| at(k).is_some_and(is_vowel_letter);
    let mut out = Vec::new();
    let mut i = 0;
    let c = |s: &str| Unit::C(s.to_string());
    while i < cs.len() {
        let ch = cs[i];
        let prev_vowel = i > 0 && vowel_at(i - 1);
        match ch {
            's' if i > 0 && cs[i - 1] == '|' => {
                out.push(c("s"));
                i += 1;
            }
            v if is_vowel_letter(v) => {
                let base = plain(v);
                let accent = (v != base).then_some(v);
                let next_vowel = vowel_at(i + 1);
                if accent.is_none() && base == 'i' && next_vowel {
                    out.push(if prev_vowel {
                        Unit::C("j".into())
                    } else {
                        Unit::IGlide
                    });
                } else if accent.is_none() && base == 'i' && prev_vowel && i + 1 == cs.len() {
                    out.push(Unit::Offglide('i'));
                } else if accent.is_none()
                    && base == 'u'
                    && prev_vowel
                    && !next_vowel
                    && matches!(plain(cs[i - 1]), 'a' | 'e')
                {
                    out.push(Unit::Offglide('u'));
                } else if accent.is_none() && base == 'u' && i == 0 && next_vowel {
                    out.push(Unit::W);
                } else {
                    out.push(Unit::V { base, accent });
                }
                i += 1;
            }
            // A boundary inside a number's word, `venti|sei`: nothing is
            // said, and an s after it stays voiceless.
            'h' | '|' => i += 1,
            'q' => {
                let double = i > 0 && cs[i - 1] == 'c';
                if !double {
                    out.push(c("k"));
                }
                if at(i + 1) == Some('u') && vowel_at(i + 2) {
                    out.push(Unit::W);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            'c' | 'g' => {
                let voiced = ch == 'g';
                let double = at(i + 1) == Some(ch);
                let j = if double { i + 2 } else { i + 1 };
                let long = if double { "ː" } else { "" };
                if voiced && at(j) == Some('n') && !double {
                    out.push(c(if prev_vowel && vowel_at(j + 1) {
                        "ɲɲ"
                    } else {
                        "ɲ"
                    }));
                    i = j + 1;
                    continue;
                }
                if voiced && !double && at(j) == Some('l') && at(j + 1) == Some('i') {
                    out.push(c("ʎ"));
                    // The i is silent before a vowel.
                    i = if vowel_at(j + 2) { j + 2 } else { j + 1 };
                    continue;
                }
                if !voiced && at(i + 1) == Some('q') {
                    out.push(c("kː"));
                    i += 1;
                    continue;
                }
                if at(j) == Some('h') {
                    out.push(c(&format!("{}{long}", if voiced { "ɡ" } else { "k" })));
                    i = j + 1;
                } else if is_front(at(j)) {
                    out.push(c(&format!("{}{long}", if voiced { "ʤ" } else { "ʧ" })));
                    // An unaccented i before another vowel is silent.
                    i = if at(j) == Some('i') && vowel_at(j + 1) {
                        j + 1
                    } else {
                        j
                    };
                } else if voiced && at(j) == Some('u') && vowel_at(j + 1) {
                    out.push(c(&format!("ɡ{long}")));
                    out.push(Unit::W);
                    i = j + 1;
                } else {
                    out.push(c(&format!("{}{long}", if voiced { "ɡ" } else { "k" })));
                    i = j;
                }
            }
            's' => {
                if at(i + 1) == Some('s') {
                    out.push(c("S"));
                    i += 2;
                } else if at(i + 1) == Some('c') && is_front(at(i + 2)) {
                    out.push(c("ʃ"));
                    i = if at(i + 2) == Some('i') && vowel_at(i + 3) {
                        i + 3
                    } else {
                        i + 2
                    };
                } else {
                    let voiced = (prev_vowel && vowel_at(i + 1)) || voiced_consonant(at(i + 1));
                    out.push(c(if voiced { "z" } else { "s" }));
                    i += 1;
                }
            }
            'z' => {
                if at(i + 1) == Some('z') {
                    out.push(c("ʦː"));
                    i += 2;
                } else {
                    out.push(c(if i == 0 { "ʣ" } else { "ʦ" }));
                    i += 1;
                }
            }
            'n' if matches!(at(i + 1), Some('g')) && !is_front(at(i + 2)) => {
                out.push(c("ŋ"));
                i += 1;
            }
            'x' => {
                out.push(c("ks"));
                i += 1;
            }
            'y' => {
                out.push(Unit::V {
                    base: 'i',
                    accent: None,
                });
                i += 1;
            }
            'r' if at(i + 1) == Some('r') => {
                out.push(c("rɾ"));
                i += 2;
            }
            k if at(i + 1) == Some(k) => {
                let s = match k {
                    'l' | 'n' | 'm' | 'f' | 'v' => format!("{k}{k}"),
                    _ => format!("{k}ː"),
                };
                out.push(Unit::C(s));
                i += 2;
            }
            k => {
                out.push(Unit::C(k.to_string()));
                i += 1;
            }
        }
    }
    out
}

/// Indices of the units that are syllables' vowels.
fn nuclei(us: &[Unit]) -> Vec<usize> {
    us.iter()
        .enumerate()
        .filter(|(_, u)| matches!(u, Unit::V { .. } | Unit::Offglide('i')))
        .map(|(k, _)| k)
        .collect()
}

/// Which of `nuclei` is stressed, by the word's spelling.
fn stressed_nucleus(word: &str, us: &[Unit], nuclei: &[usize]) -> Option<usize> {
    if nuclei.is_empty() {
        // `mio`, `zio`: the glide is the word's only vowel.
        return us.iter().position(|u| *u == Unit::IGlide);
    }
    if let Some(k) = nuclei.iter().position(|&n| {
        matches!(
            us[n],
            Unit::V {
                accent: Some(_),
                ..
            }
        )
    }) {
        return Some(k);
    }
    let n = nuclei.len();
    if n == 1 {
        return Some(0);
    }
    let ends_in_consonant = matches!(us.last(), Some(Unit::C(_)));
    if ends_in_consonant {
        if THIRD_TO_LAST.contains(&word) && n >= 3 {
            return Some(n - 3);
        }
        return Some(n - 1);
    }
    if FOURTH_TO_LAST.contains(&word) && n >= 4 {
        return Some(n - 4);
    }
    // Not across two vowels side by side: `scuola`, `farmacia`.
    if third_to_last(word, n) && nuclei[n - 3] + 1 != nuclei[n - 2] {
        return Some(n - 3);
    }
    Some(n - 2)
}

/// Whether a word of `n` syllables is stressed on the third to last.
fn third_to_last(word: &str, n: usize) -> bool {
    if n < 3 || SECOND_TO_LAST.contains(&word) {
        return false;
    }
    if THIRD_TO_LAST.contains(&word) {
        return true;
    }
    const ENDINGS: &[&str] = &[
        "issimo", "issima", "issimi", "issime", "abile", "abili", "ibile", "ibili", "evole",
        "evoli", "ico", "ica", "ici", "iche", "ere", "eri", "ero", "era", "olo", "ola", "ono",
    ];
    if ["iero", "iera", "ieri", "iere"]
        .iter()
        .any(|e| word.ends_with(e))
    {
        return false;
    }
    // A verb's `-ano` after two consonants or a `c` or `g`: `parlano`,
    // `giocano`, not `divano`.
    let verb_ano = word.strip_suffix("ano").is_some_and(|stem| {
        let mut back = stem.chars().rev();
        let (a, b) = (back.next(), back.next());
        let consonant = |c: Option<char>| c.is_some_and(|c| !is_vowel_letter(c));
        (consonant(a) && consonant(b)) || matches!(a, Some('c' | 'g'))
    });
    ENDINGS.iter().any(|e| word.ends_with(e)) || verb_ano
}

/// Whether a stressed `e` is open, from what follows it in the word.
fn open_e(word: &str, us: &[Unit], k: usize) -> bool {
    if CLOSED_E.contains(&word) {
        return false;
    }
    if OPEN_E.contains(&word) {
        return true;
    }
    if k > 0 && matches!(us[k - 1], Unit::IGlide) {
        return true;
    }
    let after: String = us[k + 1..]
        .iter()
        .map(|u| match u {
            Unit::C(s) => s.clone(),
            Unit::V { base, .. } => base.to_string(),
            Unit::IGlide => "i".into(),
            Unit::Offglide(c) => c.to_string(),
            Unit::W => "w".into(),
        })
        .collect();
    const CLOSED: &[&str] = &[
        "tː", "dː", "S", "sk", "ze", "zi", "ʦːa", "ʦːe", "ʦːo", "ʎ", "ɲ",
    ];
    if word.ends_with("mente") || word.ends_with("ese") || word.ends_with("esi") {
        return false;
    }
    !CLOSED.iter().any(|c| after.starts_with(c))
}

/// Whether a stressed `o` is open.
fn open_o(word: &str, us: &[Unit], k: usize) -> bool {
    if CLOSED_O.contains(&word) {
        return false;
    }
    if OPEN_O.contains(&word) {
        return true;
    }
    if k > 0 && matches!(us[k - 1], Unit::W) {
        return true;
    }
    if k > 0 && matches!(&us[k - 1], Unit::V { base: 'u', .. }) {
        return true;
    }
    let after: String = us[k + 1..]
        .iter()
        .map(|u| match u {
            Unit::C(s) => s.clone(),
            Unit::V { base, .. } => base.to_string(),
            Unit::IGlide => "i".into(),
            Unit::Offglide(c) => c.to_string(),
            Unit::W => "w".into(),
        })
        .collect();
    const CLOSED: &[&str] = &[
        "re", "ri", "ze", "za", "zi", "zo", "ne", "ni", "S", "ɲ", "lt", "lp", "lk", "ld", "mb",
        "nd", "nt", "nʧ", "nf", "ns", "mp", "ŋ",
    ];
    !CLOSED.iter().any(|c| after.starts_with(c))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stress {
    None,
    Secondary,
    Primary,
}

/// A word's phonemes, with the stress it takes. An elided word before an
/// apostrophe is read with the one after it, which the word lists and
/// endings go by.
fn read_word(spelled: &str, stress: Stress) -> String {
    let joined: String = spelled.chars().filter(|&c| !is_apostrophe(c)).collect();
    let word = spelled.rsplit(is_apostrophe).next().unwrap_or(spelled);
    if let Some((_, s)) = RESPELLED.iter().find(|(w, _)| *w == joined) {
        if stress == Stress::None || matches!(joined.as_str(), "più" | "cè" | "è") {
            return s.to_string();
        }
        let mark = if stress == Stress::Secondary {
            'ˌ'
        } else {
            'ˈ'
        };
        let vowel = s.find(|c: char| "aeiouAɛɔ".contains(c)).unwrap_or(0);
        return format!("{}{mark}{}", &s[..vowel], &s[vowel..]);
    }
    let us = units(&joined);
    let ns = nuclei(&us);
    let stressed = match stress {
        Stress::None => None,
        _ => stressed_nucleus(word, &us, &ns).map(|k| ns.get(k).copied().unwrap_or(k)),
    };
    // `mio`, `mia`: the glide before the only vowel carries the stress.
    let stressed_glide = stress != Stress::None
        && ns.len() <= 1
        && us.len() >= 2
        && us.get(us.len() - 2) == Some(&Unit::IGlide)
        && matches!(us.last(), Some(Unit::V { accent: None, .. }));
    let stressed = if stressed_glide {
        Some(us.len() - 2)
    } else {
        stressed
    };
    let mark = if stress == Stress::Secondary {
        "ˌ"
    } else {
        "ˈ"
    };
    let last_vowel = us.iter().rposition(|u| matches!(u, Unit::V { .. }));
    let mut s = String::new();
    for (k, u) in us.iter().enumerate() {
        let here = Some(k) == stressed;
        let after_stress = stressed.is_some_and(|t| k > t);
        match u {
            // `gn` before the stress is single: `bagnarsi`, not `ragno`.
            Unit::C(c) if c == "ɲɲ" && stressed.is_some_and(|t| t == k + 1) => s.push('ɲ'),
            Unit::C(c) => s.push_str(c),
            Unit::W => s.push('w'),
            Unit::Offglide('u') => s.push('ʊ'),
            Unit::Offglide(_) if here => {
                s.push_str(mark);
                s.push('i');
            }
            Unit::Offglide(_) => {
                let after_a = k > 0 && matches!(us[k - 1], Unit::V { base: 'a', .. });
                s.push(if after_a { 'j' } else { 'i' });
            }
            Unit::IGlide => {
                if here {
                    s.push_str(mark);
                    s.push('i');
                    continue;
                }
                let after_l_or_z =
                    k > 0 && matches!(&us[k - 1], Unit::C(c) if c == "l" || c == "ʦ" || c == "ʣ");
                let before_u = matches!(us.get(k + 1), Some(Unit::V { base: 'u', .. }))
                    && stressed != Some(k + 1);
                if after_stress || after_l_or_z || before_u {
                    s.push('i');
                } else {
                    s.push('j');
                }
            }
            Unit::V { base, accent } => {
                if here {
                    s.push_str(mark);
                }
                let v = match (base, accent, here) {
                    (_, Some('è'), _) => "ɛ",
                    (_, Some('é'), _) => "e",
                    (_, Some('ò'), _) => "ɔ",
                    (_, Some('ó'), _) => "o",
                    ('e', None, true) if open_e(word, &us, k) => "ɛ",
                    ('o', None, true) if open_o(word, &us, k) => "ɔ",
                    ('u', None, false) => "ʊ",
                    ('u', None, true) if stress == Stress::Secondary => "ʊ",
                    ('i', None, false) if k > 0 && Some(k) == last_vowel && k + 1 == us.len() => {
                        "ɪ"
                    }
                    ('a', ..) => "a",
                    ('e', ..) => "e",
                    ('i', ..) => "i",
                    ('o', ..) => "o",
                    _ => "u",
                };
                s.push_str(v);
            }
        }
    }
    s
}

const UNITS: [&str; 20] = [
    "zero",
    "uno",
    "due",
    "tre",
    "quattro",
    "cinque",
    "sei",
    "sette",
    "otto",
    "nove",
    "dieci",
    "undici",
    "dodici",
    "tredici",
    "quattordici",
    "quindici",
    "sedici",
    "diciassette",
    "diciotto",
    "diciannove",
];

const TENS: [&str; 10] = [
    "",
    "",
    "venti",
    "trenta",
    "quaranta",
    "cinquanta",
    "sessanta",
    "settanta",
    "ottanta",
    "novanta",
];

/// Under a thousand as one word: `ventitré`, `centottanta`.
fn under_thousand(n: u64) -> String {
    let (h, rest) = (n / 100, n % 100);
    let mut s = match h {
        0 => String::new(),
        1 => "cento".into(),
        h => format!("{}|cento", UNITS[h as usize]),
    };
    let tail = if rest < 20 {
        if rest == 0 {
            String::new()
        } else {
            UNITS[rest as usize].to_string()
        }
    } else {
        let (t, u) = (rest / 10, rest % 10);
        let mut tens = TENS[t as usize].to_string();
        // `ventuno`, `trentotto`: the tens lose their vowel.
        if matches!(u, 1 | 8) {
            tens.pop();
        }
        match u {
            0 => tens,
            3 => format!("{tens}|tré"),
            u => format!("{tens}|{}", UNITS[u as usize]),
        }
    };
    // `centottanta`, `centotto`.
    if !s.is_empty() && tail.starts_with('o') {
        s.pop();
    }
    if !s.is_empty() && !tail.is_empty() {
        s.push('|');
    }
    s + &tail
}

/// A whole number as Italian words.
fn number_words(n: u64) -> Vec<String> {
    if n == 0 {
        return vec!["zero".into()];
    }
    let mut out = Vec::new();
    let billions = n / 1_000_000_000;
    let millions = (n / 1_000_000) % 1000;
    let thousands = (n / 1000) % 1000;
    let rest = n % 1000;
    for (count, one, many) in [
        (billions, "miliardo", "miliardi"),
        (millions, "milione", "milioni"),
    ] {
        match count {
            0 => {}
            1 => out.extend(["un".to_string(), one.to_string()]),
            c => {
                out.push(under_thousand(c));
                out.push(many.to_string());
            }
        }
    }
    // From a thousand on, the thousands, the hundreds and the rest are said
    // as words of their own, as espeak does: `mille novecento ottantacinque`.
    match thousands {
        0 => {}
        1 => out.push("mille".into()),
        t => out.push(format!("{}|mila", under_thousand(t))),
    }
    if n >= 1000 && rest >= 100 && !rest.is_multiple_of(100) {
        out.push(under_thousand(rest / 100 * 100));
        out.push(under_thousand(rest % 100));
    } else if rest > 0 {
        out.push(under_thousand(rest));
    }
    out
}

/// Digits, with stops between the thousands, as words.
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
    ("Sig", "signor"),
    ("Sigg", "signori"),
    ("Dott", "dottor"),
    ("Dr", "dottor"),
    ("Prof", "professor"),
    ("Avv", "avvocato"),
    ("Ing", "ingegner"),
    ("ecc", "eccetera"),
    ("pag", "pagina"),
    ("tel", "telefono"),
];

/// Abbreviations with more than one stop or a feminine ending.
const PHRASES: &[(&str, &str)] = &[
    ("Sig.ra", "signora"),
    ("Sig.na", "signorina"),
    ("Dott.ssa", "dottoressa"),
    ("Prof.ssa", "professoressa"),
    ("a.C.", "avanti Cristo"),
    ("d.C.", "dopo Cristo"),
];

/// A currency's name, for one and for several.
fn currency(c: char) -> Option<(&'static str, &'static str)> {
    match c {
        '€' => Some(("euro", "euro")),
        '$' => Some(("dollaro", "dollari")),
        '£' => Some(("sterlina", "sterline")),
        _ => None,
    }
}

const MONTHS: [&str; 12] = [
    "gennaio",
    "febbraio",
    "marzo",
    "aprile",
    "maggio",
    "giugno",
    "luglio",
    "agosto",
    "settembre",
    "ottobre",
    "novembre",
    "dicembre",
];

fn take_digits(cs: &[char], i: &mut usize) -> String {
    let start = *i;
    while *i < cs.len() && cs[*i].is_ascii_digit() {
        *i += 1;
    }
    cs[start..*i].iter().collect()
}

/// A number and what it is written with, from `cs[*i]`, as words.
fn read_numeric(cs: &[char], i: &mut usize) -> Vec<String> {
    let words = |ws: &[&str]| ws.iter().map(|w| w.to_string()).collect::<Vec<_>>();
    let money_first = currency(cs[*i]);
    if money_first.is_some() {
        *i += 1;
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
                words(&["primo"])
            } else {
                number_words(n)
            };
            out.push(MONTHS[month as usize - 1].into());
            if cs.get(j) == Some(&'/') && cs.get(j + 1).is_some_and(char::is_ascii_digit) {
                j += 1;
                let year: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
                out.extend(number_words(year));
            }
            *i = j;
            return out;
        }
    }
    if money_first.is_none() && cs.get(*i) == Some(&'°') {
        *i += 1;
        return if n == 1 {
            words(&["primo"])
        } else {
            let mut out = number_words(n);
            out.push("gradi".into());
            out
        };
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
    let (whole, decimals) = match digits.split_once(',') {
        Some((w, d)) => (w.to_string(), Some(d.to_string())),
        None => (digits.clone(), None),
    };
    let money = money_first.or_else(|| {
        let at = *i + usize::from(cs.get(*i) == Some(&' '));
        let found = cs.get(at).and_then(|&c| currency(c));
        if found.is_some() {
            *i = at + 1;
        }
        found
    });
    if let Some((one, many)) = money {
        let mut out = read_number(&whole);
        if out == ["uno"] {
            out = words(&["un", one]);
        } else {
            if matches!(out.last().map(String::as_str), Some("milione" | "milioni")) {
                out.push("di".into());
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
        }
        return out;
    }
    let unit = unit_at(cs, *i);
    let mut out = read_number(&whole);
    let one = whole == "1" && decimals.is_none();
    if let Some((_, unit)) = unit
        && decimals.is_none()
    {
        // `un chilo`, `una ora`.
        if one {
            out = words(&[if unit_word(unit).2 { "una" } else { "un" }]);
        }
        if matches!(out.last().map(String::as_str), Some("milione" | "milioni")) {
            out.push("di".into());
        }
    }
    if let Some(d) = decimals {
        out.push("virgola".into());
        // `virgola cinque`, `virgola zero cinque`.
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
        out.extend(words(&["per", "cento"]));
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
        Measure::Kilogram => ("chilo", "chili", false),
        Measure::Gram => ("grammo", "grammi", false),
        Measure::Kilometre => ("chilometro", "chilometri", false),
        Measure::Metre => ("metro", "metri", false),
        Measure::Centimetre => ("centimetro", "centimetri", false),
        Measure::Millimetre => ("millimetro", "millimetri", false),
        Measure::Litre => ("litro", "litri", false),
        Measure::Millilitre => ("millilitro", "millilitri", false),
        Measure::Hour => ("ora", "ore", true),
        Measure::Minute => ("minuto", "minuti", false),
    }
}

enum Piece {
    /// Words, by their spelling; a number can be several.
    Words(Vec<String>),
    Punct(String),
    /// Read as nothing, without a pause.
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

fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '’')
}

fn tokenize(text: &str) -> Vec<Tok> {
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
            // An elided word and the next are one: `l'acqua`, `dov'è`.
            while i < cs.len()
                && (is_word_char(cs[i])
                    || (is_apostrophe(cs[i]) && cs.get(i + 1).is_some_and(|&c| is_word_char(c))))
            {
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
                Piece::Words(expansion.split(' ').map(String::from).collect())
            } else {
                Piece::Words(vec![spelled.to_lowercase()])
            }
        } else if c.is_ascii_digit()
            || (currency(c).is_some()
                && cs[i + 1..]
                    .iter()
                    .find(|c| **c != ' ')
                    .is_some_and(char::is_ascii_digit))
        {
            Piece::Words(read_numeric(&cs, &mut i))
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

/// The stress a word takes, from the word and whether another follows it.
fn word_stress(word: &str, word_follows: bool) -> Stress {
    if UNSTRESSED.contains(&word) {
        Stress::None
    } else if BEFORE_A_WORD.contains(&word) && word_follows {
        Stress::Secondary
    } else {
        Stress::Primary
    }
}

/// Italian text to Kokoro's phonemes.
#[derive(Default)]
pub struct ItalianG2p {
    /// Words read as given, ahead of the rules, by their lowercase spelling.
    words: HashMap<String, String>,
}

impl ItalianG2p {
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
                    // Several words of a spelling are said as one.
                    parts
                        .iter()
                        .map(|w| read_word(w, Stress::Primary))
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
        let follows: Vec<bool> = (0..tokens.len())
            .map(|k| {
                tokens
                    .get(k + 1)
                    .is_some_and(|t| matches!(t.piece, Piece::Words(_)))
            })
            .collect();
        tokens
            .into_iter()
            .zip(follows)
            .map(|(t, next_is_word)| {
                let phonemes = match &t.piece {
                    Piece::Words(ws) => ws
                        .iter()
                        .enumerate()
                        .map(|(k, w)| {
                            let joined: String = w.chars().filter(|&c| !is_apostrophe(c)).collect();
                            if let Some(p) = self.words.get(&joined) {
                                return p.clone();
                            }
                            let word_follows = k + 1 < ws.len() || next_is_word;
                            read_word(w, word_stress(&joined, word_follows))
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                    Piece::Punct(p) => p.clone(),
                    Piece::Silent => String::new(),
                };
                PhonemeToken {
                    text: t.text,
                    phonemes,
                    whitespace: t.whitespace,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
