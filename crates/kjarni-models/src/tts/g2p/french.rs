//! French text to the phonemes Kokoro's French voice (`ff_siwis`) reads.
//!
//! Kokoro's pipeline reads French with espeak-ng (`fr-fr`) and maps its
//! symbols to Kokoro's (misaki's `EspeakG2P("fr-fr")`). These are Kjarni's
//! own rules for the same symbols.
//!
//! - **Silent endings:** a final `e`, `es` and the verb ending `ent` are
//!   silent (`ent` is read in adverbs, `-ment` words not after `ils`/`elles`,
//!   and a list of nouns and adjectives), and so are a final `s`, `x`, `z`,
//!   `t`, `d`, `p` and `g`. Final `c`, `r`, `f` and `l` are read, but for
//!   `-er` in words of more than one syllable, read `e`.
//! - **Vowels:** `eau`/`au` `o`, `ai`/`ei` `ɛ`, `oi` `wa`, `ou` `u`, `eu`
//!   `ø` or, before a consonant that ends the word, `œ`, `ui` `yi`, `u` `y`,
//!   and an `i` before a vowel `j`. A plain `e` is `ɛ` before two consonants
//!   or a final one, `e` before a silent `z`, `r` or `d`, and otherwise `ə`,
//!   dropped between single consonants after the first syllable. `o` is `ɔ`
//!   before a consonant that ends the word or two consonants.
//! - **Nasal vowels:** a vowel before `n` or `m` and a consonant or the end
//!   is nasal: `ɑ̃` (an, en), `ɛ̃` (in, ain, ein), `ɔ̃` (on), `œ̃` (un),
//!   `jɛ̃` (ien), `wɛ̃` (oin), with a combining tilde as Kokoro reads it.
//! - **Consonants:** `ch` `ʃ`, `gn` `ɲ`, `qu` `k`, `ph` `f`, `c` and `g`
//!   soft before e and i, `s` `z` between vowels, `-tion` `sjɔ̃`, `ill` `j`
//!   after a vowel and `ij` after a consonant, silent `h`, `r` `ʁ`.
//! - **Stress:** the last full vowel of each word; articles, pronouns,
//!   prepositions and the like are unstressed unless they end a phrase, and
//!   a few (`avec`, `après`, `toujours`) take secondary stress.
//! - **Between words:** elided words (`l'eau`, `j'habite`) and hyphenated
//!   ones (`allez-vous`) are read as one, and a silent final consonant is
//!   read before a vowel (liaison): `les enfants` → `lez ɑ̃fˈɑ̃`, `un ami`
//!   → `œ̃n amˈi`, but not after `et`, after an `r`, before an aspirated
//!   `h` or across punctuation.
//! - **Numbers** are read as French words, `1985` "mille neuf cent
//!   quatre-vingt-cinq", as are times (`18h30`), dates (`24/12/2026`),
//!   euros (`3,50 €`, "trois euros cinquante"), decimals, percentages, `1er`
//!   and common abbreviations (`M.`, `Mme`, `etc.`).

use std::collections::HashMap;

use super::PhonemeToken;
use super::units::{Measure, unit_at};

/// Words read as these phonemes, ahead of the rules, with the form before a
/// vowel when it differs.
const RESPELLED: &[(&str, &str, Option<&str>)] = &[
    ("et", "e", None),
    ("est", "ɛ", Some("ɛt")),
    ("es", "ɛ", Some("ɛz")),
    ("les", "le", Some("lez")),
    ("des", "de", Some("dez")),
    ("mes", "me", Some("mez")),
    ("tes", "te", Some("tez")),
    ("ses", "se", Some("sez")),
    ("ces", "se", Some("sez")),
    ("un", "œ̃", Some("œ̃n")),
    ("on", "ɔ̃", Some("ɔ̃n")),
    ("en", "ɑ̃", Some("ɑ̃n")),
    ("mon", "mɔ̃", Some("mɔ̃n")),
    ("ton", "tɔ̃", Some("tɔ̃n")),
    ("son", "sɔ̃", Some("sɔ̃n")),
    ("ai", "e", None),
    ("eu", "y", None),
    ("plus", "ply", Some("plyz")),
    ("femme", "fam", None),
    ("femmes", "fam", Some("famz")),
    ("monsieur", "məsjø", None),
    ("messieurs", "mesjø", Some("mesjøz")),
    ("madame", "madam", None),
    ("mesdames", "medam", Some("medamz")),
    ("mademoiselle", "madmwazɛl", None),
    ("fils", "fis", None),
    ("bus", "bys", None),
    ("hier", "jɛʁ", None),
    ("dehors", "dəɔʁ", None),
    ("aujourd'hui", "oʒuʁdyi", None),
    ("examen", "ɛɡzamɛ̃", None),
    ("médecin", "medəsɛ̃", None),
    ("oignon", "ɔɲɔ̃", None),
    ("second", "səɡɔ̃", None),
    ("seconde", "səɡɔ̃d", None),
    ("gentil", "ʒɑ̃ti", None),
    ("outil", "uti", None),
    ("notre", "notʁ", None),
    ("votre", "votʁ", None),
    ("chorale", "koʁal", None),
    ("œufs", "ø", None),
    ("bœufs", "bø", Some("bøz")),
    ("pays", "pei", None),
    ("six", "sis", Some("siz")),
    ("dix", "dis", Some("diz")),
    ("neuf", "nœf", Some("nœv")),
    ("sept", "sɛt", None),
    ("huit", "yit", None),
    ("cinq", "sɛ̃k", None),
    ("vingt", "vɛ̃", Some("vɛ̃t")),
    ("vingts", "vɛ̃", Some("vɛ̃z")),
    ("cent", "sɑ̃", Some("sɑ̃t")),
    ("soixante", "swasɑ̃t", None),
    ("cents", "sɑ̃", None),
    // Inside compound numbers: vingt-cinq, dix-huit, quatre-vingts.
    ("vingt-", "vɛ̃t", None),
    ("dix-", "diz", None),
    ("quatre-", "katʁə", None),
    ("mille", "mil", None),
    ("ville", "vil", None),
    ("villes", "vil", Some("vilz")),
    ("village", "vilaʒ", None),
    ("tranquille", "tʁɑ̃kil", None),
    ("million", "miljɔ̃", None),
    ("millions", "miljɔ̃", Some("miljɔ̃z")),
    ("milliard", "miljaʁ", None),
    ("milliards", "miljaʁ", Some("miljaʁz")),
    ("euro", "øʁo", None),
    ("euros", "øʁo", Some("øʁoz")),
    ("etcetera", "ɛtseteʁa", None),
    ("y", "i", None),
];

/// Phrases read as one word, as written and as read, stressed on their
/// final ə.
const PHRASES: &[(&[&str], &str)] = &[
    (&["parce", "que"], "paʁskə"),
    (&["est", "-", "ce", "que"], "ɛskə"),
    (&["qu'", "est", "-", "ce", "que"], "kɛskə"),
];

/// Words read with no stress unless they end a phrase.
const UNSTRESSED: &[&str] = &[
    "le", "la", "les", "l", "de", "du", "des", "d", "un", "une", "et", "est", "es", "à", "a", "au",
    "aux", "en", "dans", "sur", "sous", "pour", "par", "ce", "cet", "cette", "ces", "se", "sa",
    "son", "ses", "ma", "mon", "mes", "ta", "ton", "tes", "notre", "votre", "nos", "vos", "leur",
    "leurs", "je", "tu", "il", "ils", "elle", "elles", "on", "nous", "vous", "me", "te", "ne",
    "que", "qui", "y", "très", "plus", "pas", "mais", "chez", "ou", "où", "si", "ont", "faut",
    "ai", "as", "sans", "vers", "quel", "quelle", "quels", "quelles", "près", "tout", "toute",
    "ça",
];

/// Words with secondary stress before another word.
const BEFORE_A_WORD: &[&str] = &[
    "avec", "après", "toujours", "avant", "comment", "beaucoup", "suis", "moi", "parce", "depuis",
    "pendant", "assez", "jusque",
];

/// Words in `-ent` that read it, beside the `-ment` ones.
const ENT_READ: &[&str] = &[
    "souvent",
    "comment",
    "différent",
    "différents",
    "parent",
    "argent",
    "accent",
    "absent",
    "présent",
    "content",
    "client",
    "patient",
    "vent",
    "dent",
    "cent",
    "lent",
    "serpent",
    "talent",
    "urgent",
    "évident",
    "prudent",
    "récent",
    "violent",
    "excellent",
    "intelligent",
    "président",
    "accident",
    "incident",
    "agent",
    "continent",
    "adolescent",
    "innocent",
    "équivalent",
    "important",
    "souvent",
    "orient",
    "event",
    "parent",
];

/// Words in `-er` that read the r.
const ER_READ: &[&str] = &[
    "mer", "hiver", "fer", "cher", "fier", "amer", "super", "enfer", "cancer", "hamster", "laser",
    "ver", "hier", "revolver", "cuiller", "éther",
];

/// Words whose silent t is read before a vowel, beside verbs in `-ent`.
const T_LIAISON: &[&str] = &[
    "est", "sont", "ont", "font", "vont", "faut", "grand", "petit", "tout", "quand", "dont", "cet",
    "était", "avait", "fait", "doit", "peut", "veut", "vient", "soit", "sait",
];

/// Words beginning with an aspirated h, which nothing joins into.
const ASPIRATED_H: &[&str] = &[
    "huit",
    "haut",
    "haute",
    "hauts",
    "hautes",
    "héros",
    "hasard",
    "haricot",
    "haricots",
    "honte",
    "hache",
    "haine",
    "hall",
    "hamburger",
    "hockey",
    "hors",
    "hibou",
    "hongrie",
    "handicap",
    "hollande",
    "homard",
    "hausse",
    "halte",
    "hameau",
    "hanche",
    "hangar",
    "harpe",
    "hâte",
    "hauteur",
    "hérisson",
    "hêtre",
    "hiérarchie",
    "hublot",
    "hutte",
    "onze",
    "oui",
    "huitième",
    "onzième",
    "hollandais",
    "hongrois",
];

const VOWEL_LETTERS: &str = "aeiouyàâäéèêëîïôöùûüœæ";

fn is_vowel_letter(c: char) -> bool {
    VOWEL_LETTERS.contains(c)
}

fn is_front(c: Option<char>) -> bool {
    c.is_some_and(|c| "eiyéèêëîï".contains(c))
}

/// A consonant pair that starts a syllable, after which a vowel is still
/// open: a stop or f or v and r or l.
fn onset_pair(a: char, b: char) -> bool {
    "pbtdkgcfv".contains(a) && "rl".contains(b)
}

/// How a word ends, past the letters it reads.
struct Ending {
    /// The letters read are `cs[..end]`.
    end: usize,
    /// The letters were followed by a silent `e`, `es` or `ent`, so the
    /// last consonant is read.
    final_e: bool,
    /// The first silent consonant past `end`, if any.
    silent: Option<char>,
    /// The consonant read before a vowel in liaison.
    latent: Option<char>,
}

fn ending(cs: &[char], word: &str, verb: bool) -> Ending {
    let n = cs.len();
    let ends = |s: &str| word.ends_with(s);
    let mut e = Ending {
        end: n,
        final_e: false,
        silent: None,
        latent: None,
    };
    if n > 3 && ends("ent") {
        let read = ENT_READ.contains(&word) || (ends("ment") && !verb) || ends("ient") && !verb;
        if !read || verb {
            e.end = n - 3;
            e.final_e = true;
            e.latent = Some('t');
            return e;
        }
        let mut e = ending(&cs[..n - 1], &word[..word.len() - 1], verb);
        e.silent = Some('t');
        e.latent = None;
        return e;
    }
    if n > 2 && ends("es") {
        e.end = n - 2;
        e.final_e = true;
        e.latent = Some('z');
        return e;
    }
    if n > 1 && ends("e") && cs[n - 2] != 'e' || n > 2 && ends("ée") {
        e.end = n - 1;
        e.final_e = !ends("ée");
        return e;
    }
    // Silent consonants, the last first.
    let silent_letter = |c: char| "sxztdpg".contains(c);
    let mut end = n;
    while end > 1 && silent_letter(cs[end - 1]) {
        let c = cs[end - 1];
        if end == n {
            e.latent = match c {
                's' | 'x' | 'z' => Some('z'),
                't' | 'd' => Some('t'),
                'p' => Some('p'),
                _ => None,
            };
        }
        e.silent = Some(c);
        end -= 1;
        if end < n - 1 {
            break;
        }
    }
    // A final c after a nasal is silent: blanc, banc.
    if end == n && n > 2 && cs[n - 1] == 'c' && cs[n - 2] == 'n' {
        end -= 1;
        e.silent = Some('c');
    }
    // Final -er in longer words is read e.
    if end >= 3
        && (end == n || end == n - 1 && cs[n - 1] == 's')
        && cs[end - 1] == 'r'
        && cs[end - 2] == 'e'
        && !ER_READ.contains(&word)
        && cs[..end - 2].iter().any(|&c| is_vowel_letter(c))
    {
        end -= 1;
        e.silent = Some('r');
    }
    e.end = end;
    e
}

/// The phonemes of a word, without stress, and the consonant it adds before
/// a vowel.
fn read_word(word: &str, verb: bool) -> (String, Option<String>) {
    if let Some((_, p, before)) = RESPELLED.iter().find(|(w, ..)| *w == word) {
        return (p.to_string(), before.map(String::from));
    }
    let cs: Vec<char> = word.chars().collect();
    // One syllable words ending in e read it as ə: le, je, que.
    if cs.len() <= 3
        && cs.last() == Some(&'e')
        && cs[..cs.len() - 1]
            .iter()
            .all(|&c| !is_vowel_letter(c) || c == 'u' && cs[0] == 'q')
    {
        let head: String = cs[..cs.len() - 1].iter().collect();
        let onset = match head.as_str() {
            "qu" => "k".to_string(),
            "c" => "s".to_string(),
            "j" => "ʒ".to_string(),
            h => h.to_string(),
        };
        return (format!("{onset}ə"), None);
    }
    let e = ending(&cs, word, verb);
    let end = e.end;
    let at = |k: usize| cs.get(k).copied();
    let vowel_at = |k: usize| at(k).is_some_and(is_vowel_letter);
    // Whether the letters from `k` to the end of what is read are all
    // consonants, with at least one: the word ends in a consonant read.
    let final_consonants = |k: usize| k < end && (k..end).all(|j| !is_vowel_letter(cs[j]));
    let mut s = String::new();
    let mut i = 0;
    // Number of vowels written so far, for schwa dropping.
    let mut vowels_before = 0;
    while i < end {
        let c = cs[i];
        let rest: String = cs[i..].iter().collect();
        let starts = |p: &str| rest.starts_with(p);
        let next = at(i + 1);
        // Vowels.
        if is_vowel_letter(c) {
            let nasal_after = |k: usize| {
                matches!(at(k), Some('n' | 'm'))
                    && !vowel_at(k + 1)
                    && at(k + 1) != Some(at(k).unwrap_or(' '))
                    && at(k + 1) != Some('h')
                    && k < end
            };
            let (sound, len): (String, usize) = if starts("eau") {
                ("o".into(), 3)
            } else if (starts("aill") || starts("eill") || starts("ouill")) && i + 3 < cs.len() {
                let v = if starts("ouill") {
                    "u"
                } else if c == 'a' {
                    "a"
                } else {
                    "ɛ"
                };
                (format!("{v}j"), if starts("ouill") { 5 } else { 4 })
            } else if starts("euill") || starts("œill") {
                ("œj".into(), 5)
            } else if (starts("ail") || starts("eil")) && i + 3 >= end {
                (if c == 'a' { "aj" } else { "ɛj" }.into(), 3)
            } else if starts("euil") && i + 4 >= end {
                ("œj".into(), 4)
            } else if starts("oin") && nasal_after(i + 2) {
                ("wɛ̃".into(), 3)
            } else if (starts("ain") || starts("aim") || starts("ein") || starts("eim"))
                && nasal_after(i + 2)
            {
                ("ɛ̃".into(), 3)
            } else if starts("ien") && nasal_after(i + 2) {
                // -ient at the end of a noun or adjective is jɑ̃.
                if at(i + 3) == Some('t') && i + 4 >= cs.len() {
                    ("jɑ̃".into(), 3)
                } else {
                    ("jɛ̃".into(), 3)
                }
            } else if (starts("éen") || starts("yen")) && nasal_after(i + 2) {
                (if c == 'é' { "eɛ̃" } else { "jɛ̃" }.into(), 3)
            } else if starts("eun") && nasal_after(i + 2) {
                ("œ̃".into(), 3)
            } else if starts("au") {
                ("o".into(), 2)
            } else if starts("ai") || starts("aî") || starts("ei") {
                ("ɛ".into(), 2)
            } else if starts("ay") || starts("ey") {
                ("ɛj".into(), 2)
            } else if starts("oi") || starts("oî") {
                ("wa".into(), 2)
            } else if starts("oy") {
                ("waj".into(), 2)
            } else if starts("ou") || starts("où") || starts("oû") {
                if vowel_at(i + 2) && i + 2 < end {
                    ("w".into(), 2)
                } else {
                    ("u".into(), 2)
                }
            } else if starts("eu") || starts("œu") {
                // Open before a consonant that ends the word: heure, fleur.
                let k = i + 2;
                let open =
                    final_consonants(k) && !(at(k) == Some('s') && e.final_e && k + 1 == end);
                (if open { "œ" } else { "ø" }.into(), 2)
            } else if starts("ui") && i > 0 && !matches!(cs[i - 1], 'q' | 'g') {
                ("yi".into(), 2)
            } else if matches!(c, 'a' | 'à' | 'â' | 'e') && nasal_after(i + 1) {
                ("ɑ̃".into(), 2)
            } else if matches!(c, 'i' | 'y') && nasal_after(i + 1) {
                ("ɛ̃".into(), 2)
            } else if c == 'o' && nasal_after(i + 1) {
                ("ɔ̃".into(), 2)
            } else if c == 'u' && nasal_after(i + 1) {
                ("œ̃".into(), 2)
            } else {
                let v = match c {
                    'a' | 'à' | 'â' | 'ä' => "a".to_string(),
                    'é' => "e".into(),
                    'è' | 'ê' | 'ë' => "ɛ".into(),
                    'î' | 'ï' => "i".into(),
                    'i' if at(i + 1) == Some('l') && at(i + 2) == Some('l') && i > 0 => "ij".into(),
                    'i' | 'y' => {
                        let glide = (i + 1 < end && i > 0) || (i == 0 && c == 'y');
                        if vowel_at(i + 1) && glide {
                            "j".into()
                        } else {
                            "i".into()
                        }
                    }
                    'ô' => "o".into(),
                    'u' | 'ù' | 'û' | 'ü' => "y".into(),
                    'o' => {
                        let k = i + 1;
                        // ɔ before a consonant that ends the word (but s),
                        // a doubled letter, or two consonants that do not
                        // start a syllable together; o otherwise.
                        let by_end = final_consonants(k) && at(k) != Some('s');
                        let doubled = k + 1 < cs.len() && at(k) == at(k + 1);
                        let two_consonants = k + 1 < end
                            && !vowel_at(k)
                            && !vowel_at(k + 1)
                            && !onset_pair(cs[k], cs[k + 1])
                            && !matches!((cs[k], cs[k + 1]), ('c' | 'p' | 't' | 'g', 'h'))
                            && !matches!(cs[k], 'n' | 'm');
                        let closed = by_end || doubled || two_consonants;
                        if closed { "ɔ".into() } else { "o".into() }
                    }
                    'e' => {
                        let k = i + 1;
                        if k >= end {
                            // Before silent letters: -ez, -er, -ed are e, -et ɛ.
                            match e.silent {
                                Some('t') | Some('s') | Some('x') => "ɛ".into(),
                                _ => "e".into(),
                            }
                        } else if at(k) == Some('x')
                            || final_consonants(k)
                            || k + 1 < cs.len()
                                && !vowel_at(k)
                                && !vowel_at(k + 1)
                                && !onset_pair(cs[k], cs[k + 1])
                                && !matches!(
                                    (cs[k], cs[k + 1]),
                                    ('c' | 'p' | 't', 'h') | ('g', 'n')
                                )
                        {
                            "ɛ".into()
                        } else {
                            // A schwa, dropped between single consonants
                            // after a vowel past the first syllable.
                            let ps: Vec<char> = s.chars().collect();
                            let full = |c: char| "aeiouyɛɔøœɑ\u{303}".contains(c);
                            let single_before =
                                ps.len() >= 2 && !full(ps[ps.len() - 1]) && full(ps[ps.len() - 2]);
                            if vowels_before > 0 && single_before && vowel_at(k + 1) {
                                String::new()
                            } else {
                                "ə".into()
                            }
                        }
                    }
                    'œ' => "œ".into(),
                    _ => c.to_string(),
                };
                (v, 1)
            };
            // The ll of ill after a consonant is part of it.
            let len = if sound == "ij" { 3 } else { len };
            s.push_str(&sound);
            if !sound.is_empty() {
                vowels_before += 1;
            }
            i += len;
            continue;
        }
        // Consonants.
        let prev_vowel = i > 0 && is_vowel_letter(cs[i - 1]);
        let double = next == Some(c);
        let (sound, len): (&str, usize) = match c {
            'c' if next == Some('h') => {
                if matches!(at(i + 2), Some('r' | 'l')) {
                    ("k", 2)
                } else {
                    ("ʃ", 2)
                }
            }
            'c' if next == Some('k') => ("k", 2),
            'c' if double && is_front(at(i + 2)) => ("ks", 2),
            'c' if is_front(next) => ("s", 1),
            'ç' => ("s", 1),
            'c' | 'k' => ("k", if double { 2 } else { 1 }),
            'q' => ("k", if next == Some('u') { 2 } else { 1 }),
            'g' if next == Some('n') => ("ɲ", 2),
            'g' if next == Some('u') && is_front(at(i + 2)) => ("ɡ", 2),
            'g' if is_front(next) => {
                // ge before a, o or u: mangeons.
                if next == Some('e') && matches!(at(i + 2), Some('a' | 'o' | 'u')) {
                    ("ʒ", 2)
                } else {
                    ("ʒ", 1)
                }
            }
            'g' => ("ɡ", if double { 2 } else { 1 }),
            'j' => ("ʒ", 1),
            'h' => ("", 1),
            'p' if next == Some('h') => ("f", 2),
            // compte, sept: the p between m and t is silent.
            'p' if next == Some('t') && i > 0 && cs[i - 1] == 'm' => ("", 1),
            't' if next == Some('h') => ("t", 2),
            't' if next == Some('i')
                && at(i + 2) == Some('o')
                && at(i + 3) == Some('n')
                && !(i > 0 && matches!(cs[i - 1], 's' | 'x')) =>
            {
                ("s", 1)
            }
            's' if next == Some('h') => ("ʃ", 2),
            's' if double => ("s", 2),
            's' if next == Some('c') && is_front(at(i + 2)) => ("s", 2),
            's' if prev_vowel && vowel_at(i + 1) => ("z", 1),
            'x' if i == 0 || (i == 1 && cs[0] == 'e' && vowel_at(2)) => ("ɡz", 1),
            'x' => ("ks", 1),
            'r' => ("ʁ", if double { 2 } else { 1 }),
            'l' => ("l", if double { 2 } else { 1 }),
            'w' => ("w", 1),
            _ => {
                let s = match c {
                    'b' => "b",
                    'd' => "d",
                    'f' => "f",
                    'm' => "m",
                    'n' => "n",
                    'p' => "p",
                    's' => "s",
                    't' => "t",
                    'v' => "v",
                    'z' => "z",
                    _ => "",
                };
                (s, if double { 2 } else { 1 })
            }
        };
        s.push_str(sound);
        i += len;
    }
    let latent = e.latent.map(|l| format!("{s}{l}"));
    (s, latent)
}

/// `phonemes` with `mark` before its last full vowel.
fn stress(phonemes: &str, mark: char) -> String {
    let cs: Vec<char> = phonemes.chars().collect();
    let full = |c: char| "aeiouyɛɔøœɑ".contains(c);
    let Some(k) = cs.iter().rposition(|&c| full(c)) else {
        return phonemes.to_string();
    };
    // The y of yi is a glide: huit, nuit.
    let k = if cs[k] == 'y' && k + 1 < cs.len() && cs[k + 1] == 'i' {
        k + 1
    } else {
        k
    };
    let mut out: String = cs[..k].iter().collect();
    out.push(mark);
    out.extend(&cs[k..]);
    out
}

const UNITS: [&str; 17] = [
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze",
    "douze", "treize", "quatorze", "quinze", "seize",
];

const TENS: [&str; 7] = [
    "",
    "dix",
    "vingt",
    "trente",
    "quarante",
    "cinquante",
    "soixante",
];

/// Under a hundred as words.
fn under_hundred(n: u64) -> Vec<&'static str> {
    match n {
        0..=16 => vec![UNITS[n as usize]],
        17 => vec!["dix", "sept"],
        18..=19 => vec!["dix-", UNITS[(n - 10) as usize]],
        20..=69 => {
            let (t, u) = (n / 10, n % 10);
            match u {
                0 => vec![TENS[t as usize]],
                1 => vec![TENS[t as usize], "et", "un"],
                _ if t == 2 => vec!["vingt-", UNITS[u as usize]],
                _ => vec![TENS[t as usize], UNITS[u as usize]],
            }
        }
        70..=79 => {
            let mut v = vec!["soixante"];
            if n == 71 {
                v.push("et");
            }
            v.extend(under_hundred(n - 60));
            v
        }
        80 => vec!["quatre-", "vingts"],
        _ => {
            let mut v = vec!["quatre-", "vingt"];
            v.extend(under_hundred(n - 80));
            v
        }
    }
}

fn under_thousand(n: u64) -> Vec<&'static str> {
    let (h, rest) = (n / 100, n % 100);
    let mut v = Vec::new();
    if h > 1 {
        v.push(UNITS[h as usize]);
    }
    if h > 0 {
        v.push(if h > 1 && rest == 0 { "cents" } else { "cent" });
    }
    if rest > 0 || n == 0 {
        v.extend(under_hundred(rest));
    }
    v
}

/// A whole number as French words.
fn number_words(n: u64) -> Vec<&'static str> {
    if n == 0 {
        return vec!["zéro"];
    }
    let mut v = Vec::new();
    let (billions, millions, thousands, rest) = (
        n / 1_000_000_000,
        (n / 1_000_000) % 1000,
        (n / 1000) % 1000,
        n % 1000,
    );
    for (count, one, many) in [
        (billions, "milliard", "milliards"),
        (millions, "million", "millions"),
    ] {
        if count == 1 {
            v.extend(["un", one]);
        } else if count > 1 {
            v.extend(under_thousand(count));
            v.push(many);
        }
    }
    if thousands > 1 {
        let mut t = under_thousand(thousands);
        // Cents is cent before mille: deux cent mille.
        if t.last() == Some(&"cents") {
            t.pop();
            t.push("cent");
        }
        v.extend(t);
    }
    if thousands > 0 {
        v.push("mille");
    }
    if rest > 0 {
        v.extend(under_thousand(rest));
    }
    v
}

fn is_number_word(w: &str) -> bool {
    UNITS.contains(&w)
        || TENS.contains(&w)
        || matches!(
            w,
            "et" | "cent" | "cents" | "mille" | "vingts" | "vingt-" | "dix-" | "quatre-"
        )
}

const MONTHS: [&str; 12] = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
];

/// Abbreviations read in full: as written, with or without their stop.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("M", "monsieur"),
    ("MM", "messieurs"),
    ("Mme", "madame"),
    ("Mmes", "mesdames"),
    ("Mlle", "mademoiselle"),
    ("Dr", "docteur"),
    ("Pr", "professeur"),
    ("St", "saint"),
    ("Ste", "sainte"),
    ("etc", "etcetera"),
    ("av", "avenue"),
    ("bd", "boulevard"),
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
    let owned = |ws: Vec<&str>| ws.into_iter().map(String::from).collect::<Vec<_>>();
    let mut digits = take_digits(cs, i);
    let n: u64 = digits.parse().unwrap_or(0);
    // Times: 18h30, 18:30 and, with spaces, 18 h 30.
    let spaced =
        matches!(cs.get(*i), Some(' ' | '\u{a0}' | '\u{202f}')) && cs.get(*i + 1) == Some(&'h');
    if n < 25 && (spaced || matches!(cs.get(*i), Some('h' | ':'))) {
        let at = *i + usize::from(spaced);
        let mut j = at + 1;
        if spaced
            && matches!(cs.get(j), Some(' ' | '\u{a0}' | '\u{202f}'))
            && cs.get(j + 1).is_some_and(char::is_ascii_digit)
        {
            j += 1;
        }
        let minutes = take_digits(cs, &mut j);
        let colon = cs[at] == ':';
        if !colon || minutes.len() == 2 {
            if !colon && cs.get(at + 1).is_some_and(|c| c.is_alphabetic()) {
                // 7h is fine, but not the start of a word.
            } else {
                let mut out = feminine(owned(number_words(n)));
                out.push(if n == 1 { "heure" } else { "heures" }.into());
                if let Ok(m) = minutes.parse::<u64>()
                    && m > 0
                {
                    out.extend(feminine(owned(number_words(m))));
                }
                *i = j;
                return out;
            }
        }
    }
    // Dates: 24/12/2026.
    if cs.get(*i) == Some(&'/') {
        let mut j = *i + 1;
        let month: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
        if (1..=31).contains(&n) && (1..=12).contains(&month) {
            let mut out = if n == 1 {
                vec!["premier".to_string()]
            } else {
                owned(number_words(n))
            };
            out.push(MONTHS[month as usize - 1].into());
            if cs.get(j) == Some(&'/') && cs.get(j + 1).is_some_and(char::is_ascii_digit) {
                j += 1;
                let year: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
                out.extend(owned(number_words(year)));
            }
            *i = j;
            return out;
        }
    }
    // 1er, 1re, 2e.
    let suffix: String = cs[*i..].iter().take_while(|c| c.is_alphabetic()).collect();
    if matches!(suffix.as_str(), "er" | "re" | "ère") && n == 1 {
        *i += suffix.chars().count();
        return vec![
            if suffix == "er" {
                "premier"
            } else {
                "première"
            }
            .into(),
        ];
    }
    // Thousands written with spaces: 1 000 000.
    while matches!(cs.get(*i), Some(' ' | '\u{a0}' | '\u{202f}'))
        && cs
            .get(*i + 1..*i + 4)
            .is_some_and(|d| d.iter().all(char::is_ascii_digit))
        && !cs.get(*i + 4).is_some_and(char::is_ascii_digit)
    {
        *i += 1;
        digits.push_str(&take_digits(cs, i));
    }
    let n: u64 = digits.parse().unwrap_or(0);
    let mut decimals = None;
    if cs.get(*i) == Some(&',') && cs.get(*i + 1).is_some_and(char::is_ascii_digit) {
        *i += 1;
        decimals = Some(take_digits(cs, i));
    }
    let after_space = *i + usize::from(matches!(cs.get(*i), Some(' ' | '\u{a0}' | '\u{202f}')));
    if cs.get(after_space) == Some(&'€') {
        *i = after_space + 1;
        let mut out = owned(number_words(n));
        out.push(if n == 1 { "euro" } else { "euros" }.into());
        if let Some(c) = decimals
            .and_then(|d| d.parse::<u64>().ok())
            .filter(|&c| c > 0)
        {
            out.extend(owned(number_words(c)));
        }
        return out;
    }
    if cs.get(after_space) == Some(&'%') {
        *i = after_space + 1;
        let mut out = owned(number_words(n));
        if let Some(d) = decimals {
            out.push("virgule".into());
            out.extend(owned(number_words(d.parse().unwrap_or(0))));
        }
        out.extend(["pour".into(), "cent".into()]);
        return out;
    }
    let unit = unit_at(cs, *i);
    let mut out = owned(number_words(n));
    if let Some((_, unit)) = unit
        && decimals.is_none()
        && unit_word(unit).2
    {
        out = feminine(out);
    }
    if let Some(d) = &decimals {
        out.push("virgule".into());
        if d.starts_with('0') {
            out.extend(
                d.chars()
                    .map(|c| UNITS[c.to_digit(10).unwrap_or(0) as usize].to_string()),
            );
        } else {
            out.extend(owned(number_words(d.parse().unwrap_or(0))));
        }
    }
    if let Some((len, unit)) = unit {
        *i += len;
        let (one, many, _) = unit_word(unit);
        // Plural from two: un virgule cinq kilo, deux kilos.
        out.push(if n < 2 { one } else { many }.into());
    }
    out
}

/// The unit's word in the singular and plural, and whether it is feminine.
fn unit_word(unit: Measure) -> (&'static str, &'static str, bool) {
    match unit {
        Measure::Kilogram => ("kilo", "kilos", false),
        Measure::Gram => ("gramme", "grammes", false),
        Measure::Kilometre => ("kilomètre", "kilomètres", false),
        Measure::Metre => ("mètre", "mètres", false),
        Measure::Centimetre => ("centimètre", "centimètres", false),
        Measure::Millimetre => ("millimètre", "millimètres", false),
        Measure::Litre => ("litre", "litres", false),
        Measure::Millilitre => ("millilitre", "millilitres", false),
        Measure::Hour => ("heure", "heures", true),
        Measure::Minute => ("minute", "minutes", true),
    }
}

/// A number read before a feminine noun: une heure, vingt et une minutes.
fn feminine(mut words: Vec<String>) -> Vec<String> {
    if let Some(last) = words.last_mut()
        && last == "un"
    {
        *last = "une".into();
    }
    words
}

#[derive(Debug)]
enum Piece {
    /// Words, as written in lowercase; a word that ends in an apostrophe is
    /// elided into the next, and one followed by `-` joins it.
    Words(Vec<String>),
    Punct(String),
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
    c == '\'' || c == '’'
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
        let piece = if c.is_ascii_digit() {
            Piece::Words(read_numeric(&cs, &mut i))
        } else if is_word_char(c) {
            // A word, with its elisions and hyphens: l'eau, allez-vous.
            let mut words = Vec::new();
            loop {
                let w0 = i;
                while i < cs.len() && is_word_char(cs[i]) {
                    i += 1;
                }
                let mut w: String = cs[w0..i].iter().collect();
                let abbreviation = ABBREVIATIONS.iter().find(|(a, _)| *a == w);
                if let Some((_, full)) = abbreviation
                    && (cs.get(i) == Some(&'.') || !w.chars().all(|c| c.is_lowercase()))
                {
                    if cs.get(i) == Some(&'.')
                        && cs.get(i + 1).is_none_or(|c| c.is_whitespace())
                        && !(i + 1 >= cs.len() && *full != "etcetera")
                    {
                        i += 1;
                    }
                    words.push(full.to_string());
                    break;
                }
                w = w.to_lowercase();
                if cs.get(i).copied().is_some_and(is_apostrophe)
                    && cs.get(i + 1).copied().is_some_and(is_word_char)
                {
                    let rest: String = cs[i + 1..]
                        .iter()
                        .take_while(|&&c| is_word_char(c))
                        .collect();
                    if w == "aujourd" && rest == "hui" {
                        i += 1 + rest.chars().count();
                        words.push("aujourd'hui".into());
                        break;
                    }
                    words.push(format!("{w}'"));
                    i += 1;
                    continue;
                }
                let ends_est_ce = w == "ce"
                    && words.len() >= 2
                    && words[words.len() - 1] == "-"
                    && words[words.len() - 2] == "est";
                let joins_que = w == "parce" || ends_est_ce;
                words.push(w);
                // parce que, est-ce que: read as one.
                if joins_que {
                    let mut j = i;
                    while j < cs.len() && cs[j] == ' ' {
                        j += 1;
                    }
                    let que: String = cs[j..].iter().take(3).collect::<String>().to_lowercase();
                    if j > i && que == "que" && !cs.get(j + 3).copied().is_some_and(is_word_char) {
                        words.push("que".into());
                        i = j + 3;
                        break;
                    }
                }
                if cs.get(i) == Some(&'-') && cs.get(i + 1).copied().is_some_and(is_word_char) {
                    words.push("-".into());
                    i += 1;
                    continue;
                }
                break;
            }
            Piece::Words(words)
        } else {
            i += 1;
            match c {
                '«' => Piece::Punct("“".into()),
                '»' => Piece::Punct("”".into()),
                '-' | '\'' | '’' => Piece::Punct(String::new()),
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

/// The sound an elided word gives the next.
fn elided(word: &str) -> String {
    let w = word.trim_end_matches('\'');
    match w {
        "qu" | "jusqu" | "lorsqu" | "puisqu" | "quoiqu" | "quelqu" => {
            let (p, _) = read_word(&format!("{}e", w), false);
            p.trim_end_matches('ə').to_string()
        }
        "c" => "s".into(),
        "j" => "ʒ".into(),
        _ => {
            let (p, _) = read_word(&format!("{w}e"), false);
            p.trim_end_matches('ə').to_string()
        }
    }
}

/// French text to Kokoro's phonemes.
#[derive(Default)]
pub struct FrenchG2p {
    /// Words read as given, ahead of the rules, by their lowercase spelling.
    words: HashMap<String, String>,
}

/// A word as read, before it is joined to the next.
struct Read {
    /// The phonemes, stressed.
    phonemes: String,
    /// The phonemes before a vowel, when a consonant is added.
    before_vowel: Option<String>,
    /// Starts with a vowel sound that a liaison joins into.
    open: bool,
    /// Whether nothing joins it into the next word.
    no_liaison_after: bool,
}

impl FrenchG2p {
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
                    let text = self.phonemize(spelling.trim());
                    if text.trim().is_empty() {
                        return Err(BadPronunciation(format!(
                            "\"{spelling}\", given for \"{word}\", has no words to read"
                        ))
                        .into());
                    }
                    text.split(' ').collect()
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

    /// One word, stressed by its place.
    fn read(&self, word: &str, prev: Option<&str>, last_in_phrase: bool, follows: bool) -> Read {
        if let Some(p) = self.words.get(word) {
            return Read {
                phonemes: p.clone(),
                before_vowel: None,
                open: p.starts_with(|c: char| "aeiouyɛɔøœɑə".contains(c)),
                no_liaison_after: true,
            };
        }
        let verb = prev.is_some_and(|p| matches!(p, "ils" | "elles" | "qui"));
        let (phonemes, mut before_vowel) = read_word(word, verb);
        let t_liaison = T_LIAISON.contains(&word)
            || word.ends_with("ent") && !ENT_READ.contains(&word) && !word.ends_with("ment")
            || verb && word.ends_with("ent")
            || RESPELLED.iter().any(|(w, ..)| *w == word);
        if before_vowel.as_deref().is_some_and(|b| b.ends_with('t')) && !t_liaison {
            before_vowel = None;
        }
        let pronoun_verb = word == "sont" && verb;
        let mark = if UNSTRESSED.contains(&word) || pronoun_verb {
            last_in_phrase.then_some('ˈ')
        } else if BEFORE_A_WORD.contains(&word) && follows {
            Some('ˌ')
        } else {
            Some('ˈ')
        };
        let stressed = |p: &str| match mark {
            Some(m) => stress(p, m),
            None => p.to_string(),
        };
        let open = !ASPIRATED_H.contains(&word)
            && word.starts_with(|c: char| is_vowel_letter(c) || c == 'h');
        // No liaison after et, or after an r: part, court.
        let no_liaison_after = word == "et"
            || (phonemes.ends_with('ʁ')
                && before_vowel.as_deref().is_some_and(|b| b.ends_with('t')));
        Read {
            phonemes: stressed(&phonemes),
            before_vowel: before_vowel.map(|b| stressed(&b)),
            open,
            no_liaison_after,
        }
    }

    /// The tokens of `text` with the phonemes each is read as, as
    /// [`super::EnglishG2p::tokens`] gives them.
    pub fn tokens(&self, text: &str) -> Vec<PhonemeToken> {
        let tokens = tokenize(text);
        // Every token's words read in order; elided and hyphenated words are
        // joined into one.
        let mut groups: Vec<Vec<Vec<Read>>> = Vec::with_capacity(tokens.len());
        let mut prev_word: Option<String> = None;
        for (t, tok) in tokens.iter().enumerate() {
            let Piece::Words(ws) = &tok.piece else {
                groups.push(Vec::new());
                prev_word = None;
                continue;
            };
            let next_is_word = tokens
                .get(t + 1)
                .is_some_and(|n| matches!(n.piece, Piece::Words(_)));
            let mut out: Vec<Vec<Read>> = Vec::new();
            let mut k = 0;
            let mut glue_next = false;
            while k < ws.len() {
                let w = &ws[k];
                if w == "-" {
                    glue_next = true;
                    k += 1;
                    continue;
                }
                // Phrases read as one word.
                let joined: Vec<&str> = ws.iter().map(String::as_str).collect();
                let phrase = PHRASES
                    .iter()
                    .find(|(p, _)| joined.get(k..k + p.len()).is_some_and(|s| s == *p));
                let (read, used) = if let Some((p, phones)) = phrase {
                    let follows = k + p.len() < ws.len() || next_is_word;
                    let mark = if follows { 'ˌ' } else { 'ˈ' };
                    // The stress falls on the final ə: paʁskˌə.
                    let (head, tail) = phones.split_at(phones.len() - 'ə'.len_utf8());
                    let phonemes = format!("{head}{mark}{tail}");
                    (
                        Read {
                            phonemes,
                            before_vowel: None,
                            open: false,
                            no_liaison_after: true,
                        },
                        p.len(),
                    )
                } else if w.ends_with('\'') {
                    // Elided into the next word.
                    let prefix = elided(w);
                    let mut j = k + 1;
                    let mut prefixes = vec![prefix];
                    while j < ws.len() && ws[j].ends_with('\'') {
                        prefixes.push(elided(&ws[j]));
                        j += 1;
                    }
                    let Some(next) = ws.get(j) else {
                        k = j;
                        continue;
                    };
                    let last = j + 1 >= ws.len() && !next_is_word;
                    let follows = j + 1 < ws.len() || next_is_word;
                    let mut r = self.read(next, prev_word.as_deref(), last, follows);
                    let p: String = prefixes.concat();
                    r.phonemes = format!("{p}{}", r.phonemes);
                    r.before_vowel = r.before_vowel.map(|b| format!("{p}{b}"));
                    r.open = false;
                    prev_word = Some(next.clone());
                    (r, j + 1 - k)
                } else {
                    let after_hyphen = glue_next;
                    let last = k + 1 >= ws.len() && !next_is_word;
                    let follows = k + 1 < ws.len() || next_is_word;
                    let mut r = self.read(w, prev_word.as_deref(), last, follows);
                    // A number's words are stressed only on the last.
                    let numeric = tok.text.starts_with(|c: char| c.is_ascii_digit());
                    if numeric
                        && is_number_word(w)
                        && ws.get(k + 1).is_some_and(|n| is_number_word(n))
                    {
                        r.phonemes = r.phonemes.replace(['ˈ', 'ˌ'], "");
                        r.before_vowel = r.before_vowel.map(|b| b.replace(['ˈ', 'ˌ'], ""));
                    }
                    // A pronoun after a hyphen ends its phrase: allez-vous,
                    // est-il; but not tu.
                    if after_hyphen && w != "tu" && !r.phonemes.contains(['ˈ', 'ˌ']) {
                        r.phonemes = stress(&r.phonemes, 'ˈ');
                    }
                    prev_word = Some(w.clone());
                    (r, 1)
                };
                if glue_next {
                    out.last_mut().unwrap().push(read);
                } else {
                    out.push(vec![read]);
                }
                glue_next = false;
                k += used;
            }
            groups.push(out);
        }
        // Liaison: a word's consonant before a vowel, within a phrase.
        let first_open = |t: usize, g: usize| -> bool {
            if let Some(r) = groups[t].get(g) {
                return r[0].open;
            }
            match tokens.get(t + 1).map(|n| &n.piece) {
                Some(Piece::Words(_)) => groups[t + 1].first().is_some_and(|r| r[0].open),
                _ => false,
            }
        };
        let mut spoken: Vec<String> = Vec::with_capacity(tokens.len());
        for (t, tok) in tokens.iter().enumerate() {
            let phonemes = match &tok.piece {
                Piece::Words(_) => {
                    let mut words = Vec::new();
                    for (g, group) in groups[t].iter().enumerate() {
                        let mut s = String::new();
                        for (h, r) in group.iter().enumerate() {
                            let joins = if h + 1 < group.len() {
                                group[h + 1].open
                            } else {
                                first_open(t, g + 1)
                            };
                            match &r.before_vowel {
                                Some(b) if joins && !r.no_liaison_after => s.push_str(b),
                                _ => s.push_str(&r.phonemes),
                            }
                        }
                        words.push(s);
                    }
                    words.join(" ")
                }
                Piece::Punct(p) => p.clone(),
            };
            spoken.push(phonemes);
        }
        tokens
            .into_iter()
            .zip(spoken)
            .map(|(tok, phonemes)| PhonemeToken {
                text: tok.text,
                phonemes,
                whitespace: tok.whitespace,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
