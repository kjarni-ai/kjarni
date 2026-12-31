//! Hindi text to the phonemes Kokoro's Hindi voices (`hf_alpha`, `hf_beta`,
//! `hm_omega`, `hm_psi`) read.
//!
//! Kokoro's pipeline reads Hindi with espeak-ng (`hi`) and maps its symbols
//! to Kokoro's (misaki's `EspeakG2P("hi")`). These are Kjarni's own rules
//! for the same symbols.
//!
//! - **Letters:** Devanagari spells its sounds: each consonant carries the
//!   vowel `a` unless a vowel sign or the virama follows it. Stops are
//!   plain, aspirated (`kʰ`), retroflex (`ʈ`) or palatal (`c`, `ɟ`); `ड़`
//!   and `ढ़` are `r.` and `r.h`, and the nukta letters `z`, `f`, `x`, `ɣ`,
//!   `q`. A doubled stop is long (`cː`), `ज्ञ` is `ɡj` and `क्ष` `kʃ`.
//! - **The inherent vowel** is dropped at the end of a word (but after a
//!   cluster ending in r, m, y or v) and inside one where a single consonant
//!   and a full vowel follow it and a vowel and a single consonant come
//!   before, but never after `ह`: `कमरा` `kʌmɾaː`, `बचपन` `bʌcəpən`. Kept,
//!   it is `ʌ` stressed and `ə` not; with a final `य`, `ɛj`.
//! - **Nasals:** an anusvara after the inherent vowel is the nasal of the
//!   stop after it (`ŋ`, `ɲ`, `ɳ`, `n`, `m`) and otherwise nasalises the
//!   vowel (`ĩ`, `ũ`, `ẽː`, `ɛ̃`); a candrabindu nasalises it.
//! - **Stress:** on the rightmost heaviest syllable (a long vowel or a
//!   closed one) before the last, the last only when it has a long vowel
//!   and a consonant after it, and the first when all are light. A final
//!   syllable after an unstressed one, or after a stressed one closed by a
//!   dropped vowel, takes secondary stress, as does one closed by a dropped
//!   vowel right before the stress. Postpositions, `है` and the like are
//!   unstressed; pronouns and `रहा` take secondary stress.
//! - **Numbers** are read as Hindi words, with the hundred names to 99,
//!   lakh and crore, years as hundreds (`1985` "उन्नीस सौ पचासी"), dates,
//!   rupees (`₹50` "पचास रुपये"), decimals and percentages.

use std::collections::HashMap;

use super::PhonemeToken;
use super::units::{Measure, unit_at};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Consonant,
    Vowel,
}

/// A consonant letter's phonemes.
fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "k",
        'ख' => "kʰ",
        'ग' => "ɡ",
        'घ' => "ɡʰ",
        'ङ' => "ŋ",
        'च' => "c",
        'छ' => "cʰ",
        'ज' => "ɟ",
        'झ' => "ɟʰ",
        'ञ' => "ɲ",
        'ट' => "ʈ",
        'ठ' => "ʈʰ",
        'ड' => "ɖ",
        'ढ' => "ɖʰ",
        'ण' => "ɳ",
        'त' => "t",
        'थ' => "tʰ",
        'द' => "d",
        'ध' => "dʰ",
        'न' => "n",
        'प' => "p",
        'फ' => "pʰ",
        'ब' => "b",
        'भ' => "bʰ",
        'म' => "m",
        'य' => "j",
        'र' => "ɾ",
        'ल' => "l",
        'व' => "ʋ",
        'श' => "ʃ",
        'ष' => "ʂ",
        'स' => "s",
        'ह' => "h",
        // Precomposed nukta letters.
        '\u{0958}' => "q",
        '\u{0959}' => "x",
        '\u{095A}' => "ɣ",
        '\u{095B}' => "z",
        '\u{095C}' => "r.",
        '\u{095D}' => "r.h",
        '\u{095E}' => "f",
        '\u{095F}' => "j",
        _ => return None,
    })
}

/// The consonant with a nukta after it.
fn with_nukta(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "q",
        'ख' => "x",
        'ग' => "ɣ",
        'ज' => "z",
        'ड' => "r.",
        'ढ' => "r.h",
        'फ' => "f",
        _ => return None,
    })
}

/// An independent vowel's phonemes.
fn vowel_letter(c: char) -> Option<&'static str> {
    Some(match c {
        'अ' => "a",
        'आ' => "aː",
        'इ' => "ɪ",
        'ई' => "iː",
        'उ' => "ʊ",
        'ऊ' => "uː",
        'ऋ' => "ɾɪ",
        'ए' => "eː",
        'ऐ' => "ɛː",
        'ओ' => "oː",
        'औ' => "ɔː",
        'ऑ' => "ɔ",
        'ऍ' => "ɛ",
        _ => return None,
    })
}

/// A vowel sign's phonemes.
fn vowel_sign(c: char) -> Option<&'static str> {
    Some(match c {
        'ा' => "aː",
        'ि' => "ɪ",
        'ी' => "iː",
        'ु' => "ʊ",
        'ू' => "uː",
        'ृ' => "ɾɪ",
        'े' => "eː",
        'ै' => "ɛː",
        'ो' => "oː",
        'ौ' => "ɔː",
        'ॉ' => "ɔ",
        'ॅ' => "ɛ",
        _ => return None,
    })
}

const VIRAMA: char = '्';
const NUKTA: char = '़';
const ANUSVARA: char = 'ं';
const CANDRABINDU: char = 'ँ';
const VISARGA: char = 'ः';

/// One sound of a word: a consonant, a vowel (`a` is the inherent one),
/// and how a vowel is nasalised.
#[derive(Clone, Debug)]
struct Unit {
    kind: Kind,
    sound: String,
    /// For the inherent `a`: whether it is written (अ) rather than implied.
    written: bool,
    /// For a vowel: 1 anusvara, 2 candrabindu.
    nasal: u8,
    /// For a consonant: joined to the next by a virama.
    joined: bool,
}

fn units(word: &str) -> Vec<Unit> {
    let cs: Vec<char> = word.chars().collect();
    let mut out: Vec<Unit> = Vec::new();
    let mut i = 0;
    let vowel = |sound: &str, written: bool| Unit {
        kind: Kind::Vowel,
        sound: sound.to_string(),
        written,
        nasal: 0,
        joined: false,
    };
    while i < cs.len() {
        let c = cs[i];
        if let Some(mut sound) = consonant(c) {
            i += 1;
            if cs.get(i) == Some(&NUKTA) {
                sound = with_nukta(c).unwrap_or(sound);
                i += 1;
            }
            out.push(Unit {
                kind: Kind::Consonant,
                sound: sound.to_string(),
                written: true,
                nasal: 0,
                joined: false,
            });
            match cs.get(i) {
                Some(&VIRAMA) => {
                    out.last_mut().unwrap().joined = true;
                    i += 1;
                }
                Some(&s) if vowel_sign(s).is_some() => {
                    out.push(vowel(vowel_sign(s).unwrap(), true));
                    i += 1;
                }
                _ => out.push(vowel("a", false)),
            }
        } else if let Some(sound) = vowel_letter(c) {
            out.push(vowel(sound, true));
            i += 1;
        } else if c == ANUSVARA || c == CANDRABINDU {
            if let Some(v) = out.last_mut().filter(|u| u.kind == Kind::Vowel) {
                v.nasal = if c == ANUSVARA { 1 } else { 2 };
            }
            i += 1;
        } else if c == VISARGA {
            out.push(Unit {
                kind: Kind::Consonant,
                sound: "h".into(),
                written: true,
                nasal: 0,
                joined: true,
            });
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// Whether `u` is the inherent vowel.
fn inherent(u: &Unit) -> bool {
    u.kind == Kind::Vowel && u.sound == "a" && !u.written
}

/// Drops the inherent vowels that are not read, and marks with `deleted`
/// the consonants left closing a syllable.
fn drop_schwas(us: &mut Vec<Unit>) -> Vec<bool> {
    let n = us.len();
    let mut keep = vec![true; n];
    // At the end of a word, but after a cluster ending in r, m, y or v.
    if n >= 2 && inherent(&us[n - 1]) {
        let cluster = n >= 3 && us[n - 3].joined;
        let soft_end = matches!(us[n - 2].sound.as_str(), "ɾ" | "m" | "j" | "ʋ");
        if !(cluster && soft_end) {
            keep[n - 1] = false;
        }
    }
    // Inside: between a vowel and a single consonant before, and a single
    // consonant and a full vowel after; never after h.
    for k in (1..n.saturating_sub(1)).rev() {
        if !inherent(&us[k]) || !keep[k] {
            continue;
        }
        let c = &us[k - 1];
        if c.kind != Kind::Consonant || c.sound == "h" || c.sound == "r.h" {
            continue;
        }
        // An a with an anusvara or candrabindu before is closed by its
        // nasal.
        let single_before = k >= 2
            && us[k - 2].kind == Kind::Vowel
            && !(us[k - 2].sound == "a" && us[k - 2].nasal > 0);
        let next = &us[k + 1];
        let after = us.get(k + 2);
        let full_after = next.kind == Kind::Consonant
            && !next.joined
            && after.is_some_and(|v| v.kind == Kind::Vowel && !inherent(v))
            && keep.get(k + 2).copied().unwrap_or(false)
            // Or a full vowel right after: मुंबई.
            || next.kind == Kind::Vowel && !inherent(next);
        // The first syllable keeps its vowel.
        let first_syllable = us[..k - 1].iter().all(|u| u.kind == Kind::Consonant);
        if single_before && full_after && !first_syllable {
            keep[k] = false;
        }
    }
    let mut deleted = Vec::new();
    let mut out = Vec::new();
    for (k, u) in us.drain(..).enumerate() {
        if keep[k] {
            out.push(u);
            deleted.push(false);
        } else if let Some(d) = deleted.last_mut() {
            *d = true;
        }
    }
    *us = out;
    deleted
}

/// A syllable: the indices of its vowel and its coda's consonants.
struct Syllable {
    vowel: usize,
    coda: usize,
    /// The coda was left by a dropped vowel.
    coda_from_drop: bool,
}

fn syllables(us: &[Unit], dropped: &[bool]) -> Vec<Syllable> {
    let vowels: Vec<usize> = (0..us.len())
        .filter(|&k| us[k].kind == Kind::Vowel)
        .collect();
    let mut out = Vec::new();
    for (s, &v) in vowels.iter().enumerate() {
        let next = vowels.get(s + 1).copied().unwrap_or(us.len());
        let consonants = next - v - 1;
        let coda = if s + 1 == vowels.len() {
            consonants
        } else {
            consonants.saturating_sub(1)
        };
        // A nasal from an anusvara before a stop closes it too.
        let coda = coda + usize::from(us[v].nasal == 1 && us[v].sound == "a");
        let coda_from_drop = coda > 0 && dropped.get(v + 1).copied().unwrap_or(false);
        out.push(Syllable {
            vowel: v,
            coda,
            coda_from_drop,
        });
    }
    out
}

fn long(sound: &str) -> bool {
    sound.ends_with('ː')
}

/// Words with no stress.
const UNSTRESSED: &[&str] = &[
    "है",
    "हैं",
    "और",
    "में",
    "के",
    "का",
    "की",
    "को",
    "से",
    "थी",
    "था",
    "थे",
    "हो",
    "वे",
    "कि",
    "भी",
    "ही",
    "न",
    "या",
    "तो",
    "हूँ",
    "मैं",
];

/// Words with secondary stress.
const SECONDARY: &[&str] = &[
    "मेरा",
    "मेरी",
    "मेरे",
    "मुझे",
    "तुम",
    "हम",
    "यह",
    "वह",
    "आप",
    "तक",
    "रहा",
    "रहे",
    "रही",
    "उसका",
    "उसकी",
    "उसके",
    "हमारा",
    "हमारी",
    "हमारे",
    "तुम्हारा",
    "तुम्हारी",
    "तुम्हारे",
    "अपने",
    "इसका",
    "इसकी",
    "इसके",
];

/// Words read as these phonemes, ahead of the rules.
const RESPELLED: &[(&str, &str)] = &[("क्या", "kːjaː")];

#[derive(Clone, Copy, PartialEq)]
enum Stress {
    None,
    Secondary,
    Primary,
}

/// The phonemes of a word.
fn read_word(word: &str, stress: Stress) -> String {
    if let Some((_, p)) = RESPELLED.iter().find(|(w, _)| *w == word) {
        return p.to_string();
    }
    let mut us = units(word);
    // ज्ञ and क्ष.
    for k in 0..us.len().saturating_sub(1) {
        if us[k].joined {
            match (us[k].sound.as_str(), us[k + 1].sound.as_str()) {
                ("ɟ", "ɲ") => {
                    us[k].sound = "ɡ".into();
                    us[k + 1].sound = "j".into();
                }
                ("k", "ʂ") => us[k + 1].sound = "ʃ".into(),
                _ => {}
            }
        }
    }
    let dropped = drop_schwas(&mut us);
    let syls = syllables(&us, &dropped);
    if syls.is_empty() {
        return us.iter().map(|u| u.sound.as_str()).collect();
    }
    // Weights: a long vowel or a closed syllable is heavy.
    // A long vowel, a nasal vowel or a syllable closed but by a dropped
    // vowel is heavy; a candrabindu's added n makes one heavier still.
    let weight = |s: &Syllable| {
        let u = &us[s.vowel];
        let heavy = long(&u.sound) || u.nasal > 0;
        let closed = s.coda > 0 && !s.coda_from_drop;
        1 + usize::from(heavy || closed)
            + usize::from(u.nasal == 2 && matches!(u.sound.as_str(), "ʊ" | "uː"))
    };
    // The last syllable is stressed only with a long vowel and a consonant
    // after it, or a short one and two.
    let last_heavy = |s: &Syllable| {
        let u = &us[s.vowel];
        (long(&u.sound) && s.coda > 0) || s.coda >= 2
    };
    let last = syls.len() - 1;
    let primary = {
        let mut best: Option<(usize, usize)> = None;
        for (k, s) in syls.iter().enumerate() {
            let w = if k == last && last_heavy(s) {
                3
            } else {
                weight(s)
            };
            let eligible = k < last || w >= 3;
            if eligible && w >= 2 && best.is_none_or(|(_, bw)| w >= bw) {
                best = Some((k, w));
            }
        }
        best.map_or(0, |(k, _)| k)
    };
    // Final -aya is ɛj.
    let n = us.len();
    let final_ay = n >= 2 && us[n - 1].sound == "j" && inherent(&us[n - 2]) && dropped[n - 1];
    let mut secondary = vec![false; syls.len()];
    if stress != Stress::None && syls.len() > 1 {
        if primary < last {
            let s = &syls[primary];
            let between = last - primary > 1;
            let closed_by_drop = s.coda_from_drop;
            let final_is_ay = final_ay;
            if between || closed_by_drop || final_is_ay {
                secondary[last] = true;
            }
        }
        if primary > 0 {
            let before = &syls[primary - 1];
            if before.coda_from_drop && stress == Stress::Primary {
                secondary[primary - 1] = true;
            } else if primary >= 2 && weight(&syls[0]) >= 2 && stress == Stress::Primary {
                secondary[0] = true;
            }
        }
    }
    let mut out = String::new();
    let mut syl_at: HashMap<usize, usize> = HashMap::new();
    for (k, s) in syls.iter().enumerate() {
        syl_at.insert(s.vowel, k);
    }
    for (k, u) in us.iter().enumerate() {
        match u.kind {
            Kind::Consonant => {
                // A doubled stop is long: बच्चे bʌcːeː, कुत्ता kʊtːaː.
                if u.joined
                    && let Some(next) = us.get(k + 1)
                    && next.kind == Kind::Consonant
                {
                    let same = next.sound == u.sound;
                    let aspirated = next.sound == format!("{}ʰ", u.sound);
                    let stop = !matches!(
                        u.sound.as_str(),
                        "l" | "n" | "m" | "ɾ" | "s" | "ʃ" | "j" | "ʋ"
                    );
                    if stop && same {
                        // The second one is written ː.
                        continue;
                    }
                    if stop && aspirated && u.sound == "c" {
                        out.push_str("cʰ");
                        continue;
                    }
                    if stop && aspirated {
                        continue;
                    }
                }
                let doubled = k > 0
                    && us[k - 1].joined
                    && us[k - 1].kind == Kind::Consonant
                    && (us[k - 1].sound == u.sound
                        || u.sound == format!("{}ʰ", us[k - 1].sound) && us[k - 1].sound != "c")
                    && !matches!(
                        u.sound.as_str(),
                        "l" | "n" | "m" | "ɾ" | "s" | "ʃ" | "j" | "ʋ"
                    );
                out.push_str(&u.sound);
                if doubled {
                    out.push('ː');
                }
            }
            Kind::Vowel => {
                let s = syl_at.get(&k).copied().unwrap_or(0);
                let mark = match stress {
                    Stress::None => None,
                    Stress::Secondary if s == primary => Some('ˌ'),
                    Stress::Primary if s == primary => Some('ˈ'),
                    _ if secondary[s] => Some('ˌ'),
                    _ => None,
                };
                // The mark goes before the vowel: ऋ is ɾ then ɪ.
                if u.sound == "ɾɪ" {
                    out.push('ɾ');
                }
                if let Some(m) = mark {
                    out.push(m);
                }
                let stressed = mark == Some('ˈ');
                let last_vowel = s == last;
                let at_end = k + 1 == us.len();
                let next_consonant = us.get(k + 1).map(|u| u.sound.as_str());
                let mut v = match u.sound.as_str() {
                    "a" if final_ay && last_vowel => "ɛ".to_string(),
                    "a" if stressed || mark.is_some() && u.written => "ʌ".into(),
                    "a" => "ə".into(),
                    // A final ii is short.
                    "iː" if at_end => "i".into(),
                    "ɾɪ" => "ɪ".into(),
                    other => other.to_string(),
                };
                match u.nasal {
                    0 => {}
                    1 if u.sound == "a" => {
                        // The nasal of the stop after it.
                        let nasal = match next_consonant.map(|c| c.trim_end_matches('ʰ')) {
                            Some("k" | "ɡ") => "ŋ",
                            Some("c" | "ɟ") => "ɲ",
                            Some("ʈ" | "ɖ") => "ɳ",
                            Some("p" | "b") => "m",
                            _ => "n",
                        };
                        v.push_str(nasal);
                    }
                    2 if u.sound == "a" => v.push('n'),
                    _ => {
                        // A nasalised vowel: long vowels but e lose their
                        // length.
                        let base = match v.as_str() {
                            "aː" => "a".to_string(),
                            "iː" | "i" | "ɪ" => "i".into(),
                            "uː" | "ʊ" => "u".into(),
                            "oː" => "o".into(),
                            "ɛː" => "ɛ".into(),
                            "eː" => "e".into(),
                            other => other.trim_end_matches('ː').to_string(),
                        };
                        let length = if v == "eː" { "ː" } else { "" };
                        v = format!("{base}\u{303}{length}");
                        // A candrabindu before a consonant but g adds n.
                        if u.nasal == 2
                            && matches!(base.as_str(), "a" | "u")
                            && next_consonant.is_some_and(|c| c != "ɡ")
                        {
                            v.push('n');
                        }
                    }
                }
                out.push_str(&v);
            }
        }
    }
    out
}

const UNITS: [&str; 100] = [
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पाँच",
    "छह",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "सोलह",
    "सत्रह",
    "अठारह",
    "उन्नीस",
    "बीस",
    "इक्कीस",
    "बाईस",
    "तेईस",
    "चौबीस",
    "पच्चीस",
    "छब्बीस",
    "सत्ताईस",
    "अट्ठाईस",
    "उनतीस",
    "तीस",
    "इकतीस",
    "बत्तीस",
    "तैंतीस",
    "चौंतीस",
    "पैंतीस",
    "छत्तीस",
    "सैंतीस",
    "अड़तीस",
    "उनतालीस",
    "चालीस",
    "इकतालीस",
    "बयालीस",
    "तैंतालीस",
    "चवालीस",
    "पैंतालीस",
    "छियालीस",
    "सैंतालीस",
    "अड़तालीस",
    "उनचास",
    "पचास",
    "इक्यावन",
    "बावन",
    "तिरपन",
    "चौवन",
    "पचपन",
    "छप्पन",
    "सत्तावन",
    "अट्ठावन",
    "उनसठ",
    "साठ",
    "इकसठ",
    "बासठ",
    "तिरसठ",
    "चौंसठ",
    "पैंसठ",
    "छियासठ",
    "सड़सठ",
    "अड़सठ",
    "उनहत्तर",
    "सत्तर",
    "इकहत्तर",
    "बहत्तर",
    "तिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छिहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उन्यासी",
    "अस्सी",
    "इक्यासी",
    "बयासी",
    "तिरासी",
    "चौरासी",
    "पचासी",
    "छियासी",
    "सत्तासी",
    "अट्ठासी",
    "नवासी",
    "नब्बे",
    "इक्यानवे",
    "बानवे",
    "तिरानवे",
    "चौरानवे",
    "पचानवे",
    "छियानवे",
    "सत्तानवे",
    "अट्ठानवे",
    "निन्यानवे",
];

/// A whole number as Hindi words, in lakhs and crores.
fn number_words(n: u64) -> Vec<&'static str> {
    if n < 100 {
        return vec![UNITS[n as usize]];
    }
    let mut v = Vec::new();
    let mut rest = n;
    for (size, name) in [(10_000_000, "करोड़"), (100_000, "लाख"), (1000, "हज़ार")]
    {
        let count = rest / size;
        if count > 0 {
            v.extend(number_words(count));
            v.push(name);
            rest %= size;
        }
    }
    if rest >= 100 {
        v.push(UNITS[(rest / 100) as usize]);
        v.push("सौ");
        rest %= 100;
    }
    if rest > 0 {
        v.push(UNITS[rest as usize]);
    }
    v
}

/// A year: 1985 as "उन्नीस सौ पचासी".
fn year_words(n: u64) -> Vec<&'static str> {
    if (1100..2000).contains(&n) && !n.is_multiple_of(100) {
        let mut v = vec![UNITS[(n / 100) as usize], "सौ"];
        v.push(UNITS[(n % 100) as usize]);
        v
    } else {
        number_words(n)
    }
}

const MONTHS: [&str; 12] = [
    "जनवरी",
    "फ़रवरी",
    "मार्च",
    "अप्रैल",
    "मई",
    "जून",
    "जुलाई",
    "अगस्त",
    "सितंबर",
    "अक्टूबर",
    "नवंबर",
    "दिसंबर",
];

/// Abbreviations read in full, as written before their stop.
const ABBREVIATIONS: &[(&str, &str)] = &[("डॉ", "डॉक्टर"), ("श्री", "श्री")];

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || ('०'..='९').contains(&c)
}

fn digit_value(c: char) -> u32 {
    if c.is_ascii_digit() {
        c as u32 - '0' as u32
    } else {
        c as u32 - '०' as u32
    }
}

fn take_digits(cs: &[char], i: &mut usize) -> String {
    let mut s = String::new();
    while *i < cs.len() && is_digit(cs[*i]) {
        s.push(char::from_digit(digit_value(cs[*i]), 10).unwrap_or('0'));
        *i += 1;
    }
    s
}

/// A number and what it is written with, from `cs[*i]`, as words.
fn read_numeric(cs: &[char], i: &mut usize) -> Vec<String> {
    let owned = |ws: Vec<&str>| ws.into_iter().map(String::from).collect::<Vec<_>>();
    let rupee = cs.get(*i) == Some(&'₹');
    if rupee {
        *i += 1;
        while cs.get(*i) == Some(&' ') {
            *i += 1;
        }
    }
    let mut digits = take_digits(cs, i);
    // Times: 6:30.
    if !rupee && cs.get(*i) == Some(&':') {
        let mut j = *i + 1;
        let minutes = take_digits(cs, &mut j);
        if minutes.len() == 2 {
            let mut out = owned(number_words(digits.parse().unwrap_or(0)));
            out.extend(owned(number_words(minutes.parse().unwrap_or(0))));
            *i = j;
            return out;
        }
    }
    // Dates: 24/12/2026.
    if !rupee && cs.get(*i) == Some(&'/') {
        let mut j = *i + 1;
        let month: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
        let day: u64 = digits.parse().unwrap_or(0);
        if (1..=31).contains(&day) && (1..=12).contains(&month) {
            let mut out = owned(number_words(day));
            out.push(MONTHS[month as usize - 1].into());
            if cs.get(j) == Some(&'/') && cs.get(j + 1).copied().is_some_and(is_digit) {
                j += 1;
                let year: u64 = take_digits(cs, &mut j).parse().unwrap_or(0);
                out.extend(owned(year_words(year)));
            }
            *i = j;
            return out;
        }
    }
    // Groups written with commas: 1,00,000.
    while cs.get(*i) == Some(&',')
        && cs.get(*i + 1).copied().is_some_and(is_digit)
        && cs.get(*i + 2).copied().is_some_and(is_digit)
    {
        *i += 1;
        digits.push_str(&take_digits(cs, i));
    }
    let n: u64 = digits.parse().unwrap_or(0);
    let mut decimals = None;
    if cs.get(*i) == Some(&'.') && cs.get(*i + 1).copied().is_some_and(is_digit) {
        *i += 1;
        decimals = Some(take_digits(cs, i));
    }
    let mut out = if digits.len() == 4 && decimals.is_none() && !rupee {
        owned(year_words(n))
    } else {
        owned(number_words(n))
    };
    if let Some(d) = &decimals {
        out.push("दशमलव".into());
        out.extend(
            d.chars()
                .map(|c| UNITS[c.to_digit(10).unwrap_or(0) as usize].to_string()),
        );
    }
    let after = *i + usize::from(cs.get(*i) == Some(&' '));
    if cs.get(after) == Some(&'%') {
        *i = after + 1;
        out.push("प्रतिशत".into());
    } else if !rupee && let Some((len, unit)) = unit_at(cs, *i) {
        *i += len;
        let one = n == 1 && decimals.is_none();
        out.push(unit_word(unit, one).into());
    }
    if rupee {
        out.push("रुपये".into());
    }
    out
}

/// The unit's word, after one of it or after more.
fn unit_word(unit: Measure, one: bool) -> &'static str {
    match unit {
        Measure::Kilogram => "किलो",
        Measure::Gram => "ग्राम",
        Measure::Kilometre => "किलोमीटर",
        Measure::Metre => "मीटर",
        Measure::Centimetre => "सेंटीमीटर",
        Measure::Millimetre => "मिलीमीटर",
        Measure::Litre => "लीटर",
        Measure::Millilitre => "मिलीलीटर",
        Measure::Hour if one => "घंटा",
        Measure::Hour => "घंटे",
        Measure::Minute => "मिनट",
    }
}

enum Piece {
    Words(Vec<String>),
    Punct(String),
}

struct Tok {
    text: String,
    piece: Piece,
    whitespace: String,
}

fn is_word_char(c: char) -> bool {
    ('\u{0900}'..='\u{097F}').contains(&c) && !matches!(c, '।' | '॥') && !is_digit(c)
        || c.is_alphabetic()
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
        let piece = if is_digit(c) || c == '₹' && cs.get(i + 1).copied().is_some_and(is_digit) {
            Piece::Words(read_numeric(&cs, &mut i))
        } else if is_word_char(c) {
            while i < cs.len() && is_word_char(cs[i]) {
                i += 1;
            }
            let w: String = cs[start..i].iter().collect();
            if let Some((_, full)) = ABBREVIATIONS.iter().find(|(a, _)| *a == w)
                && cs.get(i) == Some(&'.')
            {
                i += 1;
                Piece::Words(vec![full.to_string()])
            } else {
                Piece::Words(vec![w])
            }
        } else {
            i += 1;
            match c {
                // The danda ends a sentence; at the end of the text it is
                // dropped, as Kokoro's pipeline does.
                '।' | '॥' => Piece::Punct(".".into()),
                '-' => Piece::Punct(String::new()),
                _ => Piece::Punct(c.to_string()),
            }
        };
        out.push(Tok {
            text: cs[start..i].iter().collect(),
            piece,
            whitespace: String::new(),
        });
    }
    // A danda that ends the text is not read.
    if let Some(last) = out.last_mut() {
        last.whitespace.clear();
        if matches!(last.text.as_str(), "।" | "॥") {
            last.piece = Piece::Punct(String::new());
        }
    }
    out
}

/// Hindi text to Kokoro's phonemes.
/// The names of the Latin letters, as Hindi writes them.
const LATIN_LETTERS: [&str; 26] = [
    "ए",
    "बी",
    "सी",
    "डी",
    "ई",
    "एफ़",
    "जी",
    "एच",
    "आई",
    "जे",
    "के",
    "एल",
    "एम",
    "एन",
    "ओ",
    "पी",
    "क्यू",
    "आर",
    "एस",
    "टी",
    "यू",
    "वी",
    "डब्ल्यू",
    "एक्स",
    "वाई",
    "ज़ेड",
];

/// A word in Latin letters, read as the names of its letters.
fn spell_latin(word: &str) -> String {
    word.chars()
        .filter(char::is_ascii_alphabetic)
        .map(|c| {
            let name = LATIN_LETTERS[(c.to_ascii_lowercase() as u8 - b'a') as usize];
            read_word(name, Stress::Primary)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Default)]
pub struct HindiG2p {
    /// Words read as given, ahead of the rules, by their spelling.
    words: HashMap<String, String>,
}

impl HindiG2p {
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
                        .map(|w| read_word(w, Stress::Primary))
                        .collect::<Vec<_>>()
                        .join(" ")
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
    /// [`super::EnglishG2p::tokens`] gives them. A word in Latin letters is
    /// spelled out letter by letter.
    pub fn tokens(&self, text: &str) -> Vec<PhonemeToken> {
        self.tokens_with(text, None)
    }

    /// [`Self::tokens`], reading a word in Latin letters with `english`, as
    /// Kokoro's pipeline reads one through British English. A word it has
    /// no reading for is spelled out.
    pub fn tokens_with(
        &self,
        text: &str,
        english: Option<&dyn Fn(&str) -> Option<String>>,
    ) -> Vec<PhonemeToken> {
        tokenize(text)
            .into_iter()
            .map(|tok| {
                let phonemes = match &tok.piece {
                    Piece::Words(ws) => ws
                        .iter()
                        .map(|w| {
                            if let Some(p) = self.words.get(&w.to_lowercase()) {
                                return p.clone();
                            }
                            if w.chars().all(|c| c.is_ascii_alphabetic()) {
                                return english
                                    .and_then(|read| read(w))
                                    .filter(|p| !p.trim().is_empty())
                                    .unwrap_or_else(|| spell_latin(w));
                            }
                            let stress = if UNSTRESSED.contains(&w.as_str()) {
                                Stress::None
                            } else if SECONDARY.contains(&w.as_str()) {
                                Stress::Secondary
                            } else {
                                Stress::Primary
                            };
                            read_word(w, stress)
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                    Piece::Punct(p) => p.clone(),
                };
                PhonemeToken {
                    text: tok.text,
                    phonemes,
                    whitespace: tok.whitespace,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
