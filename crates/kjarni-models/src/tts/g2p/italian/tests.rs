//! Against Kokoro's own Italian pipeline on the sentences in
//! `testdata/espeak_it.json`, which `testdata/make_it.py` writes, and the
//! rules one at a time.
//!
//! espeak takes its open and closed `e` and `o`, and some of its `r` and
//! `z`, from its own dictionary, so whole sentences match less often than
//! in Spanish; the words are scored too.

use std::path::PathBuf;

use serde::Deserialize;

use super::ItalianG2p;

#[derive(Deserialize)]
struct Reference {
    sentences: Vec<Sentence>,
    held_out: Vec<Sentence>,
}

#[derive(Deserialize)]
struct Sentence {
    text: String,
    phonemes: String,
}

fn reference() -> Reference {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/espeak_it.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The shares of sentences and of words read as Kokoro's pipeline reads
/// them, printing every sentence that differs when `show`. The held-out
/// sentences are only counted, so they stay unseen by the rules.
fn compare(sentences: &[Sentence], set: &str, show: bool) -> (f64, f64) {
    let g2p = ItalianG2p::new();
    let (mut same, mut words, mut same_words) = (0, 0, 0);
    for s in sentences {
        let got = g2p.phonemize(&s.text);
        let want: Vec<&str> = s.phonemes.split(' ').collect();
        let mine: Vec<&str> = got.split(' ').collect();
        words += want.len();
        if mine.len() == want.len() {
            same_words += mine.iter().zip(&want).filter(|(a, b)| a == b).count();
        }
        if got == s.phonemes {
            same += 1;
        } else if show {
            println!("{:?}\n   kjarni: {got}\n   kokoro: {}", s.text, s.phonemes);
        }
    }
    let sentences_share = same as f64 / sentences.len() as f64;
    let words_share = same_words as f64 / words as f64;
    println!(
        "{set}: {same} of {} sentences ({:.1}%) and {same_words} of {words} words ({:.1}%) the same",
        sentences.len(),
        sentences_share * 100.0,
        words_share * 100.0
    );
    (sentences_share, words_share)
}

#[test]
fn sentences_match_kokoro_s_pipeline() {
    let r = reference();
    let (_, tuned) = compare(&r.sentences, "sentences", true);
    let (_, held_out) = compare(&r.held_out, "held out", false);
    assert!(tuned >= 0.96, "{:.1}% of words match", tuned * 100.0);
    assert!(
        held_out >= 0.82,
        "{:.1}% of held-out words match",
        held_out * 100.0
    );
}

fn read(text: &str) -> String {
    ItalianG2p::new().phonemize(text)
}

#[test]
fn letters_follow_the_spelling() {
    // c and g before e/i, ch and gh, and a silent i.
    assert_eq!(read("cena"), "ʧˈena");
    assert_eq!(read("chiesa"), "kjˈɛza");
    assert_eq!(read("giardino"), "ʤardˈino");
    assert_eq!(read("funghi"), "fˈuŋɡɪ");
    // gli, gn and sc.
    assert_eq!(read("famiglia"), "famˈiʎa");
    assert_eq!(read("ragno"), "rˈaɲɲo");
    assert_eq!(read("scienze"), "ʃˈɛnʦe");
    // s between vowels and before a voiced consonant; z at the start.
    assert_eq!(read("casa"), "kˈaza");
    assert_eq!(read("sbaglio"), "zbˈaʎo");
    assert_eq!(read("zucchero"), "ʣˈukːero");
    // qu, and u after g.
    assert_eq!(read("quadro"), "kwˈadro");
    assert_eq!(read("guerra"), "ɡwˈɛrɾa");
}

#[test]
fn double_consonants_are_long() {
    assert_eq!(read("gatto"), "ɡˈatːo");
    assert_eq!(read("acqua"), "ˈakːwa");
    assert_eq!(read("faccio"), "fˈaʧːo");
    assert_eq!(read("pizza"), "pˈiʦːa");
    assert_eq!(read("rossa"), "rˈoSa");
    assert_eq!(read("bello"), "bˈɛllo");
    assert_eq!(read("corre"), "kˈɔrɾe");
}

#[test]
fn stress_follows_the_spelling_and_endings() {
    // A written accent wins.
    assert_eq!(read("città"), "ʧitːˈa");
    assert_eq!(read("perché"), "perkˈe");
    // The second to last syllable, or the third for some endings.
    assert_eq!(read("bambino"), "bambˈino");
    assert_eq!(read("musica"), "mˈuzika");
    assert_eq!(read("antichissima"), "antikˈiSima");
    assert_eq!(read("vivono"), "vˈivono");
    assert_eq!(read("parlano"), "pˈarlano");
    assert_eq!(read("divano"), "divˈano");
    // Not across two vowels side by side.
    assert_eq!(read("scuola"), "skʊˈɔla");
    // Unstressed u and a final unstressed i.
    assert_eq!(read("turisti"), "tʊrˈistɪ");
}

#[test]
fn glides_before_the_stress_and_vowels_after_it() {
    assert_eq!(read("fiori"), "fjˈorɪ");
    assert_eq!(read("sedia"), "sˈɛdia");
    assert_eq!(read("stazione"), "staʦiˈone");
    assert_eq!(read("ciao"), "ʧˈao");
}

#[test]
fn function_words_have_less_stress() {
    assert_eq!(read("il libro di Marco"), "il lˈibro dɪ mˈarko");
    assert_eq!(read("la sua palla"), "la sˌʊa pˈalla");
    assert_eq!(read("Che ore sono?"), "ke ˈore sˈono?");
    assert_eq!(read("è già finito"), "e ʤˈa finˈito");
}

#[test]
fn elided_words_are_read_with_the_next() {
    assert_eq!(read("l'esame"), "lezˈame");
    assert_eq!(read("dov'è"), "dovˈɛ");
    assert_eq!(read("c'è"), "ʧe");
    assert_eq!(read("l'autobus"), "lˈaʊtobʊs");
}

/// Kjarni's own readings, not espeak's, which reads `24/12` with "barra"
/// and the stops in `1.000.000` as zeros.
#[test]
fn numbers_are_read_as_italian_words() {
    let g2p = ItalianG2p::new();
    let words = |text: &str| {
        let ps = g2p.phonemize(text);
        let spelled = |s: &str| g2p.phonemize(s);
        (ps, spelled)
    };
    let same = |text: &str, spelled: &str| {
        let (got, read_as) = words(text);
        assert_eq!(got, read_as(spelled), "{text}");
    };
    same("25", "venticinque");
    same("21", "ventuno");
    same("23", "ventitré");
    same("188", "centottantotto");
    same("1985", "mille novecento ottantacinque");
    same("2500", "duemila cinquecento");
    // The s of `sei` stays voiceless inside the number's word.
    assert_eq!(read("2026"), "dʊemˈila ventisˈɛi");
    same("1.000.000", "un milione");
    same("3.000.000 di persone", "tre milioni di persone");
    same("18:30", "diciotto e trenta");
    same("le 7:00", "le sette");
    same("24/12", "ventiquattro dicembre");
    same("1° gennaio", "primo gennaio");
    same("15 €", "quindici euro");
    same("3,50 €", "tre euro e cinquanta");
    same("1 €", "un euro");
    same("$20", "venti dollari");
    same("20%", "venti per cento");
    assert_eq!(read("37,5"), "trentasˈetːe vˈirɡola ʧˈinkwe");
    same("il Sig. Rossi", "il signor Rossi");
    same("la Dott.ssa Bianchi", "la dottoressa Bianchi");
    same("cani, gatti, ecc.", "cani, gatti, eccetera.");
}

#[test]
fn own_words_come_first() {
    use crate::tts::g2p::overrides::Reading;
    let mut g2p = ItalianG2p::new();
    g2p.add_words(&[
        ("Kjarni".into(), Reading::Phonemes("kjˈarni".into())),
        ("tavolo".into(), Reading::Spelling("tavòlo".into())),
    ])
    .unwrap();
    assert_eq!(g2p.phonemize("Kjarni e il tavolo"), "kjˈarni e il tavˈɔlo");
    assert!(
        g2p.add_words(&[("due parole".into(), Reading::Spelling("x".into()))])
            .is_err()
    );
}

/// The words a number and what follows it are read as, and what is left.
fn number(text: &str) -> (String, String) {
    let cs: Vec<char> = text.chars().collect();
    let mut i = 0;
    let words = super::read_numeric(&cs, &mut i).join(" ");
    (words, cs[i..].iter().collect())
}

#[test]
fn units_after_a_number_are_read_as_words() {
    assert_eq!(read("2,5 kg di caffè"), read("2,5 chili di caffè"));
    assert_eq!(
        number("2,5 kg"),
        ("due virgola cinque chili".into(), "".into())
    );
    assert_eq!(number("1 kg"), ("un chilo".into(), "".into()));
    assert_eq!(number("1 h"), ("una ora".into(), "".into()));
    assert_eq!(number("3 h"), ("tre ore".into(), "".into()));
    assert_eq!(number("10 km."), ("dieci chilometri".into(), ".".into()));
    assert_eq!(
        number("45 min"),
        ("quaranta|cinque minuti".into(), "".into())
    );
}
