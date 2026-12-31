//! Against Kokoro's own French pipeline on the sentences in
//! `testdata/espeak_fr.json`, which `testdata/make_fr.py` writes, and the
//! rules one at a time.
//!
//! espeak takes some vowels, liaisons and stresses from its own dictionary,
//! so the words are scored as well as whole sentences.

use std::path::PathBuf;

use serde::Deserialize;

use super::FrenchG2p;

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
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/espeak_fr.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The shares of sentences and of words read as Kokoro's pipeline reads
/// them, printing every sentence that differs when `show`. The held-out
/// sentences are only counted, so they stay unseen by the rules.
fn compare(sentences: &[Sentence], set: &str, show: bool) -> (f64, f64) {
    let g2p = FrenchG2p::new();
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
    assert!(tuned >= 0.99, "{:.1}% of words match", tuned * 100.0);
    assert!(
        held_out >= 0.90,
        "{:.1}% of held-out words match",
        held_out * 100.0
    );
}

fn read(text: &str) -> String {
    FrenchG2p::new().phonemize(text)
}

#[test]
fn silent_endings() {
    assert_eq!(read("pomme"), "pˈɔm");
    assert_eq!(read("livres"), "lˈivʁ");
    assert_eq!(read("petit"), "pətˈi");
    assert_eq!(read("champs"), "ʃˈɑ̃");
    assert_eq!(read("parler"), "paʁlˈe");
    assert_eq!(read("mer"), "mˈɛʁ");
    assert_eq!(read("avec du lait"), "avˌɛk dy lˈɛ");
    assert_eq!(read("blanc"), "blˈɑ̃");
    // The verb ending -ent is silent, but not in adverbs and nouns.
    assert_eq!(read("ils parlent"), "il pˈaʁl");
    assert_eq!(read("rapidement"), "ʁapidmˈɑ̃");
    assert_eq!(read("souvent"), "suvˈɑ̃");
}

#[test]
fn vowels_and_nasals() {
    assert_eq!(read("château"), "ʃatˈo");
    assert_eq!(read("maison"), "mɛzˈɔ̃");
    assert_eq!(read("soir"), "swˈaʁ");
    assert_eq!(read("heure"), "ˈœʁ");
    assert_eq!(read("deux"), "dˈø");
    assert_eq!(read("nuit"), "nyˈi");
    assert_eq!(read("bien"), "bjˈɛ̃");
    assert_eq!(read("pain"), "pˈɛ̃");
    assert_eq!(read("besoin"), "bəzwˈɛ̃");
    assert_eq!(read("une"), "ˈyn");
    // Kokoro reads a combining tilde.
    assert_eq!(read("bon"), "bˈɔ\u{303}");
}

#[test]
fn consonants_follow_the_spelling() {
    assert_eq!(read("chien"), "ʃjˈɛ̃");
    assert_eq!(read("montagne"), "mɔ̃tˈaɲ");
    assert_eq!(read("guerre"), "ɡˈɛʁ");
    assert_eq!(read("leçon"), "ləsˈɔ̃");
    assert_eq!(read("rouge"), "ʁˈuʒ");
    assert_eq!(read("nation"), "nasjˈɔ̃");
    assert_eq!(read("travail"), "tʁavˈaj");
    assert_eq!(read("fille"), "fˈij");
    assert_eq!(read("ville"), "vˈil");
    assert_eq!(read("explique"), "ɛksplˈik");
}

#[test]
fn schwa_is_dropped_between_single_consonants() {
    assert_eq!(read("acheter"), "aʃtˈe");
    assert_eq!(read("demain"), "dəmˈɛ̃");
}

#[test]
fn words_join_by_elision_hyphens_and_liaison() {
    assert_eq!(read("l'eau"), "lˈo");
    assert_eq!(read("j'habite"), "ʒabˈit");
    assert_eq!(read("allez-vous"), "alˈevˈu");
    assert_eq!(read("les enfants"), "lez ɑ̃fˈɑ̃");
    assert_eq!(read("un ami"), "œ̃n amˈi");
    assert_eq!(read("c'est un"), "sɛt ˈœ̃");
    assert_eq!(read("vous avez"), "vuz avˈe");
    // Not after et, after an r, before an aspirated h, or across a comma.
    assert_eq!(read("et ici"), "e isˈi");
    assert_eq!(read("part à"), "pˈaʁ ˈa");
    assert_eq!(read("les haricots"), "le aʁikˈo");
    assert_eq!(read("les gens, ici"), "le ʒˈɑ̃, isˈi");
    assert_eq!(read("parce que"), "paʁskˈə");
}

#[test]
fn numbers_are_read_as_french_words() {
    let words = |n: u64| super::number_words(n).join(" ");
    assert_eq!(words(17), "dix sept");
    assert_eq!(words(21), "vingt et un");
    assert_eq!(words(25), "vingt- cinq");
    assert_eq!(words(71), "soixante et onze");
    assert_eq!(words(80), "quatre- vingts");
    assert_eq!(words(97), "quatre- vingt dix sept");
    assert_eq!(words(200), "deux cents");
    assert_eq!(words(1985), "mille neuf cent quatre- vingt cinq");
    assert_eq!(words(2026), "deux mille vingt- six");
    assert_eq!(words(1_000_000), "un million");
    // Stressed on the last word, with vingt's t and dix's z read inside.
    assert_eq!(read("25"), "vɛ̃t sˈɛ̃k");
    assert_eq!(read("18h30"), "diz yˈit ˈœʁ tʁˈɑ̃t");
    assert_eq!(read("1 000 000"), read("un million"));
    assert_eq!(read("3,50 €"), read("trois euros cinquante"));
    assert_eq!(read("20 %"), read("vingt pour cent"));
    assert_eq!(read("1er"), read("premier"));
    assert_eq!(read("M. Dupont"), read("monsieur Dupont"));
}

#[test]
fn own_words_come_first() {
    use super::super::overrides::Reading;
    let mut g2p = FrenchG2p::new();
    g2p.add_words(&[("Kjarni".into(), Reading::Phonemes("kjˈaʁni".into()))])
        .unwrap();
    assert_eq!(g2p.phonemize("Kjarni"), "kjˈaʁni");
}

/// The words a number and what follows it are read as, and what is left.
fn number(text: &str) -> (String, String) {
    let cs: Vec<char> = text.chars().collect();
    let mut i = 0;
    let words = super::read_numeric(&cs, &mut i).join(" ");
    (words, cs[i..].iter().collect())
}

#[test]
fn times_written_with_spaces_read_their_hours() {
    assert_eq!(read("18 h 30"), "diz yˈit ˈœʁ tʁˈɑ̃t");
    assert_eq!(
        read("Le train part à 18 h 30."),
        read("Le train part à 18h30.")
    );
    assert_eq!(number("18 h."), ("dix- huit heures".into(), ".".into()));
    assert_eq!(number("1 h 05"), ("une heure cinq".into(), "".into()));
    assert_eq!(
        number("21 h 01"),
        ("vingt et une heures une".into(), "".into())
    );
    // Not a time: a word after the number.
    assert_eq!(
        number("18 habitants"),
        ("dix- huit".into(), " habitants".into())
    );
}

#[test]
fn units_after_a_number_are_read_as_words() {
    assert_eq!(read("2,5 kg de café"), read("2,5 kilos de café"));
    assert_eq!(
        number("2,5 kg de"),
        ("deux virgule cinq kilos".into(), " de".into())
    );
    assert_eq!(number("1 kg"), ("un kilo".into(), "".into()));
    // Plural from two: un virgule cinq kilo.
    assert_eq!(number("1,5 kg"), ("un virgule cinq kilo".into(), "".into()));
    assert_eq!(number("10 km."), ("dix kilomètres".into(), ".".into()));
    assert_eq!(
        number("250 g"),
        ("deux cent cinquante grammes".into(), "".into())
    );
    assert_eq!(
        number("30\u{a0}cm"),
        ("trente centimètres".into(), "".into())
    );
    assert_eq!(number("1 min"), ("une minute".into(), "".into()));
    assert_eq!(
        number("45 min"),
        ("quarante cinq minutes".into(), "".into())
    );
    assert_eq!(number("30 h"), ("trente heures".into(), "".into()));
    // A letter after a number that is not a unit is left alone.
    assert_eq!(number("2 l'eau"), ("deux".into(), " l'eau".into()));
    assert_eq!(number("5 mais"), ("cinq".into(), " mais".into()));
}
