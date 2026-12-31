//! Against Kokoro's own Spanish pipeline on the sentences in
//! `testdata/espeak_es.json`, which `testdata/make_es.py` writes, and the
//! rules one at a time.

use std::path::PathBuf;

use serde::Deserialize;

use super::SpanishG2p;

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
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/espeak_es.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The share of sentences read exactly as Kokoro's pipeline reads them,
/// and every one that is not.
fn compare(sentences: &[Sentence], set: &str) -> f64 {
    let g2p = SpanishG2p::new();
    let mut same = 0;
    for s in sentences {
        let got = g2p.phonemize(&s.text);
        if got == s.phonemes {
            same += 1;
        } else {
            println!("{:?}\n   kjarni: {got}\n   kokoro: {}", s.text, s.phonemes);
        }
    }
    let share = same as f64 / sentences.len() as f64;
    println!(
        "{set}: {same} of {} sentences the same ({:.1}%)",
        sentences.len(),
        share * 100.0
    );
    share
}

#[test]
fn sentences_match_kokoro_s_pipeline() {
    let r = reference();
    let tuned = compare(&r.sentences, "sentences");
    let held_out = compare(&r.held_out, "held out");
    assert!(tuned >= 0.97, "{:.1}% of sentences match", tuned * 100.0);
    assert!(held_out >= 0.95, "{:.1}% held out match", held_out * 100.0);
}

fn read(text: &str) -> String {
    SpanishG2p::new().phonemize(text)
}

#[test]
fn stress_follows_the_spelling() {
    // A vowel, n or s at the end: the second to last syllable; else the last.
    assert_eq!(read("casa"), "kˈasa");
    assert_eq!(read("comen"), "kˈomen");
    assert_eq!(read("papel"), "papˈel");
    // A written accent wins.
    assert_eq!(read("canción"), "kanθjˈon");
    assert_eq!(read("pájaro"), "pˈaxaɾo");
    // Secondary stress every other syllable from the first.
    assert_eq!(read("universidad"), "ˌuniβˌeɾsiðˈad");
    // Both stresses in a -mente adverb.
    assert_eq!(read("fácilmente"), "fˈaθilmˈente");
}

#[test]
fn function_words_have_less_stress() {
    assert_eq!(read("el perro de la casa"), "el pˈero ðe la kˈasa");
    assert_eq!(read("él"), "ˈel");
    assert_eq!(read("para ti"), "pˌaɾa tˈi");
}

#[test]
fn vowels_together() {
    assert_eq!(read("bueno"), "bwˈeno");
    assert_eq!(read("aire"), "ˈIɾe");
    assert_eq!(read("seis"), "sˈAs");
    assert_eq!(read("auto"), "ˈWto");
    assert_eq!(read("hoy"), "ˈoɪ");
    assert_eq!(read("muy"), "mˈuj");
    // Two of a, e, o are two syllables, and so is an accented i or u.
    assert_eq!(read("museo"), "musˈeo");
    assert_eq!(read("país"), "paˈis");
    // After r, l, ll or a consonant with r or l, the i or u stays a vowel.
    assert_eq!(read("cliente"), "kliˈɛnte");
    assert_eq!(read("ruido"), "ruˈiðo");
    assert_eq!(read("piano"), "pjˈano");
    assert_eq!(read("pingüino"), "pˌiŋɡuˈino");
}

#[test]
fn b_d_and_g_are_stops_after_a_pause_or_a_nasal() {
    assert_eq!(read("vamos"), "bˈamos");
    assert_eq!(read("la vaca"), "la βˈaka");
    assert_eq!(read("un beso"), "ˈum bˈeso");
    assert_eq!(read("dedo"), "dˈeðo");
    assert_eq!(read("el dedo"), "el ðˈeðo");
    assert_eq!(read("un gato"), "ˈuŋ ɡˈato");
    assert_eq!(read("mi gato"), "mi ɣˈato");
    assert_eq!(read("Hola, Diego."), "ˈola, djˈeɣo.");
    // A final d is ð only before a vowel.
    assert_eq!(read("ciudad nueva"), "θjuðˈad nwˈeβa");
    assert_eq!(read("la verdad"), "la βeɾðˈad");
}

#[test]
fn consonants_as_spelled() {
    assert_eq!(read("perro"), "pˈero");
    assert_eq!(read("pero"), "pˌeɾo");
    assert_eq!(read("honra"), "ˈonra");
    assert_eq!(read("llave"), "ʎˈaβe");
    assert_eq!(read("niño"), "nˈiɲo");
    assert_eq!(read("chico"), "ʧˈiko");
    assert_eq!(read("gente"), "xˈɛnte");
    assert_eq!(read("guerra"), "ɡˈera");
    assert_eq!(read("queso"), "kˈeso");
    assert_eq!(read("zapato"), "θapˈato");
    assert_eq!(read("examen"), "eksˈamen");
    assert_eq!(read("México"), "mˈɛxiko");
    assert_eq!(read("yo"), "ʝˈo");
    assert_eq!(read("hijo"), "ˈixo");
    assert_eq!(read("en Francia"), "em fɾˈanθja");
}

#[test]
fn numbers_are_read_as_cardinals() {
    assert_eq!(read("7"), "sjˈete");
    assert_eq!(read("21"), "bˌAntiˈuno");
    assert_eq!(read("42"), "kwaɾˌɛntaiðˈos");
    assert_eq!(read("100"), "θjˈen");
    assert_eq!(read("1985"), "mˈil nˌoβeθjˈɛntos oʧˌɛntaiθˈinko");
    assert_eq!(read("1.500"), "mˈil kinjˈɛntos");
    assert_eq!(read("3,5"), "tɾˈes kˈoma θˈinko");
    assert_eq!(read("20%"), "bˈAnte poɾ θjˈɛnto");
}

#[test]
fn times_dates_amounts_and_abbreviations_are_read_as_words() {
    let g2p = SpanishG2p::new();
    let same = |written: &str, said: &str| {
        assert_eq!(g2p.phonemize(written), g2p.phonemize(said), "{written}");
    };
    same("a las 3:30", "a las tres y media");
    same("a las 9:15", "a las nueve y cuarto");
    same("a las 10:05", "a las diez y cinco");
    same("a las 8:00", "a las ocho");
    same(
        "el 24/12/2026",
        "el veinticuatro de diciembre de dos mil veintiséis",
    );
    same("el 2/5", "el dos de mayo");
    same("cuesta 15 €", "cuesta quince euros");
    same("cuesta 15€", "cuesta quince euros");
    same("cuesta €1", "cuesta un euro");
    // 21 as numbers are said, `veinti` and `ún`.
    assert_eq!(g2p.phonemize("cuesta 21 €"), "kwˈesta βˌAntiˈun ˈeʊɾos");
    same("cuesta 3,50 €", "cuesta tres euros con cincuenta");
    same("cuesta $20", "cuesta veinte dólares");
    same(
        "El Sr. García y la Dra. López.",
        "El señor García y la doctora López.",
    );
    same("Viven en EE. UU.", "Viven en Estados Unidos");
    same("pan, leche, etc.", "pan, leche, etcétera.");
}

#[test]
fn punctuation_is_kept_and_quotes_curl() {
    assert_eq!(read("¿Qué?"), "¿kˈe?");
    assert_eq!(read("«ven»"), "“bˈen”");
    assert_eq!(read("Hola...  ¡adiós!"), "ˈola... ¡aðjˈos!");
}

#[test]
fn added_words_come_before_the_rules() {
    use crate::tts::g2p::overrides::Reading;
    let mut g2p = SpanishG2p::new();
    g2p.add_words(&[
        ("Kjarni".into(), Reading::Phonemes("kjˈaɾni".into())),
        ("wifi".into(), Reading::Spelling("guaifai".into())),
    ])
    .unwrap();
    assert_eq!(g2p.phonemize("Kjarni y wifi"), "kjˈaɾni i ɣwˈIfI");
    assert!(
        g2p.add_words(&[("x".into(), Reading::Phonemes("ʏ".into()))])
            .is_err()
    );
}

/// The words a number and what follows it are read as, and what is left.
fn number(text: &str) -> (String, String) {
    let cs: Vec<char> = text.chars().collect();
    let mut i = 0;
    let words = super::read_numeric(&cs, &mut i)
        .iter()
        .map(|w| w.concat())
        .collect::<Vec<_>>()
        .join(" ");
    (words, cs[i..].iter().collect())
}

#[test]
fn units_after_a_number_are_read_as_words() {
    assert_eq!(read("2,5 kg de café"), read("2,5 kilos de café"));
    assert_eq!(number("2,5 kg"), ("dos coma cinco kilos".into(), "".into()));
    assert_eq!(number("1 kg"), ("un kilo".into(), "".into()));
    assert_eq!(number("21 kg"), ("veintiún kilos".into(), "".into()));
    assert_eq!(number("1 h"), ("una hora".into(), "".into()));
    assert_eq!(number("21 h"), ("veintiuna horas".into(), "".into()));
    assert_eq!(number("10 km."), ("diez kilómetros".into(), ".".into()));
    assert_eq!(number("1 min"), ("un minuto".into(), "".into()));
    assert_eq!(
        number("1.000.000 km"),
        ("un millón de kilómetros".into(), "".into())
    );
}
