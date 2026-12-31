//! Against Kokoro's own Portuguese pipeline on the sentences in
//! `testdata/espeak_pt.json`, which `testdata/make_pt.py` writes, and the
//! rules one at a time.
//!
//! espeak takes some open and closed `e` and `o`, and which syllables get
//! secondary stress, from its own dictionary, so the words are scored as
//! well as whole sentences.

use std::path::PathBuf;

use serde::Deserialize;

use super::PortugueseG2p;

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
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/espeak_pt.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The shares of sentences and of words read as Kokoro's pipeline reads
/// them, printing every sentence that differs when `show`. The held-out
/// sentences are only counted, so they stay unseen by the rules.
fn compare(sentences: &[Sentence], set: &str, show: bool) -> (f64, f64) {
    let g2p = PortugueseG2p::new();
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
    assert!(tuned >= 0.98, "{:.1}% of words match", tuned * 100.0);
    assert!(
        held_out >= 0.90,
        "{:.1}% of held-out words match",
        held_out * 100.0
    );
}

fn read(text: &str) -> String {
    PortugueseG2p::new().phonemize(text)
}

#[test]
fn letters_follow_the_spelling() {
    assert_eq!(read("chave"), "ʃˈavy");
    assert_eq!(read("filho"), "fˈiljʊ");
    assert_eq!(read("ninho"), "nˈiɲʊ");
    assert_eq!(read("gente"), "ʒˈAŋʧy");
    assert_eq!(read("guerra"), "ɡˈɛxæ");
    assert_eq!(read("quadro"), "kwˈadrʊ");
    assert_eq!(read("hotel"), "otˈɛʊ");
    assert_eq!(read("caça"), "kˈasæ");
    assert_eq!(read("casa"), "kˈazæ");
    assert_eq!(read("show"), "ʃˈow");
}

#[test]
fn t_and_d_before_an_i_sound_are_affricates() {
    assert_eq!(read("tia"), "ʧˈiæ");
    assert_eq!(read("dia"), "ʤˈiæ");
    assert_eq!(read("dente"), "dˈAŋʧy");
    assert_eq!(read("tarde"), "tˈaɾəʤy");
    assert_eq!(read("todo"), "tˈodʊ");
}

#[test]
fn r_is_rough_at_the_start_and_doubled() {
    assert_eq!(read("rato"), "xˈatʊ");
    assert_eq!(read("carro"), "kˈaxʊ");
    assert_eq!(read("caro"), "kˈaɾʊ");
    assert_eq!(read("porta"), "pˈɔɾətæ");
    assert_eq!(read("mar"), "mˈar");
}

#[test]
fn nasal_vowels_and_diphthongs() {
    assert_eq!(read("pão"), "pˈɐ̃ʊ̃");
    assert_eq!(read("limões"), "limˈo\u{303}js");
    assert_eq!(read("mãe"), "mˈɐ̃y");
    assert_eq!(read("tempo"), "tˈAmpʊ");
    assert_eq!(read("jardim"), "ʒaɾəʤˈiŋ");
    assert_eq!(read("falam"), "fˈalɐ̃ʊ̃");
    assert_eq!(read("homem"), "ˈomAŋ");
    assert_eq!(read("leite"), "lˈAʧy");
    assert_eq!(read("praia"), "prˈIæ");
    assert_eq!(read("sinal"), "sinˈW");
    // Kokoro reads a combining tilde.
    assert_eq!(read("um"), "u\u{303}ŋ");
}

#[test]
fn stress_follows_the_spelling() {
    assert_eq!(read("café"), "kafˈɛ");
    assert_eq!(read("música"), "mˈuzikæ");
    assert_eq!(read("cidade"), "sˌidˈaʤy");
    assert_eq!(read("comprar"), "komprˈar");
    assert_eq!(read("estacionados"), "ˌestasˌionˈadʊs");
    assert_eq!(read("policiais"), "pˌolisiˈIs");
}

#[test]
fn function_words_are_unstressed_and_reduced() {
    assert_eq!(read("o gato"), "ʊ ɡˈatʊ");
    assert_eq!(read("de casa"), "ʤy kˈazæ");
    assert_eq!(read("pão e água"), "pˈɐ̃ʊ̃ i ˈaɡwæ");
    assert_eq!(read("você pode"), "vosˌe pˈɔʤy");
}

#[test]
fn words_join_at_their_ends() {
    // A final e or o glides into a vowel; a final s is voiced before one.
    assert_eq!(read("de água"), "ʤj ˈaɡwæ");
    assert_eq!(read("cidade é"), "sˌidˈaʤj ɛ");
    assert_eq!(read("tempo está"), "tˈAmpw estˈa");
    assert_eq!(read("os amigos"), "ʊz ˌæmˈiɡʊs");
    assert_eq!(read("os carros"), "ʊs kˈaxʊs");
    // Not into a vowel written after an h.
    assert_eq!(read("que horas"), "ky ˈɔɾæs");
}

#[test]
fn numbers_are_read_as_portuguese_words() {
    let words = |t: &str| super::number_words(t.parse().unwrap()).join(" ");
    assert_eq!(words("25"), "vinte e cinco");
    assert_eq!(words("100"), "cem");
    assert_eq!(words("120"), "cento e vinte");
    assert_eq!(words("1985"), "mil novecentos e oitenta e cinco");
    assert_eq!(words("2500"), "dois mil e quinhentos");
    assert_eq!(words("2026"), "dois mil e vinte e seis");
    assert_eq!(words("1000000"), "um milhão");
    assert_eq!(read("18:30"), read("dezoito e trinta"));
    assert_eq!(
        read("24/12/2026"),
        read("vinte e quatro de dezembro de dois mil e vinte e seis")
    );
    assert_eq!(read("R$ 3,50"), read("três reais e cinquenta centavos"));
    assert_eq!(read("R$ 1.000.000"), read("um milhão de reais"));
    assert_eq!(read("1 real"), read("um real"));
    assert_eq!(read("37,5"), read("trinta e sete vírgula cinco"));
    assert_eq!(read("20%"), read("vinte por cento"));
    assert_eq!(read("1º"), read("primeiro"));
    assert_eq!(read("Sr. Silva"), read("senhor Silva"));
    assert_eq!(read("Dra. Souza"), read("doutora Souza"));
}

#[test]
fn own_words_come_first() {
    use super::super::overrides::Reading;
    let mut g2p = PortugueseG2p::new();
    g2p.add_words(&[
        ("Kjarni".into(), Reading::Phonemes("kjˈaɾni".into())),
        ("Itaú".into(), Reading::Spelling("itaú".into())),
    ])
    .unwrap();
    assert_eq!(g2p.phonemize("Kjarni"), "kjˈaɾni");
    assert_eq!(g2p.phonemize("o Itaú"), format!("ʊ {}", read("itaú")));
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
    assert_eq!(
        read("Comprou 2,5 kg de café."),
        read("Comprou 2,5 quilos de café.")
    );
    assert_eq!(
        number("2,5 kg"),
        ("dois vírgula cinco quilos".into(), "".into())
    );
    assert_eq!(number("1 kg"), ("um quilo".into(), "".into()));
    assert_eq!(number("1 h"), ("uma hora".into(), "".into()));
    assert_eq!(number("2 h"), ("duas horas".into(), "".into()));
    assert_eq!(number("22 h"), ("vinte e duas horas".into(), "".into()));
    assert_eq!(number("10 km."), ("dez quilômetros".into(), ".".into()));
    assert_eq!(
        number("45 min"),
        ("quarenta e cinco minutos".into(), "".into())
    );
}
