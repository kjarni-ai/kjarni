//! Against Kokoro's own Hindi pipeline on the sentences in
//! `testdata/espeak_hi.json`, which `testdata/make_hi.py` writes, and the
//! rules one at a time.
//!
//! espeak's stress and dropped vowels follow its own rules and dictionary,
//! so the words are scored as well as whole sentences.

use std::path::PathBuf;

use serde::Deserialize;

use super::HindiG2p;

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
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/espeak_hi.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The shares of sentences and of words read as Kokoro's pipeline reads
/// them, printing every sentence that differs when `show`. The held-out
/// sentences are only counted, so they stay unseen by the rules.
fn compare(sentences: &[Sentence], set: &str, show: bool) -> (f64, f64) {
    let g2p = HindiG2p::new();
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
    HindiG2p::new().phonemize(text)
}

#[test]
fn letters_follow_the_script() {
    assert_eq!(read("खाना"), "kʰˈaːnaː");
    assert_eq!(read("घर"), "ɡʰˈʌɾ");
    assert_eq!(read("ठीक"), "ʈʰˈiːk");
    assert_eq!(read("ज़मीन"), "zəmˈiːn");
    assert_eq!(read("सड़क"), "sˈʌr.ək");
    assert_eq!(read("ज्ञान"), "ɡjˈaːn");
    assert_eq!(read("क्षमा"), "kʃˈʌmaː");
    assert_eq!(read("ऋषि"), "ɾˈɪʂɪ");
    // A doubled stop is long.
    assert_eq!(read("बच्चे"), "bˈʌcːeː");
    assert_eq!(read("अच्छा"), "ˈʌcʰcʰaː");
    assert_eq!(read("दिल्ली"), "dˈɪlli");
    // The precomposed nukta letters read as the decomposed ones.
    assert_eq!(read("\u{095B}मीन"), read("ज\u{093C}मीन"));
}

#[test]
fn the_inherent_vowel_is_dropped_by_its_neighbours() {
    assert_eq!(read("नाम"), "nˈaːm");
    assert_eq!(read("कमल"), "kˈʌməl");
    assert_eq!(read("कमरा"), "kˈʌmɾˌaː");
    assert_eq!(read("बचपन"), "bˈʌcəpˌən");
    // Never after h.
    assert_eq!(read("रहता"), "ɾˈʌhətˌaː");
    // Kept after a cluster ending in r.
    assert_eq!(read("समुद्र"), "səmˈʊdɾə");
}

#[test]
fn nasals() {
    assert_eq!(read("ठंडा"), "ʈʰˈʌɳɖaː");
    assert_eq!(read("पंखा"), "pˈʌŋkʰaː");
    assert_eq!(read("हिंदी"), "hˈi\u{303}di");
    assert_eq!(read("माँ"), "mˈa\u{303}");
    assert_eq!(read("किताबें"), "kɪtˈaːbe\u{303}ː");
}

#[test]
fn stress_falls_on_the_heaviest_syllable() {
    assert_eq!(read("किताब"), "kɪtˈaːb");
    assert_eq!(read("बगीचे"), "bəɡˈiːceː");
    assert_eq!(read("बहुत"), "bˈʌhʊt");
    assert_eq!(read("जानकारी"), "ɟˌaːnkˈaːɾi");
    assert_eq!(read("समय"), "sˈʌmˌɛj");
    // Postpositions and है are unstressed; pronouns take secondary stress.
    assert_eq!(read("यह मेरा घर है"), "jˌəh mˌeːɾaː ɡʰˈʌɾ hɛː");
}

#[test]
fn a_danda_ends_a_sentence() {
    assert_eq!(read("नमस्ते। आप कैसे हैं?"), "nəmˈʌsteː. ˌaːp kˈɛːseː hɛ̃?");
    assert_eq!(read("नमस्ते।"), "nəmˈʌsteː");
}

#[test]
fn numbers_are_read_as_hindi_words() {
    let words = |n: u64| super::number_words(n).join(" ");
    assert_eq!(words(25), "पच्चीस");
    assert_eq!(words(99), "निन्यानवे");
    assert_eq!(words(120), "एक सौ बीस");
    assert_eq!(words(2500), "दो हज़ार पाँच सौ");
    assert_eq!(words(100_000), "एक लाख");
    assert_eq!(words(12_000_000), "एक करोड़ बीस लाख");
    assert_eq!(super::year_words(1985).join(" "), "उन्नीस सौ पचासी");
    assert_eq!(read("1,00,000"), read("एक लाख"));
    assert_eq!(read("₹50"), read("पचास रुपये"));
    assert_eq!(read("20%"), read("बीस प्रतिशत"));
    assert_eq!(read("24/12/2026"), read("चौबीस दिसंबर दो हज़ार छब्बीस"));
    assert_eq!(read("37.5"), read("सैंतीस दशमलव पाँच"));
    assert_eq!(read("डॉ. शर्मा"), read("डॉक्टर शर्मा"));
    // Devanagari digits too.
    assert_eq!(read("२५"), read("25"));
}

#[test]
fn own_words_come_first() {
    use super::super::overrides::Reading;
    let mut g2p = HindiG2p::new();
    g2p.add_words(&[("Kjarni".into(), Reading::Phonemes("kjˈaːɾni".into()))])
        .unwrap();
    assert_eq!(g2p.phonemize("Kjarni"), "kjˈaːɾni");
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
    assert_eq!(read("2.5 kg चावल"), read("2.5 किलो चावल"));
    assert_eq!(number("10 km"), ("दस किलोमीटर".into(), "".into()));
    assert_eq!(number("1 h"), ("एक घंटा".into(), "".into()));
    assert_eq!(number("2 h"), ("दो घंटे".into(), "".into()));
}

#[test]
fn a_word_in_latin_letters_is_read_in_english() {
    // Kokoro's pipeline for "मेरा laptop नया है।", with laptop read in
    // British English: espeak-ng through misaki's EspeakG2P("hi").
    let english = |w: &str| (w == "laptop").then(|| "lˈaptɒp".to_string());
    let read = |text: &str| -> String {
        HindiG2p::new()
            .tokens_with(text, Some(&english))
            .iter()
            .map(|t| format!("{}{}", t.phonemes, t.whitespace))
            .collect()
    };
    assert_eq!(read("मेरा laptop नया है।"), "mˌeːɾaː lˈaptɒp nˈʌjaː hɛː");
    // A word English has no reading for is spelled out.
    assert_eq!(read("Ok"), "ˈoː kˈeː");
}

#[test]
fn a_word_in_latin_letters_is_spelled_without_english() {
    assert_eq!(read("Ok"), "ˈoː kˈeː");
    assert_eq!(read("PC"), read("पी सी"));
}
