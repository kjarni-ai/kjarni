use std::path::PathBuf;

use super::*;
use crate::tts::g2p::tagger_file;
use kjarni_transformers::models::ModelType;
use kjarni_transformers::models::registry::get_default_cache_dir;

/// The tagger beside Kokoro's weights in the cache, or `None` with a
/// `skipping:` line.
fn tagger() -> Option<Tagger> {
    let dir = ModelType::Kokoro82M.cache_dir(&get_default_cache_dir());
    match Some(tagger_file(&dir)).filter(|p| p.exists()) {
        Some(p) => Some(Tagger::from_file(&p).unwrap()),
        None => {
            eprintln!("skipping: the English tagger is not in {}", dir.display());
            None
        }
    }
}

#[derive(serde::Deserialize)]
struct Sentence {
    text: String,
    /// Text, whitespace, tag and norm.
    tokens: Vec<(String, String, String, String)>,
}

#[derive(serde::Deserialize)]
struct Reference {
    sentences: Vec<Sentence>,
    held_out: Vec<Sentence>,
    heteronyms: Vec<Sentence>,
}

fn reference() -> Reference {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tts/g2p/testdata/spacy_tags.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// What spaCy's `hash_string` and thinc's `NumpyOps.hash` give.
#[test]
fn hashes_are_spacy_s() {
    assert_eq!(murmur64(b"Xxxxx", 1), 16072095006890171862);
    assert_eq!(murmur64(b"", 1), 14313749767032693980);
    assert_eq!(murmur64(b"a", 1), 11901859001352538922);
    assert_eq!(murmur64(b"read", 1), 11792590063656742891);
    assert_eq!(murmur64("héllo".as_bytes(), 1), 3824679941704047990);
    assert_eq!(murmur64(b"abcdefghij", 1), 17029599333975756408);
    assert_eq!(hash_key(0, 8), [0, 0, 0, 0]);
    assert_eq!(
        hash_key(1, 8),
        [1161550108, 2247783286, 1742325162, 1224191281]
    );
    assert_eq!(
        hash_key(16072095006890171862, 8),
        [4188043930, 183582274, 1987098599, 2422857060]
    );
}

#[test]
fn shapes_are_spacy_s() {
    assert_eq!(shape("I"), "X");
    assert_eq!(shape("Hello"), "Xxxxx");
    assert_eq!(shape("notes"), "xxxx");
    assert_eq!(shape("3,000"), "d,ddd");
    assert_eq!(shape("U.S.A."), "X.X.X.");
    assert_eq!(shape("n't"), "x'x");
}

/// On spaCy's own tokens, every tag is spaCy's.
#[test]
fn tags_are_spacy_s_on_its_tokens() {
    let Some(tagger) = tagger() else { return };
    let r = reference();
    let (mut same, mut all) = (0, 0);
    for s in r.sentences.iter().chain(&r.held_out).chain(&r.heteronyms) {
        let pieces: Vec<(String, Option<String>, bool)> = s
            .tokens
            .iter()
            .map(|(t, ws, _, norm)| (t.clone(), Some(norm.clone()), !ws.is_empty()))
            .collect();
        let got = tagger.tag_pieces(&pieces);
        for ((t, _, want, _), got) in s.tokens.iter().zip(got) {
            all += 1;
            if got == want {
                same += 1;
            } else {
                println!("{:?}: {t} {got} (spaCy {want})", s.text);
            }
        }
    }
    println!("{same} of {all} tags the same");
    assert_eq!(same, all);
}

/// Norms as spaCy's vocabulary gives them, and the pieces its tokenizer
/// splits contractions into.
#[test]
fn norms_and_pieces_are_spacy_s() {
    let Some(tagger) = tagger() else { return };
    assert_eq!(tagger.norm("Hello"), "hello");
    assert_eq!(tagger.norm("colour"), "color");
    assert_eq!(tagger.norm("£"), "$");
    assert_eq!(tagger.norm("—"), "-");
    let piece = |s: &str| (s.to_string(), None::<String>);
    assert_eq!(
        tagger.split("can't"),
        [
            ("ca".to_string(), Some("can".to_string())),
            ("n't".to_string(), Some("not".to_string()))
        ]
    );
    assert_eq!(tagger.split("Smith's"), [piece("Smith"), piece("'s")]);
    assert_eq!(tagger.split("read"), [piece("read")]);
    assert_eq!(
        tagger.split("brother-in-law"),
        [
            piece("brother"),
            piece("-"),
            piece("in"),
            piece("-"),
            piece("law")
        ]
    );
    assert_eq!(tagger.split("50%"), [piece("50"), piece("%")]);
    assert_eq!(tagger.split("-5"), [piece("-5")]);
}

/// On Kjarni's own tokens, which mostly are spaCy's, the tokens both have
/// are given spaCy's tags.
#[test]
fn tags_are_spacy_s_on_kjarni_s_tokens() {
    let Some(tagger) = tagger() else { return };
    let r = reference();
    let (mut shared, mut same, mut all) = (0, 0, 0);
    for s in r.sentences.iter().chain(&r.held_out).chain(&r.heteronyms) {
        let (mut tokens, spans) = crate::tts::g2p::token::tokenize_at(&s.text, &|_| false, &[]);
        tagger.tag_tokens(&mut tokens);
        let mut at = 0;
        for (text, ws, want, _) in &s.tokens {
            all += 1;
            let span = at..at + text.len();
            at += text.len() + ws.len();
            let Some(k) = spans.iter().position(|sp| *sp == span) else {
                continue;
            };
            shared += 1;
            if tokens[k].tag == *want {
                same += 1;
            } else {
                println!("{:?}: {text} {} (spaCy {want})", s.text, tokens[k].tag);
            }
        }
    }
    println!("{shared} of {all} of spaCy's tokens are Kjarni's too; {same} of those have its tag");
    // The others are pieces Kjarni keeps whole, such as "can't" and
    // "£10", each tagged as its first piece.
    assert!(shared as f64 >= 0.95 * all as f64, "{shared} of {all}");
    assert_eq!(same, shared);
}
