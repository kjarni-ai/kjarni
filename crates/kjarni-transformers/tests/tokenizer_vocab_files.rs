//! Tokenizers built from vocab.json and merges.txt, or vocab.txt, give the
//! token ids transformers gives for the same files.
//!
//! The folders are the pinned ones of `tests/golden/tokenizers.json` (the older
//! tokenizer files, no tokenizer.json), from `scripts/references/bpe_wordpiece.py`.
//! The ids written in the pinned tests are from transformers 4.57's
//! `AutoTokenizer` on the same files; the sweeps read the golden files
//! (`tokenizers.json`, `spm.json` and `marian.json`).
//!
//!     cargo test -p kjarni-transformers --test tokenizer_vocab_files -- --ignored --nocapture

#[path = "../../../tests/support/golden.rs"]
mod golden;

use std::path::{Path, PathBuf};

use kjarni_transformers::tokenizer::load_tokenizer;
use serde_json::Value;

const ICELANDIC: &str = "Reykjavík er höfuðborg Íslands. Þórður og Ægir fóru á ströndina.";
const SPECIALS: &str = "a <mask> token, [MASK] token, [SEP] and </s> in text <s>";
const PAIR: (&str, &str) = ("Hvar er Reykjavík?", "Reykjavík er á Íslandi.");

/// A model's older tokenizer files, as pinned in `tests/golden/tokenizers.json`.
fn pinned(name: &str) -> PathBuf {
    let reference = golden::load("tokenizers");
    let model = &reference["models"][name];
    assert!(
        model.is_object(),
        "{name} is not in tests/golden/tokenizers.json"
    );
    golden::path(&model["dir"])
}

fn encode(dir: &Path, text: &str) -> Vec<u32> {
    let tok = load_tokenizer(dir).unwrap();
    tok.encode(text, true).unwrap().get_ids().to_vec()
}

fn encode_pair(dir: &Path, (a, b): (&str, &str)) -> Vec<u32> {
    let tok = load_tokenizer(dir).unwrap();
    tok.encode((a, b), true).unwrap().get_ids().to_vec()
}

#[test]
#[ignore = "downloads tokenizer files"]
fn icebert_from_vocab_json_and_merges() {
    let dir = pinned("icebert-ner");
    assert_eq!(
        encode(&dir, ICELANDIC),
        [
            0, 958, 304, 2277, 939, 18, 9776, 291, 18058, 2790, 283, 28904, 18, 2
        ]
    );
    assert_eq!(
        encode(&dir, SPECIALS),
        [
            0, 1687, 4, 293, 705, 307, 16, 2680, 11890, 4784, 65, 293, 705, 307, 16, 2680, 13121,
            52, 65, 1362, 225, 2, 3868, 15408, 225, 0, 2
        ]
    );
    assert_eq!(
        encode_pair(&dir, PAIR),
        [0, 26676, 304, 958, 35, 2, 2, 958, 304, 283, 1359, 18, 2]
    );
}

#[test]
#[ignore = "downloads tokenizer files"]
fn toxic_bert_from_vocab_txt_lowercases_and_strips_accents() {
    let dir = pinned("toxic-bert");
    assert_eq!(
        encode(&dir, ICELANDIC),
        [
            101, 28559, 9413, 7570, 11263, 29668, 11755, 3470, 1012, 1101, 2953, 29668, 3126,
            13958, 1097, 5856, 2099, 2005, 2226, 1037, 2358, 4948, 18979, 1012, 102
        ]
    );
    assert_eq!(
        encode(&dir, SPECIALS),
        [
            101, 1037, 1026, 7308, 1028, 19204, 1010, 103, 19204, 1010, 102, 1998, 1026, 1013,
            1055, 1028, 1999, 3793, 1026, 1055, 1028, 102
        ]
    );
    assert_eq!(
        encode_pair(&dir, PAIR),
        [
            101, 1044, 10755, 9413, 28559, 1029, 102, 28559, 9413, 1037, 2479, 2072, 1012, 102
        ]
    );
}

#[test]
#[ignore = "downloads tokenizer files"]
fn mpnet_from_vocab_txt_uses_s_tokens_and_a_double_separator() {
    let dir = pinned("mpnet");
    assert_eq!(
        encode(&dir, SPECIALS),
        [
            0, 1041, 30526, 19208, 1014, 1035, 7312, 1037, 19208, 1014, 1035, 19806, 1037, 2002, 2,
            2003, 3797, 0, 2
        ]
    );
    assert_eq!(
        encode_pair(&dir, PAIR),
        [
            0, 1048, 10759, 9417, 28563, 1033, 2, 2, 28563, 9417, 1041, 2483, 2076, 1016, 2
        ]
    );
}

#[test]
#[ignore = "downloads tokenizer files"]
fn gpt2_from_vocab_json_and_merges_adds_no_special_tokens() {
    let dir = pinned("gpt2");
    assert_eq!(
        encode(&dir, SPECIALS),
        [
            64, 1279, 27932, 29, 11241, 11, 685, 31180, 42, 60, 11241, 11, 685, 5188, 47, 60, 290,
            7359, 82, 29, 287, 2420, 1279, 82, 29
        ]
    );
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
#[ignore = "downloads the tokenizer files of 18 models"]
fn matches_transformers_on_every_reference_model() {
    let reference: Value = golden::load("tokenizers");
    let texts: Vec<&str> = reference["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let pairs: Vec<(&str, &str)> = reference["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_str().unwrap(), p[1].as_str().unwrap()))
        .collect();

    let mut failures = Vec::new();
    for (name, model) in reference["models"].as_object().unwrap() {
        // Only the files transformers saw: no tokenizer.json.
        let dir = golden::path(&model["dir"]);
        let tok = match load_tokenizer(&dir) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{name}: {e:#}"));
                continue;
            }
        };
        let mut bad = 0;
        for (i, text) in texts.iter().enumerate() {
            for (key, special) in [("single", true), ("bare", false)] {
                let got = tok.encode(*text, special).unwrap().get_ids().to_vec();
                let want = ids(&model[key][i]);
                if got != want {
                    bad += 1;
                    failures.push(format!(
                        "{name} {key} {text:?}\n   got  {got:?}\n   want {want:?}"
                    ));
                }
            }
        }
        for (i, (a, b)) in pairs.iter().enumerate() {
            let got = tok.encode((*a, *b), true).unwrap().get_ids().to_vec();
            let want = ids(&model["pairs"][i]);
            if got != want {
                bad += 1;
                failures.push(format!(
                    "{name} pair {a:?}\n   got  {got:?}\n   want {want:?}"
                ));
            }
        }
        eprintln!(
            "{name:30} {}",
            if bad == 0 {
                "ok".to_string()
            } else {
                format!("{bad} mismatches")
            }
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The tokenizer's JSON with its large parts replaced by fingerprints, as
/// `fingerprint` in `scripts/references/spm.py` writes them to the golden file:
/// a Unigram vocab by its length, a hash of its pieces, the sum of its scores
/// and every 64th entry; a BPE or WordPiece vocab and the merges by length and
/// hash; any string over 4096 characters by its hash.
fn fingerprint(value: &Value) -> Value {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    let sha = |text: &str| format!("{:x}", Sha256::digest(text.as_bytes()));
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| {
                    let out = match (k.as_str(), v) {
                        ("vocab", Value::Array(entries)) => {
                            let step = (entries.len() / 64).max(1);
                            let pieces: Vec<&str> =
                                entries.iter().map(|e| e[0].as_str().unwrap()).collect();
                            let score_sum: f64 =
                                entries.iter().map(|e| e[1].as_f64().unwrap()).sum();
                            let sample: Vec<Value> =
                                entries.iter().step_by(step).cloned().collect();
                            json!({
                                "len": entries.len(),
                                "pieces_sha256": sha(&pieces.join("\n")),
                                "score_sum": score_sum,
                                "sample": sample,
                            })
                        }
                        ("vocab", Value::Object(vocab)) => {
                            let mut entries: Vec<(&String, u64)> = vocab
                                .iter()
                                .map(|(p, i)| (p, i.as_u64().unwrap()))
                                .collect();
                            entries.sort_by_key(|&(_, i)| i);
                            let lines: Vec<String> =
                                entries.iter().map(|(p, i)| format!("{p}\t{i}")).collect();
                            json!({"len": vocab.len(), "sha256": sha(&lines.join("\n"))})
                        }
                        ("merges", Value::Array(merges)) => {
                            let lines: Vec<String> = merges
                                .iter()
                                .map(|m| match m {
                                    Value::String(s) => s.clone(),
                                    Value::Array(pair) => pair
                                        .iter()
                                        .map(|p| p.as_str().unwrap())
                                        .collect::<Vec<_>>()
                                        .join(" "),
                                    other => panic!("merge {other}"),
                                })
                                .collect();
                            json!({"len": merges.len(), "sha256": sha(&lines.join("\n"))})
                        }
                        _ => fingerprint(v),
                    };
                    (k.clone(), out)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(fingerprint).collect()),
        Value::String(s) if s.chars().count() > 4096 => json!({"sha256": sha(s)}),
        other => other.clone(),
    }
}

/// SentencePiece tokenizers against transformers 4.57's conversion of the same
/// `.model` files: the pinned folders of `tests/golden/spm.json`, used without
/// their tokenizer.json. Besides ids and offsets, the tokenizer itself must
/// equal transformers', section by section (large parts by fingerprint).
#[test]
#[ignore = "downloads the tokenizer files of 14 models"]
fn sentencepiece_matches_transformers_on_every_reference_model() {
    let reference: Value = golden::load("spm");
    let texts: Vec<&str> = reference["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let pair = (
        reference["pair"][0].as_str().unwrap(),
        reference["pair"][1].as_str().unwrap(),
    );

    let mut failures = Vec::new();
    let mut checked = 0;
    for (name, want) in reference["models"].as_object().unwrap() {
        let src = golden::path(&reference["folders"][name]);
        let dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(&src).unwrap().flatten() {
            if entry.file_name() != "tokenizer.json" && entry.path().is_file() {
                std::fs::copy(entry.path(), dir.path().join(entry.file_name())).unwrap();
            }
        }
        let loaded = load_tokenizer(dir.path());
        if want.get("error").is_some() {
            if loaded.is_ok() {
                failures.push(format!("{name}: transformers fails, Kjarni loaded it"));
            }
            continue;
        }
        let tok = match loaded {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{name}: {e:#}"));
                continue;
            }
        };
        checked += 1;

        let got = fingerprint(&serde_json::from_str(&tok.to_string(false).unwrap()).unwrap());
        for section in [
            "model",
            "normalizer",
            "pre_tokenizer",
            "post_processor",
            "decoder",
            "added_tokens",
        ] {
            if got[section] != want["backend"][section] {
                let g = got[section].to_string();
                let w = want["backend"][section].to_string();
                let at = g.chars().zip(w.chars()).take_while(|(a, b)| a == b).count();
                let around = |s: &str| {
                    s.chars()
                        .skip(at.saturating_sub(60))
                        .take(160)
                        .collect::<String>()
                };
                failures.push(format!(
                    "{name}: {section} differs at char {at}\n  kjarni: {}\n  hf:     {}",
                    around(&g),
                    around(&w)
                ));
            }
        }

        for (special, key) in [(true, "with_special"), (false, "without_special")] {
            for (i, text) in texts.iter().enumerate() {
                let enc = tok.encode_char_offsets(*text, special).unwrap();
                let ids = enc.get_ids().to_vec();
                let offsets: Vec<Vec<usize>> =
                    enc.get_offsets().iter().map(|&(a, b)| vec![a, b]).collect();
                let w = &want[key][i];
                let want_ids: Vec<u32> = serde_json::from_value(w["ids"].clone()).unwrap();
                let want_offsets: Vec<Vec<usize>> =
                    serde_json::from_value(w["offsets"].clone()).unwrap();
                if ids != want_ids {
                    failures.push(format!(
                        "{name} {key} {text:?}: ids {ids:?} want {want_ids:?}"
                    ));
                } else if offsets != want_offsets {
                    failures.push(format!(
                        "{name} {key} {text:?}: offsets {offsets:?} want {want_offsets:?}"
                    ));
                }
            }
        }
        let ids = tok.encode(pair, true).unwrap().get_ids().to_vec();
        let want_pair: Vec<u32> = serde_json::from_value(want["pair"].clone()).unwrap();
        if ids != want_pair {
            failures.push(format!("{name} pair: {ids:?} want {want_pair:?}"));
        }
    }
    eprintln!("checked {checked} SentencePiece tokenizers");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Marian folders (`source.spm`, `target.spm`, `vocab.json`) against
/// transformers' `MarianTokenizer`: the ids of each text, with an id the model
/// has no embedding for read as `<unk>` as the seq2seq encoder reads it, and
/// the decoded text of target-language ids. Golden values:
/// `tests/golden/marian.json`, from `scripts/references/marian.py`.
#[test]
#[ignore = "downloads the tokenizer files of 5 Marian models"]
fn marian_matches_transformers() {
    let reference: serde_json::Value = golden::load("marian");
    let mut failures = Vec::new();
    for (name, model) in reference["models"].as_object().unwrap() {
        let dir = golden::path(&model["dir"]);
        let tok = match kjarni_transformers::tokenizer::load_tokenizer(&dir) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{name}: {e:#}"));
                continue;
            }
        };
        let vocab: std::collections::HashMap<String, u32> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json")).unwrap())
                .unwrap();
        let size = vocab.len() as u32;
        let unk = vocab["<unk>"];
        for case in model["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let got: Vec<u32> = tok
                .encode(text, true)
                .unwrap()
                .get_ids()
                .iter()
                .map(|&id| if id >= size { unk } else { id })
                .collect();
            if got != want {
                failures.push(format!(
                    "{name}: {text:?}\n  kjarni: {got:?}\n  hf:     {want:?}"
                ));
            }
        }
        let ids: Vec<u32> = serde_json::from_value(model["decode"]["ids"].clone()).unwrap();
        let want = model["decode"]["text"].as_str().unwrap();
        let got = tok.decode(&ids, true).unwrap();
        if got != want {
            failures.push(format!(
                "{name}: decode\n  kjarni: {got:?}\n  hf:     {want:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The tokenizer.json the registry downloads for each Opus-MT pair splits text
/// in the pair's source language as `MarianTokenizer` does with the
/// Helsinki-NLP folder: pieces only the target vocabulary has are never chosen
/// (#382). Golden values: `published` in `tests/golden/marian.json`.
#[test]
#[ignore = "downloads the tokenizer.json of 8 Opus-MT models"]
fn published_opus_mt_tokenizers_match_transformers() {
    let reference: serde_json::Value = golden::load("marian");
    let mut failures = Vec::new();
    let mut checked = 0;
    for (pair, model) in reference["published"].as_object().unwrap() {
        let tok = load_tokenizer(&golden::path(&model["dir"])).unwrap();
        for case in model["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let got = tok.encode(text, true).unwrap().get_ids().to_vec();
            checked += 1;
            if got != want {
                failures.push(format!(
                    "{pair}: {text:?}\n  kjarni: {got:?}\n  hf:     {want:?}"
                ));
            }
        }
    }
    eprintln!("{checked} texts checked");
    assert!(checked > 40, "{checked}");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
