//! Japanese word segmentation: nagisa's segmenter (MIT), its words exactly.
//!
//! Japanese is written without spaces, so words are found by a model. This is
//! nagisa 0.3.2's word segmenter, `nagisa.wakati`: each character is read
//! with its neighbours (unigram, bigram and character-type embeddings in a
//! window of three) and with the dictionary words that start and end there,
//! a bidirectional LSTM gives each character scores for beginning, middle,
//! end or single, and a Viterbi decode over the tag transitions gives the
//! words. The text is NFKC-normalized first, as nagisa normalizes it, and the
//! features read it lowercased. nagisa's part-of-speech model is not needed
//! for the words and is not included.
//!
//! nagisa is Copyright (c) 2018 taishi-i, under the MIT licence: the
//! features, the LSTM and the decode here follow its `nagisa_utils` and
//! `np_model`, and the weights are its `nagisa_v001` model's.

use std::collections::HashMap;
use std::ops::Range;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use ndarray::{Array1, Array2};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

/// The tags a word's last character and a word of one character have; its
/// first character's is 0 and those inside it 1.
const END: usize = 2;
const SINGLE: usize = 3;
/// The Viterbi decode's start and end states.
const START_STATE: usize = 4;
const END_STATE: usize = 5;
const STATES: usize = 6;

/// The padding id of the character-type window.
const CHARTYPE_PAD: usize = 6;
/// The vocabularies' padding id for the unigram and bigram windows.
const PAD: usize = 1;

#[derive(Deserialize)]
struct Config {
    window_size: usize,
    max_word_chars: usize,
    forget_bias: f32,
    /// The vocabulary file beside the config, read when loading a folder.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    vocab_name: String,
}

#[derive(Deserialize)]
struct Vocab {
    unigrams: HashMap<String, usize>,
    bigrams: HashMap<String, usize>,
    words: HashMap<String, usize>,
}

/// One direction of the LSTM: gates packed [input, forget, output, cell].
struct Lstm {
    wx: Array2<f32>,
    wh: Array2<f32>,
    bias: Array1<f32>,
}

impl Lstm {
    /// The hidden state at each position, walking forward or backward.
    fn run(&self, inputs: &Array2<f32>, backward: bool) -> Array2<f32> {
        let steps = inputs.nrows();
        let hidden = self.wh.ncols();
        // Every step's input projection at once: x·Wxᵀ + b.
        let projected = inputs.dot(&self.wx.t()) + &self.bias;
        let mut out = Array2::<f32>::zeros((steps, hidden));
        let mut h = Array1::<f32>::zeros(hidden);
        let mut c = Array1::<f32>::zeros(hidden);
        for t in 0..steps {
            let row = if backward { steps - 1 - t } else { t };
            let gates = &projected.row(row) + &self.wh.dot(&h);
            for j in 0..hidden {
                let input = sigmoid(gates[j]);
                let forget = sigmoid(gates[hidden + j]);
                let output = sigmoid(gates[2 * hidden + j]);
                let cell = gates[3 * hidden + j].tanh();
                c[j] = forget * c[j] + input * cell;
                h[j] = output * c[j].tanh();
            }
            out.row_mut(row).assign(&h);
        }
        out
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// nagisa's word segmenter.
pub struct JapaneseSegmenter {
    unigrams: HashMap<String, usize>,
    bigrams: HashMap<String, usize>,
    words: HashMap<String, usize>,
    unigram_emb: Array2<f32>,
    bigram_emb: Array2<f32>,
    chartype_emb: Array2<f32>,
    word_emb: Array2<f32>,
    forward: Lstm,
    backward: Lstm,
    output_w: Array2<f32>,
    output_b: Array1<f32>,
    transitions: Array2<f32>,
    window: usize,
    max_word_chars: usize,
}

/// A character of the normalized text, with the bytes of the original text
/// it came from.
struct Normalized {
    c: char,
    from: Range<usize>,
}

impl JapaneseSegmenter {
    /// Loads the segmenter from its `config.json`, `model.safetensors` and
    /// the vocabulary file the config names.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_folder(dir: &Path) -> Result<Self> {
        let read =
            |name: &str| std::fs::read(dir.join(name)).with_context(|| format!("reading {name}"));
        let config: Config = serde_json::from_slice(&read("config.json")?)
            .context("parsing the Japanese segmenter's config.json")?;
        let vocab = read(&config.vocab_name)?;
        let weights = read("model.safetensors")?;
        Self::load(&config, &vocab, &weights)
    }

    /// Loads the segmenter from the contents of its `config.json`, its
    /// vocabulary file and `model.safetensors`.
    pub fn from_bytes(config: &[u8], vocab: &[u8], weights: &[u8]) -> Result<Self> {
        let config: Config = serde_json::from_slice(config)
            .context("parsing the Japanese segmenter's config.json")?;
        Self::load(&config, vocab, weights)
    }

    /// Downloads the segmenter on first use, then loads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(cache_dir: Option<PathBuf>, quiet: bool) -> Result<Self> {
        use kjarni_transformers::models::ModelType;
        use kjarni_transformers::models::registry::{
            WeightsFormat, download_model_files, get_default_cache_dir,
        };
        let model_type = ModelType::NagisaJa;
        let dir = model_type.cache_dir(&cache_dir.unwrap_or_else(get_default_cache_dir));
        download_model_files(
            &dir,
            &model_type.info().paths,
            WeightsFormat::SafeTensors,
            quiet,
        )
        .await?;
        Self::from_folder(&dir)
    }

    fn load(config: &Config, vocab: &[u8], weights: &[u8]) -> Result<Self> {
        let vocab: Vocab =
            serde_json::from_slice(vocab).context("parsing the Japanese segmenter's vocabulary")?;
        let tensors = safetensors::SafeTensors::deserialize(weights)
            .context("reading the Japanese segmenter's weights")?;
        let floats = |data: &[u8]| -> Vec<f32> {
            data.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let matrix = |name: &str| -> Result<Array2<f32>> {
            let t = tensors
                .tensor(name)
                .with_context(|| format!("no tensor {name}"))?;
            let shape = t.shape();
            if shape.len() != 2 || t.dtype() != safetensors::Dtype::F32 {
                return Err(anyhow!("{name} is not a 2-D f32 tensor"));
            }
            Ok(Array2::from_shape_vec(
                (shape[0], shape[1]),
                floats(t.data()),
            )?)
        };
        let vector = |name: &str| -> Result<Array1<f32>> {
            let t = tensors
                .tensor(name)
                .with_context(|| format!("no tensor {name}"))?;
            if t.shape().len() != 1 || t.dtype() != safetensors::Dtype::F32 {
                return Err(anyhow!("{name} is not a 1-D f32 tensor"));
            }
            Ok(Array1::from(floats(t.data())))
        };
        // DyNet's LSTM adds a constant to the forget gate's bias.
        let lstm = |prefix: &str| -> Result<Lstm> {
            let wh = matrix(&format!("{prefix}.wh"))?;
            let hidden = wh.ncols();
            let mut bias = vector(&format!("{prefix}.b"))?;
            for b in bias.slice_mut(ndarray::s![hidden..2 * hidden]) {
                *b += config.forget_bias;
            }
            Ok(Lstm {
                wx: matrix(&format!("{prefix}.wx"))?,
                wh,
                bias,
            })
        };
        let segmenter = Self {
            unigrams: vocab.unigrams,
            bigrams: vocab.bigrams,
            words: vocab.words,
            unigram_emb: matrix("unigram.weight")?,
            bigram_emb: matrix("bigram.weight")?,
            chartype_emb: matrix("chartype.weight")?,
            word_emb: matrix("word.weight")?,
            forward: lstm("lstm.forward")?,
            backward: lstm("lstm.backward")?,
            output_w: matrix("output.weight")?,
            output_b: vector("output.bias")?,
            transitions: matrix("transitions")?,
            window: config.window_size,
            max_word_chars: config.max_word_chars,
        };
        if segmenter.window.is_multiple_of(2) || segmenter.transitions.dim() != (STATES, STATES) {
            return Err(anyhow!("the Japanese segmenter's shapes are not nagisa's"));
        }
        for key in ["oov", "pad"] {
            for (name, map) in [
                ("unigrams", &segmenter.unigrams),
                ("bigrams", &segmenter.bigrams),
                ("words", &segmenter.words),
            ] {
                if !map.contains_key(key) {
                    return Err(anyhow!("the {name} vocabulary has no '{key}'"));
                }
            }
        }
        Ok(segmenter)
    }

    /// The words of `text`, as `nagisa.wakati` gives them: from the
    /// normalized text, so full-width letters and digits come out half-width
    /// and a space as an ideographic space, and trailing spaces dropped.
    pub fn words(&self, text: &str) -> Vec<String> {
        self.word_chars(text)
            .into_iter()
            .map(|w| w.into_iter().map(|(c, _)| c).collect())
            .collect()
    }

    /// [`Self::words`], each as the range of bytes of `text` it came from.
    pub fn word_spans(&self, text: &str) -> Vec<Range<usize>> {
        self.word_chars(text)
            .into_iter()
            .map(|w| w[0].1.start..w[w.len() - 1].1.end)
            .collect()
    }

    /// [`Self::words`], each as its characters with the range of bytes of
    /// `text` each came from. Characters normalized from the same written
    /// one share its range.
    pub fn word_chars(&self, text: &str) -> Vec<Vec<(char, Range<usize>)>> {
        let chars = normalize(text);
        self.word_ranges(&chars)
            .into_iter()
            .map(|r| chars[r].iter().map(|n| (n.c, n.from.clone())).collect())
            .collect()
    }

    /// The words as ranges of normalized characters.
    fn word_ranges(&self, chars: &[Normalized]) -> Vec<Range<usize>> {
        if chars.is_empty() {
            return Vec::new();
        }
        let text: String = chars.iter().map(|n| n.c).collect();
        let lower: Vec<char> = text.to_lowercase().chars().collect();
        // Lowercasing keeps one character for one here: 'İ', which it would
        // not, was replaced when normalizing.
        let lower = if lower.len() == chars.len() {
            lower
        } else {
            chars.iter().map(|n| n.c).collect()
        };
        let scores = self.scores(&lower);
        let tags = viterbi(&self.transitions, &scores);
        let mut words = Vec::new();
        let mut start = None;
        for (i, &tag) in tags.iter().enumerate() {
            match tag {
                SINGLE => {
                    if let Some(s) = start.take() {
                        words.push(s..i);
                    }
                    words.push(i..i + 1);
                }
                END => {
                    words.push(start.take().unwrap_or(i)..i + 1);
                }
                _ => {
                    start.get_or_insert(i);
                }
            }
        }
        if let Some(s) = start {
            words.push(s..chars.len());
        }
        words
    }

    /// Each character's scores for the four tags and the two Viterbi
    /// states.
    fn scores(&self, chars: &[char]) -> Array2<f32> {
        let n = chars.len();
        let id = |map: &HashMap<String, usize>, key: &str| -> usize {
            map.get(key).copied().unwrap_or(map["oov"])
        };
        let unigram: Vec<usize> = chars
            .iter()
            .map(|c| id(&self.unigrams, c.encode_utf8(&mut [0; 4])))
            .collect();
        let bigram: Vec<usize> = (0..n)
            .map(|i| {
                let key: String = if i + 1 == n {
                    format!("{}<E>", chars[i])
                } else {
                    chars[i..i + 2].iter().collect()
                };
                id(&self.bigrams, &key)
            })
            .collect();
        let chartype: Vec<usize> = chars.iter().map(|&c| chartype(c)).collect();
        let (starting, ending) = self.dictionary_words(chars);

        let du = self.unigram_emb.ncols();
        let db = self.bigram_emb.ncols();
        let dc = self.chartype_emb.ncols();
        let dw = self.word_emb.ncols();
        let w = self.window;
        let half = w / 2;
        let width = w * (du + db + dc) + 2 * dw;
        let mut inputs = Array2::<f32>::zeros((n, width));
        for t in 0..n {
            let mut row = inputs.row_mut(t);
            let mut at = 0;
            let windowed = |ids: &[usize], pad: usize, k: usize| -> usize {
                (t + k)
                    .checked_sub(half)
                    .and_then(|i| ids.get(i).copied())
                    .unwrap_or(pad)
            };
            for (ids, emb, pad, dim) in [
                (&unigram, &self.unigram_emb, PAD, du),
                (&bigram, &self.bigram_emb, PAD, db),
                (&chartype, &self.chartype_emb, CHARTYPE_PAD, dc),
            ] {
                for k in 0..w {
                    let i = windowed(ids, pad, k);
                    row.slice_mut(ndarray::s![at..at + dim]).assign(&emb.row(i));
                    at += dim;
                }
            }
            for list in [&starting[t], &ending[t]] {
                let mut sum = row.slice_mut(ndarray::s![at..at + dw]);
                for &i in list {
                    sum += &self.word_emb.row(i);
                }
                at += dw;
            }
        }

        let forward = self.forward.run(&inputs, false);
        let backward = self.backward.run(&inputs, true);
        let hidden = ndarray::concatenate(ndarray::Axis(1), &[forward.view(), backward.view()])
            .expect("both directions have a row per character");
        hidden.dot(&self.output_w.t()) + &self.output_b
    }

    /// The ids of the dictionary words that start at each character, shortest
    /// first, and of those that end at each, shortest first; the unknown
    /// word's id where none does.
    fn dictionary_words(&self, chars: &[char]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let n = chars.len();
        let oov = self.words["oov"];
        let mut starting = vec![Vec::new(); n];
        let mut ending = vec![Vec::new(); n];
        for (i, here) in starting.iter_mut().enumerate() {
            let mut sub = String::new();
            for (j, &c) in chars.iter().enumerate().skip(i).take(self.max_word_chars) {
                sub.push(c);
                if let Some(&id) = self.words.get(&sub) {
                    here.push(id);
                    ending[j].push(id);
                }
            }
        }
        for list in &mut ending {
            list.reverse();
        }
        for list in starting.iter_mut().chain(ending.iter_mut()) {
            if list.is_empty() {
                list.push(oov);
            }
        }
        (starting, ending)
    }
}

/// nagisa's character types: hiragana, katakana, kanji, Latin letter, digit,
/// other.
fn chartype(c: char) -> usize {
    match c as u32 {
        0x61..=0x7a | 0x41..=0x5a => 3,
        0x30..=0x39 => 4,
        0..0x80 => 5,
        0x3040..=0x309f => 0,
        0x30a1..=0x30fa => 1,
        0x4e00..=0x9fa5 => 2,
        _ => {
            let folded: String = std::iter::once(c).nfkc().collect();
            if folded.chars().any(|c| c.is_ascii_alphabetic()) {
                3
            } else if folded.chars().any(|c| c.is_ascii_digit()) {
                4
            } else {
                5
            }
        }
    }
}

/// The text as nagisa reads it: trailing whitespace dropped, NFKC, 'İ' as
/// 'I' and a space as an ideographic space. Each character keeps the bytes
/// of the original it came from: a character with the marks that follow it
/// is normalized on its own, and what it gives spans all of it.
fn normalize(text: &str) -> Vec<Normalized> {
    let text = text.trim_end();
    let mut out = Vec::new();
    let mut indices = text.char_indices().peekable();
    while let Some((start, c)) = indices.next() {
        let mut end = start + c.len_utf8();
        // Marks that combine with the character before them in NFKC, the
        // half-width voicing marks among them.
        while let Some(&(at, next)) = indices.peek() {
            let combines = unicode_normalization::char::canonical_combining_class(next) != 0
                || matches!(next, '\u{FF9E}' | '\u{FF9F}');
            if !combines {
                break;
            }
            end = at + next.len_utf8();
            indices.next();
        }
        for c in text[start..end].nfkc() {
            let c = match c {
                '\u{130}' => 'I',
                ' ' => '\u{3000}',
                c => c,
            };
            out.push(Normalized {
                c,
                from: start..end,
            });
        }
    }
    out
}

/// The best tag for each character: Viterbi over the transitions, in f64,
/// the first tag kept on a tie.
fn viterbi(transitions: &Array2<f32>, scores: &Array2<f32>) -> Vec<usize> {
    // The best state to come from into `to`, and its score, from `best`.
    let step = |best: &[f64; STATES], to: usize| -> (usize, f64) {
        let mut arg = (0, f64::NEG_INFINITY);
        for (from, &b) in best.iter().enumerate() {
            let v = b + transitions[[to, from]] as f64;
            if v > arg.1 {
                arg = (from, v);
            }
        }
        arg
    };
    let mut best = [-1e10f64; STATES];
    best[START_STATE] = 0.0;
    let mut back = Vec::with_capacity(scores.nrows());
    for row in scores.rows() {
        let mut next = [0f64; STATES];
        let mut from = [0usize; STATES];
        for (to, (n, f)) in next.iter_mut().zip(from.iter_mut()).enumerate() {
            let (arg, value) = step(&best, to);
            *n = value + row[to] as f64;
            *f = arg;
        }
        back.push(from);
        best = next;
    }
    let mut tag = step(&best, END_STATE).0;
    let mut tags = vec![0; back.len()];
    for (t, from) in back.iter().enumerate().rev() {
        tags[t] = tag;
        tag = from[tag];
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_types_are_nagisas() {
        let types: Vec<usize> = "あア漢aZ5!ＡＢ１①é".chars().map(chartype).collect();
        assert_eq!(types, [0, 1, 2, 3, 3, 4, 5, 3, 3, 4, 4, 5]);
    }

    #[test]
    fn normalizing_keeps_where_each_character_came_from() {
        let text = "ｶﾞＡ b  ";
        let chars = normalize(text);
        let got: String = chars.iter().map(|n| n.c).collect();
        assert_eq!(got, "ガA\u{3000}b");
        assert_eq!(&text[chars[0].from.clone()], "ｶﾞ");
        assert_eq!(&text[chars[1].from.clone()], "Ａ");
        assert_eq!(&text[chars[3].from.clone()], "b");
    }

    #[test]
    fn viterbi_follows_the_scores_and_transitions() {
        // Transitions that allow any tag after any: the best tag per
        // character wins, the first on a tie.
        let transitions = Array2::<f32>::zeros((STATES, STATES));
        let scores = ndarray::arr2(&[
            [5.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        ]);
        assert_eq!(viterbi(&transitions, &scores), [0, END, 0]);
    }
}
