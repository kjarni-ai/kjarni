//! spaCy's small English part-of-speech tagger (`en_core_web_sm` 3.8, MIT),
//! the one misaki reads heteronyms by: "read" as a present or past verb,
//! "close" as a verb or an adjective, "bass" as the fish or the guitar.
//!
//! Each token is six features: its norm, first letter, last three letters,
//! shape, whether a space follows and whether it is a space. Each feature is
//! hashed into a table of vectors and the six are joined and reduced by a
//! maxout layer. Four windowed maxout layers, each seeing a token and its
//! neighbours, are added on, and a softmax over the 50 Penn Treebank tags
//! gives each token its tag. `testdata/make_tagger.py` writes the weights
//! and tables as one safetensors file.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use safetensors::SafeTensors;

use super::token::Token;

const WIDTH: usize = 96;
const PIECES: usize = 3;

/// A table of vectors a feature's hash picks four rows of.
struct HashEmbed {
    rows: usize,
    seed: u32,
    vectors: Vec<f32>,
}

/// `out` maxout units of `PIECES` linear pieces each, followed by a layer
/// norm.
struct Maxout {
    inputs: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
    gain: Vec<f32>,
    shift: Vec<f32>,
}

impl Maxout {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; WIDTH];
        for (o, out) in y.iter_mut().enumerate() {
            let mut best = f32::NEG_INFINITY;
            for p in 0..PIECES {
                let row = &self.weight[(o * PIECES + p) * self.inputs..][..self.inputs];
                let v =
                    row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + self.bias[o * PIECES + p];
                best = best.max(v);
            }
            *out = best;
        }
        let mean = y.iter().sum::<f32>() / WIDTH as f32;
        let var = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / WIDTH as f32 + 1e-8;
        let scale = var.sqrt().recip();
        for (k, v) in y.iter_mut().enumerate() {
            *v = (*v - mean) * scale * self.gain[k] + self.shift[k];
        }
        y
    }
}

/// spaCy's tagger, with the tables it reads its features through.
pub struct Tagger {
    embeds: Vec<HashEmbed>,
    /// The first reduces the joined features; the others are the encoder's.
    layers: Vec<Maxout>,
    softmax_weight: Vec<f32>,
    softmax_bias: Vec<f32>,
    tags: Vec<String>,
    /// Zero rows the encoder adds before and after a sentence.
    padding: usize,
    /// Norms by the hash of the word as written: British spellings and
    /// such.
    norms: HashMap<u64, String>,
    /// Norms of symbols: currency signs as `$`, dashes and quotes.
    base_norms: HashMap<String, String>,
    /// The tokenizer's exceptions: a word split into pieces, each with its
    /// norm (empty for none).
    exceptions: HashMap<String, Vec<(String, String)>>,
    /// Strings spaCy gives a fixed id rather than a hash.
    symbols: HashMap<String, u64>,
}

fn floats(st: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = st
        .tensor(name)
        .with_context(|| format!("the tagger has no {name}"))?;
    if t.shape() != shape {
        bail!("the tagger's {name} is {:?}, not {shape:?}", t.shape());
    }
    if t.dtype() != safetensors::Dtype::F32 {
        bail!("the tagger's {name} is not f32");
    }
    Ok(t.data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

impl Tagger {
    /// From the bytes of `tagger_en.safetensors`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes)?;
        let meta = meta
            .metadata()
            .as_ref()
            .ok_or_else(|| anyhow!("the tagger file has no metadata"))?;
        let field = |k: &str| {
            meta.get(k)
                .ok_or_else(|| anyhow!("the tagger file's metadata has no {k}"))
        };
        let tags: Vec<String> = serde_json::from_str(field("tags")?)?;
        let norms: HashMap<String, String> = serde_json::from_str(field("norms")?)?;
        let norms = norms
            .into_iter()
            .map(|(k, v)| Ok((k.parse::<u64>()?, v)))
            .collect::<Result<_>>()?;
        let exceptions: HashMap<String, Vec<(String, String)>> =
            serde_json::from_str(field("exceptions")?)?;
        let base_norms: HashMap<String, String> = serde_json::from_str(field("base_norms")?)?;
        let symbols: HashMap<String, u64> = serde_json::from_str(field("symbols")?)?;
        let padding: usize = field("padding")?.parse()?;

        let st = SafeTensors::deserialize(bytes)?;
        let mut embeds = Vec::new();
        for k in 0..6 {
            let name = format!("embed.{k}");
            let rows = st
                .tensor(&name)
                .with_context(|| format!("the tagger has no {name}"))?
                .shape()[0];
            let seed = st.tensor(&format!("{name}.seed"))?.data();
            embeds.push(HashEmbed {
                rows,
                seed: u32::from_le_bytes([seed[0], seed[1], seed[2], seed[3]]),
                vectors: floats(&st, &name, &[rows, WIDTH])?,
            });
        }
        let mut layers = Vec::new();
        for k in 0..5 {
            let inputs = if k == 0 { 6 * WIDTH } else { 3 * WIDTH };
            layers.push(Maxout {
                inputs,
                weight: floats(&st, &format!("maxout.{k}.weight"), &[WIDTH, PIECES, inputs])?,
                bias: floats(&st, &format!("maxout.{k}.bias"), &[WIDTH, PIECES])?,
                gain: floats(&st, &format!("norm.{k}.weight"), &[WIDTH])?,
                shift: floats(&st, &format!("norm.{k}.bias"), &[WIDTH])?,
            });
        }
        Ok(Self {
            embeds,
            layers,
            softmax_weight: floats(&st, "softmax.weight", &[tags.len(), WIDTH])?,
            softmax_bias: floats(&st, "softmax.bias", &[tags.len()])?,
            tags,
            padding,
            norms,
            base_norms,
            exceptions,
            symbols,
        })
    }

    /// From `tagger_en.safetensors`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// spaCy's id for a string: a fixed one for its symbols, otherwise the
    /// string's hash.
    fn id(&self, s: &str) -> u64 {
        match self.symbols.get(s) {
            Some(&id) => id,
            None => murmur64(s.as_bytes(), 1),
        }
    }

    fn norm(&self, text: &str) -> String {
        self.norms
            .get(&murmur64(text.as_bytes(), 1))
            .or_else(|| self.base_norms.get(text))
            .cloned()
            .unwrap_or_else(|| text.to_lowercase())
    }

    /// The tags of a sentence's pieces: each its text, its norm if the
    /// tokenizer gives it one, and whether a space follows.
    fn tag_pieces(&self, pieces: &[(String, Option<String>, bool)]) -> Vec<&str> {
        let n = pieces.len();
        if n == 0 {
            return Vec::new();
        }
        let pad = self.padding;
        let mut x = vec![vec![0.0f32; WIDTH]; n + 2 * pad];
        for (i, (text, norm, space)) in pieces.iter().enumerate() {
            let chars: Vec<char> = text.chars().collect();
            let norm = match norm {
                Some(n) if !n.is_empty() => n.clone(),
                _ => self.norm(text),
            };
            let prefix: String = chars.iter().take(1).collect();
            let suffix: String = chars[chars.len().saturating_sub(3)..].iter().collect();
            let features = [
                self.id(&norm),
                self.id(&prefix),
                self.id(&suffix),
                self.id(&shape(text)),
                u64::from(*space),
                u64::from(!chars.is_empty() && chars.iter().all(|c| c.is_whitespace())),
            ];
            let mut joined = Vec::with_capacity(6 * WIDTH);
            for (embed, &f) in self.embeds.iter().zip(&features) {
                let mut v = [0.0f32; WIDTH];
                for key in hash_key(f, embed.seed) {
                    let row = &embed.vectors[(key as usize % embed.rows) * WIDTH..][..WIDTH];
                    for (a, b) in v.iter_mut().zip(row) {
                        *a += b;
                    }
                }
                joined.extend_from_slice(&v);
            }
            x[pad + i] = self.layers[0].forward(&joined);
        }
        for layer in &self.layers[1..] {
            let zero = vec![0.0f32; WIDTH];
            let next: Vec<Vec<f32>> = (0..x.len())
                .map(|i| {
                    let before = if i > 0 { &x[i - 1] } else { &zero };
                    let after = x.get(i + 1).unwrap_or(&zero);
                    let window: Vec<f32> = [before.as_slice(), &x[i], after].concat();
                    let y = layer.forward(&window);
                    x[i].iter().zip(y).map(|(a, b)| a + b).collect()
                })
                .collect();
            x = next;
        }
        x[pad..pad + n]
            .iter()
            .map(|v| {
                let (best, _) = self
                    .softmax_weight
                    .chunks_exact(WIDTH)
                    .zip(&self.softmax_bias)
                    .map(|(w, b)| w.iter().zip(v).map(|(w, x)| w * x).sum::<f32>() + b)
                    .enumerate()
                    .fold(
                        (0, f32::NEG_INFINITY),
                        |a, (k, s)| if s > a.1 { (k, s) } else { a },
                    );
                self.tags[best].as_str()
            })
            .collect()
    }

    /// The pieces spaCy's tokenizer splits a token into: an exception's
    /// pieces ("can't" is "ca" and "n't"), a hyphen between letters on its
    /// own, a `%` after a number, and a word's `'s`.
    fn split(&self, text: &str) -> Vec<(String, Option<String>)> {
        if let Some(pieces) = self.exceptions.get(text) {
            return pieces
                .iter()
                .map(|(t, n)| (t.clone(), Some(n.clone())))
                .collect();
        }
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        for k in 1..chars.len().saturating_sub(1) {
            let (at, c) = chars[k];
            if matches!(c, '-' | '–' | '—')
                && chars[k - 1].1.is_alphabetic()
                && chars[k + 1].1.is_alphabetic()
            {
                let mut out = self.split(&text[..at]);
                out.push((c.to_string(), None));
                out.extend(self.split(&text[at + c.len_utf8()..]));
                return out;
            }
        }
        if let Some(number) = text.strip_suffix('%')
            && number.ends_with(|c: char| c.is_ascii_digit())
        {
            return vec![(number.to_string(), None), ("%".to_string(), None)];
        }
        for s in ["'s", "'S", "’s", "’S"] {
            if let Some(word) = text.strip_suffix(s)
                && !word.is_empty()
            {
                return vec![(word.to_string(), None), (s.to_string(), None)];
            }
        }
        vec![(text.to_string(), None)]
    }

    /// Tags a sentence's tokens as spaCy's tagger does. A token spaCy would
    /// split is tagged as its first piece.
    pub fn tag_tokens(&self, tokens: &mut [Token]) {
        let mut pieces = Vec::new();
        let mut first = Vec::with_capacity(tokens.len());
        for t in tokens.iter() {
            let split = self.split(&t.text);
            let last = split.len() - 1;
            first.push(pieces.len());
            for (k, (text, norm)) in split.into_iter().enumerate() {
                pieces.push((text, norm, k == last && !t.whitespace.is_empty()));
            }
        }
        let tags: Vec<String> = self
            .tag_pieces(&pieces)
            .into_iter()
            .map(str::to_string)
            .collect();
        for (t, &i) in tokens.iter_mut().zip(&first) {
            t.tag = tags[i].clone();
        }
    }

    /// The tags of words, each with whether a space follows, as spaCy gives
    /// them.
    pub fn tag(&self, words: &[(&str, bool)]) -> Vec<String> {
        let pieces: Vec<(String, Option<String>, bool)> = words
            .iter()
            .map(|&(w, space)| (w.to_string(), None, space))
            .collect();
        self.tag_pieces(&pieces)
            .into_iter()
            .map(str::to_string)
            .collect()
    }
}

/// spaCy's word shape: letters as `X` or `x`, digits as `d`, anything else
/// as itself, with no more than four of a kind in a row.
fn shape(text: &str) -> String {
    if text.chars().count() >= 100 {
        return "LONG".into();
    }
    let mut out = String::new();
    let mut last = None;
    let mut run = 0;
    for c in text.chars() {
        let s = if c.is_alphabetic() {
            if c.is_uppercase() { 'X' } else { 'x' }
        } else if c.is_numeric() {
            'd'
        } else {
            c
        };
        if Some(s) == last {
            run += 1;
        } else {
            run = 0;
            last = Some(s);
        }
        if run < 4 {
            out.push(s);
        }
    }
    out
}

/// MurmurHash64A, which spaCy hashes strings with.
fn murmur64(data: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4_a793_5bd1_e995;
    const R: u32 = 47;
    let mut h = seed ^ (data.len() as u64).wrapping_mul(M);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let mut k = u64::from_le_bytes(c.try_into().unwrap());
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }
    let tail = chunks.remainder();
    if !tail.is_empty() {
        for (i, &b) in tail.iter().enumerate() {
            h ^= u64::from(b) << (8 * i);
        }
        h = h.wrapping_mul(M);
    }
    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

/// thinc's MurmurHash3 x64 128-bit hash of a feature's eight bytes, as four
/// 32-bit keys, which pick the four rows of a table a feature adds up.
fn hash_key(key: u64, seed: u32) -> [u32; 4] {
    let fmix = |mut h: u64| {
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^= h >> 33;
        h
    };
    let mut h1 = key
        .wrapping_mul(0x87c3_7b91_1142_53d5)
        .rotate_left(31)
        .wrapping_mul(0x4cf5_ad43_2745_937f);
    h1 ^= u64::from(seed) ^ 8;
    let mut h2 = u64::from(seed) ^ 8;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    [h1 as u32, (h1 >> 32) as u32, h2 as u32, (h2 >> 32) as u32]
}

#[cfg(test)]
mod tests;
