//! Word times for Whisper, the way OpenAI's transcribe finds them: a few
//! cross-attention heads of the decoder follow the audio closely as it writes,
//! so their attention, aligned to the tokens by dynamic time warping, says
//! where in the audio each token was heard.
//!
//! This follows transformers' `_extract_token_timestamps`: the alignment
//! heads' attention over the frames that hold audio, standardized across
//! tokens, median-filtered over time and averaged across heads, then warped
//! against the tokens. A token is spoken where the warping path first reaches
//! its row.

use anyhow::{Result, anyhow};
use kjarni_transformers::cpu::encoder_decoder::{
    decoder_cross_attn::DecoderCrossAttention, decoder_cross_attn_layer::CrossDecoderLayer,
};
use kjarni_transformers::encoder_decoder::traits::{
    CpuCrossAttentionKVCache, CpuEncoderDecoderOps,
};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use kjarni_transformers::{
    WgpuContext,
    encoder_decoder::traits::{GpuCrossAttentionKVCache, GpuEncoderDecoderOps},
    gpu::{GpuFrameContext, GpuTensor},
    models::base::ModelInput,
};
use ndarray::{Array2, Array3, Array4, Axis, s};
use tokenizers::Tokenizer;

/// The alignment heads' attention while the decoder reads each row of
/// `tokens`, `[batch, tokens]`, on the GPU: for each row, for each head,
/// `[tokens, frames]` over the row's first `frames` encoder frames. One pass
/// of the decoder's layers up to the last alignment head, over the whole
/// batch, reading back only those layers' cross-attention.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub(super) async fn gpu_alignment_attention(
    ops: &dyn GpuEncoderDecoderOps,
    context: &std::sync::Arc<WgpuContext>,
    cross_kv: &GpuCrossAttentionKVCache,
    tokens: &Array2<u32>,
    heads: &[(usize, usize)],
    frames: &[usize],
) -> Result<Vec<Vec<Array2<f32>>>> {
    let (batch, len) = tokens.dim();
    let ids = GpuTensor::from_ndarray(context, tokens)?;
    let mask = GpuTensor::from_ndarray(context, &Array2::<f32>::ones((batch, len)))?;
    let needed = heads.iter().map(|&(l, _)| l + 1).max().unwrap_or(0);
    let layers = ops.decoder().layers();
    anyhow::ensure!(
        needed <= layers.len() && needed <= cross_kv.0.len(),
        "the decoder has {} layers; the alignment heads need {needed}",
        layers.len()
    );

    let pool = context.get_inference_pool();
    let pool_guard = pool.lock().await;
    let mut frame = GpuFrameContext::new(context, pool_guard);
    let (cmd, pool) = frame.resources();
    let embedded = ops.embed_decoder_tokens(cmd, pool, ModelInput::TokensGpu(&ids), 0)?;
    let mut hidden = ops.decoder().embed_norm(cmd, pool, &embedded)?;
    let mut probs = Vec::new();
    for (l, layer) in layers.iter().enumerate().take(needed) {
        // Whisper normalizes each sublayer's input.
        let (output, _, _, cross) = layer.forward_prenorm_with_cross_probs(
            cmd,
            &hidden,
            &cross_kv.0[l],
            &mask,
            None,
            None,
            0,
            None,
            pool,
        )?;
        if heads.iter().any(|&(hl, _)| hl == l) {
            probs.push((l, cross));
        }
        hidden = output;
    }
    frame.finish();

    let mut out = vec![vec![Array2::<f32>::zeros((0, 0)); heads.len()]; batch];
    for (l, cross) in probs {
        let cross: Array4<f32> = cross.to_ndarray_4d().await?;
        for (i, &(_, h)) in heads.iter().enumerate().filter(|(_, x)| x.0 == l) {
            for (r, row) in out.iter_mut().enumerate() {
                let f = frames[r].min(cross.dim().3);
                row[i] = cross.slice(s![r, h, .., ..f]).to_owned();
            }
        }
    }
    Ok(out)
}

/// Seconds per encoder frame: two log-mel hops.
pub(super) const FRAME_SECONDS: f32 = 0.02;
/// Width of the median filter over time, as transformers and OpenAI use.
const MEDIAN_FILTER_WIDTH: usize = 7;

/// A word of a transcript and when it was spoken.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperWord {
    /// The word as written, with its leading space and attached punctuation.
    pub text: String,
    /// Seconds from the start of the recording.
    pub start: f32,
    pub end: f32,
    /// How sure the model was of the word, 0 to 1: the mean probability of
    /// its tokens, as OpenAI's transcribe gives it. `None` where no
    /// probabilities were kept.
    pub probability: Option<f32>,
}

/// The `(layer, head)` pairs whose cross-attention follows the audio, as
/// OpenAI lists them for each released model and transformers copies into
/// `generation_config.json`. Other models use every head of the second half
/// of the decoder, OpenAI's default.
pub(super) fn alignment_heads(
    layers: usize,
    heads: usize,
    hidden: usize,
    vocab: usize,
) -> Vec<(usize, usize)> {
    match (layers, hidden, vocab) {
        // whisper-small
        (12, 768, 51865) => vec![
            (5, 3),
            (5, 9),
            (8, 0),
            (8, 4),
            (8, 7),
            (8, 8),
            (9, 0),
            (9, 7),
            (9, 9),
            (10, 5),
        ],
        // whisper-large-v3
        (32, 1280, 51866) => vec![
            (7, 0),
            (10, 17),
            (12, 18),
            (13, 12),
            (16, 1),
            (17, 14),
            (19, 11),
            (21, 4),
            (24, 1),
            (25, 6),
        ],
        // whisper-large-v3-turbo
        (4, 1280, 51866) => vec![(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
        _ => (layers / 2..layers)
            .flat_map(|l| (0..heads).map(move |h| (l, h)))
            .collect(),
    }
}

/// The alignment heads' attention while the decoder reads `tokens`: for each
/// head, `[tokens, frames]`, over the first `frames` encoder frames.
/// `cross_kv` holds the keys and values of a batch of windows' encoder
/// output, of which `tokens` were decoded from row `row`.
pub(super) fn alignment_attention(
    ops: &dyn CpuEncoderDecoderOps,
    cross_kv: &CpuCrossAttentionKVCache,
    row: usize,
    tokens: &[u32],
    heads: &[(usize, usize)],
    frames: usize,
) -> Result<Vec<Array2<f32>>> {
    let decoder = ops.decoder();
    let ids = Array2::from_shape_vec((1, tokens.len()), tokens.to_vec())?;
    #[allow(
        deprecated,
        reason = "internal caller of an API deprecated without a named replacement"
    )]
    let mut hidden = decoder.embed_and_normalize(&ids, 0)?;
    let mut out = vec![Array2::<f32>::zeros((0, 0)); heads.len()];
    // Layers after the last alignment head do not change its attention.
    let needed = heads.iter().map(|&(l, _)| l + 1).max().unwrap_or(0);
    for (l, layer) in decoder.layers().iter().enumerate().take(needed) {
        let (k_t, v) = cross_kv
            .0
            .get(l)
            .ok_or_else(|| anyhow!("no cross-attention keys for layer {l}"))?;
        let (after_self, _) = layer.self_attention(&hidden, None, None)?;
        if l + 1 == needed {
            store_heads(layer, &after_self, k_t, row, heads, l, frames, &mut out)?;
            break;
        }
        anyhow::ensure!(layer.pre_norm, "word times need Whisper's pre-norm layers");
        // Cross-attention one head at a time, each a matrix product that
        // runs on every core, reading the alignment heads on the way.
        let attn = &layer.cross_attn;
        let (rows, d) = (after_self.dim().1, attn.head_dim);
        let q = cross_queries(layer, &after_self)?;
        let mut context = Array2::<f32>::zeros((rows, attn.num_heads * d));
        for h in 0..attn.num_heads {
            let probs = head_probabilities(attn, &q, k_t, row, h);
            for (i, _) in heads.iter().enumerate().filter(|(_, x)| **x == (l, h)) {
                out[i] = probs.slice(s![.., ..frames.min(probs.ncols())]).to_owned();
            }
            context
                .slice_mut(s![.., h * d..(h + 1) * d])
                .assign(&probs.dot(&v.slice(s![row, h, .., ..])));
        }
        let projected = attn.o_proj.matmul(&context.view());
        let after_cross =
            &after_self + &projected.into_shape_with_order((1, rows, attn.num_heads * d))?;
        hidden = layer.feed_forward(&after_cross)?;
    }
    Ok(out)
}

/// The cross-attention queries of a pre-norm layer, `[rows, hidden]`.
fn cross_queries(layer: &CrossDecoderLayer, after_self: &Array3<f32>) -> Result<Array2<f32>> {
    let attn = &layer.cross_attn;
    let normed = layer.cross_attn_layer_norm.forward(after_self);
    let rows = normed.dim().1;
    Ok(attn.q_proj.matmul(
        &normed
            .view()
            .into_shape_with_order((rows, attn.num_heads * attn.head_dim))?,
    ))
}

/// Head `h`'s attention over the encoder frames of batch row `row`,
/// `[rows, 1500]`.
fn head_probabilities(
    attn: &DecoderCrossAttention,
    q: &Array2<f32>,
    k_t: &Array4<f32>,
    row: usize,
    h: usize,
) -> Array2<f32> {
    let d = attn.head_dim;
    let mut scores: Array2<f32> =
        q.slice(s![.., h * d..(h + 1) * d])
            .dot(&k_t.slice(s![row, h, .., ..]));
    if attn.scale_qk {
        scores.mapv_inplace(|x| x * attn.scale_factor);
    }
    for mut row in scores.rows_mut() {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for x in row.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        row.mapv_inplace(|x| x / sum);
    }
    scores
}

/// Stores the attention of layer `l`'s alignment heads into `out`.
fn store_heads(
    layer: &CrossDecoderLayer,
    after_self: &Array3<f32>,
    k_t: &Array4<f32>,
    row: usize,
    heads: &[(usize, usize)],
    l: usize,
    frames: usize,
    out: &mut [Array2<f32>],
) -> Result<()> {
    if !heads.iter().any(|&(hl, _)| hl == l) {
        return Ok(());
    }
    let q = cross_queries(layer, after_self)?;
    for (i, &(_, h)) in heads.iter().enumerate().filter(|(_, x)| x.0 == l) {
        let probs = head_probabilities(&layer.cross_attn, &q, k_t, row, h);
        out[i] = probs.slice(s![.., ..frames.min(probs.ncols())]).to_owned();
    }
    Ok(())
}

/// When each row of `attention` is spoken, in seconds from the window's
/// start: the heads' attention, standardized per frame across rows, smoothed
/// over time and averaged, then warped against the rows.
pub(super) fn row_times(attention: &[Array2<f32>]) -> Vec<f32> {
    let Some(first) = attention.first() else {
        return Vec::new();
    };
    let (rows, frames) = first.dim();
    if rows == 0 || frames == 0 {
        return vec![0.0; rows];
    }
    let mut matrix = Array2::<f64>::zeros((rows, frames));
    for head in attention {
        let mut w = head.mapv(f64::from);
        for mut column in w.columns_mut() {
            let mean = column.mean().unwrap_or(0.0);
            let var = column.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / rows as f64;
            let std = var.sqrt();
            column.mapv_inplace(|x| (x - mean) / std);
        }
        let w = median_filter(&w, MEDIAN_FILTER_WIDTH);
        matrix += &w;
    }
    matrix /= attention.len() as f64;

    let (text_indices, time_indices) = dynamic_time_warping(&matrix.mapv(|x| -x));
    let mut times = Vec::with_capacity(rows);
    let mut previous = None;
    for (&t, &f) in text_indices.iter().zip(&time_indices) {
        if previous != Some(t) {
            times.push(f as f32 * FRAME_SECONDS);
            previous = Some(t);
        }
    }
    times
}

/// A median over a window of `width` along each row, the edges padded by
/// reflection. Rows no longer than half the width are left as they are.
fn median_filter(x: &Array2<f64>, width: usize) -> Array2<f64> {
    let pad = width / 2;
    let n = x.ncols();
    if n <= pad {
        return x.clone();
    }
    let mut out = Array2::<f64>::zeros(x.dim());
    let mut window = vec![0f64; width];
    for (r, row) in x.axis_iter(Axis(0)).enumerate() {
        let reflect = |i: isize| -> f64 {
            let i = if i < 0 {
                -i
            } else if i >= n as isize {
                2 * (n as isize - 1) - i
            } else {
                i
            };
            row[i as usize]
        };
        for c in 0..n {
            for (k, w) in window.iter_mut().enumerate() {
                *w = reflect(c as isize + k as isize - pad as isize);
            }
            window.sort_by(f64::total_cmp);
            out[[r, c]] = window[pad];
        }
    }
    out
}

/// The cheapest monotonic path through `cost` from its first cell to its
/// last, as transformers' `_dynamic_time_warping` finds it, ties broken the
/// same way. Returns the row and column of each cell on the path, in order.
fn dynamic_time_warping(cost: &Array2<f64>) -> (Vec<usize>, Vec<usize>) {
    let (n, m) = cost.dim();
    let mut acc = Array2::<f32>::from_elem((n + 1, m + 1), f32::INFINITY);
    let mut trace = Array2::<i8>::from_elem((n + 1, m + 1), -1);
    acc[[0, 0]] = 0.0;
    for j in 1..=m {
        for i in 1..=n {
            let c0 = acc[[i - 1, j - 1]];
            let c1 = acc[[i - 1, j]];
            let c2 = acc[[i, j - 1]];
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            acc[[i, j]] = (cost[[i - 1, j - 1]] + c as f64) as f32;
            trace[[i, j]] = t;
        }
    }
    for j in 0..=m {
        trace[[0, j]] = 2;
    }
    for i in 0..=n {
        trace[[i, 0]] = 1;
    }
    let (mut i, mut j) = (n, m);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    while i > 0 || j > 0 {
        rows.push(i.wrapping_sub(1));
        cols.push(j.wrapping_sub(1));
        match trace[[i, j]] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    rows.reverse();
    cols.reverse();
    // The path's first step leaves the origin, which is not a cell.
    let start = rows
        .iter()
        .zip(&cols)
        .position(|(&r, &c)| r != usize::MAX && c != usize::MAX)
        .unwrap_or(rows.len());
    (rows[start..].to_vec(), cols[start..].to_vec())
}

/// Shortens words that swallow a pause, as OpenAI's transcribe does. A
/// word's end is where the next token starts, so a word before a pause runs
/// through it. A word longer than twice the median word, at most 1.4
/// seconds, is cut to that length: from its start if it ends a sentence,
/// back from its end if the word before it did.
pub(super) fn truncate_long_words(words: &mut [&mut WhisperWord]) {
    const SENTENCE_ENDS: &[char] = &['.', '。', '!', '！', '?', '？'];
    let mut durations: Vec<f32> = words
        .iter()
        .map(|w| w.end - w.start)
        .filter(|&d| d > 0.0)
        .collect();
    if durations.is_empty() {
        return;
    }
    durations.sort_by(f32::total_cmp);
    let n = durations.len();
    let median = if n % 2 == 1 {
        durations[n / 2]
    } else {
        (durations[n / 2 - 1] + durations[n / 2]) / 2.0
    };
    let max = 2.0 * median.min(0.7);
    for i in 1..words.len() {
        if words[i].end - words[i].start <= max {
            continue;
        }
        if words[i].text.trim_end().ends_with(SENTENCE_ENDS) {
            words[i].end = words[i].start + max;
        } else if words[i - 1].text.trim_end().ends_with(SENTENCE_ENDS) {
            words[i].start = words[i].end - max;
        }
    }
}

/// Splits `tokens` into words, as OpenAI and transformers do for languages
/// written with spaces: at token boundaries that decode to whole characters,
/// starting a new word at a leading space or a punctuation mark, then moving
/// opening punctuation onto the next word and closing punctuation onto the
/// previous one. Returns each word with the indices of its tokens.
pub(super) fn split_words(tokenizer: &Tokenizer, tokens: &[u32]) -> Vec<(String, Vec<usize>)> {
    const REPLACEMENT: char = '\u{fffd}';
    const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    const PREPENDED: &str = "\"'“¡¿([{-";
    const APPENDED: &str = "\"'.。,，!！?？:：”)]}、";
    let decode = |ids: &[u32]| tokenizer.decode(ids, false).unwrap_or_default();

    // Whole characters first.
    let full = decode(tokens);
    let full_chars: Vec<char> = full.chars().collect();
    let mut pieces: Vec<(String, Vec<usize>)> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut offset = 0usize;
    for i in 0..tokens.len() {
        current.push(i);
        let ids: Vec<u32> = current.iter().map(|&k| tokens[k]).collect();
        let text = decode(&ids);
        let chars: Vec<char> = text.chars().collect();
        let complete = match chars.iter().position(|&c| c == REPLACEMENT) {
            None => true,
            Some(p) => offset + p >= full_chars.len() || full_chars[offset + p] == REPLACEMENT,
        };
        if complete {
            offset += chars.len();
            pieces.push((text, std::mem::take(&mut current)));
        }
    }

    // Then words, at spaces and punctuation.
    let mut words: Vec<(String, Vec<usize>)> = Vec::new();
    for (text, indices) in pieces {
        let punctuation = PUNCTUATION.contains(text.trim());
        if text.starts_with(' ') || punctuation || words.is_empty() {
            words.push((text, indices));
        } else {
            let last = words.last_mut().expect("not empty");
            last.0.push_str(&text);
            last.1.extend(indices);
        }
    }

    // Opening punctuation joins the word after it.
    if words.len() >= 2 {
        let mut j = words.len() - 1;
        for i in (0..words.len() - 1).rev() {
            if words[i].0.starts_with(' ') && PREPENDED.contains(words[i].0.trim()) {
                let (text, indices) = std::mem::take(&mut words[i]);
                words[j].0 = text + &words[j].0;
                let mut joined = indices;
                joined.extend(std::mem::take(&mut words[j].1));
                words[j].1 = joined;
            } else {
                j = i;
            }
        }
    }
    // Closing punctuation joins the word before it.
    let mut i = 0;
    for j in 1..words.len() {
        if !words[i].0.ends_with(' ') && !words[j].0.is_empty() && APPENDED.contains(&*words[j].0) {
            let (text, indices) = std::mem::take(&mut words[j]);
            words[i].0.push_str(&text);
            words[i].1.extend(indices);
        } else {
            i = j;
        }
    }
    words.retain(|(text, indices)| !text.is_empty() && !indices.is_empty());
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn warping_follows_the_cheapest_diagonal() {
        // Three rows over six frames, each row cheapest over two frames.
        let cost = array![
            [0.0, 0.0, 9.0, 9.0, 9.0, 9.0],
            [9.0, 9.0, 0.0, 0.0, 9.0, 9.0],
            [9.0, 9.0, 9.0, 9.0, 0.0, 0.0],
        ];
        let (rows, cols) = dynamic_time_warping(&cost);
        assert_eq!(rows, vec![0, 0, 1, 1, 2, 2]);
        assert_eq!(cols, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn median_filter_reflects_at_the_edges() {
        let x = array![[5.0, 1.0, 9.0, 2.0, 7.0]];
        // Width 3: [1, 5, 1] → 1, [5, 1, 9] → 5, [1, 9, 2] → 2, [9, 2, 7] → 7, [2, 7, 2] → 2.
        assert_eq!(median_filter(&x, 3), array![[1.0, 5.0, 2.0, 7.0, 2.0]]);
    }

    #[test]
    fn each_row_takes_the_frame_where_its_attention_starts() {
        // One head attending to frames 2, 10 and 20 in turn.
        let mut head = Array2::<f32>::from_elem((3, 30), 0.01);
        for (row, frames) in [(0, 2..10), (1, 10..20), (2, 20..30)] {
            for f in frames {
                head[[row, f]] = 0.9;
            }
        }
        let times = row_times(&[head]);
        assert_eq!(times.len(), 3);
        assert!((times[1] - 0.2).abs() < 0.05, "{times:?}");
        assert!((times[2] - 0.4).abs() < 0.05, "{times:?}");
    }

    #[test]
    fn known_models_use_their_published_heads() {
        assert_eq!(alignment_heads(12, 12, 768, 51865).len(), 10);
        assert_eq!(alignment_heads(32, 20, 1280, 51866)[0], (7, 0));
        // An unknown model: every head of the second half.
        assert_eq!(alignment_heads(4, 6, 384, 51865).len(), 12);
    }

    #[test]
    fn a_sentence_end_does_not_run_through_the_pause_after_it() {
        let word = |text: &str, start: f32, end: f32| WhisperWord {
            text: text.into(),
            start,
            end,
            probability: None,
        };
        let mut words = [
            word(" Ask", 0.0, 0.3),
            word(" what", 0.3, 0.6),
            word(" you", 0.6, 0.9),
            word(" can.", 0.9, 4.0),
            word(" Four", 4.0, 6.0),
            word(" score", 6.0, 6.3),
        ];
        let mut refs: Vec<&mut WhisperWord> = words.iter_mut().collect();
        truncate_long_words(&mut refs);
        // Median 0.3 s, so at most 0.6 s.
        assert!((words[3].end - 1.5).abs() < 1e-5, "{:?}", words[3]);
        assert!((words[4].start - 5.4).abs() < 1e-5, "{:?}", words[4]);
        assert_eq!((words[5].start, words[5].end), (6.0, 6.3));
    }
}
