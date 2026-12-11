//! The Arrival-Order Speaker Cache and FIFO queue of Streaming Sortformer.
//!
//! Every chunk attends to a few hundred earlier encoder inputs: the most
//! recent frames in a FIFO queue, and in the speaker cache a selection of older
//! frames that best represent each speaker. That is how a speaker keeps the
//! same output channel across chunks. When the cache overflows it is
//! compressed: each frame is scored by how clearly it belongs to one speaker,
//! and the best frames per speaker are kept, grouped by speaker, plus one
//! learned silence frame per speaker.

use ndarray::{Array2, ArrayView1, ArrayView2, Axis, concatenate, s};

use super::config::SpeakerCacheConfig;

pub struct SpeakerCache {
    fifo_length: usize,
    update_period: usize,
    cache_length: usize,
    num_silence: usize,
    threshold: f32,
    latest_boost: f32,
    num_speakers: usize,
    subsampling: usize,
    min_positive_scores: usize,
    num_strong_boosted: usize,
    num_weak_boosted: usize,
    /// `[cached frames, hidden]`.
    embeds: Array2<f32>,
    /// `[cached frames, speakers]`, read only once the cache is compressed.
    probs: Array2<f32>,
    /// `[queued frames, hidden]`.
    fifo: Array2<f32>,
    compressed: bool,
}

impl SpeakerCache {
    pub fn new(
        config: &SpeakerCacheConfig,
        hidden: usize,
        fifo_length: usize,
        update_period: usize,
    ) -> Self {
        let budget = (config.speaker_cache_length / config.num_speakers)
            .saturating_sub(config.speaker_cache_silence_frames_per_speaker)
            as f32;
        Self {
            fifo_length,
            update_period,
            cache_length: config.speaker_cache_length,
            num_silence: config.speaker_cache_silence_frames_per_speaker,
            threshold: config.prediction_score_threshold,
            latest_boost: config.latest_frames_score_boost,
            num_speakers: config.num_speakers,
            subsampling: config.subsampling_factor,
            min_positive_scores: (budget * config.min_positive_scores_rate).floor() as usize,
            num_strong_boosted: (budget * config.strong_boost_rate).floor() as usize,
            num_weak_boosted: (budget * config.weak_boost_rate).floor() as usize,
            embeds: Array2::zeros((0, hidden)),
            probs: Array2::zeros((0, config.num_speakers)),
            fifo: Array2::zeros((0, hidden)),
            compressed: false,
        }
    }

    /// The cached frames, then the queued ones: what a chunk attends to ahead
    /// of its own frames.
    pub fn context(&self) -> Array2<f32> {
        concatenate(Axis(0), &[self.embeds.view(), self.fifo.view()]).expect("same width")
    }

    /// Speaker probabilities per encoder frame: the sigmoid of the logits,
    /// averaged over each frame's `subsampling` output frames, zero where
    /// `mask` is false.
    fn pool(&self, logits: &ArrayView2<f32>, mask: Option<&[bool]>) -> Array2<f32> {
        let frames = logits.nrows() / self.subsampling;
        let mut probs = Array2::<f32>::zeros((frames, self.num_speakers));
        for f in 0..frames {
            if mask.is_some_and(|m| !m[f]) {
                continue;
            }
            for s in 0..self.num_speakers {
                let mut sum = 0.0;
                for j in 0..self.subsampling {
                    sum += sigmoid(logits[[f * self.subsampling + j, s]]);
                }
                probs[[f, s]] = sum / self.subsampling as f32;
            }
        }
        probs
    }

    fn num_popped(&self, queued: usize) -> usize {
        if queued <= self.fifo_length {
            return 0;
        }
        self.update_period
            .max(queued - self.fifo_length)
            .min(queued)
    }

    /// Pushes a processed chunk to the FIFO queue, moving its oldest frames to
    /// the speaker cache when it overflows.
    ///
    /// `input` is the chunk's encoder input: [`Self::context`], then
    /// `lookback` frames fed again from the previous chunk, the
    /// `chunk_frames` frames of the chunk, and its look-ahead. `logits` are
    /// the model's outputs for all of it.
    pub fn update(
        &mut self,
        input: &ArrayView2<f32>,
        logits: &ArrayView2<f32>,
        silence: &ArrayView1<f32>,
        chunk_frames: usize,
        mask: Option<&[bool]>,
        lookback: usize,
    ) {
        let (n_cache, n_fifo) = (self.embeds.nrows(), self.fifo.nrows());
        let probs = self.pool(logits, mask);

        let chunk_start = n_cache + n_fifo + lookback;
        let chunk = input.slice(s![chunk_start..chunk_start + chunk_frames, ..]);
        let mut fifo = concatenate(Axis(0), &[self.fifo.view(), chunk]).expect("same width");

        let popped = self.num_popped(fifo.nrows());
        if popped > 0 {
            let fifo_probs = concatenate(
                Axis(0),
                &[
                    probs.slice(s![n_cache..n_cache + n_fifo, ..]),
                    probs.slice(s![chunk_start..chunk_start + chunk_frames, ..]),
                ],
            )
            .expect("same width");
            // An uncompressed cache still holds plain chunk frames, whose
            // probabilities this step estimates again; a compressed one is out
            // of order, so the probabilities stored with it are the only ones.
            let stored = if self.compressed {
                self.probs.clone()
            } else {
                probs.slice(s![..n_cache, ..]).to_owned()
            };
            let mut embeds =
                concatenate(Axis(0), &[self.embeds.view(), fifo.slice(s![..popped, ..])])
                    .expect("same width");
            let mut cache_probs = concatenate(
                Axis(0),
                &[stored.view(), fifo_probs.slice(s![..popped, ..])],
            )
            .expect("same width");
            fifo = fifo.slice(s![popped.., ..]).to_owned();

            if embeds.nrows() > self.cache_length {
                (embeds, cache_probs) = self.compress(&embeds, &cache_probs, silence);
                self.compressed = true;
            }
            self.embeds = embeds;
            self.probs = cache_probs;
        }
        self.fifo = fifo;
    }

    /// How clearly each frame belongs to each speaker: the log-odds of that
    /// speaker against the rest. Frames where the speaker is not talking score
    /// minus infinity, and so do non-positive frames of a speaker that has
    /// enough positive ones.
    fn frame_scores(&self, probs: &Array2<f32>) -> Array2<f32> {
        let th = self.threshold;
        let (frames, speakers) = probs.dim();
        let mut scores = Array2::<f32>::zeros((frames, speakers));
        for f in 0..frames {
            let row = probs.row(f);
            let complement_sum: f32 = row.iter().map(|&p| (1.0 - p).max(th).ln()).sum();
            for s in 0..speakers {
                let p = row[s];
                scores[[f, s]] = if p > 0.5 {
                    p.max(th).ln() - (1.0 - p).max(th).ln() + complement_sum - 0.5f32.ln()
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        for s in 0..speakers {
            let positive = scores.column(s).iter().filter(|&&x| x > 0.0).count();
            if positive >= self.min_positive_scores {
                for f in 0..frames {
                    let x = scores[[f, s]];
                    if x.is_finite() && x <= 0.0 {
                        scores[[f, s]] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        scores
    }

    /// Adds `boost` to each speaker's `count` best frames.
    fn boost(scores: &mut Array2<f32>, count: usize, boost: f32) {
        for mut column in scores.columns_mut() {
            for f in top_k(column.iter().copied(), count) {
                column[f] += boost;
            }
        }
    }

    /// Keeps the `cache_length` most important frames, grouped by speaker and
    /// in their original order within a speaker, with the silence frame in
    /// each speaker's reserved slots and in any slot left unfilled.
    fn compress(
        &self,
        embeds: &Array2<f32>,
        probs: &Array2<f32>,
        silence: &ArrayView1<f32>,
    ) -> (Array2<f32>, Array2<f32>) {
        let (frames, speakers) = probs.dim();
        let mut scores = self.frame_scores(probs);
        // Frames past the cache's capacity are the ones just popped from the FIFO.
        scores
            .slice_mut(s![self.cache_length.min(frames).., ..])
            .mapv_inplace(|x| x + self.latest_boost);
        let ln2 = std::f32::consts::LN_2;
        Self::boost(&mut scores, self.num_strong_boosted, 2.0 * ln2);
        Self::boost(&mut scores, self.num_weak_boosted, ln2);

        let scored = frames + self.num_silence;
        let sentinel = scored * speakers;
        // Speaker-major, as the reference flattens it.
        let flat = (0..speakers).flat_map(|s| {
            let column = scores.column(s);
            (0..scored).map(move |f| if f < frames { column[f] } else { f32::INFINITY })
        });
        let flat: Vec<f32> = flat.collect();
        let mut chosen: Vec<usize> = top_k(flat.iter().copied(), self.cache_length)
            .into_iter()
            .map(|i| {
                if flat[i] == f32::NEG_INFINITY {
                    sentinel
                } else {
                    i
                }
            })
            .collect();
        chosen.sort_unstable();

        let hidden = embeds.ncols();
        let mut out_embeds = Array2::<f32>::zeros((chosen.len(), hidden));
        let mut out_probs = Array2::<f32>::zeros((chosen.len(), speakers));
        for (row, &index) in chosen.iter().enumerate() {
            let frame = if index == sentinel {
                frames
            } else {
                (index % scored).min(frames)
            };
            if frame < frames {
                out_embeds.row_mut(row).assign(&embeds.row(frame));
                out_probs.row_mut(row).assign(&probs.row(frame));
            } else {
                out_embeds.row_mut(row).assign(silence);
            }
        }
        (out_embeds, out_probs)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Indices of the `k` largest values; among equal values the earlier index
/// wins.
fn top_k(values: impl Iterator<Item = f32>, k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = values.enumerate().collect();
    let k = k.min(indexed.len());
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    indexed.truncate(k);
    indexed.into_iter().map(|(i, _)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn config() -> SpeakerCacheConfig {
        SpeakerCacheConfig {
            fifo_length: 4,
            speaker_cache_update_period: 3,
            speaker_cache_length: 8,
            speaker_cache_silence_frames_per_speaker: 1,
            prediction_score_threshold: 0.25,
            latest_frames_score_boost: 0.05,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_positive_scores_rate: 0.5,
            num_speakers: 2,
            subsampling_factor: 1,
        }
    }

    #[test]
    fn frames_move_to_the_cache_only_when_the_fifo_overflows() {
        let mut cache = SpeakerCache::new(&config(), 3, 4, 3);
        let silence = Array1::<f32>::zeros(3);
        let input = Array2::from_shape_fn((3, 3), |(r, c)| (r * 3 + c) as f32);
        let logits = Array2::<f32>::zeros((3, 2));
        cache.update(&input.view(), &logits.view(), &silence.view(), 3, None, 0);
        assert_eq!((cache.embeds.nrows(), cache.fifo.nrows()), (0, 3));

        // Three more frames: six queued, so max(3, 6 - 4) = 3 move.
        let mut input2 = cache.context();
        input2
            .append(Axis(0), Array2::from_elem((3, 3), 9.0).view())
            .unwrap();
        let logits2 = Array2::<f32>::zeros((6, 2));
        cache.update(&input2.view(), &logits2.view(), &silence.view(), 3, None, 0);
        assert_eq!((cache.embeds.nrows(), cache.fifo.nrows()), (3, 3));
        assert_eq!(cache.embeds.row(0).to_vec(), vec![0.0, 1.0, 2.0]);
        assert_eq!(cache.fifo.row(2).to_vec(), vec![9.0, 9.0, 9.0]);
    }

    #[test]
    fn compression_keeps_each_speakers_clearest_frames_grouped_by_speaker() {
        let cache = SpeakerCache::new(&config(), 1, 4, 3);
        // Ten frames: speaker 0 talks in the first five, speaker 1 in the rest,
        // with confidence rising frame by frame.
        let probs = Array2::from_shape_fn((10, 2), |(f, s)| {
            let mine = if f < 5 { 0 } else { 1 };
            if s == mine {
                0.6 + 0.07 * (f % 5) as f32
            } else {
                0.05
            }
        });
        let embeds = Array2::from_shape_fn((10, 1), |(f, _)| f as f32);
        let silence = Array1::from_elem(1, -1.0);
        let (kept, kept_probs) = cache.compress(&embeds, &probs, &silence.view());
        assert_eq!(kept.nrows(), 8);
        // Budget per speaker: 8 / 2 - 1 = 3 frames plus one silence slot.
        let order: Vec<f32> = kept.column(0).to_vec();
        assert_eq!(order, vec![2.0, 3.0, 4.0, -1.0, 7.0, 8.0, 9.0, -1.0]);
        assert_eq!(kept_probs.row(3).to_vec(), vec![0.0, 0.0]);
    }
}
