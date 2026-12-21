//! Speech segments from Silero VAD's probabilities, as the reference
//! implementation's `get_speech_timestamps_from_probs` finds them.

use super::{FRAME_SAMPLES, SAMPLE_RATE};

/// Where speech starts and ends, in samples of 16 kHz audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    pub start: usize,
    pub end: usize,
}

impl SpeechSegment {
    pub fn start_secs(&self) -> f64 {
        self.start as f64 / SAMPLE_RATE as f64
    }

    pub fn end_secs(&self) -> f64 {
        self.end as f64 / SAMPLE_RATE as f64
    }
}

/// How probabilities become segments. The defaults are the reference
/// implementation's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadOptions {
    /// Speech starts at a frame this likely to be speech.
    pub threshold: f32,
    /// Speech may end at a frame less likely than this; `None` is
    /// `threshold - 0.15`, at least 0.01.
    pub neg_threshold: Option<f32>,
    /// Shorter speech is dropped.
    pub min_speech_ms: u32,
    /// Longer speech is split, at its longest silence when it has one.
    pub max_speech_secs: f64,
    /// Speech ends only after this much silence.
    pub min_silence_ms: u32,
    /// Added to each end of a segment, without overlapping the next.
    pub speech_pad_ms: u32,
    /// A silence this long inside overlong speech is where it may be split.
    pub min_silence_at_max_speech_ms: u32,
    /// Split overlong speech at its longest such silence, rather than the
    /// last.
    pub split_at_longest_silence: bool,
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: None,
            min_speech_ms: 250,
            max_speech_secs: f64::INFINITY,
            min_silence_ms: 100,
            speech_pad_ms: 30,
            min_silence_at_max_speech_ms: 98,
            split_at_longest_silence: true,
        }
    }
}

#[derive(Default)]
struct Open {
    start: Option<i64>,
}

/// The segments of speech in `audio_len` samples whose probabilities, one per
/// 512 samples, are `probs`.
pub fn speech_segments(probs: &[f32], audio_len: usize, o: &VadOptions) -> Vec<SpeechSegment> {
    let rate = SAMPLE_RATE as f64;
    let window = FRAME_SAMPLES as i64;
    let audio_len = audio_len as i64;
    let min_speech = rate * o.min_speech_ms as f64 / 1000.0;
    let pad = (SAMPLE_RATE as i64 * o.speech_pad_ms as i64) / 1000;
    let max_speech = rate * o.max_speech_secs - window as f64 - 2.0 * pad as f64;
    let min_silence = rate * o.min_silence_ms as f64 / 1000.0;
    let min_silence_at_max = rate * o.min_silence_at_max_speech_ms as f64 / 1000.0;
    let neg = o.neg_threshold.unwrap_or((o.threshold - 0.15).max(0.01));

    let mut triggered = false;
    let mut speeches: Vec<(i64, i64)> = Vec::new();
    let mut current = Open::default();
    let mut temp_end: i64 = 0;
    let mut prev_end: i64 = 0;
    let mut next_start: i64 = 0;
    let mut possible_ends: Vec<(i64, i64)> = Vec::new();

    for (i, &p) in probs.iter().enumerate() {
        let cur = window * i as i64;
        if p >= o.threshold && temp_end != 0 {
            let sil = cur - temp_end;
            if sil as f64 > min_silence_at_max {
                possible_ends.push((temp_end, sil));
            }
            temp_end = 0;
            if next_start < prev_end {
                next_start = cur;
            }
        }
        if p >= o.threshold && !triggered {
            triggered = true;
            current.start = Some(cur);
            continue;
        }
        if triggered
            && let Some(start) = current.start
            && (cur - start) as f64 > max_speech
        {
            if o.split_at_longest_silence && !possible_ends.is_empty() {
                // The first of the longest, as Python's `max` keeps it.
                let (end, dur) = possible_ends
                    .iter()
                    .copied()
                    .fold(
                        possible_ends[0],
                        |best, e| if e.1 > best.1 { e } else { best },
                    );
                prev_end = end;
                speeches.push((start, prev_end));
                current = Open::default();
                next_start = prev_end + dur;
                if next_start < prev_end + cur {
                    current.start = Some(next_start);
                } else {
                    triggered = false;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else if prev_end != 0 {
                speeches.push((start, prev_end));
                current = Open::default();
                if next_start < prev_end {
                    triggered = false;
                } else {
                    current.start = Some(next_start);
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else {
                speeches.push((start, cur));
                current = Open::default();
                if temp_end != 0 || p < neg {
                    triggered = false;
                } else {
                    current.start = Some(cur);
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
                continue;
            }
        }
        if p < neg && triggered {
            if temp_end == 0 {
                temp_end = cur;
            }
            let sil_now = cur - temp_end;
            if !o.split_at_longest_silence && sil_now as f64 > min_silence_at_max {
                prev_end = temp_end;
            }
            if (sil_now as f64) < min_silence {
                continue;
            }
            if let Some(start) = current.start
                && (temp_end - start) as f64 > min_speech
            {
                speeches.push((start, temp_end));
            }
            current = Open::default();
            prev_end = 0;
            next_start = 0;
            temp_end = 0;
            triggered = false;
            possible_ends.clear();
        }
    }
    if let Some(start) = current.start
        && (audio_len - start) as f64 > min_speech
    {
        speeches.push((start, audio_len));
    }

    let n = speeches.len();
    for i in 0..n {
        if i == 0 {
            speeches[i].0 = (speeches[i].0 - pad).max(0);
        }
        if i != n - 1 {
            let silence = speeches[i + 1].0 - speeches[i].1;
            if silence < 2 * pad {
                speeches[i].1 += silence.div_euclid(2);
                speeches[i + 1].0 = (speeches[i + 1].0 - silence.div_euclid(2)).max(0);
            } else {
                speeches[i].1 = (speeches[i].1 + pad).min(audio_len);
                speeches[i + 1].0 = (speeches[i + 1].0 - pad).max(0);
            }
        } else {
            speeches[i].1 = (speeches[i].1 + pad).min(audio_len);
        }
    }
    speeches
        .into_iter()
        .map(|(start, end)| SpeechSegment {
            start: start as usize,
            end: end as usize,
        })
        .collect()
}
