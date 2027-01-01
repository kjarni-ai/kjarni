//! Notes from Basic Pitch's frames, as basic-pitch's `note_creation` makes
//! them: peaks in the onsets start notes, which last while their key's note
//! activity stays above a threshold; then, with the melodia pass, the
//! strongest activity left starts more notes, traced forwards and backwards.
//! Each note gets pitch bends from the contour, in thirds of a semitone.
//!
//! The arithmetic follows numpy's: activity and thresholds in f64, onsets
//! taken latest first and highest key first, ties to the first index.

use ndarray::{Array2, ArrayView2};

use super::{CONTOUR_BINS, FRAMES_PER_WINDOW, HOP, KEYS, LOWEST_MIDI, Pitches, SAMPLE_RATE};

/// How frames become notes. The defaults are basic-pitch's.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteOptions {
    /// An onset starts a note where its peak reaches this (default 0.5).
    pub onset_threshold: f64,
    /// A note lasts while its activity stays at or above this (default 0.3).
    pub frame_threshold: f64,
    /// Notes this many frames long or shorter are dropped (default 11, about
    /// 128 ms).
    pub min_note_frames: usize,
    /// Also start notes where the activity jumps, not only at onset peaks
    /// (default on).
    pub infer_onsets: bool,
    /// After the onsets, start notes at the strongest activity left (default
    /// on).
    pub melodia: bool,
    /// Keys below this frequency in Hz are ignored (default none).
    pub min_frequency: Option<f64>,
    /// Keys at or above this frequency in Hz are ignored (default none).
    pub max_frequency: Option<f64>,
    /// Frames below the threshold a note may hold before it ends (default 11).
    pub energy_tolerance: usize,
}

impl Default for NoteOptions {
    fn default() -> Self {
        Self {
            onset_threshold: 0.5,
            frame_threshold: 0.3,
            min_note_frames: 11,
            infer_onsets: true,
            melodia: true,
            min_frequency: None,
            max_frequency: None,
            energy_tolerance: 11,
        }
    }
}

impl NoteOptions {
    /// `min_note_frames` for a shortest note in milliseconds, rounded as
    /// basic-pitch does (127.7 ms is 11 frames).
    pub fn frames_for_ms(ms: f64) -> usize {
        (ms / 1000.0 * (SAMPLE_RATE as f64 / HOP as f64)).round_ties_even() as usize
    }
}

/// A note in frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameNote {
    /// First frame.
    pub start: usize,
    /// The frame after the last.
    pub end: usize,
    /// Piano key, 0 for A0.
    pub key: usize,
    /// The mean note activity over the note, 0 to 1.
    pub amplitude: f32,
}

/// A note in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub start: f64,
    pub end: f64,
    /// MIDI note number, 21 (A0) to 108 (C8).
    pub pitch: u8,
    /// 0 to 1; as a MIDI velocity, `round(127 * amplitude)`.
    pub amplitude: f32,
    /// One per frame of the note, in thirds of a semitone from the key.
    pub bends: Vec<i32>,
}

/// The notes in a recording's frames, with pitch bends, in seconds, in the
/// order basic-pitch finds them.
pub fn notes(pitches: &Pitches, options: &NoteOptions) -> Vec<Note> {
    frame_notes(pitches.note.view(), pitches.onset.view(), options)
        .into_iter()
        .map(|n| Note {
            start: frame_time(n.start),
            end: frame_time(n.end),
            pitch: LOWEST_MIDI + n.key as u8,
            amplitude: n.amplitude,
            bends: pitch_bends(pitches.contour.view(), &n),
        })
        .collect()
}

/// Seconds at a frame of a whole recording, as basic-pitch times them: each
/// window of [`FRAMES_PER_WINDOW`] frames counted back by the part of a frame
/// a window is short of, plus its 1.8 ms.
pub fn frame_time(frame: usize) -> f64 {
    let hop = HOP as f64 / SAMPLE_RATE as f64;
    let window_samples = (SAMPLE_RATE as f64 * 2.0 - HOP as f64) / HOP as f64;
    let offset = hop * (FRAMES_PER_WINDOW as f64 - window_samples) + 0.0018;
    frame as f64 * hop - offset * (frame / FRAMES_PER_WINDOW) as f64
}

const LAST_KEY: usize = KEYS - 1;

/// The notes in note activity and onsets, `[frames, 88]` each.
pub fn frame_notes(
    note: ArrayView2<f32>,
    onset: ArrayView2<f32>,
    options: &NoteOptions,
) -> Vec<FrameNote> {
    let (n, keys) = note.dim();
    assert_eq!(keys, KEYS, "note activity has {keys} keys, not {KEYS}");
    assert_eq!(onset.dim(), (n, KEYS), "onsets and notes differ in shape");

    let mut frames = note.to_owned();
    let mut onsets = onset.mapv(f64::from);
    constrain(&mut frames, &mut onsets, options);
    if options.infer_onsets {
        onsets = inferred_onsets(&onsets, &frames);
    }
    let thresh = options.frame_threshold;
    let tol = options.energy_tolerance;
    let mut energy = frames.mapv(f64::from);
    let mut out = Vec::new();

    // Peaks in time at or over the onset threshold, latest first.
    let mut starts = Vec::new();
    for t in 1..n.saturating_sub(1) {
        for k in 0..KEYS {
            let v = onsets[[t, k]];
            if v > onsets[[t - 1, k]] && v > onsets[[t + 1, k]] && v >= options.onset_threshold {
                starts.push((t, k));
            }
        }
    }
    for &(start, k) in starts.iter().rev() {
        if start + 1 >= n {
            continue;
        }
        let mut i = start + 1;
        let mut below = 0;
        while i + 1 < n && below < tol {
            below = if energy[[i, k]] < thresh {
                below + 1
            } else {
                0
            };
            i += 1;
        }
        i -= below;
        if i - start <= options.min_note_frames {
            continue;
        }
        for t in start..i {
            clear(&mut energy, t, k);
        }
        out.push(FrameNote {
            start,
            end: i,
            key: k,
            amplitude: mean(&frames, start, i, k),
        });
    }

    if options.melodia {
        let mut rows = RowMax::new(&energy);
        while let Some((mid, k)) = rows.argmax_over(&energy, thresh) {
            energy[[mid, k]] = 0.0;
            rows.touch(mid);
            let mut i = mid + 1;
            let mut below = 0;
            while i + 1 < n && below < tol {
                below = if energy[[i, k]] < thresh {
                    below + 1
                } else {
                    0
                };
                clear(&mut energy, i, k);
                rows.touch(i);
                i += 1;
            }
            let end = i - 1 - below;
            let mut i = mid as isize - 1;
            let mut below = 0;
            while i > 0 && below < tol {
                let t = i as usize;
                below = if energy[[t, k]] < thresh {
                    below + 1
                } else {
                    0
                };
                clear(&mut energy, t, k);
                rows.touch(t);
                i -= 1;
            }
            let start = (i + 1) as usize + below;
            if end <= start || end - start <= options.min_note_frames {
                continue;
            }
            out.push(FrameNote {
                start,
                end,
                key: k,
                amplitude: mean(&frames, start, end, k),
            });
        }
    }
    out
}

/// Zeroes a key's energy at a frame, and its neighbours'.
fn clear(energy: &mut Array2<f64>, t: usize, k: usize) {
    energy[[t, k]] = 0.0;
    if k < LAST_KEY {
        energy[[t, k + 1]] = 0.0;
    }
    if k > 0 {
        energy[[t, k - 1]] = 0.0;
    }
}

fn mean(frames: &Array2<f32>, start: usize, end: usize, k: usize) -> f32 {
    let sum: f64 = (start..end).map(|t| frames[[t, k]] as f64).sum();
    (sum / (end - start) as f64) as f32
}

/// Keys outside the frequency limits set to zero, as `constrain_frequency`.
fn constrain(frames: &mut Array2<f32>, onsets: &mut Array2<f64>, o: &NoteOptions) {
    let key =
        |hz: f64| ((12.0 * (hz / 440.0).log2() + 69.0) - LOWEST_MIDI as f64).round_ties_even();
    let clamp = |k: f64| k.clamp(0.0, KEYS as f64) as usize;
    if let Some(hz) = o.max_frequency {
        let from = clamp(key(hz));
        frames.slice_mut(ndarray::s![.., from..]).fill(0.0);
        onsets.slice_mut(ndarray::s![.., from..]).fill(0.0);
    }
    if let Some(hz) = o.min_frequency {
        let to = clamp(key(hz));
        frames.slice_mut(ndarray::s![.., ..to]).fill(0.0);
        onsets.slice_mut(ndarray::s![.., ..to]).fill(0.0);
    }
}

/// The onsets, or where the activity rises more, scaled to the onsets' peak:
/// the smaller of the rises over one and two frames, none in the first two.
fn inferred_onsets(onsets: &Array2<f64>, frames: &Array2<f32>) -> Array2<f64> {
    let (n, keys) = frames.dim();
    let at = |t: isize, k: usize| {
        if t < 0 {
            0.0
        } else {
            frames[[t as usize, k]] as f64
        }
    };
    let mut diff = Array2::<f64>::zeros((n, keys));
    for t in 2..n {
        for k in 0..keys {
            let ti = t as isize;
            let d = (at(ti, k) - at(ti - 1, k)).min(at(ti, k) - at(ti - 2, k));
            diff[[t, k]] = d.max(0.0);
        }
    }
    let top_diff = diff.iter().cloned().fold(0.0, f64::max);
    let top_onset = onsets.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if top_diff > 0.0 {
        diff.mapv_inplace(|d| top_onset * d / top_diff);
    }
    let mut out = onsets.clone();
    out.zip_mut_with(&diff, |o, &d| *o = o.max(d));
    out
}

/// Each row's largest value, kept up to date as rows change, so the melodia
/// pass finds the largest value left without reading every frame each time.
struct RowMax {
    max: Vec<f64>,
}

impl RowMax {
    fn new(energy: &Array2<f64>) -> Self {
        let max = energy
            .rows()
            .into_iter()
            .map(|r| r.fold(f64::NEG_INFINITY, |a, &b| a.max(b)))
            .collect();
        Self { max }
    }

    fn touch(&mut self, t: usize) {
        self.max[t] = f64::NAN;
    }

    /// The first (frame, key) holding the largest value, if over `thresh`.
    fn argmax_over(&mut self, energy: &Array2<f64>, thresh: f64) -> Option<(usize, usize)> {
        let mut best: Option<(f64, usize)> = None;
        for t in 0..self.max.len() {
            if self.max[t].is_nan() {
                self.max[t] = energy.row(t).fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            }
            if best.is_none_or(|(v, _)| self.max[t] > v) {
                best = Some((self.max[t], t));
            }
        }
        let (v, t) = best?;
        if v <= thresh {
            return None;
        }
        let k = energy.row(t).iter().position(|&x| x == v)?;
        Some((t, k))
    }
}

/// A note's pitch bends from the contour: at each frame, the contour's
/// strongest bin within 25 bins of the key, weighed by a Gaussian (standard
/// deviation 5 bins), in bins from the key's own.
pub fn pitch_bends(contour: ArrayView2<f32>, note: &FrameNote) -> Vec<i32> {
    const TOL: usize = 25;
    const LEN: usize = 2 * TOL + 1;
    let gauss: Vec<f64> = (0..LEN)
        .map(|i| {
            let x = i as f64 - TOL as f64;
            (-0.5 * (x / 5.0).powi(2)).exp()
        })
        .collect();
    let bin = 3 * note.key;
    let lo = bin.saturating_sub(TOL);
    let hi = (bin + TOL + 1).min(CONTOUR_BINS);
    let g0 = TOL.saturating_sub(bin);
    let shift = TOL as i32 - g0 as i32;
    (note.start..note.end)
        .map(|t| {
            let mut best = (f64::NEG_INFINITY, 0usize);
            for (j, c) in (lo..hi).enumerate() {
                let v = contour[[t, c]] as f64 * gauss[g0 + j];
                if v > best.0 {
                    best = (v, j);
                }
            }
            best.1 as i32 - shift
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_follow_basic_pitch() {
        assert_eq!(frame_time(0), 0.0);
        assert!((frame_time(171) - 171.0 * 256.0 / 22050.0).abs() < 1e-12);
        // The second window's frames are counted back by (172 - 43844/256)
        // frames and 1.8 ms.
        let back = 256.0 / 22050.0 * (172.0 - 43844.0 / 256.0) + 0.0018;
        assert!((frame_time(172) - (172.0 * 256.0 / 22050.0 - back)).abs() < 1e-12);
        assert_eq!(NoteOptions::frames_for_ms(127.7), 11);
    }

    #[test]
    fn a_held_key_is_one_note() {
        let mut note = Array2::<f32>::zeros((60, KEYS));
        let mut onset = Array2::<f32>::zeros((60, KEYS));
        note.slice_mut(ndarray::s![10..40, 39]).fill(0.75);
        onset[[10, 39]] = 0.875;
        let got = frame_notes(note.view(), onset.view(), &NoteOptions::default());
        assert_eq!(
            got,
            vec![FrameNote {
                start: 10,
                end: 40,
                key: 39,
                amplitude: 0.75
            }]
        );
    }
}
