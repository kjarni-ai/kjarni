//! The log-mel spectrogram, as torchlibrosa computes it: a periodic Hann
//! window, the power spectrum, the mel weights stored with the model, and
//! decibels with a floor of -100.

use anyhow::{Result, ensure};
use kjarni_transformers::audio::hann_window;
use ndarray::Array2;

pub struct LogMel {
    hann: Vec<f32>,
    /// Each mel bin's first frequency bin and its weights from there on.
    filters: Vec<(usize, Vec<f32>)>,
    /// `cos` and `-sin` of `2π · k / n` for the first half turn.
    twiddles: Vec<(f32, f32)>,
}

impl LogMel {
    /// `mel` is `[n_fft / 2 + 1, bins]`.
    pub fn new(mel: Array2<f32>) -> Result<Self> {
        let n = (mel.nrows().max(1) - 1) * 2;
        ensure!(
            n.is_power_of_two() && n > super::HOP,
            "the mel weights have {} frequencies, expected a power of two and one",
            mel.nrows()
        );
        let filters = mel
            .columns()
            .into_iter()
            .map(|c| {
                let first = c.iter().position(|&v| v != 0.0).unwrap_or(0);
                let end = c.iter().rposition(|&v| v != 0.0).map_or(first, |e| e + 1);
                (first, c.iter().take(end).skip(first).copied().collect())
            })
            .collect();
        let twiddles = (0..n / 2)
            .map(|k| {
                let angle = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        Ok(Self {
            hann: hann_window(n),
            filters,
            twiddles,
        })
    }

    pub fn window(&self) -> usize {
        self.hann.len()
    }

    pub fn bins(&self) -> usize {
        self.filters.len()
    }

    /// One frame, from the first [`window`](Self::window) samples of `audio`.
    pub fn frame(&self, audio: &[f32], out: &mut [f32]) {
        let n = self.window();
        let bits = n.trailing_zeros();
        let mut z = vec![(0.0f32, 0.0f32); n];
        for (i, (x, w)) in audio[..n].iter().zip(&self.hann).enumerate() {
            z[i.reverse_bits() >> (usize::BITS - bits)].0 = x * w;
        }
        self.fft(&mut z);
        let power: Vec<f32> = z[..=n / 2].iter().map(|(r, i)| r * r + i * i).collect();
        for (v, (first, weights)) in out.iter_mut().zip(&self.filters) {
            let sum: f32 = weights
                .iter()
                .zip(&power[*first..])
                .map(|(w, p)| w * p)
                .sum();
            *v = 10.0 * sum.max(1e-10).log10();
        }
    }

    /// A radix-2 transform in place, its input in bit-reversed order.
    fn fft(&self, z: &mut [(f32, f32)]) {
        let n = z.len();
        let mut half = 1;
        while half < n {
            let stride = n / (2 * half);
            for block in z.chunks_exact_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                for (k, (a, b)) in a.iter_mut().zip(b).enumerate() {
                    let (c, s) = self.twiddles[k * stride];
                    let t = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                    *b = (a.0 - t.0, a.1 - t.1);
                    *a = (a.0 + t.0, a.1 + t.1);
                }
            }
            half *= 2;
        }
    }
}
