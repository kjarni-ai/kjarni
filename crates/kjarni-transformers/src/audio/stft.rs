//! A short-time Fourier transform and its inverse, as `torch.stft` and
//! `torch.istft` compute them with `center=True` and a periodic Hann window
//! as long as the frame.
//!
//! The transforms are plain DFTs as matrix products, which for the short
//! frames vocoders use (Kokoro's are 20 samples) is as fast as an FFT.

use ndarray::{Array2, ArrayView2, Axis, s};

/// A periodic Hann window, as `torch.hann_window(n)`.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            (0.5 - 0.5 * angle.cos()) as f32
        })
        .collect()
}

/// `cos` and `sin` of `2π · k · i / n` for `i` in the frame and `k` up to
/// `n / 2`, `[n, n/2 + 1]`. Angles are reduced mod `n` and computed in f64,
/// and the quarter turns are exact, so the DC and Nyquist bins of a real
/// signal have an imaginary part of exactly zero, as an FFT gives them.
fn dft_tables(n: usize) -> (Array2<f32>, Array2<f32>) {
    let bins = n / 2 + 1;
    let mut cos = Array2::<f32>::zeros((n, bins));
    let mut sin = Array2::<f32>::zeros((n, bins));
    for i in 0..n {
        for k in 0..bins {
            let turn = (k * i) % n;
            let (c, s) = if (4 * turn).is_multiple_of(n) {
                match 4 * turn / n {
                    0 => (1.0, 0.0),
                    1 => (0.0, 1.0),
                    2 => (-1.0, 0.0),
                    _ => (0.0, -1.0),
                }
            } else {
                let angle = 2.0 * std::f64::consts::PI * turn as f64 / n as f64;
                (angle.cos(), angle.sin())
            };
            cos[[i, k]] = c as f32;
            sin[[i, k]] = s as f32;
        }
    }
    (cos, sin)
}

/// Magnitude and phase of the STFT of `signal`, each `[frames, n_fft/2 + 1]`
/// with `frames = len / hop + 1`: `torch.stft(signal, n_fft, hop, n_fft,
/// window=hann_window(n_fft), center=True, pad_mode="reflect")`, then
/// `abs` and `angle`. Imaginary parts that are zero in exact arithmetic are
/// zero here, where an FFT leaves rounding noise whose sign turns a phase of
/// π into -π.
pub fn stft_magnitude_phase(
    signal: &[f32],
    n_fft: usize,
    hop: usize,
) -> (Array2<f32>, Array2<f32>) {
    let pad = n_fft / 2;
    let n = signal.len();
    assert!(
        n > pad,
        "a signal of {n} samples is too short to reflect {pad}"
    );
    let padded: Vec<f32> = (0..n + 2 * pad)
        .map(|i| {
            let j = i as isize - pad as isize;
            let j = if j < 0 {
                -j
            } else if j as usize >= n {
                2 * (n as isize - 1) - j
            } else {
                j
            };
            signal[j as usize]
        })
        .collect();
    let frames = (padded.len() - n_fft) / hop + 1;
    let window = hann_window(n_fft);
    let mut windowed = Array2::<f32>::zeros((frames, n_fft));
    for (t, mut row) in windowed.axis_iter_mut(Axis(0)).enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            *v = padded[t * hop + i] * window[i];
        }
    }
    let (cos, sin) = dft_tables(n_fft);
    let re = windowed.dot(&cos);
    let im = windowed.dot(&sin);
    let bins = n_fft / 2 + 1;
    let mut magnitude = Array2::<f32>::zeros((frames, bins));
    let mut phase = Array2::<f32>::zeros((frames, bins));
    for t in 0..frames {
        for k in 0..bins {
            // A real signal's DC and Nyquist bins have no imaginary part, and
            // nor does the first frame, which reflection makes symmetric
            // about its centre. Their phase is set rather than left to
            // `atan2`, whose π is one unit in the last place short on some
            // platforms.
            let (r, i) = (re[[t, k]], -im[[t, k]]);
            if t == 0 || k == 0 || 2 * k == n_fft {
                magnitude[[t, k]] = r.abs();
                phase[[t, k]] = if r.is_sign_negative() {
                    std::f32::consts::PI
                } else {
                    0.0
                };
            } else {
                magnitude[[t, k]] = r.hypot(i);
                phase[[t, k]] = i.atan2(r);
            }
        }
    }
    (magnitude, phase)
}

/// The signal whose STFT has `magnitude` and `phase`, each
/// `[frames, n_fft/2 + 1]`: `torch.istft(magnitude * exp(1j * phase), n_fft,
/// hop, n_fft, window=hann_window(n_fft), center=True)`, `hop * (frames - 1)`
/// samples.
pub fn istft(
    magnitude: ArrayView2<f32>,
    phase: ArrayView2<f32>,
    n_fft: usize,
    hop: usize,
) -> Vec<f32> {
    let (frames, bins) = magnitude.dim();
    assert_eq!(bins, n_fft / 2 + 1, "{bins} bins for a {n_fft}-point frame");
    assert_eq!(phase.dim(), magnitude.dim());

    // irfft: the DC and Nyquist bins count once, the others twice, and their
    // imaginary parts are ignored.
    let mut re = Array2::<f32>::zeros((frames, bins));
    let mut im = Array2::<f32>::zeros((frames, bins));
    for t in 0..frames {
        for k in 0..bins {
            let (m, p) = (magnitude[[t, k]], phase[[t, k]]);
            let (r, i) = (m * p.cos(), m * p.sin());
            let edge = k == 0 || 2 * k == n_fft;
            let weight = if edge { 1.0 } else { 2.0 } / n_fft as f32;
            re[[t, k]] = r * weight;
            im[[t, k]] = if edge { 0.0 } else { i * weight };
        }
    }
    let (cos, sin) = dft_tables(n_fft);
    let samples = re.dot(&cos.t()) - im.dot(&sin.t());

    let window = hann_window(n_fft);
    let total = n_fft + hop * (frames - 1);
    let mut out = vec![0.0f32; total];
    let mut envelope = vec![0.0f32; total];
    for t in 0..frames {
        let row = samples.slice(s![t, ..]);
        for i in 0..n_fft {
            out[t * hop + i] += row[i] * window[i];
            envelope[t * hop + i] += window[i] * window[i];
        }
    }
    let start = n_fft / 2;
    let end = total - n_fft / 2;
    out[start..end]
        .iter()
        .zip(&envelope[start..end])
        .map(|(&v, &e)| v / e)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signal survives the round trip, away from its reflected edges.
    #[test]
    fn istft_inverts_stft() {
        let signal: Vec<f32> = (0..400)
            .map(|i| (i as f32 * 0.37).sin() + 0.3 * (i as f32 * 1.91).cos())
            .collect();
        let (magnitude, phase) = stft_magnitude_phase(&signal, 20, 5);
        assert_eq!(magnitude.dim(), (81, 11));
        let back = istft(magnitude.view(), phase.view(), 20, 5);
        assert_eq!(back.len(), 400);
        for (a, b) in signal.iter().zip(&back) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }

    /// The DC bin of a signal with a negative mean has phase +π, not -π.
    #[test]
    fn dc_phase_is_pi_for_a_negative_sum() {
        let signal = vec![-1.0f32; 50];
        let (_, phase) = stft_magnitude_phase(&signal, 20, 5);
        assert_eq!(phase[[3, 0]], std::f32::consts::PI);
    }
}
