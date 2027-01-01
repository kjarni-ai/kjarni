//! Band-limited resampling, as `torchaudio.functional.resample` computes it:
//! a windowed-sinc FIR filter per output phase, applied as a strided
//! convolution.

use rayon::prelude::*;

/// The window of a [`SincResampler`]'s filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SincWindow {
    /// `sinc_interp_hann`, torchaudio's default.
    Hann,
    /// `sinc_interp_kaiser` with this `beta`.
    Kaiser(f64),
}

/// torchaudio's resampler between two integer rates, with its filter built
/// once.
#[derive(Debug, Clone)]
pub struct SincResampler {
    /// `orig_freq / gcd`: input samples per block.
    orig: usize,
    /// `new_freq / gcd`: output samples per block.
    new: usize,
    /// Zeros of padding before the signal; the filter spans `2 * width + orig`.
    width: usize,
    /// `[new][2 * width + orig]`.
    kernels: Vec<Vec<f32>>,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The modified Bessel function of the first kind, order 0, by its power
/// series.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..500 {
        term *= quarter / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

impl SincResampler {
    /// `torchaudio.functional.resample(x, from, to, lowpass_filter_width,
    /// rolloff, resampling_method)`; torchaudio's defaults are a width of 6, a
    /// rolloff of 0.99 and [`SincWindow::Hann`].
    pub fn new(
        from: u32,
        to: u32,
        lowpass_filter_width: usize,
        rolloff: f64,
        window: SincWindow,
    ) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        assert!(
            lowpass_filter_width > 0,
            "the filter width must be positive"
        );
        let g = gcd(from as usize, to as usize);
        let (orig, new) = (from as usize / g, to as usize / g);
        let lpw = lowpass_filter_width as f64;
        let base = orig.min(new) as f64 * rolloff;
        let width = (lpw * orig as f64 / base).ceil() as usize;
        let taps = 2 * width + orig;
        // torch.i0 of a float32 scalar.
        let i0_beta = match window {
            SincWindow::Kaiser(beta) => bessel_i0(beta as f32 as f64) as f32 as f64,
            SincWindow::Hann => 1.0,
        };
        let scale = base / orig as f64;
        let kernels = (0..new)
            .map(|p| {
                // `arange(0, -new, -1) / new` is a float32 division.
                let phase = (-(p as f32) / new as f32) as f64;
                (0..taps)
                    .map(|j| {
                        let idx = (j as f64 - width as f64) / orig as f64;
                        let t = ((phase + idx) * base).clamp(-lpw, lpw);
                        let w = match window {
                            SincWindow::Hann => {
                                let c = (t * std::f64::consts::PI / lpw / 2.0).cos();
                                c * c
                            }
                            SincWindow::Kaiser(beta) => {
                                let r = t / lpw;
                                bessel_i0(beta * (1.0 - r * r).sqrt()) / i0_beta
                            }
                        };
                        let t = t * std::f64::consts::PI;
                        let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                        (sinc * (w * scale)) as f32
                    })
                    .collect()
            })
            .collect();
        Self {
            orig,
            new,
            width,
            kernels,
        }
    }

    /// torchaudio's defaults: a Hann-windowed filter 6 zero crossings wide,
    /// rolling off at 99% of the lower Nyquist frequency.
    pub fn default_for(from: u32, to: u32) -> Self {
        Self::new(from, to, 6, 0.99, SincWindow::Hann)
    }

    /// How many samples `len` input samples become: `ceil(new * len / orig)`.
    pub fn output_len(&self, len: usize) -> usize {
        (self.new as f64 * len as f64 / self.orig as f64).ceil() as usize
    }

    /// Resamples `signal`.
    pub fn process(&self, signal: &[f32]) -> Vec<f32> {
        if self.orig == self.new {
            return signal.to_vec();
        }
        let len = signal.len();
        let taps = 2 * self.width + self.orig;
        // Zero-padded by `width` before and `width + orig` after.
        let at = |i: usize| -> f32 {
            let j = i as isize - self.width as isize;
            if j >= 0 && (j as usize) < len {
                signal[j as usize]
            } else {
                0.0
            }
        };
        let blocks = (len + 2 * self.width + self.orig - taps) / self.orig + 1;
        let target = self.output_len(len);
        let mut out = vec![0.0f32; blocks * self.new];
        out.par_chunks_mut(self.new)
            .enumerate()
            .for_each(|(block, outs)| {
                let start = block * self.orig;
                let interior = start >= self.width && start + taps <= len + self.width;
                for (o, kernel) in outs.iter_mut().zip(&self.kernels) {
                    let mut acc = 0.0f32;
                    if interior {
                        let x = &signal[start - self.width..start - self.width + taps];
                        for (a, b) in x.iter().zip(kernel) {
                            acc += a * b;
                        }
                    } else {
                        for (j, b) in kernel.iter().enumerate() {
                            acc += at(start + j) * b;
                        }
                    }
                    *o = acc;
                }
            });
        out.truncate(target);
        out
    }
}

/// `torchaudio.functional.resample(signal, from, to)` with its defaults.
pub fn resample_sinc(signal: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return signal.to_vec();
    }
    SincResampler::default_for(from, to).process(signal)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// I0 against torch.i0 in float64.
    #[test]
    fn bessel_i0_matches_scipy() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-15);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-14);
        assert!((bessel_i0(14.769_656_459_379_492) / 271_903.640_681_456_6 - 1.0).abs() < 1e-13);
    }

    /// The lengths torchaudio gives, and a constant stays constant away from
    /// the edges.
    #[test]
    fn lengths_and_a_constant_signal() {
        let r = SincResampler::default_for(44_100, 24_000);
        assert_eq!(r.output_len(352_800), 192_000);
        assert_eq!(r.output_len(1), 1);
        let out = r.process(&vec![0.5; 44_100]);
        assert_eq!(out.len(), 24_000);
        for v in &out[100..23_900] {
            assert!((v - 0.5).abs() < 2e-3, "{v}");
        }
        let up = SincResampler::new(22_050, 44_100, 64, 0.95, SincWindow::Kaiser(14.77));
        assert_eq!(up.process(&[0.0; 1001]).len(), 2002);
    }
}
