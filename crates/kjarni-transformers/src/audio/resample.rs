//! Band-limited resampling, as `torchaudio.functional.resample` computes it:
//! a windowed-sinc FIR filter per output phase.
//!
//! [`resample`] and the streaming [`Resampler`] bring audio to the models'
//! rate with a Kaiser-windowed sinc 64 zero crossings wide, resampy's
//! `kaiser_best`, as torchaudio computes it with
//! `resampling_method="sinc_interp_kaiser"`. Going down, what lies above the
//! new rate's Nyquist frequency is filtered out instead of folding back into
//! the band, as it does with linear interpolation; a shorter filter, such as
//! torchaudio's default six zero crossings, lets enough through that the
//! diarizer can hear two voices as one.
//!
//! [`SincResampler`] takes any of torchaudio's settings for a whole signal
//! at once, as a strided convolution.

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

/// Zero crossings of the sinc on each side, torchaudio's `lowpass_filter_width`.
const ZERO_CROSSINGS: f64 = 64.0;
/// The cutoff as a fraction of the lower rate's Nyquist frequency.
const ROLLOFF: f64 = 0.9475937167399596;
/// The Kaiser window's shape.
const BETA: f64 = 14.769656459379492;

/// `samples` at `from` Hz resampled to `to` Hz: `ceil(len * to / from)`
/// samples, torchaudio's `resample` with resampy's `kaiser_best` settings to
/// within float rounding.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    let mut resampler = Resampler::new(from, to);
    let mut out = resampler.push(samples);
    out.extend(resampler.finish());
    out
}

/// [`resample`] for a stream that arrives in pieces: the pieces together give
/// what resampling the whole would. Each output sample waits for the input up
/// to 64 periods of the lower rate after it, 4 ms at 16 kHz.
pub struct Resampler {
    /// The rates divided by their greatest common divisor.
    from: u64,
    to: u64,
    /// For each of the `to` phases, the input sample its first tap reads,
    /// relative to the first sample of its block of `from`, and the taps.
    phases: Vec<(i64, Vec<f32>)>,
    /// Input not yet used up, starting at input sample `base`, which may be
    /// before the first: those are zeros.
    pending: Vec<f32>,
    base: i64,
    /// The next output sample to write.
    next: u64,
    total_in: u64,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        let g = (gcd(from as usize, to as usize) as u64).max(1);
        let (from, to) = (from as u64 / g, to as u64 / g);
        let phases = if from == to {
            Vec::new()
        } else {
            (0..to).map(|p| taps(from, to, p)).collect()
        };
        let base = phases.iter().map(|(s, _)| *s).min().unwrap_or(0).min(0);
        Self {
            from,
            to,
            pending: vec![0.0; (-base) as usize],
            phases,
            base,
            next: 0,
            total_in: 0,
        }
    }

    /// The output samples `input` completes, possibly none.
    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if self.from == self.to {
            return input.to_vec();
        }
        self.total_in += input.len() as u64;
        self.pending.extend_from_slice(input);
        let available = self.total_in as i64;
        let mut out = Vec::new();
        loop {
            let (first, taps) = self.phase(self.next);
            if first + taps.len() as i64 > available {
                break;
            }
            out.push(self.sample(self.next));
            self.next += 1;
        }
        self.drop_used();
        out
    }

    /// The last output samples, which read past the end of the input: zeros
    /// there, as torchaudio pads.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.from == self.to || self.total_in == 0 {
            return Vec::new();
        }
        let total_out = (self.total_in * self.to).div_ceil(self.from);
        let mut out = Vec::new();
        while self.next < total_out {
            let (first, taps) = self.phase(self.next);
            let end = first + taps.len() as i64;
            let have = self.base + self.pending.len() as i64;
            if end > have {
                self.pending
                    .resize(self.pending.len() + (end - have) as usize, 0.0);
            }
            out.push(self.sample(self.next));
            self.next += 1;
        }
        out
    }

    /// Output sample `i`'s first input sample, and its taps.
    fn phase(&self, i: u64) -> (i64, &[f32]) {
        let (block, phase) = (i / self.to, i % self.to);
        let (offset, taps) = &self.phases[phase as usize];
        ((block * self.from) as i64 + offset, taps)
    }

    fn sample(&self, i: u64) -> f32 {
        let (first, taps) = self.phase(i);
        let start = (first - self.base) as usize;
        dot(&self.pending[start..start + taps.len()], taps)
    }

    /// Forgets the input no output sample from `next` on reads.
    fn drop_used(&mut self) {
        let (first, _) = self.phase(self.next);
        let keep_from = first.min(self.base + self.pending.len() as i64);
        if keep_from > self.base {
            self.pending.drain(..(keep_from - self.base) as usize);
            self.base = keep_from;
        }
    }
}

/// Phase `phase`'s first input sample, relative to its block's first, and its
/// taps: torchaudio's `_get_sinc_resample_kernel` with `sinc_interp_kaiser`,
/// keeping only the taps inside the window; outside it torchaudio's are zero
/// to within 1e-20.
fn taps(from: u64, to: u64, phase: u64) -> (i64, Vec<f32>) {
    let base_freq = from.min(to) as f64 * ROLLOFF;
    let width = (ZERO_CROSSINGS * from as f64 / base_freq).ceil() as i64;
    let scale = base_freq / from as f64;
    let mut first = None;
    let mut taps = Vec::new();
    for k in -width..width + from as i64 {
        // Distance from the output sample to input sample k, in periods of
        // the cutoff.
        let t = (k as f64 / from as f64 - phase as f64 / to as f64) * base_freq;
        if t.abs() >= ZERO_CROSSINGS {
            if first.is_some() {
                break;
            }
            continue;
        }
        first.get_or_insert(k);
        let window =
            bessel_i0(BETA * (1.0 - (t / ZERO_CROSSINGS).powi(2)).sqrt()) / bessel_i0(BETA);
        let x = t * std::f64::consts::PI;
        let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
        taps.push((sinc * window * scale) as f32);
    }
    (first.unwrap_or(0), taps)
}

/// `a · b`, in eight running sums so that it vectorises.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a8
        .remainder()
        .iter()
        .zip(b8.remainder())
        .map(|(x, w)| x * w)
        .sum();
    for (x, w) in a8.zip(b8) {
        for i in 0..8 {
            sums[i] += x[i] * w[i];
        }
    }
    sums.iter().sum::<f32>() + tail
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

#[cfg(test)]
mod stream_tests {
    use super::*;

    /// A chirp toward the input's Nyquist frequency over noise from an LCG,
    /// as `ref.py` builds it for torchaudio.
    fn signal(n: usize) -> Vec<f32> {
        let mut state: u64 = 12345;
        (0..n)
            .map(|i| {
                state = (state * 1664525 + 1013904223) % (1 << 32);
                let i = i as f64;
                (0.5 * (0.0005 * i * i).sin() + 0.3 * (state as f64 / 4294967296.0 - 0.5)) as f32
            })
            .collect()
    }

    /// `torchaudio.functional.resample(signal(4417), from, to,
    /// lowpass_filter_width=64, rolloff=0.9475937167399596,
    /// resampling_method="sinc_interp_kaiser", beta=14.769656459379492)` from
    /// torchaudio 2.11.1 (torch 2.16.0, CPU): its length, its energy and
    /// samples at the start, middle and end.
    #[allow(clippy::type_complexity)]
    const TORCHAUDIO: &[((u32, u32), usize, f64, &[(usize, f32)])] = &[
        (
            (24000, 16000),
            2945,
            182.786056,
            &[
                (0, -1.2758532e-01),
                (1, -8.8116057e-02),
                (2, 9.3066722e-02),
                (7, 1.8202957e-02),
                (981, 3.7119171e-01),
                (1472, 9.3679577e-03),
                (2942, -4.4707420e-01),
                (2943, 3.7379390e-01),
                (2944, -2.0136516e-01),
            ],
        ),
        (
            (44100, 16000),
            1603,
            51.709142,
            &[
                (0, -8.7542139e-02),
                (1, 5.0145853e-03),
                (2, 2.0961728e-02),
                (7, 1.9053869e-01),
                (534, -4.6679359e-02),
                (801, 2.9307108e-02),
                (1600, 3.8882751e-02),
                (1601, 3.2644253e-02),
                (1602, -2.3711018e-02),
            ],
        ),
        (
            (48000, 16000),
            1473,
            43.584114,
            &[
                (0, -7.8645580e-02),
                (1, 6.2772334e-03),
                (2, 1.8288977e-02),
                (7, 1.7432240e-01),
                (491, -6.7322284e-02),
                (736, 1.8629903e-02),
                (1470, 2.1460677e-02),
                (1471, 4.2367667e-02),
                (1472, -4.2171754e-02),
            ],
        ),
        (
            (22050, 16000),
            3206,
            230.818476,
            &[
                (0, -1.3105614e-01),
                (1, -1.0453060e-01),
                (2, 8.3887875e-02),
                (7, -5.2558143e-02),
                (1068, 2.3661979e-01),
                (1603, 1.7040539e-01),
                (3203, 2.6566672e-01),
                (3204, 2.5650633e-02),
                (3205, -2.2202848e-01),
            ],
        ),
        (
            (48000, 24000),
            2209,
            98.033859,
            &[
                (0, -1.3548842e-01),
                (1, -6.6045541e-03),
                (2, 4.8719697e-02),
                (7, 2.0837516e-02),
                (736, 2.7742986e-02),
                (1104, 2.4160804e-02),
                (2206, 1.3211295e-02),
                (2207, 1.9123107e-03),
                (2208, 8.9035928e-03),
            ],
        ),
        (
            (8000, 16000),
            8834,
            1061.863020,
            &[
                (0, -1.5093020e-01),
                (1, -1.9576427e-01),
                (2, -1.3752243e-01),
                (7, 1.1860816e-01),
                (2944, 1.4556500e-01),
                (4417, 3.1147408e-01),
                (8831, -1.0656598e-01),
                (8832, -3.9819306e-01),
                (8833, -2.8132278e-01),
            ],
        ),
        (
            (16000, 48000),
            13251,
            1592.790930,
            &[
                (0, -1.5093020e-01),
                (1, -1.9210482e-01),
                (2, -1.8680531e-01),
                (7, 9.9105462e-03),
                (4417, -1.2241213e-01),
                (6625, 1.3055435e-01),
                (13248, -3.9819306e-01),
                (13249, -3.5566756e-01),
                (13250, -1.9024980e-01),
            ],
        ),
    ];

    #[test]
    fn resampling_matches_torchaudio() {
        let x = signal(4417);
        for &((from, to), len, energy, values) in TORCHAUDIO {
            let y = resample(&x, from, to);
            assert_eq!(y.len(), len, "{from} -> {to}");
            let got: f64 = y.iter().map(|&v| (v as f64) * (v as f64)).sum();
            assert!(
                (got - energy).abs() < 1e-4 * energy,
                "{from} -> {to}: energy {got}, not {energy}"
            );
            for &(i, want) in values {
                assert!(
                    (y[i] - want).abs() < 1e-5,
                    "{from} -> {to}: sample {i} is {}, not {want}",
                    y[i]
                );
            }
        }
    }

    #[test]
    fn a_stream_in_pieces_is_resampled_as_the_whole() {
        let x = signal(4417);
        for (from, to) in [
            (24000, 16000),
            (44100, 16000),
            (16000, 48000),
            (48000, 48000),
        ] {
            let whole = resample(&x, from, to);
            for piece in [1, 7, 160, 1000, 4417] {
                let mut r = Resampler::new(from, to);
                let mut streamed = r.push(&[]);
                for chunk in x.chunks(piece) {
                    streamed.extend(r.push(chunk));
                }
                streamed.extend(r.finish());
                assert_eq!(streamed, whole, "{from} -> {to} in pieces of {piece}");
            }
        }
    }

    fn tone(hz: f64, rate: u32, seconds: f64) -> Vec<f32> {
        (0..(rate as f64 * seconds) as usize)
            .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    /// RMS away from the edges, where the filter reads the zeros around the
    /// signal.
    fn rms(y: &[f32]) -> f64 {
        let mid = &y[y.len() / 10..y.len() * 9 / 10];
        (mid.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / mid.len() as f64).sqrt()
    }

    #[test]
    fn a_tone_above_the_new_nyquist_frequency_is_filtered_out() {
        // 10 kHz at 24 kHz is past 16 kHz's 8 kHz: linear interpolation
        // folds it back to 6 kHz at about half its level (an RMS near 0.35).
        // torchaudio's filter leaves it more than 40 dB down.
        for (hz, from) in [(10_000.0, 24_000), (12_000.0, 44_100), (12_000.0, 48_000)] {
            let y = resample(&tone(hz, from, 0.5), from, 16_000);
            assert!(rms(&y) < 7e-3, "{hz} Hz at {from}: rms {}", rms(&y));
        }
    }

    #[test]
    fn a_tone_in_the_band_passes_unchanged() {
        let sine = std::f64::consts::FRAC_1_SQRT_2;
        for (from, to) in [(24_000, 16_000), (44_100, 16_000), (16_000, 48_000)] {
            let y = resample(&tone(1_000.0, from, 0.5), from, to);
            assert!(
                (rms(&y) - sine).abs() < 1e-3,
                "{from} -> {to}: rms {}",
                rms(&y)
            );
            let want = tone(1_000.0, to, 0.5);
            let n = want.len().min(y.len());
            let off = y[n / 10..n * 9 / 10]
                .iter()
                .zip(&want[n / 10..n * 9 / 10])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(off < 2e-3, "{from} -> {to}: off by {off}");
        }
    }

    #[test]
    fn the_same_rate_and_no_input_are_left_alone() {
        let x = signal(100);
        assert_eq!(resample(&x, 16_000, 16_000), x);
        assert!(resample(&[], 24_000, 16_000).is_empty());
        let mut r = Resampler::new(24_000, 16_000);
        assert!(r.push(&[]).is_empty());
        assert!(r.finish().is_empty());
    }
}
