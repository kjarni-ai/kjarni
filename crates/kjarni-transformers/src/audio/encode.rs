//! Mono audio written as WAV, raw PCM, FLAC, Opus or MP3.
//!
//! Every encoder is pure Rust, so this builds wherever Kjarni does without a C
//! toolchain: FLAC with `flacenc` (Apache-2.0), Opus in Ogg with `opus-pure`
//! (BSD-3-Clause), MP3 with `rusty_mp3` (Apache-2.0). The compressed formats
//! are left out of the browser build, where WAV and PCM remain.

use std::fmt;
use std::str::FromStr;

use anyhow::{Result, anyhow};

/// A format Kjarni can write audio in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioFormat {
    /// 16-bit PCM WAV.
    Wav,
    /// 32-bit float WAV: the samples exactly as made.
    WavFloat,
    /// 16-bit little-endian samples with no header, as OpenAI's `pcm`.
    Pcm,
    /// Lossless, about half the size of a 16-bit WAV for speech.
    Flac,
    /// Opus in an Ogg file: the smallest for speech at a given quality.
    Opus,
    /// MP3, which everything plays.
    Mp3,
}

impl AudioFormat {
    /// Every format, in the order they are listed to users.
    pub const ALL: [AudioFormat; 6] = [
        AudioFormat::Wav,
        AudioFormat::WavFloat,
        AudioFormat::Pcm,
        AudioFormat::Flac,
        AudioFormat::Opus,
        AudioFormat::Mp3,
    ];

    /// The format a file name's extension names: `.wav`, `.pcm`, `.flac`,
    /// `.opus` or `.ogg`, `.mp3`. Case does not matter.
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Option<AudioFormat> {
        let ext = path.as_ref().extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "wav" => Some(AudioFormat::Wav),
            "pcm" | "raw" => Some(AudioFormat::Pcm),
            "flac" => Some(AudioFormat::Flac),
            "opus" | "ogg" => Some(AudioFormat::Opus),
            "mp3" => Some(AudioFormat::Mp3),
            _ => None,
        }
    }

    /// The name `FromStr` takes and `Display` gives.
    pub fn name(self) -> &'static str {
        match self {
            AudioFormat::Wav => "wav",
            AudioFormat::WavFloat => "wav-float",
            AudioFormat::Pcm => "pcm",
            AudioFormat::Flac => "flac",
            AudioFormat::Opus => "opus",
            AudioFormat::Mp3 => "mp3",
        }
    }

    /// The file extension, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            AudioFormat::Wav | AudioFormat::WavFloat => "wav",
            AudioFormat::Pcm => "pcm",
            AudioFormat::Flac => "flac",
            AudioFormat::Opus => "opus",
            AudioFormat::Mp3 => "mp3",
        }
    }

    /// The MIME type to serve it as.
    pub fn content_type(self) -> &'static str {
        match self {
            AudioFormat::Wav | AudioFormat::WavFloat => "audio/wav",
            AudioFormat::Pcm => "audio/pcm",
            AudioFormat::Flac => "audio/flac",
            AudioFormat::Opus => "audio/ogg",
            AudioFormat::Mp3 => "audio/mpeg",
        }
    }
}

impl fmt::Display for AudioFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for AudioFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let lower = s.to_ascii_lowercase();
        AudioFormat::ALL
            .into_iter()
            .find(|f| f.name() == lower)
            .or(match lower.as_str() {
                "ogg" => Some(AudioFormat::Opus),
                "float" | "f32" => Some(AudioFormat::WavFloat),
                _ => None,
            })
            .ok_or_else(|| {
                anyhow!(
                    "unknown audio format '{s}'; Kjarni writes {}",
                    AudioFormat::ALL.map(AudioFormat::name).join(", ")
                )
            })
    }
}

/// Mono samples in [-1, 1] encoded as `format`.
///
/// Opus takes 8, 12, 16, 24 or 48 kHz; audio at another rate is resampled
/// to 48 kHz first. MP3 takes the MPEG rates (8 to 48 kHz); another rate is
/// an error.
pub fn encode_audio(samples: &[f32], sample_rate: u32, format: AudioFormat) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        return Err(anyhow!("a sample rate of 0"));
    }
    match format {
        AudioFormat::Wav => Ok(super::wav_bytes(samples, sample_rate)),
        AudioFormat::WavFloat => Ok(super::wav_f32_bytes(samples, sample_rate)),
        AudioFormat::Pcm => Ok(super::pcm16_bytes(samples)),
        #[cfg(not(target_arch = "wasm32"))]
        AudioFormat::Flac => flac(samples, sample_rate),
        #[cfg(not(target_arch = "wasm32"))]
        AudioFormat::Opus => opus(samples, sample_rate),
        #[cfg(not(target_arch = "wasm32"))]
        AudioFormat::Mp3 => mp3(samples, sample_rate),
        #[cfg(target_arch = "wasm32")]
        other => Err(anyhow!(
            "{other} is not written in the browser build; wav and pcm are"
        )),
    }
}

/// A sample in [-1, 1] as 16-bit, the same rounding as `pcm16_bytes`.
#[cfg(not(target_arch = "wasm32"))]
fn to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

#[cfg(not(target_arch = "wasm32"))]
fn flac(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    use flacenc::component::BitRepr;
    use flacenc::error::Verify;

    let ints: Vec<i32> = samples.iter().map(|&s| to_i16(s) as i32).collect();
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| anyhow!("FLAC settings: {e:?}"))?;
    let source = flacenc::source::MemSource::from_samples(&ints, 1, 16, sample_rate as usize);
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| anyhow!("FLAC encoding failed: {e:?}"))?;
    // In a stream of fixed-size blocks the minimum block size is that size:
    // the shorter last block does not count. flacenc counts it, and readers
    // that check (Symphonia among them) then refuse the file.
    let info = stream.stream_info_mut();
    let block = info.max_block_size();
    if info.min_block_size() < block {
        info.set_block_sizes(block, block)
            .map_err(|e| anyhow!("FLAC block sizes: {e:?}"))?;
    }
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| anyhow!("FLAC encoding failed: {e:?}"))?;
    Ok(sink.as_slice().to_vec())
}

/// Bits a second for speech in Opus: transparent for a single voice.
#[cfg(not(target_arch = "wasm32"))]
const OPUS_BITRATE: i32 = 32_000;

#[cfg(not(target_arch = "wasm32"))]
fn opus(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    use opus_pure::{Application, MAX_PACKET_BYTES, OggOpusWriter, OpusEncoder, OpusHead};

    let resampled;
    let (pcm, rate) = if matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) {
        (samples, sample_rate)
    } else {
        resampled = super::loader::resample(samples, sample_rate, 48_000)?;
        (&resampled[..], 48_000)
    };
    let opus_err = |e: opus_pure::Error| anyhow!("Opus encoding failed: {e}");

    // The general mode, not the speech one: at this rate it keeps the waveform
    // closer, and speech tracks may carry music or the original audio under them.
    let mut encoder = OpusEncoder::new(rate as i32, 1, Application::Audio).map_err(opus_err)?;
    encoder.bitrate_bps = OPUS_BITRATE;
    let head = OpusHead::for_encoder(&encoder, rate);

    // Opus codes 20 ms frames and runs `pre_skip` samples (at 48 kHz) behind
    // its input. Enough frames are coded to cover the input plus that delay,
    // and the last packet's duration ends the stream on the last real sample.
    let frame = (rate / 50) as usize;
    let ticks = 48_000 / rate as usize;
    let lookahead = (head.pre_skip as usize).div_ceil(ticks);
    let frames = (pcm.len() + lookahead).div_ceil(frame).max(1);
    let final_granule = u64::from(head.pre_skip) + (pcm.len() * ticks) as u64;

    let mut writer = OggOpusWriter::new(Vec::new(), head).map_err(opus_err)?;
    let mut packet = vec![0u8; MAX_PACKET_BYTES];
    let mut block = vec![0.0f32; frame];
    for i in 0..frames {
        let start = (i * frame).min(pcm.len());
        let end = (start + frame).min(pcm.len());
        block[..end - start].copy_from_slice(&pcm[start..end]);
        block[end - start..].fill(0.0);
        let n = encoder
            .encode(&block, frame, &mut packet)
            .map_err(opus_err)?;
        if i + 1 == frames {
            let duration = final_granule.saturating_sub(writer.granule() as u64);
            writer
                .write_packet_with_duration(&packet[..n], duration as u32)
                .map_err(opus_err)?;
        } else {
            writer.write_packet(&packet[..n]).map_err(opus_err)?;
        }
    }
    writer.finish().map_err(opus_err)
}

/// MP3 bit rate: 64 kbps mono is clean speech at 22–24 kHz and up.
#[cfg(not(target_arch = "wasm32"))]
const MP3_KBPS: u32 = 64;

#[cfg(not(target_arch = "wasm32"))]
fn mp3(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};

    if !matches!(
        sample_rate,
        8_000 | 11_025 | 12_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000
    ) {
        return Err(anyhow!(
            "MP3 takes 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz, not {sample_rate} Hz"
        ));
    }
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: MP3_KBPS,
        vbr_quality: None,
    });
    encoder
        .push_pcm_f32(samples, 1, sample_rate)
        .map_err(|e| anyhow!("MP3 encoding failed: {e}"))?;
    encoder.finish();
    let mut out = Vec::new();
    while let Ok(packet) = encoder.next_packet() {
        out.extend_from_slice(&packet);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{AudioLoaderConfig, load_audio_bytes};

    /// Two seconds of a voice-like signal: a 180 Hz tone with harmonics,
    /// swelling and fading like syllables, then a quiet tail.
    fn speechlike(rate: u32) -> Vec<f32> {
        let n = rate as usize * 2;
        (0..n)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let envelope = (std::f32::consts::PI * 3.0 * t).sin().abs();
                let tone: f32 = (1..=4)
                    .map(|h| (2.0 * std::f32::consts::PI * 180.0 * h as f32 * t).sin() / h as f32)
                    .sum();
                0.3 * envelope * tone
            })
            .collect()
    }

    fn read_back(bytes: &[u8], format: AudioFormat, rate: u32) -> Vec<f32> {
        let config = AudioLoaderConfig {
            target_sample_rate: rate,
            normalize: false,
            ..Default::default()
        };
        load_audio_bytes(bytes, format.extension(), &config)
            .unwrap()
            .samples
    }

    /// Signal-to-noise ratio of `back` against `original`, in dB, at the
    /// offset (within 10 ms) that lines them up best.
    fn snr_db(original: &[f32], back: &[f32], rate: u32) -> f32 {
        let max_shift = rate as usize / 100;
        let len = original.len().min(back.len());
        let signal: f32 = original[..len].iter().map(|s| s * s).sum();
        (0..=max_shift)
            .flat_map(|d| [(d, 0), (0, d)])
            .map(|(a, b)| {
                let n = len - a.max(b);
                let noise: f32 = (0..n)
                    .map(|i| (original[i + a] - back[i + b]).powi(2))
                    .sum();
                10.0 * (signal / noise.max(1e-12)).log10()
            })
            .fold(f32::MIN, f32::max)
    }

    #[test]
    fn formats_come_from_names_and_extensions() {
        for f in AudioFormat::ALL {
            assert_eq!(f.name().parse::<AudioFormat>().unwrap(), f);
        }
        assert_eq!(AudioFormat::from_path("a/B.MP3"), Some(AudioFormat::Mp3));
        assert_eq!(AudioFormat::from_path("x.ogg"), Some(AudioFormat::Opus));
        assert_eq!(AudioFormat::from_path("x.flac"), Some(AudioFormat::Flac));
        assert_eq!(AudioFormat::from_path("x.m4a"), None);
        assert_eq!(AudioFormat::from_path("noext"), None);
        let err = "aac".parse::<AudioFormat>().unwrap_err().to_string();
        assert!(
            err.contains("wav, wav-float, pcm, flac, opus, mp3"),
            "{err}"
        );
    }

    #[test]
    fn a_float_wav_holds_the_samples_exactly() {
        let samples = speechlike(24_000);
        let bytes = encode_audio(&samples, 24_000, AudioFormat::WavFloat).unwrap();
        let reader = hound::WavReader::new(std::io::Cursor::new(&bytes)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_format, hound::SampleFormat::Float);
        assert_eq!(
            (spec.channels, spec.sample_rate, spec.bits_per_sample),
            (1, 24_000, 32)
        );
        let back: Vec<f32> = reader.into_samples::<f32>().map(Result::unwrap).collect();
        assert_eq!(back, samples);
        assert_eq!(read_back(&bytes, AudioFormat::WavFloat, 24_000), samples);
    }

    /// FLAC is lossless: what comes back is the 16-bit WAV's samples.
    #[test]
    fn flac_is_the_16_bit_samples_exactly() {
        let samples = speechlike(24_000);
        let flac = encode_audio(&samples, 24_000, AudioFormat::Flac).unwrap();
        let wav = encode_audio(&samples, 24_000, AudioFormat::Wav).unwrap();
        assert_eq!(&flac[..4], b"fLaC");
        // STREAMINFO is the first block: minimum and maximum block size are
        // its first two 16-bit fields, and equal for fixed-size blocks.
        assert_eq!(flac[8..10], flac[10..12]);
        assert!(
            flac.len() < wav.len() / 2,
            "{} vs {}",
            flac.len(),
            wav.len()
        );
        assert_eq!(
            read_back(&flac, AudioFormat::Flac, 24_000),
            read_back(&wav, AudioFormat::Wav, 24_000)
        );
    }

    /// Opus is lossy; it comes back the same length, lined up, and close.
    #[test]
    fn opus_comes_back_the_same_length_and_close() {
        for rate in [24_000, 44_100] {
            let samples = speechlike(rate);
            let bytes = encode_audio(&samples, rate, AudioFormat::Opus).unwrap();
            assert_eq!(&bytes[..4], b"OggS");
            // 32 kbps for 2 s is 8 kB, plus Ogg framing.
            assert!(bytes.len() < 12_000, "{rate}: {} bytes", bytes.len());
            let back = read_back(&bytes, AudioFormat::Opus, rate);
            let expected = samples.len() as i64;
            assert!(
                (back.len() as i64 - expected).abs() <= rate as i64 / 1000,
                "{rate}: {} samples back, {expected} in",
                back.len()
            );
            let snr = snr_db(&samples, &back, rate);
            assert!(snr > 10.0, "{rate}: {snr:.1} dB");
        }
    }

    /// MP3 is lossy and pads its start; it comes back at least as long, within
    /// two frames, and close once lined up.
    #[test]
    fn mp3_comes_back_close() {
        let rate = 24_000;
        let samples = speechlike(rate);
        let bytes = encode_audio(&samples, rate, AudioFormat::Mp3).unwrap();
        // 64 kbps for 2 s is 16 kB.
        assert!(bytes.len() < 20_000, "{} bytes", bytes.len());
        let back = read_back(&bytes, AudioFormat::Mp3, rate);
        assert!(
            back.len() + 1 >= samples.len() && back.len() <= samples.len() + 2 * 1152,
            "{} samples back, {} in",
            back.len(),
            samples.len()
        );
        let snr = snr_db(&samples, &back, rate);
        assert!(snr > 10.0, "{snr:.1} dB");
        let err = encode_audio(&samples, 22_000, AudioFormat::Mp3).unwrap_err();
        assert!(err.to_string().contains("not 22000 Hz"), "{err}");
    }

    #[test]
    fn silence_and_a_single_sample_encode() {
        for format in AudioFormat::ALL {
            for samples in [vec![], vec![0.0], vec![0.0; 24_000]] {
                let bytes = encode_audio(&samples, 24_000, format)
                    .unwrap_or_else(|e| panic!("{format} {}: {e}", samples.len()));
                assert!(!bytes.is_empty() || format == AudioFormat::Pcm);
            }
        }
    }
}
