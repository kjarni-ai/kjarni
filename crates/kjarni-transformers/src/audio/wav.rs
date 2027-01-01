//! Audio out: 16-bit PCM, as WAV or as raw samples.

/// Samples in [-1, 1] as 16-bit little-endian PCM, clipped.
pub fn pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

/// Mono samples in [-1, 1] as a 16-bit PCM WAV file.
pub fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data = pcm16_bytes(samples);
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

/// Mono samples as a 32-bit float WAV file (`WAVE_FORMAT_IEEE_FLOAT`).
pub fn wav_f32_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    float_wav(&[samples], sample_rate)
}

/// Stereo samples as a 32-bit float WAV file; `right` as long as `left`.
pub fn wav_stereo_f32_bytes(left: &[f32], right: &[f32], sample_rate: u32) -> Vec<u8> {
    assert_eq!(left.len(), right.len(), "the channels differ in length");
    float_wav(&[left, right], sample_rate)
}

/// Channels of equal length as an interleaved 32-bit float WAV file.
fn float_wav(channels: &[&[f32]], sample_rate: u32) -> Vec<u8> {
    let n = channels.len() as u32;
    let frames = channels[0].len() as u32;
    let data_len = frames * n * 4;
    let mut out = Vec::with_capacity(58 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(50 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&18u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&(n as u16).to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4 * n).to_le_bytes());
    out.extend_from_slice(&((4 * n) as u16).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // no extension
    // Non-PCM WAV files carry a fact chunk with the frame count.
    out.extend_from_slice(b"fact");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&frames.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..frames as usize {
        for c in channels {
            out.extend_from_slice(&c[i].to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Kjarni writes, Kjarni reads back.
    #[test]
    fn a_wav_reads_back() {
        let samples: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let bytes = wav_bytes(&samples, 24_000);
        let reader = hound::WavReader::new(std::io::Cursor::new(&bytes)).unwrap();
        let spec = reader.spec();
        assert_eq!(
            (spec.channels, spec.sample_rate, spec.bits_per_sample),
            (1, 24_000, 16)
        );
        let back: Vec<i16> = reader.into_samples::<i16>().map(Result::unwrap).collect();
        assert_eq!(back.len(), samples.len());
        for (a, b) in samples.iter().zip(&back) {
            assert!((a - *b as f32 / 32767.0).abs() < 1e-4);
        }
        assert_eq!(pcm16_bytes(&[2.0, -2.0]), [0xff, 0x7f, 0x01, 0x80]);
    }
}
