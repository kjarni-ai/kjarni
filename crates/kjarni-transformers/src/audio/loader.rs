use anyhow::{Result, anyhow};
use std::path::Path;

/// Audio sample data with metadata
#[derive(Debug, Clone)]
pub struct AudioData {
    /// Samples normalized to [-1.0, 1.0]
    pub samples: Vec<f32>,
    /// Original sample rate before resampling
    pub original_sample_rate: u32,
    /// Current sample rate (after resampling if applied)
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo)
    pub channels: u16,
    /// Duration in seconds
    pub duration_secs: f32,
}

impl AudioData {
    /// Duration in seconds
    pub fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// Number of samples
    pub fn num_samples(&self) -> usize {
        self.samples.len()
    }
}

/// Audio loader configuration
#[derive(Debug, Clone)]
pub struct AudioLoaderConfig {
    /// Target sample rate (Whisper uses 16000); 0 keeps the file's own.
    pub target_sample_rate: u32,
    /// Convert to mono
    pub mono: bool,
    /// Normalize samples to [-1, 1]
    pub normalize: bool,
    /// Maximum duration in seconds (None = no limit)
    pub max_duration_secs: Option<f32>,
    /// Pad or truncate to exact duration (for Whisper's 30s chunks)
    pub target_duration_secs: Option<f32>,
}

impl Default for AudioLoaderConfig {
    fn default() -> Self {
        Self {
            target_sample_rate: 16000, // Whisper's sample rate
            mono: true,
            normalize: true,
            max_duration_secs: None,
            target_duration_secs: None,
        }
    }
}

impl AudioLoaderConfig {
    /// Config for Whisper (16kHz, mono, 30s chunks)
    pub fn for_whisper() -> Self {
        Self {
            target_sample_rate: 16000,
            mono: true,
            normalize: false,
            max_duration_secs: Some(30.0),
            target_duration_secs: Some(30.0), // Pad to 30s
        }
    }
}

/// Load audio from file
/// File extensions the loader decodes. MP4, M4A, M4B and MOV are read for
/// their AAC audio track, and `.aac` is a raw ADTS stream; AAC-LC only.
pub const AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "oga", "opus", "m4a", "mp4", "m4b", "mov", "aac", "webm", "weba",
    "mkv", "mka",
];

fn decoder_format(format: &str) -> &str {
    match format {
        "oga" => "ogg",
        "weba" => "webm",
        format => format,
    }
}

fn unsupported(format: &str) -> anyhow::Error {
    anyhow!(
        "Unsupported audio format: '{}'. Use {}.",
        format,
        AUDIO_EXTENSIONS.join(", ")
    )
}

pub fn load_audio<P: AsRef<Path>>(path: P, config: &AudioLoaderConfig) -> Result<AudioData> {
    let path = path.as_ref();

    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    match extension.as_str() {
        "wav" => load_wav(path, config),
        e if AUDIO_EXTENSIONS.contains(&e) => {
            let file = std::fs::File::open(path)
                .map_err(|e| anyhow!("Failed to open {}: {}", path.display(), e))?;
            let (samples, sample_rate, channels) =
                decode_compressed(Box::new(file), decoder_format(&extension))?;
            finish_samples(samples, sample_rate, channels, config)
        }
        _ => Err(unsupported(&extension)),
    }
}

/// Every channel of an audio file at its own sample rate, unmixed and not
/// normalised: `(channels, sample_rate)`.
pub fn load_audio_channels<P: AsRef<Path>>(path: P) -> Result<(Vec<Vec<f32>>, u32)> {
    let config = AudioLoaderConfig {
        target_sample_rate: 0,
        mono: false,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    let audio = load_audio(path, &config)?;
    Ok((
        deinterleave(&audio.samples, audio.channels),
        audio.sample_rate,
    ))
}

/// Interleaved frames into one vector per channel.
fn deinterleave(samples: &[f32], channels: u16) -> Vec<Vec<f32>> {
    let n = channels.max(1) as usize;
    (0..n)
        .map(|c| samples.iter().skip(c).step_by(n).copied().collect())
        .collect()
}

/// Load audio from raw bytes (useful for streaming/API)
pub fn load_audio_bytes(
    bytes: &[u8],
    format: &str,
    config: &AudioLoaderConfig,
) -> Result<AudioData> {
    let format = format.to_lowercase();
    match format.as_str() {
        "wav" => load_wav_bytes(bytes, config),
        f if AUDIO_EXTENSIONS.contains(&f) => {
            let source = std::io::Cursor::new(bytes.to_vec());
            let (samples, sample_rate, channels) =
                decode_compressed(Box::new(source), decoder_format(&format))?;
            finish_samples(samples, sample_rate, channels, config)
        }
        _ => Err(unsupported(&format)),
    }
}

/// Symphonia's decoders, and Opus, which Symphonia does not have.
fn codecs() -> &'static symphonia::core::codecs::registry::CodecRegistry {
    use symphonia::core::codecs::registry::CodecRegistry;
    use symphonia::core::common::Tier;
    static CODECS: std::sync::LazyLock<CodecRegistry> = std::sync::LazyLock::new(|| {
        let mut codecs = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut codecs);
        // At the fallback tier, so a first-party Symphonia Opus decoder wins
        // when there is one.
        codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
        codecs
    });
    &CODECS
}

/// Decodes MP3, FLAC, Ogg (Vorbis or Opus), AAC, and the audio track of an
/// MP4, WebM or Matroska file, to interleaved samples in [-1, 1], with the
/// stream's sample rate and channel count.
fn decode_compressed(
    source: Box<dyn symphonia::core::io::MediaSource>,
    extension: &str,
) -> Result<(Vec<f32>, u32, u16)> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let stream = MediaSourceStream::new(source, Default::default());
    let mut hint = Hint::new();
    hint.with_extension(extension);
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| anyhow!("Could not read {} audio: {}", extension, e))?;

    // The default audio track, or failing that the first: a video file's
    // first track is often the picture.
    let track = format
        .default_track(TrackType::Audio)
        .or_else(|| {
            format
                .tracks()
                .iter()
                .find(|t| t.codec_params.as_ref().is_some_and(|p| p.audio().is_some()))
        })
        .ok_or_else(|| anyhow!("No audio track found in the {} file", extension))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("No audio track found in the {} file", extension))?
        .clone();
    // The encoder's delay at the start, from the container, or for Opus from
    // its header's pre-skip, which WebM and Matroska carry without stating it.
    // Opus counts it at 48 kHz whatever rate it decodes to; other codecs at
    // the track's rate.
    let opus = params.codec == symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
    let delay = track.delay.or_else(|| opus_pre_skip(&params)).unwrap_or(0) as u64;
    let delay_rate = if opus {
        48_000
    } else {
        params.sample_rate.unwrap_or(0) as u64
    };
    let mut sample_rate = params.sample_rate.unwrap_or(0);
    let mut channels = params.channels.as_ref().map_or(0, |c| c.count() as u16);
    let mut decoder = codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!("Cannot decode this {} file: {}", extension, e))?;

    let mut samples = Vec::new();
    let mut decoded_samples = Vec::new();
    // Whether the delay was marked on the packets, and so already trimmed.
    let mut trimmed_start = false;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(anyhow!("Failed to read {} audio: {}", extension, e)),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            // A damaged frame is skipped, as players do, rather than failing the file.
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("Failed to decode {} audio: {}", extension, e)),
        };
        let spec = decoded.spec().clone();
        sample_rate = spec.rate();
        channels = spec.channels().count() as u16;
        decoded_samples.clear();
        decoded.copy_to_vec_interleaved(&mut decoded_samples);
        // The encoder's delay and padding, which the container marks on each
        // packet. Some decoders (MP3, Vorbis) trim it themselves and return
        // `dur` frames; others (AAC, Opus) return all of them. Trimming here
        // what a decoder left gives every format the length of the audio that
        // was encoded.
        let (start, end) = (
            packet.trim_start.get() as usize,
            packet.trim_end.get() as usize,
        );
        let frames = decoded.frames();
        let n = channels as usize;
        trimmed_start |= start > 0;
        if (start > 0 || end > 0) && frames == packet.dur.get() as usize + start + end {
            samples.extend_from_slice(&decoded_samples[start * n..(frames - end) * n]);
        } else {
            samples.extend_from_slice(&decoded_samples);
        }
    }

    if sample_rate == 0 || channels == 0 {
        return Err(anyhow!("The {} file contains no audio", extension));
    }
    if !trimmed_start && delay > 0 && delay_rate > 0 {
        let frames = (delay * sample_rate as u64 / delay_rate) as usize;
        samples.drain(..(frames * channels as usize).min(samples.len()));
    }
    Ok((samples, sample_rate, channels))
}

/// The pre-skip in an Opus track's `OpusHead` (RFC 7845): the samples at 48
/// kHz the decoder outputs before the audio begins.
fn opus_pre_skip(params: &symphonia::core::codecs::audio::AudioCodecParameters) -> Option<u32> {
    let head = params.extra_data.as_deref()?;
    (head.len() >= 12 && head.starts_with(b"OpusHead"))
        .then(|| u16::from_le_bytes([head[10], head[11]]) as u32)
}

/// Load WAV file using hound
fn load_wav<P: AsRef<Path>>(path: P, config: &AudioLoaderConfig) -> Result<AudioData> {
    let reader = hound::WavReader::open(path.as_ref())
        .map_err(|e| anyhow!("Failed to open WAV file: {}", e))?;

    load_wav_reader(reader, config)
}

/// Load WAV from bytes
fn load_wav_bytes(bytes: &[u8], config: &AudioLoaderConfig) -> Result<AudioData> {
    let cursor = std::io::Cursor::new(bytes);
    let reader =
        hound::WavReader::new(cursor).map_err(|e| anyhow!("Failed to read WAV bytes: {}", e))?;

    load_wav_reader(reader, config)
}

/// Common WAV loading logic
fn load_wav_reader<R: std::io::Read>(
    reader: hound::WavReader<R>,
    config: &AudioLoaderConfig,
) -> Result<AudioData> {
    let spec = reader.spec();
    let sample_format = spec.sample_format;
    let bits_per_sample = spec.bits_per_sample;

    // Read and convert samples to f32
    let samples: Vec<f32> = match sample_format {
        hound::SampleFormat::Int => {
            let max_value = (1u32 << (bits_per_sample - 1)) as f32;
            match bits_per_sample {
                8 => reader
                    .into_samples::<i8>()
                    .map(|s| s.map(|v| v as f32 / max_value))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| anyhow!("Failed to read samples: {}", e))?,
                16 => reader
                    .into_samples::<i16>()
                    .map(|s| s.map(|v| v as f32 / max_value))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| anyhow!("Failed to read samples: {}", e))?,
                24 | 32 => reader
                    .into_samples::<i32>()
                    .map(|s| s.map(|v| v as f32 / max_value))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| anyhow!("Failed to read samples: {}", e))?,
                _ => return Err(anyhow!("Unsupported bit depth: {}", bits_per_sample)),
            }
        }
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| anyhow!("Failed to read float samples: {}", e))?,
    };

    finish_samples(samples, spec.sample_rate, spec.channels, config)
}

/// Mixes interleaved samples down, resamples and trims or pads them as the config asks.
fn finish_samples(
    samples: Vec<f32>,
    original_sample_rate: u32,
    channels: u16,
    config: &AudioLoaderConfig,
) -> Result<AudioData> {
    // Convert to mono if needed
    let samples = if config.mono && channels > 1 {
        convert_to_mono(&samples, channels as usize)
    } else {
        samples
    };

    // Resample if needed; a target of 0 keeps the file's rate.
    let (samples, sample_rate) =
        if config.target_sample_rate != 0 && original_sample_rate != config.target_sample_rate {
            let resampled = resample(&samples, original_sample_rate, config.target_sample_rate)?;
            (resampled, config.target_sample_rate)
        } else {
            (samples, original_sample_rate)
        };

    // Apply max duration
    let samples = if let Some(max_secs) = config.max_duration_secs {
        let max_samples = (max_secs * sample_rate as f32) as usize;
        if samples.len() > max_samples {
            samples[..max_samples].to_vec()
        } else {
            samples
        }
    } else {
        samples
    };

    // Pad/truncate to target duration
    let samples = if let Some(target_secs) = config.target_duration_secs {
        let target_samples = (target_secs * sample_rate as f32) as usize;
        pad_or_truncate(&samples, target_samples)
    } else {
        samples
    };

    // Normalize if needed
    let samples = if config.normalize {
        normalize_samples(&samples)
    } else {
        samples
    };

    let duration_secs = samples.len() as f32 / sample_rate as f32;

    Ok(AudioData {
        samples,
        original_sample_rate,
        sample_rate,
        channels: if config.mono { 1 } else { channels },
        duration_secs,
    })
}

/// Convert stereo (or multi-channel) to mono by averaging
fn convert_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    samples
        .chunks(channels)
        .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Resample audio to target sample rate using linear interpolation
pub(super) fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    let ratio = to_rate as f64 / from_rate as f64;
    let output_len = (samples.len() as f64 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let src_idx = i as f64 / ratio;
        let src_idx_floor = src_idx.floor() as usize;
        let src_idx_ceil = (src_idx_floor + 1).min(samples.len() - 1);
        let frac = src_idx - src_idx_floor as f64;

        let sample = if src_idx_floor < samples.len() {
            let a = samples[src_idx_floor];
            let b = samples[src_idx_ceil];
            a + (b - a) * frac as f32
        } else {
            0.0
        };

        output.push(sample);
    }

    Ok(output)
}

/// High-quality resampling using rubato (sinc interpolation)
#[cfg(feature = "rubato")]
fn resample_hq(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    use rubato::{FftFixedIn, Resampler};

    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    let mut resampler = FftFixedIn::<f32>::new(
        from_rate as usize,
        to_rate as usize,
        1024, // chunk size
        2,    // sub chunks
        1,    // channels
    )
    .map_err(|e| anyhow!("Failed to create resampler: {}", e))?;

    let input = vec![samples.to_vec()];
    let mut output = resampler
        .process(&input, None)
        .map_err(|e| anyhow!("Resampling failed: {}", e))?;

    Ok(output.pop().unwrap_or_default())
}

/// Pad or truncate samples to exact length
fn pad_or_truncate(samples: &[f32], target_len: usize) -> Vec<f32> {
    if samples.len() >= target_len {
        samples[..target_len].to_vec()
    } else {
        let mut padded = samples.to_vec();
        padded.resize(target_len, 0.0);
        padded
    }
}

fn normalize_samples(samples: &[f32]) -> Vec<f32> {
    let max_abs = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);

    if max_abs > 0.0 && max_abs != 1.0 {
        samples.iter().map(|s| s / max_abs).collect()
    } else {
        samples.to_vec()
    }
}

pub fn load_audio_for_whisper<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let config = AudioLoaderConfig::for_whisper();
    let audio = load_audio(path, &config)?;
    Ok(audio.samples)
}

pub fn create_sine_wave(frequency: f32, duration_secs: f32, sample_rate: u32) -> Vec<f32> {
    let num_samples = (duration_secs * sample_rate as f32) as usize;
    (0..num_samples)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            (2.0 * std::f32::consts::PI * frequency * t).sin()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 48 kHz stereo WAV comes back as two channels at 48 kHz.
    #[test]
    fn channels_keep_the_rate_and_stay_apart() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut bytes, spec).unwrap();
        for i in 0..100i16 {
            w.write_sample(i * 100).unwrap();
            w.write_sample(-i * 100).unwrap();
        }
        w.finalize().unwrap();
        let dir = std::env::temp_dir().join(format!("kjarni-channels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stereo.wav");
        std::fs::write(&path, bytes.into_inner()).unwrap();
        let (channels, rate) = load_audio_channels(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(rate, 48_000);
        assert_eq!(channels.len(), 2);
        assert_eq!(channels[0].len(), 100);
        assert_eq!(channels[0][3], 300.0 / 32768.0);
        assert_eq!(channels[1][3], -300.0 / 32768.0);
    }

    #[test]
    fn test_convert_to_mono() {
        let stereo = vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0];
        let mono = convert_to_mono(&stereo, 2);
        assert_eq!(mono, vec![0.5, 0.5, 0.5]);
    }

    #[test]
    fn test_pad_or_truncate() {
        let samples = vec![1.0, 2.0, 3.0];

        let truncated = pad_or_truncate(&samples, 2);
        assert_eq!(truncated, vec![1.0, 2.0]);
        let padded = pad_or_truncate(&samples, 5);
        assert_eq!(padded, vec![1.0, 2.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn test_normalize() {
        let samples = vec![0.5, -1.0, 0.25];
        let normalized = normalize_samples(&samples);
        assert_eq!(normalized, vec![0.5, -1.0, 0.25]);

        let samples = vec![0.25, -0.5, 0.125];
        let normalized = normalize_samples(&samples);
        assert_eq!(normalized, vec![0.5, -1.0, 0.25]);
    }

    #[test]
    fn test_create_sine_wave() {
        let wave = create_sine_wave(440.0, 0.01, 16000);
        assert_eq!(wave.len(), 160);
        assert!(wave[0].abs() < 0.01);
    }

    #[test]
    fn test_resample() {
        let samples: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let resampled = resample(&samples, 1000, 500).unwrap();
        assert_eq!(resampled.len(), 50);
    }

    /// The test clips are one quiet 0.5 s, 440 Hz sine, 44.1 kHz stereo,
    /// written by ffmpeg as WAV, FLAC, MP3 (64 kb/s), Ogg Vorbis, AAC-LC
    /// (64 kb/s) in M4A, MP4 and a raw ADTS stream, Opus (64 kb/s) in Ogg and
    /// WebM, and Vorbis in Matroska.
    fn testdata(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/audio/testdata")
            .join(name)
    }

    fn whisper_input() -> AudioLoaderConfig {
        AudioLoaderConfig {
            target_sample_rate: 16000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        }
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    /// Upward zero crossings per second over the middle of the clip.
    fn frequency(samples: &[f32], rate: u32) -> f32 {
        let middle = &samples[samples.len() / 5..samples.len() * 4 / 5];
        let crossings = middle
            .windows(2)
            .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
            .count();
        crossings as f32 * rate as f32 / middle.len() as f32
    }

    #[test]
    fn compressed_formats_decode_to_the_same_tone_as_wav() {
        let wav = load_audio(testdata("tone.wav"), &whisper_input()).unwrap();
        assert_eq!(wav.samples.len(), 8000);
        assert!((rms(&wav.samples) - 0.03123).abs() < 1e-5);

        // FLAC is lossless: the same samples as the WAV.
        let flac = load_audio(testdata("tone.flac"), &whisper_input()).unwrap();
        assert_eq!(flac.samples, wav.samples);

        // MP3 and Vorbis are lossy, so the level moves a little; the length, rate
        // and pitch must not.
        for (name, len, level) in [("tone.mp3", 8000, 0.02967), ("tone.ogg", 8000, 0.03137)] {
            let audio = load_audio(testdata(name), &whisper_input()).unwrap();
            assert_eq!(audio.original_sample_rate, 44100, "{name}");
            assert_eq!(audio.sample_rate, 16000, "{name}");
            assert_eq!(audio.channels, 1, "{name}");
            assert_eq!(audio.samples.len(), len, "{name}");
            assert!((rms(&audio.samples) - level).abs() < 1e-4, "{name}");
            assert!(
                (frequency(&audio.samples, 16000) - 440.0).abs() < 5.0,
                "{name}"
            );
        }
    }

    /// AAC keeps the encoder's lead-in: 8545 samples at 16 kHz where the WAV
    /// has 8000, the extra being silence at the start and the last frame's
    /// padding. MP4 files mark the lead-in for trimming, which this decoder
    /// does not apply, so timestamps from an AAC file run about 23 ms late.
    #[test]
    fn aac_decodes_to_the_same_tone_as_wav() {
        for name in ["tone.m4a", "tone.mp4", "tone.aac"] {
            let audio = load_audio(testdata(name), &whisper_input()).unwrap();
            assert_eq!(audio.original_sample_rate, 44100, "{name}");
            assert_eq!(audio.channels, 1, "{name}");
            assert_eq!(audio.samples.len(), 8545, "{name}");
            assert!((rms(&audio.samples) - 0.03009).abs() < 1e-4, "{name}");
            assert!(
                (frequency(&audio.samples, 16000) - 440.0).abs() < 5.0,
                "{name}"
            );
        }
    }

    #[test]
    fn compressed_bytes_decode_like_files() {
        for (name, format) in [
            ("tone.mp3", "MP3"),
            ("tone.flac", "flac"),
            ("tone.ogg", "ogg"),
            ("tone.m4a", "m4a"),
            ("tone.aac", "AAC"),
            ("tone.opus", "opus"),
            ("tone.webm", "webm"),
            ("tone.opus", "oga"),
            ("tone.webm", "weba"),
            ("tone.mkv", "mkv"),
        ] {
            let from_file = load_audio(testdata(name), &whisper_input()).unwrap();
            let bytes = std::fs::read(testdata(name)).unwrap();
            let from_bytes = load_audio_bytes(&bytes, format, &whisper_input()).unwrap();
            assert_eq!(from_bytes.samples, from_file.samples, "{name}");
        }
    }

    #[test]
    fn alternate_ogg_and_webm_extensions_decode_from_files() {
        let dir = tempfile::tempdir().unwrap();
        for (source, alias) in [("tone.opus", "tone.oga"), ("tone.webm", "tone.weba")] {
            let path = dir.path().join(alias);
            std::fs::copy(testdata(source), &path).unwrap();

            let alias_audio = load_audio(&path, &whisper_input()).unwrap();
            let source_audio = load_audio(testdata(source), &whisper_input()).unwrap();
            assert_eq!(alias_audio.samples, source_audio.samples, "{alias}");
        }
    }

    /// Opus decodes at 48 kHz from Ogg and WebM, and the encoder's delay
    /// (its header's pre-skip) is trimmed, so the tone starts where the WAV's
    /// does. Ogg marks the end padding too; WebM does not, so it keeps 216
    /// samples of silence at the end. Matroska does not mark Vorbis's end
    /// padding either: 11 samples late.
    #[test]
    fn opus_webm_and_matroska_decode_to_the_same_tone_as_wav() {
        for (name, len, level) in [
            ("tone.opus", 8000, 0.03134),
            ("tone.webm", 8216, 0.03092),
            ("tone.mkv", 8011, 0.03137),
        ] {
            let audio = load_audio(testdata(name), &whisper_input()).unwrap();
            assert_eq!(audio.channels, 1, "{name}");
            assert_eq!(audio.samples.len(), len, "{name}");
            assert!((rms(&audio.samples) - level).abs() < 1e-4, "{name}");
            assert!(
                (frequency(&audio.samples, 16000) - 440.0).abs() < 5.0,
                "{name}"
            );
        }
        let ogg = load_audio(testdata("tone.opus"), &whisper_input()).unwrap();
        let webm = load_audio(testdata("tone.webm"), &whisper_input()).unwrap();
        assert_eq!(
            webm.samples[..8000],
            ogg.samples[..],
            "the same Opus stream"
        );
    }

    #[test]
    fn unsupported_formats_name_the_supported_ones() {
        let err = load_audio(testdata("tone.wma"), &whisper_input()).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Unsupported audio format: 'wma'. \
             Use wav, mp3, flac, ogg, oga, opus, m4a, mp4, m4b, mov, aac, webm, weba, mkv, mka."
        );
        // A WAV renamed to .mp3 is not MP3 data and fails rather than decoding noise.
        let wav = std::fs::read(testdata("tone.wav")).unwrap();
        assert!(load_audio_bytes(&wav[..2000], "mp3", &whisper_input()).is_err());
    }

    #[test]
    fn test_audio_loader_config() {
        let config = AudioLoaderConfig::for_whisper();
        assert_eq!(config.target_sample_rate, 16000);
        assert!(config.mono);
        assert_eq!(config.target_duration_secs, Some(30.0));
    }
}
