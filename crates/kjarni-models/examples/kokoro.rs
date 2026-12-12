//! Speaks a phoneme string with Kokoro-82M and writes a WAV file.
//!
//! ```text
//! hf download hexgrad/Kokoro-82M --local-dir kokoro
//! cargo run --release -p kjarni-models --example kokoro -- kokoro af_heart "həlˈO wˈɜɹld." hello.wav
//! ```
//!
//! The phonemes are misaki's, as Kokoro was trained on them.

use std::path::Path;

use anyhow::{Context, Result};
use kjarni_models::models::kokoro::{KokoroModel, Noise};

/// 16-bit PCM, mono.
fn write_wav(path: &str, samples: &[f32], rate: u32) -> Result<()> {
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect();
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).with_context(|| format!("writing {path}"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, voice, phonemes, out] = args.as_slice() else {
        anyhow::bail!("usage: kokoro <model folder> <voice> <phonemes> <out.wav>");
    };
    let model = KokoroModel::from_folder(Path::new(dir))?;
    let voice = model.voice(voice)?;
    let start = std::time::Instant::now();
    let speech = model.synthesize(phonemes, &voice, 1.0, Noise::default())?;
    let seconds = speech.audio.len() as f64 / model.sample_rate() as f64;
    println!(
        "{seconds:.2} s of speech in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    write_wav(out, &speech.audio, model.sample_rate())
}
