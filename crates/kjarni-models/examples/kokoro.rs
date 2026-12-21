//! Speaks English text with Kokoro-82M and writes a WAV file.
//!
//! ```text
//! python scripts/kokoro_safetensors.py kokoro
//! cargo run --release -p kjarni-models --example kokoro -- kokoro af_heart "Hello world." hello.wav
//! ```
//!
//! The text becomes misaki's phonemes, American for a voice whose name
//! starts with `a` and British for `b`, with byt5-g2p for words the
//! dictionaries lack. A folder without the dictionaries, such as
//! hexgrad/Kokoro-82M's own, takes phonemes instead of text.

use std::path::Path;

use anyhow::{Context, Result};
use kjarni_models::models::kokoro::{KokoroModel, Noise};
use kjarni_models::tts::g2p::{EnglishG2p, byt5::Byt5Fallback, lexicon_file};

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

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, name, text, out] = args.as_slice() else {
        anyhow::bail!("usage: kokoro <model folder> <voice> <text> <out.wav>");
    };
    let model = KokoroModel::from_folder(Path::new(dir))?;
    let voice = model.voice(name)?;
    let lexicon = lexicon_file(Path::new(dir))?;
    let phonemes = if lexicon.exists() {
        let british = name.starts_with('b');
        let fallback = Byt5Fallback::from_registry(british, None).await?;
        let g2p = EnglishG2p::from_file(&lexicon, british, Some(Box::new(fallback)))?;
        let phonemes = g2p.phonemize(text)?;
        println!("{phonemes}");
        phonemes
    } else {
        text.clone()
    };
    let phonemes = &phonemes;
    let start = std::time::Instant::now();
    let speech = model.synthesize(phonemes, &voice, 1.0, Noise::default())?;
    let seconds = speech.audio.len() as f64 / model.sample_rate() as f64;
    println!(
        "{seconds:.2} s of speech in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    write_wav(out, &speech.audio, model.sample_rate())
}
