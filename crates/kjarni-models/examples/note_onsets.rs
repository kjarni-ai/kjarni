//! Prints the notes that start in a recording, with onset weights from a file.
//!
//!     cargo run --release -p kjarni-models --example note_onsets -- weights.safetensors song.wav [live]
//!
//! With `live` the recording is pushed 40 ms at a time, as a microphone would.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use kjarni_models::models::note_onsets::{HOP, LOWEST_MIDI, NoteOnsets, OnsetStream, SAMPLE_RATE};
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use ndarray::{Array2, Axis};

/// How high a peak counts as a note.
const THRESHOLD: f32 = 0.3;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [weights, recording, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: note_onsets <weights.safetensors> <recording> [live]");
    };
    let model = NoteOnsets::from_pretrained(Path::new(weights)).context("loading the weights")?;
    let config = AudioLoaderConfig {
        target_sample_rate: SAMPLE_RATE,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    let audio = load_audio(Path::new(recording), &config)?.samples;
    let started = Instant::now();
    let onsets = if rest.first().is_some_and(|a| a == "live") {
        let mut stream = OnsetStream::new(&model);
        let mut all = Array2::zeros((0, model.keys()));
        for chunk in audio.chunks(4 * HOP) {
            if let Some(ready) = stream.push(&model, chunk) {
                all.append(Axis(0), ready.view())?;
            }
        }
        if let Some(rest) = stream.finish(&model) {
            all.append(Axis(0), rest.view())?;
        }
        all
    } else {
        model.onsets(&audio)?
    };
    let took = started.elapsed().as_secs_f32();
    let seconds = audio.len() as f32 / SAMPLE_RATE as f32;
    eprintln!("{seconds:.1} s of audio in {took:.2} s");

    let at = |t: usize, k: usize| onsets.get([t, k]).copied().unwrap_or(0.0);
    for t in 0..onsets.nrows() {
        for k in 0..onsets.ncols() {
            let v = at(t, k);
            if v >= THRESHOLD && v > at(t.wrapping_sub(1), k) && v >= at(t + 1, k) {
                let time = (t * HOP) as f32 / SAMPLE_RATE as f32;
                println!("{time:.2}\t{}\t{v:.2}", k + LOWEST_MIDI as usize);
            }
        }
    }
    Ok(())
}
