//! Text to speech with Kokoro.

use anyhow::{Result, anyhow};
use kjarni::speaker::{AudioFormat, SpeakOptions, Speaker, SpokenWord};

pub struct SpeakArgs<'a> {
    pub input: &'a [String],
    pub output: Option<&'a str>,
    pub words: Option<&'a str>,
    pub voice: &'a str,
    pub speed: f32,
    pub model: &'a str,
    pub model_path: Option<&'a str>,
    pub phonemes: bool,
    pub show_phonemes: bool,
    pub list_voices: bool,
    pub seed: u64,
    pub fallback: bool,
    pub lexicons: &'a [String],
    pub gpu: bool,
    pub quiet: bool,
}

pub async fn run(args: SpeakArgs<'_>) -> Result<()> {
    let format = args.output.map(output_format).transpose()?;
    let mut builder = match args.model_path {
        Some(path) => Speaker::builder("").model_path(path),
        None => Speaker::builder(args.model),
    };
    // Listing voices or speaking phonemes needs no dictionaries or byt5-g2p.
    let fallback = args.fallback && !args.phonemes && !args.list_voices;
    builder = builder
        .voice(args.voice)
        .speed(args.speed)
        .seed(args.seed)
        .fallback(fallback);
    for path in args.lexicons {
        builder = builder.lexicon(path);
    }
    builder = if args.gpu {
        builder.gpu()
    } else {
        builder.cpu()
    };
    if args.quiet {
        builder = builder.quiet();
    }
    let speaker = builder.build().await?;

    if args.list_voices {
        for voice in speaker.voices() {
            println!("{voice}");
        }
        return Ok(());
    }

    let text = crate::commands::util::resolve_inputs(args.input)?.join("\n");
    if text.trim().is_empty() {
        return Err(anyhow!("Nothing to speak: no text given."));
    }
    let options = SpeakOptions::default();

    if args.show_phonemes {
        println!("{}", speaker.phonemes(&text, None)?);
        return Ok(());
    }

    if let Some(words_path) = args.words {
        let timed = speaker.speak_timed(&text, &options)?;
        std::fs::write(words_path, words_json(&timed.words)?)?;
        match args.output {
            Some(path) => {
                let format = format.unwrap_or(AudioFormat::Wav);
                std::fs::write(path, timed.speech.encode(format)?)?;
            }
            None => {
                let mut player = crate::commands::play::Player::open(speaker.sample_rate())?;
                player.play(timed.speech.samples.clone())?;
                player.finish()?;
            }
        }
        if !args.quiet {
            eprintln!(
                "{:.1} s of speech, {} words timed in {words_path}",
                timed.speech.duration(),
                timed.words.iter().filter(|w| w.is_word()).count()
            );
        }
        return Ok(());
    }

    match args.output {
        Some(path) => {
            let speech = if args.phonemes {
                speaker.speak_phonemes(&text, &options)?
            } else {
                speaker.speak_with(&text, &options)?
            };
            let format = format.unwrap_or(AudioFormat::Wav);
            std::fs::write(path, speech.encode(format)?)?;
            if !args.quiet {
                eprintln!("{:.1} s of speech written to {path}", speech.duration());
            }
        }
        None => {
            let mut player = crate::commands::play::Player::open(speaker.sample_rate())?;
            if args.phonemes {
                player.play(speaker.speak_phonemes(&text, &options)?.samples)?;
            } else {
                for piece in speaker.stream_with(&text, &options)? {
                    player.play(piece?.samples)?;
                }
            }
            player.finish()?;
        }
    }
    Ok(())
}

/// The format the output's extension names, checked before the model loads.
fn output_format(path: &str) -> Result<AudioFormat> {
    AudioFormat::from_path(path).ok_or_else(|| {
        anyhow!(
            "Kjarni writes speech as .wav, .flac, .opus (or .ogg), .mp3 or raw 16-bit .pcm, \
             not '{path}'."
        )
    })
}

/// Each spoken token as `{"text", "phonemes", "start", "end"}`, times in
/// seconds to the millisecond.
fn words_json(words: &[SpokenWord]) -> Result<String> {
    let ms = |t: f32| (t as f64 * 1000.0).round() / 1000.0;
    let list: Vec<serde_json::Value> = words
        .iter()
        .map(|w| {
            serde_json::json!({
                "text": w.text,
                "phonemes": w.phonemes,
                "start": ms(w.start),
                "end": ms(w.end),
            })
        })
        .collect();
    Ok(serde_json::to_string_pretty(&list)? + "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_written_as_json_to_the_millisecond() {
        let words = [SpokenWord {
            text: "Hello".into(),
            phonemes: "həlˈO".into(),
            start: 0.25,
            end: 0.67500001,
        }];
        let v: serde_json::Value = serde_json::from_str(&words_json(&words).unwrap()).unwrap();
        assert_eq!(
            v,
            serde_json::json!([{ "text": "Hello", "phonemes": "həlˈO", "start": 0.25, "end": 0.675 }])
        );
    }

    #[test]
    fn the_extension_picks_the_format() {
        assert_eq!(output_format("out.wav").unwrap(), AudioFormat::Wav);
        assert_eq!(output_format("OUT.WAV").unwrap(), AudioFormat::Wav);
        assert_eq!(output_format("raw.pcm").unwrap(), AudioFormat::Pcm);
        assert_eq!(output_format("a.flac").unwrap(), AudioFormat::Flac);
        assert_eq!(output_format("a.opus").unwrap(), AudioFormat::Opus);
        assert_eq!(output_format("a.mp3").unwrap(), AudioFormat::Mp3);
        let err = output_format("out.m4a").unwrap_err().to_string();
        assert!(err.contains(".mp3"), "{err}");
    }
}
