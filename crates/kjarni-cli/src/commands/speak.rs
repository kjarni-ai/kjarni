//! Text to speech with Kokoro.

use anyhow::{Result, anyhow};
use kjarni::speaker::{
    AudioFormat, CaptionOptions, Fit, SpeakOptions, Speaker, Speech, SpokenWord, parse_captions,
};

pub struct SpeakArgs<'a> {
    pub input: &'a [String],
    pub output: Option<&'a str>,
    pub words: Option<&'a str>,
    pub srt: Option<&'a str>,
    pub voices: Option<&'a str>,
    pub mix: Option<&'a str>,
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

    if let Some(captions) = args.srt {
        let path = args
            .output
            .ok_or_else(|| anyhow!("--srt needs -o for the track"))?;
        return speak_captions(&speaker, captions, path, &args);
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
pub(crate) fn output_format(path: &str) -> Result<AudioFormat> {
    AudioFormat::from_path(path).ok_or_else(|| {
        anyhow!(
            "Kjarni writes speech as .wav, .flac, .opus (or .ogg), .mp3 or raw 16-bit .pcm, \
             not '{path}'."
        )
    })
}

/// `speech` as a file in the format `path`'s extension names.
fn encode_for(speech: &Speech, path: &str) -> Result<Vec<u8>> {
    Ok(speech.encode(output_format(path)?)?)
}

/// `--srt`: the captions spoken as one track, mixed over `--mix` if given.
fn speak_captions(speaker: &Speaker, captions: &str, path: &str, args: &SpeakArgs) -> Result<()> {
    let text =
        std::fs::read_to_string(captions).map_err(|e| anyhow!("Cannot read {captions}: {e}"))?;
    let cues = parse_captions(&text)?;
    if cues.is_empty() {
        return Err(anyhow!("No captions in {captions}"));
    }
    let options = CaptionOptions {
        voices: args
            .voices
            .map(parse_voices)
            .transpose()?
            .unwrap_or_default(),
        ..Default::default()
    };
    let track = speaker.speak_captions(&cues, &options)?;
    let speech = match args.mix {
        Some(original) => track.mix_over_file(original, 12.0)?,
        None => track.speech.clone(),
    };
    std::fs::write(path, encode_for(&speech, path)?)?;
    if !args.quiet {
        for (name, voice) in &track.voices {
            eprintln!("{name}: {voice}");
        }
        for cue in &track.cues {
            let c = &cues[cue.index];
            let note = match (cue.fit, cue.ran_on) {
                (_, true) => "ran into the gap after it",
                (Fit::TooLong, _) => "too long even at 1.3x: overlaps what follows",
                _ => continue,
            };
            eprintln!(
                "caption {} at {:.2} s ({:.1} s): {note}",
                cue.index + 1,
                c.start,
                c.end - c.start
            );
        }
        eprintln!(
            "{} captions spoken in {:.1} s of audio, written to {path}",
            track.cues.len(),
            speech.duration()
        );
    }
    Ok(())
}

/// `"Speaker 1=am_michael,Speaker 2=af_heart"` as pairs.
pub(crate) fn parse_voices(list: &str) -> Result<Vec<(String, String)>> {
    list.split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|pair| {
            let (name, voice) = pair
                .split_once('=')
                .ok_or_else(|| anyhow!("--voices takes NAME=VOICE pairs, not '{pair}'"))?;
            Ok((name.trim().to_string(), voice.trim().to_string()))
        })
        .collect()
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
    fn voices_are_name_voice_pairs() {
        assert_eq!(
            parse_voices("Speaker 1=am_michael, Anna = af_heart,").unwrap(),
            [
                ("Speaker 1".to_string(), "am_michael".to_string()),
                ("Anna".to_string(), "af_heart".to_string())
            ]
        );
        assert!(parse_voices("am_michael").is_err());
    }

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
    fn caption_tracks_are_written_in_the_format_the_extension_names() {
        let speech = Speech {
            samples: (0..24_000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect(),
            sample_rate: 24_000,
        };
        let head = |path: &str| encode_for(&speech, path).unwrap()[..4].to_vec();
        assert_eq!(head("a.wav"), b"RIFF");
        assert_eq!(head("a.flac"), b"fLaC");
        assert_eq!(head("a.opus"), b"OggS");
        assert_eq!(head("a.ogg"), b"OggS");
        let mp3 = encode_for(&speech, "a.mp3").unwrap();
        assert!(
            mp3.starts_with(b"ID3") || (mp3[0] == 0xFF && mp3[1] & 0xE0 == 0xE0),
            "not an MP3: {:02x?}",
            &mp3[..4]
        );
        assert_eq!(encode_for(&speech, "a.pcm").unwrap().len(), 48_000);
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
