//! `kjarni dub`: a recording or video spoken again in English, caption by
//! caption, a voice per speaker, over its own audio.

use anyhow::{Result, anyhow};
use kjarni::speaker::{CaptionOptions, Cue, Fit, Speaker, parse_captions};
use kjarni::transcriber::{Transcriber, TranscriptionSegment, segments_to_srt};
use kjarni::translator::Translator;

/// Languages dubbed from: those with an Opus-MT model into English, and
/// English itself, spoken again.
pub const DUB_FROM: [&str; 5] = ["en", "de", "es", "fr", "zh"];

pub struct DubArgs<'a> {
    pub input: &'a str,
    pub output: &'a str,
    pub language: Option<&'a str>,
    pub model: &'a str,
    pub voices: Option<&'a str>,
    pub captions: Option<&'a str>,
    pub no_mix: bool,
    pub gpu: bool,
    pub quiet: bool,
}

/// The Opus-MT model from `language` into English, or `None` for English.
fn translation_model(language: &str) -> Result<Option<String>> {
    let language = language.to_ascii_lowercase();
    if language == "en" || language == "english" {
        return Ok(None);
    }
    if !DUB_FROM.contains(&language.as_str()) {
        return Err(anyhow!(
            "Cannot dub from '{language}' yet: Kjarni translates into English from {}",
            DUB_FROM[1..].join(", ")
        ));
    }
    Ok(Some(format!("opus-mt-{language}-en")))
}

/// The captions of transcribed segments as SRT, split to caption length as
/// `kjarni transcribe -f srt` writes them, and read back: what is spoken is
/// what the file says.
fn captions(segments: &[TranscriptionSegment]) -> Result<(String, Vec<Cue>)> {
    let segments: Vec<TranscriptionSegment> = segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .cloned()
        .collect();
    let srt = segments_to_srt(&segments);
    let cues = parse_captions(&srt)?;
    Ok((srt, cues))
}

pub async fn run(args: DubArgs<'_>) -> Result<()> {
    let format = crate::commands::speak::output_format(args.output)?;
    if let Some(language) = args.language {
        translation_model(language)?;
    }
    let path = std::path::Path::new(args.input);
    if !path.is_file() {
        return Err(anyhow!("Not a file: {}", args.input));
    }

    // Who says what, and when.
    let (segments, language) = {
        let mut builder = Transcriber::builder(args.model)
            .timestamps(true)
            .speakers(true);
        builder = if args.gpu {
            builder.gpu()
        } else {
            builder.cpu()
        };
        if args.quiet {
            builder = builder.quiet();
        }
        if let Some(language) = args.language {
            builder = builder.language(language);
        }
        let transcriber = builder.build().await.map_err(|e| anyhow!("{e}"))?;
        let result = transcriber
            .transcribe_file(args.input)
            .map_err(|e| anyhow!("Transcription failed: {e}"))?;
        (result.segments, result.language)
    };
    let mut segments = segments;
    if segments.iter().all(|s| s.text.trim().is_empty()) {
        return Err(anyhow!("Nothing was said in {}", args.input));
    }

    // Into English, a segment at a time so each keeps its sentence. The
    // words' times are of the original, so the captions are split anew.
    if let Some(model) = translation_model(&language)? {
        let mut builder = Translator::builder(&model);
        builder = if args.gpu {
            builder.gpu()
        } else {
            builder.cpu()
        };
        if args.quiet {
            builder = builder.quiet();
        }
        let translator = builder.build().await.map_err(|e| anyhow!("{e}"))?;
        for segment in &mut segments {
            if segment.text.trim().is_empty() {
                continue;
            }
            segment.text = translator
                .translate(segment.text.trim(), &language, "en")
                .await
                .map_err(|e| anyhow!("Translation failed: {e}"))?
                .trim()
                .to_string();
            segment.words.clear();
        }
    }
    let (srt, cues) = captions(&segments)?;
    if !args.quiet {
        eprintln!("\n{} captions from {language}", cues.len());
    }
    if let Some(file) = args.captions {
        std::fs::write(file, &srt)?;
    }

    // Spoken in place.
    let mut builder = Speaker::builder("kokoro-82m");
    builder = if args.gpu {
        builder.gpu()
    } else {
        builder.cpu()
    };
    if args.quiet {
        builder = builder.quiet();
    }
    let speaker = builder.build().await?;
    let options = CaptionOptions {
        voices: args
            .voices
            .map(crate::commands::speak::parse_voices)
            .transpose()?
            .unwrap_or_default(),
        ..Default::default()
    };
    let track = speaker.speak_captions(&cues, &options)?;
    let speech = if args.no_mix {
        track.speech.clone()
    } else {
        track.mix_over_file(args.input, 12.0)?
    };
    std::fs::write(args.output, speech.encode(format)?)?;

    if !args.quiet {
        for (name, voice) in &track.voices {
            eprintln!("{name}: {voice}");
        }
        for cue in &track.cues {
            if cue.fit == Fit::TooLong {
                let c = &cues[cue.index];
                eprintln!(
                    "caption {} at {:.2} s is too long even at 1.3x: \"{}\"",
                    cue.index + 1,
                    c.start,
                    c.text
                );
            }
        }
        eprintln!(
            "Dubbed {} captions into {:.1} s of audio, written to {}",
            track.cues.len(),
            speech.duration(),
            args.output
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_with_a_model_into_english_are_dubbed() {
        assert_eq!(translation_model("en").unwrap(), None);
        assert_eq!(translation_model("English").unwrap(), None);
        assert_eq!(
            translation_model("DE").unwrap().as_deref(),
            Some("opus-mt-de-en")
        );
        let err = translation_model("is").unwrap_err().to_string();
        assert!(err.contains("de, es, fr, zh"), "{err}");
    }

    #[test]
    fn captions_are_the_srt_written() {
        let seg = |start, end, text: &str, speaker| TranscriptionSegment {
            start,
            end,
            text: text.into(),
            words: Vec::new(),
            speaker,
        };
        let (srt, cues) = captions(&[
            seg(0.0, 1.5, " Hello.", Some(0)),
            seg(1.5, 2.0, "  ", Some(1)),
            seg(
                2.0,
                6.0,
                " Hi! It is good to see you all here today, after such a long and cold winter, and we have a lot to talk about.",
                Some(1),
            ),
            seg(6.0, 7.0, " Nobody.", None),
        ])
        .unwrap();
        assert_eq!(parse_captions(&srt).unwrap(), cues);
        assert_eq!(cues[0].speaker.as_deref(), Some("Speaker 1"));
        assert_eq!(cues[0].text, "Hello.");
        // The long line is split in two over its time, both Speaker 2's.
        assert_eq!(cues.len(), 4, "{cues:?}");
        assert_eq!((cues[1].start, cues[2].end), (2.0, 6.0));
        assert!(cues[1].end > 2.0 && cues[1].end == cues[2].start);
        assert!(
            cues[1..3]
                .iter()
                .all(|c| c.speaker.as_deref() == Some("Speaker 2"))
        );
        assert_eq!(cues[3].speaker, None);
    }
}
