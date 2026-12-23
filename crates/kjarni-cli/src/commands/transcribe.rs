//! Transcription command using Whisper models

use anyhow::{Result, anyhow};
use futures::{StreamExt, pin_mut};
use std::io::{self, Write};
use std::path::Path;

use kjarni::transcriber::{KnownVoice, Transcriber, TranscriptionResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Text,
    Srt,
    Vtt,
    Json,
}

impl OutputFormat {
    fn parse(format: &str) -> Result<Self> {
        match format.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            "json" => Ok(Self::Json),
            other => Err(anyhow!(
                "Unknown format: '{}'. Use: text, srt, vtt, json",
                other
            )),
        }
    }

    fn needs_timestamps(self) -> bool {
        matches!(self, Self::Srt | Self::Vtt | Self::Json)
    }
}

/// Run the transcribe command.
pub async fn run(
    file: &str,
    model: &str,
    model_path: Option<&str>,
    language: Option<&str>,
    translate: bool,
    timestamps: bool,
    speakers: bool,
    max_speakers: Option<usize>,
    num_speakers: Option<usize>,
    known_voices: Option<&str>,
    prompt: Option<&str>,
    carry_prompt: bool,
    format: &str,
    max_tokens: Option<usize>,
    no_stream: bool,
    gpu: bool,
    quiet: bool,
) -> Result<()> {
    let output_format = OutputFormat::parse(format)?;
    let speakers =
        speakers || max_speakers.is_some() || num_speakers.is_some() || known_voices.is_some();
    let need_timestamps = timestamps || speakers || output_format.needs_timestamps();

    // Validate input file exists
    let path = Path::new(file);
    if !path.exists() {
        return Err(anyhow!("Audio file not found: {}", file));
    }
    if !path.is_file() {
        return Err(anyhow!("Path is not a file: {}", file));
    }

    // Build transcriber
    let mut builder = Transcriber::builder(model);
    if let Some(path) = model_path {
        builder = builder.model_path(path);
    }

    if gpu {
        builder = builder.gpu();
    } else {
        builder = builder.cpu();
    }

    if quiet {
        builder = builder.quiet();
    }

    if let Some(lang) = language {
        builder = builder.language(lang);
    }

    if translate {
        builder = builder.translate();
    }

    if need_timestamps {
        builder = builder.timestamps(true);
    }

    if speakers {
        builder = builder.speakers(true);
    }

    if let Some(n) = num_speakers {
        builder = builder.num_speakers(n);
    }
    if let Some(file) = known_voices {
        builder = builder.known_voices(read_known_voices(file)?);
    }
    if let Some(n) = max_speakers {
        builder = builder.max_speakers(n);
    }

    if let Some(text) = prompt {
        builder = builder.prompt(text).carry_prompt(carry_prompt);
    }

    if let Some(max) = max_tokens {
        builder = builder.max_tokens(max);
    }

    let transcriber = builder.build().await.map_err(|e| anyhow!("{}", e))?;

    // Show info
    if !quiet {
        eprintln!("Model: {}", transcriber.model_name());
        eprintln!("Device: {:?}", transcriber.device());
        if let Some(lang) = language {
            eprintln!("Language: {}", lang);
        } else {
            eprintln!("Language: auto-detect");
        }
        if translate {
            eprintln!("Task: translate to English");
        } else {
            eprintln!("Task: transcribe");
        }
        if speakers {
            eprintln!("Speakers: Nemotron 3 Diarization");
        }
        eprintln!("Input: {}", file);
        eprintln!();
    }

    if !streams(no_stream, need_timestamps) {
        // Full result mode
        let result = transcriber
            .transcribe_file(file)
            .map_err(|e| anyhow!("Transcription failed: {}", e))?;

        print!("{}", render_output(&result, output_format, timestamps));

        if !quiet {
            eprintln!();
            eprintln!("Duration: {:.2}s", result.duration_secs);
            eprintln!("Language: {}", result.language);
        }
    } else {
        // Streaming mode
        let stream = transcriber
            .stream_file(file)
            .await
            .map_err(|e| anyhow!("Transcription failed: {}", e))?;

        pin_mut!(stream);

        let mut stdout = io::stdout();
        let mut generated_any = false;

        while let Some(token_result) = stream.next().await {
            let token = token_result.map_err(|e| anyhow!("Streaming error: {}", e))?;

            // Skip special tokens in streaming output
            if !token.is_special {
                print!("{}", token.text);
                stdout.flush()?;
                generated_any = true;
            }
        }

        if generated_any {
            println!();
        }
    }

    Ok(())
}

/// Whether to print tokens as they decode. Streamed tokens carry no times, so
/// `--timestamps` and subtitle formats wait for the full result.
fn streams(no_stream: bool, need_timestamps: bool) -> bool {
    !no_stream && !need_timestamps
}

fn render_output(result: &TranscriptionResult, format: OutputFormat, timestamps: bool) -> String {
    let speaker = |s: Option<usize>| {
        s.map(|s| format!("{}: ", result.speaker_label(s)))
            .unwrap_or_default()
    };
    match format {
        OutputFormat::Json => format!("{:#}\n", transcript_json(result)),
        OutputFormat::Srt => result.to_srt(),
        OutputFormat::Vtt => result.to_vtt(),
        OutputFormat::Text => {
            if timestamps && !result.segments.is_empty() {
                let mut out = String::new();
                for segment in &result.segments {
                    out.push_str(&format!(
                        "[{} --> {}] {}{}\n",
                        format_timestamp(segment.start),
                        format_timestamp(segment.end),
                        speaker(segment.speaker),
                        segment.text.trim()
                    ));
                }
                out
            } else if result.segments.iter().any(|s| s.speaker.is_some()) {
                // One paragraph per turn.
                let mut turns: Vec<(Option<usize>, String)> = Vec::new();
                for segment in &result.segments {
                    match turns.last_mut() {
                        Some((who, text)) if *who == segment.speaker => {
                            // Kyutai's and Parakeet's segments open without
                            // the space Whisper's have.
                            if !segment.text.starts_with(char::is_whitespace)
                                && !text.ends_with(char::is_whitespace)
                            {
                                text.push(' ');
                            }
                            text.push_str(&segment.text)
                        }
                        _ => turns.push((segment.speaker, segment.text.clone())),
                    }
                }
                turns
                    .iter()
                    .map(|(who, text)| format!("{}{}\n", speaker(*who), text.trim()))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                format!("{}\n", result.text.trim())
            }
        }
    }
}

/// The transcript as JSON: segments with their words, speakers numbered from
/// 0 as in the API, and each speaker's voice.
fn transcript_json(result: &TranscriptionResult) -> serde_json::Value {
    use serde_json::json;
    let segments: Vec<_> = result
        .segments
        .iter()
        .map(|s| {
            let words: Vec<_> = s
                .words
                .iter()
                .map(|w| {
                    json!({
                        "start": w.start,
                        "end": w.end,
                        "text": w.text,
                        "speaker": w.speaker,
                        "probability": w.probability,
                    })
                })
                .collect();
            json!({
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "speaker": s.speaker,
                "words": words,
            })
        })
        .collect();
    json!({
        "text": result.text,
        "language": result.language,
        "duration_secs": result.duration_secs,
        "segments": segments,
        "voices": voices_json(&result.voices),
    })
}

/// Speakers' voices as JSON: speaker, name, seconds of speech and embedding,
/// the shape `--known-voices` reads back.
pub(crate) fn voices_json(voices: &[kjarni::transcriber::SpeakerVoice]) -> serde_json::Value {
    voices
        .iter()
        .map(|v| {
            serde_json::json!({
                "speaker": v.speaker,
                "name": v.name,
                "speech_secs": v.speech_secs,
                "embedding": v.embedding,
            })
        })
        .collect()
}

/// Known voices from `file`: a list of `{"name", "embedding"}`, or a
/// transcript from `--format json` whose voices have names. Voices without a
/// name are left out.
pub(crate) fn read_known_voices(file: &str) -> Result<Vec<KnownVoice>> {
    let text = std::fs::read_to_string(file)
        .map_err(|e| anyhow!("Cannot read known voices from {file}: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| anyhow!("{file} is not JSON: {e}"))?;
    let list = match &value {
        serde_json::Value::Array(list) => list,
        serde_json::Value::Object(o) => match o.get("voices") {
            Some(serde_json::Value::Array(list)) => list,
            _ => return Err(anyhow!("{file} has no \"voices\" list")),
        },
        _ => return Err(anyhow!("{file} should hold a list of voices")),
    };
    let mut voices = Vec::new();
    for v in list {
        let Some(name) = v.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let embedding = v
            .get("embedding")
            .and_then(|e| e.as_array())
            .and_then(|e| {
                e.iter()
                    .map(|x| x.as_f64().map(|x| x as f32))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| {
                anyhow!("the voice {name:?} in {file} has no list of numbers as its embedding")
            })?;
        voices.push(KnownVoice {
            name: name.to_string(),
            embedding,
        });
    }
    if voices.is_empty() {
        return Err(anyhow!("{file} has no voice with a name"));
    }
    Ok(voices)
}

/// Format seconds as HH:MM:SS.mmm or MM:SS.mmm
fn format_timestamp(seconds: f32) -> String {
    let total_ms = (seconds * 1000.0) as u64;
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let secs = total_secs % 60;
    let total_mins = total_secs / 60;
    let mins = total_mins % 60;
    let hours = total_mins / 60;

    if hours > 0 {
        format!("{:02}:{:02}:{:02}.{:03}", hours, mins, secs, ms)
    } else {
        format!("{:02}:{:02}.{:03}", mins, secs, ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kjarni::transcriber::TranscriptionSegment;

    #[test]
    fn timestamps_turn_off_streaming() {
        assert!(streams(false, false));
        assert!(!streams(false, true));
        assert!(!streams(true, false));
        assert!(!streams(true, true));
    }

    #[test]
    fn timestamps_format_as_minutes_or_hours() {
        assert_eq!(format_timestamp(0.0), "00:00.000");
        assert_eq!(format_timestamp(29.54), "00:29.540");
        assert_eq!(format_timestamp(3725.5), "01:02:05.500");
    }

    #[test]
    fn parses_supported_formats_and_rejects_unknown() {
        assert_eq!(OutputFormat::parse("text").unwrap(), OutputFormat::Text);
        assert_eq!(OutputFormat::parse("srt").unwrap(), OutputFormat::Srt);
        assert_eq!(OutputFormat::parse("VTT").unwrap(), OutputFormat::Vtt);
        assert!(!OutputFormat::Text.needs_timestamps());
        assert!(OutputFormat::Srt.needs_timestamps());
        assert!(OutputFormat::Vtt.needs_timestamps());

        assert_eq!(OutputFormat::parse("json").unwrap(), OutputFormat::Json);
        assert!(OutputFormat::Json.needs_timestamps());

        let err = OutputFormat::parse("xml").unwrap_err().to_string();
        assert!(err.contains("Unknown format"));
        assert!(err.contains("text, srt, vtt, json"));
    }

    /// A transcript's voices, saved with `--format json` and given names,
    /// come back as known voices; voices left without a name are skipped.
    #[test]
    fn json_voices_come_back_as_known_voices() {
        use kjarni::transcriber::SpeakerVoice;
        let voice = |speaker: usize, x: f32| SpeakerVoice {
            speaker,
            embedding: vec![x; 192],
            speech_secs: 4.5,
            name: None,
        };
        let result = TranscriptionResult {
            text: " Hi.".into(),
            segments: vec![TranscriptionSegment {
                start: 0.0,
                end: 1.0,
                text: " Hi.".into(),
                speaker: Some(1),
                ..Default::default()
            }],
            language: "en".into(),
            duration_secs: 1.0,
            voices: vec![voice(0, 0.5), voice(1, -0.25)],
        };
        let out = render_output(&result, OutputFormat::Json, false);
        let mut json: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(json["segments"][0]["speaker"], 1);
        assert_eq!(json["voices"][1]["speech_secs"], 4.5);
        assert_eq!(json["voices"][0]["name"], serde_json::Value::Null);
        json["voices"][1]["name"] = "Anna".into();

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("voices.json");
        std::fs::write(&file, json.to_string()).unwrap();
        let known = read_known_voices(file.to_str().unwrap()).unwrap();
        assert_eq!(known.len(), 1);
        assert_eq!(known[0].name, "Anna");
        assert_eq!(known[0].embedding, vec![-0.25; 192]);

        std::fs::write(&file, r#"[{"name": "A", "embedding": "no"}]"#).unwrap();
        let err = read_known_voices(file.to_str().unwrap()).unwrap_err();
        assert!(err.to_string().contains("no list of numbers"), "{err}");
    }

    #[test]
    fn speaker_turns_are_paragraphs() {
        let seg = |start: f32, text: &str, speaker: usize| TranscriptionSegment {
            start,
            end: start + 1.0,
            text: text.into(),
            speaker: Some(speaker),
            ..Default::default()
        };
        let result = TranscriptionResult {
            text: " Ask not. What you can do. Four score.".into(),
            segments: vec![
                seg(0.0, " Ask not.", 0),
                seg(1.0, " What you can do.", 0),
                seg(2.0, " Four score.", 1),
            ],
            language: "en".into(),
            duration_secs: 3.0,
            voices: Vec::new(),
        };
        assert_eq!(
            render_output(&result, OutputFormat::Text, false),
            "Speaker 1: Ask not. What you can do.\n\nSpeaker 2: Four score.\n"
        );
        assert_eq!(
            render_output(&result, OutputFormat::Text, true),
            "[00:00.000 --> 00:01.000] Speaker 1: Ask not.\n\
             [00:01.000 --> 00:02.000] Speaker 1: What you can do.\n\
             [00:02.000 --> 00:03.000] Speaker 2: Four score.\n"
        );
    }

    #[test]
    fn known_voices_name_their_turns() {
        let seg = |start: f32, text: &str, speaker: usize| TranscriptionSegment {
            start,
            end: start + 1.0,
            text: text.into(),
            speaker: Some(speaker),
            ..Default::default()
        };
        let result = TranscriptionResult {
            text: " Ask not. Four score.".into(),
            segments: vec![seg(0.0, " Ask not.", 0), seg(1.0, " Four score.", 1)],
            language: "en".into(),
            duration_secs: 2.0,
            voices: vec![kjarni::transcriber::SpeakerVoice {
                speaker: 0,
                embedding: Vec::new(),
                speech_secs: 1.0,
                name: Some("Host".into()),
            }],
        };
        assert_eq!(
            render_output(&result, OutputFormat::Text, false),
            "Host: Ask not.\n\nSpeaker 2: Four score.\n"
        );
        assert_eq!(
            render_output(&result, OutputFormat::Text, true),
            "[00:00.000 --> 00:01.000] Host: Ask not.\n\
             [00:01.000 --> 00:02.000] Speaker 2: Four score.\n"
        );
        assert!(render_output(&result, OutputFormat::Srt, false).contains("\nHost: Ask not."));
        assert!(render_output(&result, OutputFormat::Vtt, false).contains("<v Host>Ask not."));
    }

    /// Kyutai's and Parakeet's segments open without a space; a turn still
    /// has one between its sentences.
    #[test]
    fn a_turn_spaces_segments_that_open_without_one() {
        let seg = |start: f32, text: &str, speaker: usize| TranscriptionSegment {
            start,
            end: start + 1.0,
            text: text.into(),
            speaker: Some(speaker),
            ..Default::default()
        };
        let result = TranscriptionResult {
            text: "Ask not. What you can do. Four score.".into(),
            segments: vec![
                seg(0.0, "Ask not.", 0),
                seg(1.0, "What you can do.", 0),
                seg(2.0, "Four score.", 1),
            ],
            language: "en".into(),
            duration_secs: 3.0,
            voices: Vec::new(),
        };
        assert_eq!(
            render_output(&result, OutputFormat::Text, false),
            "Speaker 1: Ask not. What you can do.\n\nSpeaker 2: Four score.\n"
        );
    }

    #[test]
    fn renders_srt_vtt_and_text_outputs() {
        let result = TranscriptionResult {
            text: " Hello world. This is a longer sentence that should wrap across lines cleanly."
                .into(),
            segments: vec![
                TranscriptionSegment {
                    start: 0.0,
                    end: 1.2,
                    text: " Hello world.".into(),
                    ..Default::default()
                },
                TranscriptionSegment {
                    start: 1.2,
                    end: 5.0,
                    text: " This is a longer sentence that should wrap across lines cleanly."
                        .into(),
                    ..Default::default()
                },
            ],
            language: "en".into(),
            duration_secs: 5.0,
            voices: Vec::new(),
        };

        assert_eq!(
            render_output(&result, OutputFormat::Text, false),
            "Hello world. This is a longer sentence that should wrap across lines cleanly.\n"
        );
        assert_eq!(
            render_output(&result, OutputFormat::Text, true),
            "[00:00.000 --> 00:01.200] Hello world.\n\
             [00:01.200 --> 00:05.000] This is a longer sentence that should wrap across lines cleanly.\n"
        );
        assert_eq!(
            render_output(&result, OutputFormat::Srt, false),
            "1\n00:00:00,000 --> 00:00:01,200\nHello world.\n\n\
             2\n00:00:01,200 --> 00:00:05,000\n\
             This is a longer sentence that should wrap\n\
             across lines cleanly.\n\n"
        );
        assert_eq!(
            render_output(&result, OutputFormat::Vtt, false),
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:01.200\nHello world.\n\n\
             00:00:01.200 --> 00:00:05.000\n\
             This is a longer sentence that should wrap\n\
             across lines cleanly.\n\n"
        );
    }
}
