//! When anyone speaks in a recording.

use anyhow::{Result, anyhow};
use kjarni::vad::{SpeechDetection, VoiceDetector};
use serde_json::json;

pub struct VadArgs<'a> {
    pub file: &'a str,
    pub threshold: f32,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
    pub format: &'a str,
    pub quiet: bool,
}

pub async fn run(args: VadArgs<'_>) -> Result<()> {
    check_format(args.format)?;
    let mut builder = VoiceDetector::builder()
        .threshold(args.threshold)
        .min_silence_ms(args.min_silence_ms)
        .speech_pad_ms(args.speech_pad_ms);
    if args.quiet {
        builder = builder.quiet();
    }
    let vad = builder.build().await?;
    let found = vad.detect_file(args.file)?;
    print!("{}", format_detection(&found, args.format)?);
    Ok(())
}

fn check_format(format: &str) -> Result<()> {
    match format {
        "text" | "json" => Ok(()),
        other => Err(anyhow!("Unknown format '{other}'. Use text or json.")),
    }
}

/// `HH:MM:SS.ss`.
fn clock(seconds: f32) -> String {
    let centis = (seconds.max(0.0) * 100.0).round() as u64;
    let (h, rest) = (centis / 360_000, centis % 360_000);
    let (m, rest) = (rest / 6_000, rest % 6_000);
    format!("{h:02}:{m:02}:{:02}.{:02}", rest / 100, rest % 100)
}

fn format_detection(d: &SpeechDetection, format: &str) -> Result<String> {
    check_format(format)?;
    Ok(match format {
        "json" => {
            // Milliseconds are as fine as the model's 32 ms frames allow.
            let ms = |secs: f32| (secs as f64 * 1000.0).round() / 1000.0;
            let segments: Vec<_> = d
                .segments
                .iter()
                .map(|s| json!({ "start": ms(s.start), "end": ms(s.end) }))
                .collect();
            let doc = json!({
                "duration": ms(d.duration_secs),
                "speech": ms(d.speech_secs()),
                "segments": segments,
            });
            format!("{}\n", serde_json::to_string_pretty(&doc)?)
        }
        _ => d
            .segments
            .iter()
            .map(|s| format!("{} - {}\n", clock(s.start), clock(s.end)))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kjarni::vad::SpeechSegment;

    fn two() -> SpeechDetection {
        SpeechDetection {
            segments: vec![
                SpeechSegment {
                    start: 1.25,
                    end: 4.5,
                },
                SpeechSegment {
                    start: 3725.5,
                    end: 3730.0,
                },
            ],
            duration_secs: 3731.0,
        }
    }

    #[test]
    fn text_prints_one_segment_a_line() {
        assert_eq!(
            format_detection(&two(), "text").unwrap(),
            "00:00:01.25 - 00:00:04.50\n01:02:05.50 - 01:02:10.00\n"
        );
    }

    #[test]
    fn json_gives_the_segments_and_the_total_speech() {
        let json: serde_json::Value =
            serde_json::from_str(&format_detection(&two(), "json").unwrap()).unwrap();
        assert_eq!(json["duration"], 3731.0);
        assert_eq!(json["speech"], 7.75);
        assert_eq!(json["segments"][1]["start"], 3725.5);
        // f32 seconds print as milliseconds, not as 7.5000005.
        let noisy = SpeechDetection {
            segments: vec![SpeechSegment {
                start: 0.29,
                end: 7.7900004,
            }],
            duration_secs: 11.0,
        };
        let json: serde_json::Value =
            serde_json::from_str(&format_detection(&noisy, "json").unwrap()).unwrap();
        assert_eq!(json["speech"], 7.5);
        assert_eq!(json["segments"][0]["end"], 7.79);
        assert!(format_detection(&two(), "srt").is_err());
    }
}
