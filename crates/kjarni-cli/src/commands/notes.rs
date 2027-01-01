//! Which notes are played in a recording.

use anyhow::{Result, anyhow, bail};
use kjarni::notes::{NoteTranscriber, NoteTranscription};
use serde_json::json;

pub struct NotesArgs<'a> {
    pub file: &'a str,
    pub onset_threshold: f32,
    pub frame_threshold: f32,
    pub min_note_ms: f32,
    pub min_frequency: Option<f32>,
    pub max_frequency: Option<f32>,
    pub no_melodia: bool,
    pub format: Option<&'a str>,
    pub output: Option<&'a str>,
    pub quiet: bool,
}

pub async fn run(args: NotesArgs<'_>) -> Result<()> {
    let format = format_for(args.format, args.output)?;
    let mut builder = NoteTranscriber::builder()
        .onset_threshold(args.onset_threshold)
        .frame_threshold(args.frame_threshold)
        .min_note_ms(args.min_note_ms)
        .melodia(!args.no_melodia);
    if let Some(hz) = args.min_frequency {
        builder = builder.min_frequency(hz);
    }
    if let Some(hz) = args.max_frequency {
        builder = builder.max_frequency(hz);
    }
    if args.quiet {
        builder = builder.quiet();
    }
    let found = builder.build().await?.transcribe_file(args.file)?;
    let bytes = match format {
        "midi" => found.to_midi(),
        other => format_notes(&found, other)?.into_bytes(),
    };
    match args.output {
        Some(path) => std::fs::write(path, bytes).map_err(|e| anyhow!("writing {path}: {e}"))?,
        None => print!("{}", String::from_utf8(bytes)?),
    }
    Ok(())
}

/// The format asked for, or the output file's: `.mid` and `.midi` are MIDI.
fn format_for<'a>(format: Option<&'a str>, output: Option<&str>) -> Result<&'a str> {
    let by_name = output.and_then(|o| {
        let o = o.to_ascii_lowercase();
        (o.ends_with(".mid") || o.ends_with(".midi")).then_some("midi")
    });
    let format = format.or(by_name).unwrap_or("text");
    match format {
        "text" | "json" => Ok(format),
        "midi" if output.is_some() => Ok("midi"),
        "midi" => bail!("MIDI is a binary file: give it a name with -o, such as -o notes.mid"),
        other => bail!("Unknown format '{other}'. Use text, json or midi."),
    }
}

const NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// `C4` for MIDI 60.
fn name(pitch: u8) -> String {
    format!("{}{}", NAMES[pitch as usize % 12], pitch as i32 / 12 - 1)
}

fn format_notes(t: &NoteTranscription, format: &str) -> Result<String> {
    Ok(match format {
        "json" => {
            let ms = |secs: f64| (secs * 1000.0).round() / 1000.0;
            let notes: Vec<_> = t
                .notes
                .iter()
                .map(|n| {
                    json!({
                        "start": ms(n.start),
                        "end": ms(n.end),
                        "pitch": n.pitch,
                        "name": name(n.pitch),
                        "amplitude": (n.amplitude as f64 * 1000.0).round() / 1000.0,
                        "bends": n.bends,
                    })
                })
                .collect();
            let doc = json!({ "duration": ms(t.duration_secs), "notes": notes });
            format!("{}\n", serde_json::to_string_pretty(&doc)?)
        }
        _ => t
            .notes
            .iter()
            .map(|n| {
                format!(
                    "{:7.3} - {:7.3}  {:<4} {:3}  {:.2}\n",
                    n.start,
                    n.end,
                    name(n.pitch),
                    n.pitch,
                    n.amplitude
                )
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kjarni::notes::Note;

    fn two() -> NoteTranscription {
        NoteTranscription {
            notes: vec![
                Note {
                    start: 0.104,
                    end: 0.998,
                    pitch: 60,
                    amplitude: 0.7431,
                    bends: vec![0, 1],
                },
                Note {
                    start: 1.091,
                    end: 1.498,
                    pitch: 73,
                    amplitude: 0.689,
                    bends: vec![],
                },
            ],
            duration_secs: 2.5,
        }
    }

    #[test]
    fn notes_have_their_names() {
        assert_eq!(name(60), "C4");
        assert_eq!(name(21), "A0");
        assert_eq!(name(73), "C#5");
        assert_eq!(name(108), "C8");
    }

    #[test]
    fn text_is_one_note_a_line() {
        assert_eq!(
            format_notes(&two(), "text").unwrap(),
            "  0.104 -   0.998  C4    60  0.74\n  1.091 -   1.498  C#5   73  0.69\n"
        );
    }

    #[test]
    fn json_holds_times_pitches_and_bends() {
        let doc: serde_json::Value =
            serde_json::from_str(&format_notes(&two(), "json").unwrap()).unwrap();
        assert_eq!(doc["duration"], 2.5);
        assert_eq!(doc["notes"][0]["pitch"], 60);
        assert_eq!(doc["notes"][0]["name"], "C4");
        assert_eq!(doc["notes"][0]["amplitude"], 0.743);
        assert_eq!(doc["notes"][0]["bends"], json!([0, 1]));
        assert_eq!(doc["notes"][1]["start"], 1.091);
    }

    #[test]
    fn midi_goes_to_a_file() {
        assert_eq!(format_for(None, Some("out.MID")).unwrap(), "midi");
        assert_eq!(format_for(Some("midi"), Some("out.bin")).unwrap(), "midi");
        assert_eq!(format_for(Some("json"), Some("out.mid")).unwrap(), "json");
        assert_eq!(format_for(None, None).unwrap(), "text");
        assert!(format_for(Some("midi"), None).is_err());
        assert!(format_for(Some("csv"), None).is_err());
    }
}
