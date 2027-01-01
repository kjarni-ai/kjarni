//! Where the beats and bar starts are in a recording of music.

use anyhow::{Result, anyhow, bail};
use kjarni::beats::{BeatTrack, BeatTracker};
use serde_json::json;

pub struct BeatsArgs<'a> {
    pub file: &'a str,
    pub small: bool,
    pub format: &'a str,
    pub output: Option<&'a str>,
    pub quiet: bool,
}

pub async fn run(args: BeatsArgs<'_>) -> Result<()> {
    check_format(args.format)?;
    let mut builder = BeatTracker::builder().small(args.small);
    if args.quiet {
        builder = builder.quiet();
    }
    let found = builder.build().await?.track_file(args.file)?;
    let text = format_beats(&found, args.format)?;
    match args.output {
        Some(path) => std::fs::write(path, text).map_err(|e| anyhow!("writing {path}: {e}"))?,
        None => print!("{text}"),
    }
    Ok(())
}

fn check_format(format: &str) -> Result<()> {
    match format {
        "text" | "json" => Ok(()),
        other => bail!("Unknown format '{other}'. Use text or json."),
    }
}

/// Seconds to the millisecond, as the frames are 20 ms apart.
fn ms(secs: f64) -> f64 {
    (secs * 1000.0).round() / 1000.0
}

fn format_beats(t: &BeatTrack, format: &str) -> Result<String> {
    Ok(match format {
        "json" => {
            let doc = json!({
                "duration": ms(t.duration_secs),
                "tempo": t.tempo_bpm().map(|b| (b * 10.0).round() / 10.0),
                "beats": t.beats.iter().map(|&b| ms(b)).collect::<Vec<_>>(),
                "downbeats": t.downbeats.iter().map(|&b| ms(b)).collect::<Vec<_>>(),
            });
            format!("{}\n", serde_json::to_string_pretty(&doc)?)
        }
        _ => {
            let mut out = String::new();
            if let Some(bpm) = t.tempo_bpm() {
                out.push_str(&format!("# {bpm:.1} bpm\n"));
            }
            let mut bar = 0;
            for &b in &t.beats {
                if t.downbeats.contains(&b) {
                    bar += 1;
                    out.push_str(&format!("{b:8.3}  bar {bar}\n"));
                } else {
                    out.push_str(&format!("{b:8.3}\n"));
                }
            }
            out
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track() -> BeatTrack {
        BeatTrack {
            beats: vec![0.26, 0.76, 1.26, 1.76, 2.26],
            downbeats: vec![0.26, 2.26],
            duration_secs: 3.0,
        }
    }

    #[test]
    fn text_marks_each_bar() {
        assert_eq!(
            format_beats(&track(), "text").unwrap(),
            "# 120.0 bpm\n   0.260  bar 1\n   0.760\n   1.260\n   1.760\n   2.260  bar 2\n"
        );
    }

    #[test]
    fn json_holds_the_tempo_beats_and_bars() {
        let doc: serde_json::Value =
            serde_json::from_str(&format_beats(&track(), "json").unwrap()).unwrap();
        assert_eq!(doc["tempo"], 120.0);
        assert_eq!(doc["beats"][1], 0.76);
        assert_eq!(doc["downbeats"], json!([0.26, 2.26]));
        assert_eq!(doc["duration"], 3.0);
    }

    #[test]
    fn no_beats_is_no_tempo() {
        let empty = BeatTrack::default();
        assert_eq!(format_beats(&empty, "text").unwrap(), "");
        let doc: serde_json::Value =
            serde_json::from_str(&format_beats(&empty, "json").unwrap()).unwrap();
        assert!(doc["tempo"].is_null());
        assert!(check_format("midi").is_err());
    }
}
