//! A song split into vocals, drums, bass and other, as WAV files.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use kjarni::stems::{Quality, StemSeparator, Stems};

pub struct StemsArgs<'a> {
    pub file: &'a str,
    pub output: Option<&'a str>,
    pub stems: Option<&'a str>,
    pub quality: Option<&'a str>,
    pub quiet: bool,
}

const NAMES: [&str; 4] = ["vocals", "drums", "bass", "other"];

pub async fn run(args: StemsArgs<'_>) -> Result<()> {
    let wanted = wanted_stems(args.stems)?;
    let quality = args.quality.map(parse_quality).transpose()?;
    let dir = output_dir(args.file, args.output);
    let mut builder = StemSeparator::builder();
    if let Some(q) = quality {
        builder = builder.quality(q);
    }
    if args.quiet {
        builder = builder.quiet();
    }
    let separator = builder.build().await?;
    let quiet = args.quiet;
    let song = separator.separate_file_with_progress(args.file, |done, total| {
        if !quiet {
            eprint!("\rSeparating: {done}/{total} chunks");
            let _ = std::io::stderr().flush();
        }
        true
    })?;
    if !quiet {
        eprintln!();
    }
    let song = Stems {
        stems: song
            .stems
            .into_iter()
            .filter(|s| wanted.contains(&s.name.as_str()))
            .collect(),
        sample_rate: song.sample_rate,
    };
    for path in song
        .write_wavs(&dir)
        .map_err(|e| anyhow!("writing to {}: {e}", dir.display()))?
    {
        println!("{}", path.display());
    }
    Ok(())
}

/// The stems to write: all four, or those named in a comma-separated list.
fn wanted_stems(list: Option<&str>) -> Result<Vec<&str>> {
    let Some(list) = list else {
        return Ok(NAMES.to_vec());
    };
    let mut wanted = Vec::new();
    for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match NAMES.iter().find(|n| **n == name) {
            Some(n) if !wanted.contains(n) => wanted.push(*n),
            Some(_) => {}
            None => bail!("Unknown stem '{name}'. Use vocals, drums, bass or other."),
        }
    }
    if wanted.is_empty() {
        bail!("--stems names no stems. Use vocals, drums, bass or other.");
    }
    Ok(wanted)
}

fn parse_quality(name: &str) -> Result<Quality> {
    Quality::parse(name)
        .ok_or_else(|| anyhow!("Unknown quality '{name}'. Use medium, high or highest."))
}

/// `-o` if given, otherwise `separated/<song name>`.
fn output_dir(file: &str, output: Option<&str>) -> PathBuf {
    match output {
        Some(dir) => PathBuf::from(dir),
        None => {
            let name = Path::new(file)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "song".into());
            Path::new("separated").join(name)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_are_all_four_or_the_ones_named() {
        assert_eq!(wanted_stems(None).unwrap(), NAMES);
        assert_eq!(
            wanted_stems(Some("vocals, bass,vocals")).unwrap(),
            ["vocals", "bass"]
        );
        assert!(
            wanted_stems(Some("piano"))
                .unwrap_err()
                .to_string()
                .contains("piano")
        );
        assert!(wanted_stems(Some(",")).is_err());
    }

    #[test]
    fn qualities_parse() {
        assert_eq!(parse_quality("highest").unwrap(), Quality::Highest);
        assert!(parse_quality("max").is_err());
    }

    #[test]
    fn stems_go_next_to_a_folder_named_for_the_song() {
        assert_eq!(
            output_dir("music/Song One.mp3", None),
            Path::new("separated/Song One")
        );
        assert_eq!(output_dir("song.wav", Some("out")), Path::new("out"));
    }
}
