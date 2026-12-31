//! New notes for a stretch of a song, JSON in and JSON out.

use std::io::Read;

use anyhow::{Context, Result};
use kjarni::music::{FillRequest, MusicWriter};

pub struct MusicArgs<'a> {
    /// A JSON file, or `-` for standard input.
    pub input: &'a str,
    pub gpu: bool,
    pub quiet: bool,
}

pub async fn run(args: MusicArgs<'_>) -> Result<()> {
    let text = if args.input == "-" {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .context("reading the request from standard input")?;
        s
    } else {
        std::fs::read_to_string(args.input).with_context(|| format!("reading {}", args.input))?
    };
    let request = parse(&text)?;
    let mut builder = MusicWriter::builder();
    if args.gpu {
        builder = builder.gpu();
    }
    if args.quiet {
        builder = builder.quiet();
    }
    let writer = builder.build().await?;
    let response = writer.fill(&request).await?;
    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

fn parse(text: &str) -> Result<FillRequest> {
    serde_json::from_str(text).context("the request is not a fill request")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_names_what_is_wrong_with_it() {
        let err = parse(r#"{"start": 1}"#).unwrap_err();
        assert!(
            format!("{err:#}").contains("missing field `end`"),
            "{err:#}"
        );
        assert!(parse(r#"{"start": 0, "end": 2, "count": 3}"#).is_ok());
    }
}
