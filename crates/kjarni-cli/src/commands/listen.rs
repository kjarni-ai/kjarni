//! `kjarni listen`: speech to text from the microphone, word by word.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Result, anyhow};
use kjarni::transcriber::{LiveWord, Transcriber};

use super::mic::Microphone;

/// Past this many seconds behind the microphone, say once that the model is
/// not keeping up.
const LAG_WARNING_SECS: f32 = 3.0;

/// Run the listen command.
pub async fn run(
    model: &str,
    model_path: Option<&str>,
    language: Option<&str>,
    device: Option<&str>,
    gpu: bool,
    quiet: bool,
) -> Result<()> {
    let mut builder = Transcriber::builder(model);
    if let Some(path) = model_path {
        builder = builder.model_path(path);
    }
    builder = if gpu { builder.gpu() } else { builder.cpu() };
    if quiet {
        builder = builder.quiet();
    }
    if let Some(lang) = language {
        builder = builder.language(lang);
    }
    let transcriber = builder.build().await.map_err(|e| anyhow!("{e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                stop.store(true, Ordering::Relaxed);
            }
        });
    }
    let device = device.map(str::to_string);
    tokio::task::spawn_blocking(move || listen(&transcriber, device.as_deref(), &stop, quiet))
        .await
        .map_err(|e| anyhow!("{e}"))?
}

/// Captures and transcribes until `stop`, on this thread: some platforms'
/// audio streams must stay on the thread that opened them.
fn listen(
    transcriber: &Transcriber,
    device: Option<&str>,
    stop: &AtomicBool,
    quiet: bool,
) -> Result<()> {
    let mic = Microphone::open(device)?;
    let mut live = transcriber.live(mic.sample_rate())?;
    if !quiet {
        eprintln!(
            "Listening on {} ({} Hz) with {}. Press Ctrl-C to stop.",
            mic.name(),
            mic.sample_rate(),
            transcriber.model_name()
        );
    }
    let mut out = Printer::default();
    let mut warned = false;
    while !stop.load(Ordering::Relaxed) {
        let Some(samples) = mic.recv_timeout(Duration::from_millis(100))? else {
            continue;
        };
        out.print(&live.push(&samples)?)?;
        let behind = mic.captured_secs() - live.duration_secs();
        if !warned && behind > LAG_WARNING_SECS {
            warned = true;
            eprintln!(
                "\n[{behind:.0} s behind the microphone: this device is too slow for live \
                 speech with this model{}]",
                if transcriber.device() == kjarni::Device::Cpu {
                    "; try --gpu"
                } else {
                    ""
                }
            );
        }
    }
    drop(mic);
    out.print(&live.finish()?)?;
    out.end()
}

/// Writes words as they come, a sentence to a line.
#[derive(Default)]
struct Printer {
    mid_line: bool,
}

impl Printer {
    fn print(&mut self, words: &[LiveWord]) -> Result<()> {
        let mut stdout = std::io::stdout().lock();
        self.write(&mut stdout, words)?;
        stdout.flush()?;
        Ok(())
    }

    fn write(&mut self, out: &mut impl Write, words: &[LiveWord]) -> Result<()> {
        // A word from the model can hold more than one, such as "crêpes. Pour".
        for word in words.iter().flat_map(|w| w.text.split_whitespace()) {
            if self.mid_line {
                write!(out, " ")?;
            }
            write!(out, "{word}")?;
            self.mid_line = true;
            if word.ends_with(['.', '?', '!']) {
                writeln!(out)?;
                self.mid_line = false;
            }
        }
        Ok(())
    }

    fn end(&mut self) -> Result<()> {
        if self.mid_line {
            println!();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(texts: &[&str]) -> Vec<LiveWord> {
        texts
            .iter()
            .map(|t| LiveWord {
                text: t.to_string(),
                start: 0.0,
            })
            .collect()
    }

    /// A sentence to a line, across pushes, including a sentence that ends
    /// inside one of the model's words.
    #[test]
    fn printer_puts_each_sentence_on_its_own_line() {
        let mut printer = Printer::default();
        let mut out = Vec::new();
        printer
            .write(&mut out, &words(&["Bonjour,", "nous"]))
            .unwrap();
        printer
            .write(
                &mut out,
                &words(&["allons", "préparer", "des", "crêpes. Pour"]),
            )
            .unwrap();
        printer.write(&mut out, &words(&["cela?", "Oui"])).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Bonjour, nous allons préparer des crêpes.\nPour cela?\nOui"
        );
        assert!(printer.mid_line);
    }
}
