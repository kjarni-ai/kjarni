//! `kjarni listen`: speech to text from the microphone or what the computer
//! plays, word by word.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Result, anyhow};
use kjarni::capture::{Capture, CaptureOptions, Read, Source};
use kjarni::transcriber::{LiveWord, Transcriber};
use kjarni::translator::{TranslatedCaption, Translator, default_model};

/// The rate audio is recorded at; the transcriber resamples it.
const RATE: u32 = 24_000;

/// What to record.
pub struct Input {
    pub device: Option<String>,
    /// What the computer plays, instead of the microphone.
    pub system: bool,
    /// Also save the recording here, as WAV.
    pub save: Option<String>,
}

impl Input {
    fn options(&self) -> CaptureOptions {
        let source = if self.system {
            Source::SystemAudio
        } else {
            Source::Microphone
        };
        let mut options = CaptureOptions::new(source).sample_rate(RATE);
        if let Some(device) = &self.device {
            options = options.device(device);
        }
        if let Some(path) = &self.save {
            options = options.wav(path);
        }
        options
    }
}

/// `--translate-to` and `--translate-model`.
pub struct Translation {
    to: Option<String>,
    model: Option<String>,
}

impl Translation {
    pub fn new(to: Option<String>, model: Option<String>) -> Self {
        Self { to, model }
    }
}

/// Past this many seconds behind the recording, say once that the model is
/// not keeping up.
const LAG_WARNING_SECS: f32 = 3.0;

/// Run the listen command.
pub async fn run(
    model: &str,
    model_path: Option<&str>,
    language: Option<&str>,
    input: Input,
    gpu: bool,
    speakers: bool,
    max_speakers: Option<usize>,
    translation: Translation,
    quiet: bool,
) -> Result<()> {
    let mut builder = Transcriber::builder(model).speakers(speakers);
    if let Some(n) = max_speakers {
        builder = builder.max_speakers(n);
    }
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

    let translator = match (&translation.to, language) {
        (Some(to), Some(from)) => {
            let model = translation
                .model
                .clone()
                .unwrap_or_else(|| default_model(from, to).to_string());
            let mut builder = Translator::builder(&model);
            builder = if gpu { builder.gpu() } else { builder.cpu() };
            if quiet {
                builder = builder.quiet();
            }
            let translator = builder.build().await.map_err(|e| anyhow!("{e}"))?;
            Some((translator, from.to_string(), to.clone()))
        }
        _ => None,
    };

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                stop.store(true, Ordering::Relaxed);
            }
        });
    }
    let runtime = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || {
        let translation = translator
            .as_ref()
            .map(|(t, from, to)| t.live(from, to))
            .transpose()?;
        listen(&transcriber, &input, &stop, translation, &runtime, quiet)
    })
    .await
    .map_err(|e| anyhow!("{e}"))?
}

/// Records and transcribes until `stop`.
fn listen(
    transcriber: &Transcriber,
    input: &Input,
    stop: &AtomicBool,
    mut translation: Option<kjarni::translator::LiveTranslation>,
    runtime: &tokio::runtime::Handle,
    quiet: bool,
) -> Result<()> {
    let mut capture = Capture::open(input.options())?;
    let mut live = transcriber.live(capture.sample_rate())?;
    if !quiet {
        eprintln!(
            "Listening to {}{} with {}. Press Ctrl-C to stop.",
            if input.system { "what plays on " } else { "" },
            capture.device_name(),
            transcriber.model_name()
        );
    }
    let mut out = Printer {
        tentative: std::io::IsTerminal::is_terminal(&std::io::stdout()),
        ..Printer::default()
    };
    let mut warned = false;
    while !stop.load(Ordering::Relaxed) {
        let samples = match capture.read(Duration::from_millis(100))? {
            Read::Samples(samples) => samples,
            Read::Nothing => continue,
            Read::Ended => break,
        };
        let words = live.push(&samples)?;
        out.print(&words)?;
        if let Some(t) = &mut translation {
            out.translations(&runtime.block_on(t.push(&words))?)?;
        }
        let behind = capture.captured_secs() - live.duration_secs();
        if !warned && behind > LAG_WARNING_SECS {
            warned = true;
            eprintln!(
                "\n[{behind:.0} s behind the recording: this device is too slow for live \
                 speech with this model{}]",
                if transcriber.device() == kjarni::Device::Cpu {
                    "; try --gpu"
                } else {
                    ""
                }
            );
        }
    }
    // Audio not yet heard is dropped, so Ctrl-C stops at once however far
    // behind the model is; the saved file has all of it.
    capture.stop()?;
    let words = live.finish()?;
    out.print(&words)?;
    if let Some(t) = &mut translation {
        let mut captions = runtime.block_on(t.push(&words))?;
        captions.extend(runtime.block_on(t.finish())?);
        out.translations(&captions)?;
    }
    out.end()
}

/// Writes words as they come, a sentence to a line, and a line labelled
/// `Speaker N:` where the speaker changes. With `tentative`, the words not
/// yet final follow in grey and are rewritten by the next print.
#[derive(Default)]
struct Printer {
    mid_line: bool,
    tentative: bool,
    /// Whether grey words follow the cursor's saved place.
    shown: bool,
    /// The speaker of the last final word written.
    speaker: Option<usize>,
}

const SAVE_CURSOR: &str = "\x1b7";
const RESTORE_AND_CLEAR: &str = "\x1b8\x1b[J";
const GREY: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

impl Printer {
    fn print(&mut self, words: &[LiveWord]) -> Result<()> {
        let mut stdout = std::io::stdout().lock();
        self.write(&mut stdout, words)?;
        stdout.flush()?;
        Ok(())
    }

    fn write(&mut self, out: &mut impl Write, words: &[LiveWord]) -> Result<()> {
        if self.shown {
            write!(out, "{RESTORE_AND_CLEAR}")?;
            self.shown = false;
        }
        for live in words.iter().filter(|w| w.is_final) {
            if live.speaker.is_some() && live.speaker != self.speaker {
                if self.mid_line {
                    writeln!(out)?;
                }
                self.speaker = live.speaker;
                write!(out, "Speaker {}:", live.speaker.unwrap_or(0) + 1)?;
                self.mid_line = true;
            }
            // A word from the model can hold more than one, such as "crêpes. Pour".
            for word in live.text.split_whitespace() {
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
        }
        let tentative: Vec<&str> = words
            .iter()
            .filter(|w| !w.is_final)
            .map(|w| w.text.as_str())
            .collect();
        if self.tentative && !tentative.is_empty() {
            let gap = if self.mid_line { " " } else { "" };
            write!(
                out,
                "{SAVE_CURSOR}{GREY}{gap}{}{RESET}",
                tentative.join(" ")
            )?;
            self.shown = true;
        }
        Ok(())
    }

    /// Writes each translation on a line of its own, after the words so far.
    fn translations(&mut self, captions: &[TranslatedCaption]) -> Result<()> {
        if captions.is_empty() {
            return Ok(());
        }
        let mut stdout = std::io::stdout().lock();
        self.write_translations(&mut stdout, captions)?;
        stdout.flush()?;
        Ok(())
    }

    fn write_translations(
        &mut self,
        out: &mut impl Write,
        captions: &[TranslatedCaption],
    ) -> Result<()> {
        if self.shown {
            write!(out, "{RESTORE_AND_CLEAR}")?;
            self.shown = false;
        }
        if self.mid_line {
            writeln!(out)?;
            self.mid_line = false;
        }
        for caption in captions {
            writeln!(out, "  → {}", caption.translation.trim())?;
        }
        Ok(())
    }

    fn end(&mut self) -> Result<()> {
        let mut stdout = std::io::stdout().lock();
        if self.shown {
            write!(stdout, "{RESTORE_AND_CLEAR}")?;
            self.shown = false;
        }
        if self.mid_line {
            writeln!(stdout)?;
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
                is_final: true,
                speaker: None,
            })
            .collect()
    }

    fn tentative(texts: &[&str]) -> Vec<LiveWord> {
        let mut w = words(texts);
        for w in &mut w {
            w.is_final = false;
        }
        w
    }

    /// Tentative words follow in grey on a terminal and are wiped by the next
    /// print; elsewhere only final words are written.
    #[test]
    fn printer_shows_tentative_words_until_the_next_print() {
        let first = tentative(&["Four", "score"]);
        let mut second = words(&["Four", "score"]);
        second.extend(tentative(&["and", "seven"]));
        let third = words(&["and", "seven."]);

        let mut printer = Printer {
            tentative: true,
            ..Printer::default()
        };
        let mut out = Vec::new();
        for push in [&first, &second, &third] {
            printer.write(&mut out, push).unwrap();
        }
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "\x1b7\x1b[2mFour score\x1b[0m\x1b8\x1b[JFour score\x1b7\x1b[2m and seven\x1b[0m\x1b8\x1b[J and seven.\n"
        );

        let mut printer = Printer::default();
        let mut out = Vec::new();
        for push in [&first, &second, &third] {
            printer.write(&mut out, push).unwrap();
        }
        assert_eq!(String::from_utf8(out).unwrap(), "Four score and seven.\n");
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

    /// A translation goes on a line of its own under the words so far,
    /// clearing the grey words, which the next print gives again.
    #[test]
    fn translations_go_on_their_own_lines() {
        let caption = |translation: &str| TranslatedCaption {
            start: 0.0,
            end: 0.0,
            speaker: None,
            text: String::new(),
            translation: format!("{translation} "),
            took: Duration::ZERO,
        };
        let mut printer = Printer {
            tentative: true,
            ..Printer::default()
        };
        let mut out = Vec::new();
        printer.write(&mut out, &words(&["Hello."])).unwrap();
        printer
            .write_translations(&mut out, &[caption("Hallo.")])
            .unwrap();
        printer
            .write(&mut out, &words(&["Fine", "thanks"]))
            .unwrap();
        printer.write(&mut out, &tentative(&["and"])).unwrap();
        printer
            .write_translations(&mut out, &[caption("Gut, danke"), caption("Und")])
            .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!(
                "Hello.\n  → Hallo.\nFine thanks{SAVE_CURSOR}{GREY} and{RESET}\
                 {RESTORE_AND_CLEAR}\n  → Gut, danke\n  → Und\n"
            )
        );
        assert!(!printer.mid_line && !printer.shown);
    }

    /// With speakers, a line labelled `Speaker N:` opens where the speaker
    /// changes, also inside a sentence, and words without a speaker go on
    /// the line they are on.
    #[test]
    fn printer_opens_a_line_for_each_new_speaker() {
        let said = |texts: &[&str], speaker: Option<usize>| {
            let mut w = words(texts);
            for w in &mut w {
                w.speaker = speaker;
            }
            w
        };
        let mut printer = Printer::default();
        let mut out = Vec::new();
        printer
            .write(&mut out, &said(&["Ask", "not."], Some(0)))
            .unwrap();
        printer
            .write(&mut out, &said(&["Four", "score"], Some(1)))
            .unwrap();
        printer.write(&mut out, &said(&["and"], None)).unwrap();
        printer
            .write(&mut out, &said(&["seven", "years"], Some(1)))
            .unwrap();
        printer
            .write(&mut out, &said(&["And", "so"], Some(0)))
            .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Speaker 1: Ask not.\nSpeaker 2: Four score and seven years\nSpeaker 1: And so"
        );
    }
}
