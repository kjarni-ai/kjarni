//! Text from PDFs, page by page.
//!
//! Only the text layer is read. A scanned PDF is pictures of pages and has none;
//! reading it needs OCR, so it is reported as an error rather than indexed as
//! nothing.

use anyhow::{Result, bail};
use pdf_extract::{Document, PlainTextOutput, output_doc_page};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// Fewer readable characters than this in a whole PDF means it has no text layer.
const MIN_TEXT_CHARS: usize = 16;

/// Above this share of unreadable characters the text is font-encoding garbage.
const MAX_UNREADABLE_SHARE: f32 = 0.3;

/// The text of each page, first page first. A page that cannot be read comes back
/// empty, so the page numbers of the others stay right.
pub fn pages(path: &Path) -> Result<Vec<String>> {
    let bytes = std::fs::read(path)?;
    pages_from_bytes(&bytes)
}

/// [`pages`], from the bytes of a PDF.
pub fn pages_from_bytes(bytes: &[u8]) -> Result<Vec<String>> {
    let mut doc = match quietly(|| Document::load_mem(bytes)) {
        Some(Ok(doc)) => doc,
        Some(Err(e)) => bail!("not a readable PDF: {e}"),
        None => bail!("not a readable PDF"),
    };
    if doc.is_encrypted() && doc.decrypt("").is_err() {
        bail!("the PDF is protected with a password");
    }

    let numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
    if numbers.is_empty() {
        if doc.trailer.get(b"Encrypt").is_ok() {
            bail!("the PDF is encrypted in a way kjarni cannot decrypt");
        }
        bail!("the PDF has no pages");
    }
    let pages: Vec<String> = numbers
        .into_iter()
        .map(|n| {
            let text = quietly(|| {
                let mut text = String::new();
                let mut output = PlainTextOutput::new(&mut text);
                output_doc_page(&doc, &mut output, n).map(|()| text)
            });
            match text {
                Some(Ok(text)) => tidy(&text),
                _ => {
                    log::warn!("could not read the text of page {n}");
                    String::new()
                }
            }
        })
        .collect();

    let (readable, unreadable) =
        pages
            .iter()
            .flat_map(|p| p.chars())
            .fold((0usize, 0usize), |(ok, bad), c| match c {
                c if c.is_whitespace() => (ok, bad),
                c if is_unreadable(c) => (ok, bad + 1),
                _ => (ok + 1, bad),
            });
    if readable < MIN_TEXT_CHARS {
        bail!("the PDF has no text layer; a scanned PDF needs OCR, which kjarni does not do yet");
    }
    if unreadable as f32 > MAX_UNREADABLE_SHARE * (readable + unreadable) as f32 {
        bail!("the PDF's text cannot be decoded: its fonts have no mapping to Unicode");
    }
    Ok(pages)
}

/// Runs `f`, turning a panic into `None`. The PDF parser panics on some malformed
/// files and pages, and one bad page must not end a whole folder's indexing.
fn quietly<T>(f: impl FnOnce() -> T) -> Option<T> {
    silence_parser_panics();
    catch_unwind(AssertUnwindSafe(f)).ok()
}

/// Keeps the parser's panics, which [`quietly`] turns into errors, from printing
/// a "thread panicked" message. Installed once and never removed; every other
/// panic still goes to the hook that was there before.
fn silence_parser_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let in_parser = info.location().is_some_and(|l| {
                let file = l.file();
                file.contains("pdf-extract") || file.contains("lopdf")
            });
            if !in_parser {
                previous(info);
            }
        }));
    });
}

/// Characters a font without a Unicode mapping turns into.
fn is_unreadable(c: char) -> bool {
    c == '\u{FFFD}' || c.is_control() || ('\u{E000}'..='\u{F8FF}').contains(&c)
}

/// Spells out ligatures, joins words hyphenated across lines, drops trailing
/// spaces and runs of blank lines, and trims the page.
fn tidy(text: &str) -> String {
    let text = expand_ligatures(text);
    let mut out = String::with_capacity(text.len());
    // A line that ended in a hyphenated word, waiting for the rest of the word.
    let mut pending = String::new();
    let mut blank_run = 0;
    for line in text.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            if !pending.is_empty() {
                out.push_str(&pending);
                out.push('\n');
                pending.clear();
            }
            blank_run += 1;
            if blank_run == 1 && !out.is_empty() {
                out.push('\n');
            }
            continue;
        }
        blank_run = 0;
        let line = if pending.is_empty() {
            line.to_string()
        } else if line.trim_start().starts_with(char::is_lowercase) {
            std::mem::take(&mut pending) + line.trim_start()
        } else {
            // "Jean-" then "Paul": a hyphen that belongs to the word.
            out.push_str(&std::mem::take(&mut pending));
            out.push_str("-\n");
            line.to_string()
        };
        match line.strip_suffix('-') {
            Some(stem) if stem.ends_with(char::is_alphabetic) => pending = stem.to_string(),
            _ => {
                out.push_str(&line);
                out.push('\n');
            }
        }
    }
    if !pending.is_empty() {
        out.push_str(&pending);
        out.push('-');
    }
    out.trim().to_string()
}

/// The typographic ligatures PDFs keep as single characters, written out, so
/// "ﬁrst" matches a search for "first".
fn expand_ligatures(text: &str) -> std::borrow::Cow<'_, str> {
    const LIGATURES: [(char, &str); 7] = [
        ('\u{FB00}', "ff"),
        ('\u{FB01}', "fi"),
        ('\u{FB02}', "fl"),
        ('\u{FB03}', "ffi"),
        ('\u{FB04}', "ffl"),
        ('\u{FB05}', "st"),
        ('\u{FB06}', "st"),
    ];
    if !text.contains(|c| ('\u{FB00}'..='\u{FB06}').contains(&c)) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        match LIGATURES.iter().find(|(l, _)| *l == c) {
            Some((_, spelled)) => out.push_str(spelled),
            None => out.push(c),
        }
    }
    out.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/pdf")
            .join(name)
    }

    #[test]
    fn each_page_is_read_in_order() {
        let pages = pages(&fixture("single.pdf")).unwrap();
        assert_eq!(
            pages,
            [
                "The kitchen renovation budget is twelve thousand euros.",
                "Page two is about the garden: plant the apple trees in April.",
            ]
        );
    }

    #[test]
    fn two_columns_read_left_then_right_with_hyphenation_joined() {
        let pages = pages(&fixture("columns.pdf")).unwrap();
        assert_eq!(pages.len(), 1);
        let text = pages[0].split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            text,
            "Left column. The heat pump draws two kilowatts at full load and runs mostly at \
             night when electricity is cheapest. Right column. The solar panels on the roof \
             produce enough in summer to cover the whole household consumption."
        );
    }

    #[test]
    fn a_scanned_pdf_says_it_has_no_text() {
        let err = pages(&fixture("scanned.pdf")).unwrap_err().to_string();
        assert!(err.contains("no text layer"), "{err}");
    }

    #[test]
    fn a_password_protected_pdf_says_so() {
        let err = pages(&fixture("encrypted.pdf")).unwrap_err().to_string();
        assert!(err.contains("password"), "{err}");
    }

    #[test]
    fn encryption_the_parser_cannot_undo_says_so() {
        let err = pages(&fixture("aes.pdf")).unwrap_err().to_string();
        assert!(err.contains("cannot decrypt"), "{err}");
    }

    #[test]
    fn encryption_with_an_empty_password_is_read() {
        assert_eq!(
            pages(&fixture("owner-only.pdf")).unwrap(),
            pages(&fixture("single.pdf")).unwrap()
        );
    }

    #[test]
    fn a_file_that_is_not_a_pdf_is_an_error() {
        let err = pages_from_bytes(b"%PDF-1.4 but nothing else").unwrap_err();
        assert!(err.to_string().contains("not a readable PDF"), "{err}");
    }

    #[test]
    fn garbage_from_unmapped_fonts_is_refused() {
        assert!(is_unreadable('\u{E012}'));
        assert!(is_unreadable('\u{FFFD}'));
        assert!(!is_unreadable('é'));
    }

    #[test]
    fn hyphenated_words_are_joined_and_blank_runs_collapsed() {
        assert_eq!(
            tidy("the indemni-\nfication clause  \n\n\n\nnext para"),
            "the indemnification clause\n\nnext para"
        );
        // A dash before a capital or a number is kept: "Covid-\n19", "Jean-\nPaul".
        assert_eq!(tidy("Jean-\nPaul Sartre"), "Jean-\nPaul Sartre");
        // A joined line that itself ends in a hyphenated word is joined again.
        assert_eq!(
            tidy("lan-\nguage model, the MLM ob-\njective enables"),
            "language model, the MLM objective enables"
        );
        // A page that ends mid-word keeps its hyphen.
        assert_eq!(
            tidy("continued on the next pa-"),
            "continued on the next pa-"
        );
    }

    #[test]
    fn ligatures_are_spelled_out() {
        assert_eq!(
            tidy("the \u{FB01}rst e\u{FB00}ect, \u{FB02}ow"),
            "the first effect, flow"
        );
    }
}
