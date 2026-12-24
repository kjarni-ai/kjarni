//! Captions read from SRT and WebVTT, spoken in place, and mixed over the
//! audio they came from.

use std::collections::HashMap;

use super::types::{Fit, FitOptions, SpeakerError, SpeakerResult, Speech};

/// One caption: when it is shown, who says it if the file names them, and
/// its text.
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    /// Seconds from the start.
    pub start: f32,
    pub end: f32,
    /// The speaker the caption names: `Speaker 2: …` in SRT, as `kjarni
    /// transcribe --speakers` writes it, or `<v Speaker 2>…` in WebVTT.
    pub speaker: Option<String>,
    /// The text, its lines joined by spaces, with the speaker and any
    /// markup taken out.
    pub text: String,
}

fn bad(message: String) -> SpeakerError {
    SpeakerError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    ))
}

/// `00:01:02,500`, `01:02.500` or `1:02:03.250` in seconds.
fn timestamp(s: &str) -> Option<f32> {
    let s = s.trim().replace(',', ".");
    let parts: Vec<&str> = s.split(':').collect();
    let (h, m, sec) = match parts.as_slice() {
        [h, m, sec] => (h.parse::<f32>().ok()?, m.parse::<f32>().ok()?, *sec),
        [m, sec] => (0.0, m.parse::<f32>().ok()?, *sec),
        _ => return None,
    };
    let sec: f32 = sec.parse().ok()?;
    (m < 60.0 && sec < 60.0 && h >= 0.0 && m >= 0.0 && sec >= 0.0)
        .then_some(h * 3600.0 + m * 60.0 + sec)
}

/// The `start --> end` of a timing line, ignoring WebVTT cue settings.
fn timing(line: &str) -> Option<(f32, f32)> {
    let (a, b) = line.split_once("-->")?;
    let b = b.split_whitespace().next()?;
    Some((timestamp(a)?, timestamp(b)?))
}

/// Text with tags (`<i>`, `<c.x>`, `{\an8}`) taken out.
fn strip_markup(text: &str) -> String {
    let mut out = String::new();
    let mut depth = None;
    for c in text.chars() {
        match (depth, c) {
            (None, '<') => depth = Some('>'),
            (None, '{') => depth = Some('}'),
            (Some(close), c) if c == close => depth = None,
            (Some(_), _) => {}
            (None, c) => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A `Name: ` at the start of `text` that may name a speaker: up to three
/// words, each starting with a capital or a digit.
fn speaker_prefix(text: &str) -> Option<(&str, &str)> {
    let (name, rest) = text.split_once(": ")?;
    let words: Vec<&str> = name.split(' ').collect();
    let ok = (1..=3).contains(&words.len())
        && words.iter().all(|w| {
            w.chars()
                .next()
                .is_some_and(|c| c.is_uppercase() || c.is_ascii_digit())
                && w.chars().all(|c| c.is_alphanumeric() || "'’.-".contains(c))
        });
    ok.then_some((name, rest.trim_start()))
}

/// Captions from an SRT or WebVTT file's text, in the order they are shown.
///
/// A `Name: ` prefix is taken for a speaker when it is `Speaker` and a
/// number, or when two cues or more begin with it, so a lone "Note: …"
/// stays text.
pub fn parse_captions(text: &str) -> SpeakerResult<Vec<Cue>> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let vtt = text.trim_start().starts_with("WEBVTT");
    let mut cues = Vec::new();
    for block in text.split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
        let Some(at) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let (start, end) = timing(lines[at])
            .ok_or_else(|| bad(format!("Cannot read the caption times '{}'", lines[at])))?;
        if end < start {
            return Err(bad(format!(
                "A caption ends before it starts: '{}'",
                lines[at]
            )));
        }
        let raw = lines[at + 1..].join(" ");
        let mut speaker = None;
        let mut body = raw.as_str();
        if vtt
            && let Some(rest) = body.trim_start().strip_prefix("<v")
            && let Some((name, after)) = rest.split_once('>')
        {
            let name = name.trim_start_matches(|c: char| c == '.' || c.is_alphanumeric());
            speaker = Some(name.trim().to_string()).filter(|n| !n.is_empty());
            body = after;
        }
        cues.push(Cue {
            start,
            end,
            speaker,
            text: strip_markup(body),
        });
    }
    // Prefixes that name speakers.
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for c in &cues {
        if c.speaker.is_none()
            && let Some((name, _)) = speaker_prefix(&c.text)
        {
            *counts.entry(name).or_default() += 1;
        }
    }
    let names: Vec<String> = counts
        .into_iter()
        .filter(|(name, n)| {
            *n >= 2
                || name
                    .strip_prefix("Speaker ")
                    .is_some_and(|d| d.parse::<u32>().is_ok())
        })
        .map(|(name, _)| name.to_string())
        .collect();
    for c in &mut cues {
        if c.speaker.is_some() {
            continue;
        }
        if let Some((name, rest)) = speaker_prefix(&c.text)
            && names.iter().any(|n| n == name)
        {
            let (name, rest) = (name.to_string(), rest.to_string());
            c.speaker = Some(name);
            c.text = rest;
        }
    }
    cues.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(cues)
}

/// What a caption says aloud: its text without `[music]`, `(laughs)` and the
/// like, or nothing when that is all it has.
pub fn spoken_text(text: &str) -> String {
    let mut out = String::new();
    let mut close = None;
    for c in text.chars() {
        match (close, c) {
            (None, '[') => close = Some(']'),
            (None, '(') => close = Some(')'),
            (Some(x), c) if c == x => close = None,
            (Some(_), _) => {}
            (None, '♪') => {}
            (None, c) => out.push(c),
        }
    }
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if out.chars().any(char::is_alphanumeric) {
        out
    } else {
        String::new()
    }
}

/// Voices given to speakers in turn when none is chosen: men's and women's
/// American and British voices, alternating, so neighbours sound apart.
pub const CAPTION_VOICES: [&str; 8] = [
    "af_heart",
    "am_michael",
    "bf_emma",
    "bm_george",
    "af_bella",
    "am_fenrir",
    "bf_isabella",
    "bm_lewis",
];

/// A voice for each speaker, in the order they first speak: the one
/// `chosen` gives, or else the next of `default` and then
/// [`CAPTION_VOICES`] not yet taken that `available` has. The same
/// captions always get the same voices. Cues with no speaker take
/// `default`.
pub fn assign_voices(
    cues: &[Cue],
    chosen: &[(String, String)],
    default: &str,
    available: &[String],
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut taken: Vec<String> = chosen.iter().map(|(_, v)| v.clone()).collect();
    let mut pool = std::iter::once(default)
        .chain(CAPTION_VOICES)
        .filter(|v| available.iter().any(|a| a == v))
        .map(str::to_string)
        .collect::<Vec<_>>()
        .into_iter();
    for cue in cues {
        let Some(name) = &cue.speaker else { continue };
        if out.iter().any(|(n, _)| n == name) {
            continue;
        }
        let voice = match chosen.iter().find(|(n, _)| n == name) {
            Some((_, v)) => v.clone(),
            None => pool
                .by_ref()
                .find(|v| !taken.contains(v))
                .unwrap_or_else(|| default.to_string()),
        };
        taken.push(voice.clone());
        out.push((name.clone(), voice));
    }
    out
}

/// How [`Speaker::speak_captions`](super::Speaker::speak_captions) speaks.
#[derive(Debug, Clone, Default)]
pub struct CaptionOptions {
    /// A voice for a speaker the captions name, such as
    /// `("Speaker 1", "am_michael")`; the rest are given voices in turn.
    pub voices: Vec<(String, String)>,
    /// How far the speed may move to fit each caption.
    pub fit: FitOptions,
}

/// Where a caption was spoken in the track.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenCue {
    /// Its place in the captions given.
    pub index: usize,
    /// When its speech starts and ends, in seconds.
    pub start: f32,
    pub end: f32,
    pub voice: String,
    pub speed: f32,
    /// How it fitted its own time, or with `ran_on` the time it ran on
    /// for.
    pub fit: Fit,
    /// Whether it was too long for its own time and ran into the gap
    /// after it.
    pub ran_on: bool,
}

/// Captions spoken in place, as one track.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptionTrack {
    /// Speech at each caption's time and silence between, at least as long
    /// as the last caption.
    pub speech: Speech,
    /// The captions spoken, in order; those with nothing to say are left
    /// out.
    pub cues: Vec<SpokenCue>,
    /// The voice each speaker was given.
    pub voices: Vec<(String, String)>,
}

impl CaptionTrack {
    /// The track over `original`, the audio the captions came from at the
    /// same sample rate, lowered by `duck_db` decibels while a caption is
    /// spoken and back over 150 ms either side. As long as the longer of
    /// the two.
    pub fn mix_over(&self, original: &[f32], duck_db: f32) -> Vec<f32> {
        let rate = self.speech.sample_rate as f32;
        let n = original.len().max(self.speech.samples.len());
        let low = 10f32.powf(-duck_db.abs() / 20.0);
        let ramp = 0.15 * rate;
        // How far into a caption's speech each sample is, as a gain.
        let mut gain = vec![1.0f32; n];
        for cue in &self.cues {
            let (a, b) = (cue.start * rate, cue.end * rate);
            let from = ((a - ramp).max(0.0) as usize).min(n);
            let to = ((b + ramp) as usize).min(n);
            for (i, g) in gain.iter_mut().enumerate().take(to).skip(from) {
                let t = i as f32;
                let depth = if t < a {
                    (t - (a - ramp)) / ramp
                } else if t > b {
                    ((b + ramp) - t) / ramp
                } else {
                    1.0
                };
                *g = g.min(1.0 - (1.0 - low) * depth.clamp(0.0, 1.0));
            }
        }
        (0..n)
            .map(|i| {
                let o = original.get(i).copied().unwrap_or(0.0) * gain[i];
                let s = self.speech.samples.get(i).copied().unwrap_or(0.0);
                (o + s).clamp(-1.0, 1.0)
            })
            .collect()
    }
}

impl CaptionTrack {
    /// [`Self::mix_over`] the audio of a file: a recording or a video
    /// Kjarni reads, mixed down to mono at the track's rate.
    pub fn mix_over_file(
        &self,
        path: impl AsRef<std::path::Path>,
        duck_db: f32,
    ) -> SpeakerResult<Speech> {
        use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
        let config = AudioLoaderConfig {
            target_sample_rate: self.speech.sample_rate,
            mono: true,
            normalize: false,
            ..Default::default()
        };
        let original = load_audio(path, &config)?;
        Ok(Speech {
            samples: self.mix_over(&original.samples, duck_db),
            sample_rate: self.speech.sample_rate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: &str = "\u{feff}1\r\n00:00:01,000 --> 00:00:03,500\r\nSpeaker 1: Hello there.\r\n\r\n\
        2\r\n00:00:04,000 --> 00:00:06,000\r\nSpeaker 2: Hi! How are\r\n<i>you</i>?\r\n\r\n\
        3\r\n00:01:02,250 --> 00:01:04,000\r\n[music]\r\n\r\n";

    #[test]
    fn srt_cues_have_times_speakers_and_text() {
        let cues = parse_captions(SRT).unwrap();
        assert_eq!(cues.len(), 3);
        assert_eq!((cues[0].start, cues[0].end), (1.0, 3.5));
        assert_eq!(cues[0].speaker.as_deref(), Some("Speaker 1"));
        assert_eq!(cues[0].text, "Hello there.");
        assert_eq!(cues[1].speaker.as_deref(), Some("Speaker 2"));
        assert_eq!(cues[1].text, "Hi! How are you?");
        assert_eq!((cues[2].start, cues[2].end), (62.25, 64.0));
        assert_eq!(cues[2].speaker, None);
        assert_eq!(spoken_text(&cues[2].text), "");
    }

    #[test]
    fn vtt_voices_name_the_speaker() {
        let vtt = "WEBVTT\n\nNOTE made by hand\n\n00:01.000 --> 00:02.500 align:start\n\
            <v.loud Anna>Over here!\n\n1:00:00.000 --> 1:00:01.000\nNobody: says this.\n";
        let cues = parse_captions(vtt).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start, cues[0].end), (1.0, 2.5));
        assert_eq!(cues[0].speaker.as_deref(), Some("Anna"));
        assert_eq!(cues[0].text, "Over here!");
        // One cue alone with a name and a colon is text.
        assert_eq!(cues[1].start, 3600.0);
        assert_eq!(cues[1].speaker, None);
        assert_eq!(cues[1].text, "Nobody: says this.");
    }

    #[test]
    fn a_name_on_two_cues_is_a_speaker() {
        let srt = "1\n00:00:00,000 --> 00:00:01,000\nAnna: One.\n\n\
            2\n00:00:01,000 --> 00:00:02,000\nNote: this is text.\n\n\
            3\n00:00:02,000 --> 00:00:03,000\nAnna: Two.\n";
        let cues = parse_captions(srt).unwrap();
        assert_eq!(cues[0].speaker.as_deref(), Some("Anna"));
        assert_eq!(cues[1].speaker, None);
        assert_eq!(cues[1].text, "Note: this is text.");
        assert_eq!(cues[2].text, "Two.");
    }

    #[test]
    fn bad_times_are_errors() {
        let err = parse_captions("1\n00:00:0x,000 --> 00:00:01,000\nHi\n").unwrap_err();
        assert!(err.to_string().contains("00:00:0x"), "{err}");
        let err = parse_captions("1\n00:00:02,000 --> 00:00:01,000\nHi\n").unwrap_err();
        assert!(err.to_string().contains("ends before"), "{err}");
        assert!(parse_captions("").unwrap().is_empty());
    }

    #[test]
    fn sounds_in_brackets_are_not_spoken() {
        assert_eq!(
            spoken_text("(laughs) Well, [door slams] fine."),
            "Well, fine."
        );
        assert_eq!(spoken_text("♪ ♪"), "");
        assert_eq!(spoken_text("..."), "");
    }

    #[test]
    fn each_speaker_gets_a_voice_of_their_own_the_same_each_time() {
        let cue = |s: &str| Cue {
            start: 0.0,
            end: 1.0,
            speaker: Some(s.into()),
            text: "x".into(),
        };
        let cues = [cue("B"), cue("A"), cue("B"), cue("C")];
        let available: Vec<String> = ["af_heart", "am_michael", "bf_emma", "bm_george"]
            .map(String::from)
            .to_vec();
        let voices = assign_voices(&cues, &[], "af_heart", &available);
        assert_eq!(
            voices,
            [
                ("B".into(), "af_heart".into()),
                ("A".into(), "am_michael".into()),
                ("C".into(), "bf_emma".into())
            ]
        );
        assert_eq!(assign_voices(&cues, &[], "af_heart", &available), voices);
        // A chosen voice is kept, and not given to anyone else.
        let chosen = [("A".to_string(), "af_heart".to_string())];
        let voices = assign_voices(&cues, &chosen, "af_heart", &available);
        assert_eq!(voices[0], ("B".into(), "am_michael".into()));
        assert_eq!(voices[1], ("A".into(), "af_heart".into()));
    }

    #[test]
    fn the_original_is_lowered_under_the_speech() {
        let rate = 1000;
        let track = CaptionTrack {
            speech: Speech {
                samples: vec![0.0; 2000],
                sample_rate: rate,
            },
            cues: vec![SpokenCue {
                index: 0,
                start: 1.0,
                end: 1.5,
                voice: "af_heart".into(),
                speed: 1.0,
                fit: Fit::Fits,
                ran_on: false,
            }],
            voices: Vec::new(),
        };
        let mixed = track.mix_over(&vec![0.5; 3000], 12.0);
        assert_eq!(mixed.len(), 3000);
        assert_eq!(mixed[500], 0.5);
        let low = 0.5 * 10f32.powf(-12.0 / 20.0);
        assert!((mixed[1200] - low).abs() < 1e-6);
        // Halfway down the ramp in, and back to full past the ramp out.
        assert!(mixed[925] < 0.5 && mixed[925] > low);
        assert_eq!(mixed[1700], 0.5);
    }
}
