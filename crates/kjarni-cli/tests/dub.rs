//! `kjarni dub` end to end: a recording with two speakers transcribed,
//! spoken again in place, and transcribed back.

use std::path::PathBuf;
use std::process::Command;

fn kjarni(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_kjarni"))
        .args(args)
        .output()
        .expect("run kjarni");
    assert!(
        out.status.success(),
        "kjarni {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The samples and rate of a 16-bit PCM WAV file.
fn read_wav(bytes: &[u8]) -> (Vec<f32>, f32) {
    assert_eq!(&bytes[..4], b"RIFF");
    let mut at = 12;
    let mut rate = 0;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..(at + 8 + len).min(bytes.len())];
        if id == b"fmt " {
            assert_eq!(u16::from_le_bytes([body[14], body[15]]), 16, "16-bit");
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
        } else if id == b"data" {
            let samples = body
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
            return (samples, rate as f32);
        }
        at += 8 + len + (len & 1);
    }
    panic!("no data chunk");
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// The length of the longest common subsequence of two word lists.
fn common(a: &[String], b: &[String]) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for x in a {
        let mut diag = 0;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = if x == y {
                diag + 1
            } else {
                row[j + 1].max(row[j])
            };
            diag = up;
        }
    }
    row[b.len()]
}

/// Each caption's speech starts within 100 ms of its time, and Whisper hears
/// at least 90% of the captions' words, in order, in the speech alone.
#[test]
#[ignore = "downloads whisper-large-v3-turbo, nemotron diarization and kokoro-82m"]
fn a_dub_speaks_each_caption_at_its_time() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni/tests/fixtures/two_speakers.flac");
    let dir = std::env::temp_dir().join(format!("kjarni-dub-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("dub.wav");
    let srt = dir.join("dub.srt");
    kjarni(&[
        "dub",
        "-q",
        "--no-mix",
        fixture.to_str().unwrap(),
        "-o",
        wav.to_str().unwrap(),
        "--captions",
        srt.to_str().unwrap(),
    ]);
    let cues = kjarni::speaker::parse_captions(&std::fs::read_to_string(&srt).unwrap()).unwrap();
    assert!(cues.len() >= 3, "{cues:?}");
    let speakers: std::collections::HashSet<_> =
        cues.iter().filter_map(|c| c.speaker.clone()).collect();
    assert_eq!(speakers.len(), 2, "{cues:?}");

    let (samples, rate) = read_wav(&std::fs::read(&wav).unwrap());
    let loud = |a: f32, b: f32| {
        let (a, b) = (
            (a.max(0.0) * rate) as usize,
            ((b * rate) as usize).min(samples.len()),
        );
        samples[a..b].iter().any(|s| s.abs() >= 0.01)
    };
    let mut prev_end = 0.0f32;
    for cue in &cues {
        if kjarni::speaker::spoken_text(&cue.text).is_empty() {
            continue;
        }
        assert!(
            loud(cue.start, cue.start + 0.1),
            "nothing spoken in 100 ms after {cue:?}"
        );
        // Quiet just before, unless the line before runs up to it.
        if cue.start - prev_end > 0.2 {
            assert!(
                !loud(cue.start - 0.1, cue.start - 0.005),
                "speech before {cue:?}"
            );
        }
        prev_end = cue.end;
    }

    let heard = kjarni(&["transcribe", "-q", "-l", "en", wav.to_str().unwrap()]);
    let said: Vec<String> = cues
        .iter()
        .flat_map(|c| words(&kjarni::speaker::spoken_text(&c.text)))
        .collect();
    let back = words(&heard);
    let found = common(&said, &back);
    assert!(
        found as f32 >= 0.9 * said.len() as f32,
        "{found} of {} words came back\nsaid: {said:?}\nheard: {heard}",
        said.len()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_output_format_kjarni_cannot_write_is_refused_first() {
    let out = Command::new(env!("CARGO_BIN_EXE_kjarni"))
        .args(["dub", "no-such-recording.mp4", "-o", "dubbed.m4a"])
        .output()
        .expect("run kjarni");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(".mp3") && err.contains("dubbed.m4a"), "{err}");
}
