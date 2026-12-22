//! Parakeet TDT through `Transcriber`, loaded from the folder the golden
//! values name: the transcript is transformers' (`tests/golden/parakeet.json`,
//! from `scripts/references/parakeet.py`), with words and segments timed by
//! the frames the model emits tokens at, streamed and live too.
//!
//!     cargo test --release -p kjarni --test parakeet_transcriber -- --include-ignored --nocapture

#[path = "../../../tests/support/golden.rs"]
mod golden;

use futures::StreamExt;
use kjarni::transcriber::{Transcriber, TranscriberError};
use serde_json::Value;

async fn transcriber(reference: &Value, timestamps: bool) -> Transcriber {
    Transcriber::builder("custom")
        .model_path(golden::path(&reference["dir"]))
        .timestamps(timestamps)
        .word_timestamps(timestamps)
        .quiet()
        .build()
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "downloads nvidia/parakeet-tdt-0.6b-v3"]
async fn a_file_transcribes_as_transformers_does() {
    let reference = golden::load("parakeet");
    let plain = transcriber(&reference, false).await;
    let timed = transcriber(&reference, true).await;
    for (name, clip) in reference["clips"].as_object().unwrap() {
        let audio = golden::path(&clip["audio"]);
        let want = clip["text"].as_str().unwrap();

        let result = plain.transcribe_file(&audio).unwrap();
        assert_eq!(result.text, want, "{name}");
        assert_eq!(result.segments.len(), 1, "{name}: one segment untimed");
        assert_eq!(result.language, "und", "{name}");

        let result = timed.transcribe_file(&audio).unwrap();
        assert_eq!(result.text, want, "{name}: timed");
        let joined: Vec<&str> = result.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(joined.join(" "), want, "{name}: segments");
        let words: String = result
            .segments
            .iter()
            .flat_map(|s| &s.words)
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            words.split_whitespace().collect::<Vec<_>>().join(" "),
            want,
            "{name}: words"
        );
        // The first token is emitted at the frame transformers gives, 80 ms each.
        let first_frame = clip["tokens"][0][1].as_u64().unwrap() as f32;
        let first = &result.segments[0].words[0];
        assert!(
            (first.start - first_frame * 0.08).abs() < 1e-5,
            "{name}: {first:?}"
        );
        for s in &result.segments {
            assert!(s.start <= s.end, "{name}: {s:?}");
            assert_eq!(s.start, s.words[0].start, "{name}");
        }

        let mut stream = plain.stream_file(&audio).await.unwrap();
        let mut streamed = String::new();
        while let Some(token) = stream.next().await {
            streamed.push_str(&token.unwrap().text);
        }
        assert_eq!(streamed, want, "{name}: streamed");
        eprintln!("{name}: {want}");
    }
}

/// A language Parakeet knows is the transcript's; one it does not, a prompt,
/// translation and the GPU are refused before anything loads.
#[tokio::test]
async fn settings_parakeet_cannot_honour_are_refused() {
    let build = |b: kjarni::transcriber::TranscriberBuilder| async move {
        match b.quiet().build().await {
            Err(TranscriberError::InvalidConfig(m)) => m,
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
    };
    let p = || Transcriber::builder("parakeet-tdt-0.6b-v3");
    assert!(
        build(p().language("is"))
            .await
            .contains("does not know the language 'is'")
    );
    assert!(build(p().translate()).await.contains("does not translate"));
    assert!(
        build(p().prompt("Kjarni"))
            .await
            .contains("Parakeet takes no prompt")
    );
    assert!(build(p().gpu()).await.contains("CPU for now"));
}

#[tokio::test]
#[ignore = "downloads nvidia/parakeet-tdt-0.6b-v3"]
async fn a_language_it_knows_names_the_transcript() {
    let reference = golden::load("parakeet");
    let t = Transcriber::builder("custom")
        .model_path(golden::path(&reference["dir"]))
        .language("en")
        .quiet()
        .build()
        .await
        .unwrap();
    let clip = &reference["clips"]["speech.wav"];
    let result = t.transcribe_file(golden::path(&clip["audio"])).unwrap();
    assert_eq!(result.language, "en");
    assert_eq!(result.text, clip["text"].as_str().unwrap());
}
