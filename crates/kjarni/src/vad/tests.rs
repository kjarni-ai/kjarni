use super::*;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

async fn detector() -> VoiceDetector {
    VoiceDetector::builder()
        .quiet()
        .build()
        .await
        .expect("Silero VAD loads")
}

/// Segments in seconds are the model's, in samples over 16 000:
/// `speech.wav`'s speech, which Silero hears as two stretches either side of
/// the pause after "ask not what your country can do for you".
#[tokio::test]
async fn a_file_gives_its_speech_in_seconds() {
    let found = detector().await.detect_file(fixture("speech.wav")).unwrap();
    assert!(
        (found.duration_secs - 11.0).abs() < 1e-3,
        "{}",
        found.duration_secs
    );
    let model = SileroVad::from_registry(None, true).await.unwrap();
    let audio = load_audio(
        fixture("speech.wav"),
        &AudioLoaderConfig {
            target_sample_rate: 16_000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        },
    )
    .unwrap()
    .samples;
    let want: Vec<SpeechSegment> = model
        .speech_segments(&audio, &VadOptions::default())
        .into_iter()
        .map(|s| SpeechSegment {
            start: s.start as f32 / 16_000.0,
            end: s.end as f32 / 16_000.0,
        })
        .collect();
    assert!(!want.is_empty());
    assert_eq!(found.segments, want);
    assert!(
        found.speech_secs() > 5.0 && found.speech_secs() < 11.0,
        "{}",
        found.speech_secs()
    );
}

/// Audio at another rate is resampled: 48 kHz speech finds the same speech
/// as 16 kHz, give or take a frame at each edge.
#[tokio::test]
async fn another_sample_rate_finds_the_same_speech() {
    let vad = detector().await;
    let at16 = vad.detect_file(fixture("speech.wav")).unwrap();
    let audio = load_audio(
        fixture("speech.wav"),
        &AudioLoaderConfig {
            target_sample_rate: 48_000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        },
    )
    .unwrap();
    let at48 = vad.detect(&audio.samples, 48_000).unwrap();
    assert_eq!(at48.segments.len(), at16.segments.len());
    for (a, b) in at48.segments.iter().zip(&at16.segments) {
        assert!(
            (a.start - b.start).abs() <= 0.064 && (a.end - b.end).abs() <= 0.064,
            "{a:?} {b:?}"
        );
    }
}

/// Silence is no speech, and a stream fed in pieces scores what the whole
/// recording does.
#[tokio::test]
async fn silence_has_no_speech_and_a_stream_matches_the_whole() {
    let vad = detector().await;
    let silence = vad.detect(&vec![0.0; 48_000], 16_000).unwrap();
    assert!(silence.segments.is_empty());
    assert_eq!(silence.duration_secs, 3.0);

    let audio: Vec<f32> = (0..40_000)
        .map(|i| ((i as f32) * 0.05).sin() * 0.1)
        .collect();
    let whole = vad.probabilities(&audio, 16_000).unwrap();
    let mut stream = vad.stream(16_000).unwrap();
    let mut got = Vec::new();
    for piece in audio.chunks(777) {
        got.extend(stream.push(piece));
    }
    got.extend(stream.finish());
    assert_eq!(got, whole);
    assert_eq!(stream.frames(), whole.len());
}

#[tokio::test]
async fn bad_settings_are_refused() {
    for builder in [
        VoiceDetector::builder().threshold(1.5),
        VoiceDetector::builder().threshold(-0.1),
        VoiceDetector::builder().max_speech_secs(0.0),
    ] {
        assert!(matches!(
            builder.quiet().build().await,
            Err(TranscriberError::InvalidConfig(_))
        ));
    }
    let vad = detector().await;
    assert!(matches!(
        vad.detect(&[0.0; 10], 0),
        Err(TranscriberError::InvalidConfig(_))
    ));
    assert!(vad.stream(0).is_err());
    assert!(matches!(
        vad.detect_file("/no/such/file.wav"),
        Err(TranscriberError::InvalidAudioPath(_))
    ));
}
