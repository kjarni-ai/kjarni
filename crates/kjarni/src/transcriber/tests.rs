//! Transcriber integration tests.

#[cfg(test)]
mod tests {
    use super::super::*;

    /// A phrase that must appear in the transcription of the fixture.
    ///
    /// Asserting on content rather than `!is_empty()` is the point: a decode
    /// that silently produces fluent nonsense — the failure mode a broken
    /// kernel or a mis-loaded weight actually produces — passes an emptiness
    /// check and fails this one.
    const EXPECTED_PHRASE: &str = "ask not what your country can do for you";

    /// Absolute path to the spoken-word fixture used by the `#[ignore]`d
    /// integration tests.
    ///
    /// Resolved from CARGO_MANIFEST_DIR rather than a relative path, which would
    /// depend on the directory cargo happens to run the test binary from.
    fn speech_fixture() -> std::path::PathBuf {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech.wav");

        assert!(
            path.exists(),
            "missing speech fixture at {}\n\
             These tests transcribe real speech, so they need a short \
             spoken-word WAV (16 kHz mono is ideal).\n\
             Add one at that path, then re-run with `cargo test -- --ignored`.",
            path.display()
        );

        path
    }

    #[test]
    fn test_task_display() {
        assert_eq!(Task::Transcribe.to_string(), "transcribe");
        assert_eq!(Task::Translate.to_string(), "translate");
    }

    #[test]
    fn test_preset_defaults() {
        let preset = TranscriberPreset::Default;
        assert_eq!(preset.task(), Task::Transcribe);
        assert_eq!(preset.language(), None);
        assert!(!preset.timestamps());
    }

    #[test]
    fn test_preset_english() {
        let preset = TranscriberPreset::English;
        assert_eq!(preset.language(), Some("en"));
        assert_eq!(preset.task(), Task::Transcribe);
    }

    #[test]
    fn test_preset_translate() {
        let preset = TranscriberPreset::Translate;
        assert_eq!(preset.task(), Task::Translate);
    }

    #[test]
    fn test_error_display() {
        let err = TranscriberError::InvalidConfig("bad value".into());
        assert!(err.to_string().contains("bad value"));

        let err = TranscriberError::UnsupportedFormat("xyz".into());
        assert!(err.to_string().contains("xyz"));
    }

    #[test]
    fn test_progress_constructors() {
        let p = TranscriptionProgress::encoding(2, 10);
        assert_eq!(p.stage, TranscriptionStage::Encoding);
        assert_eq!(p.current, 2);
        assert_eq!(p.total, Some(10));

        let p = TranscriptionProgress::loading_audio();
        assert_eq!(p.stage, TranscriptionStage::LoadingAudio);
    }

    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn test_transcribe_file() {
        let transcriber = Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber");

        assert_eq!(transcriber.device(), kjarni_transformers::Device::Cpu);

        let result = transcriber
            .transcribe_file(speech_fixture())
            .expect("Transcription failed");

        assert!(
            result.text.to_lowercase().contains(EXPECTED_PHRASE),
            "transcription did not contain the expected phrase.\n  expected: {EXPECTED_PHRASE}\n  got: {}",
            result.text
        );
        assert_eq!(result.language, "en");
        assert!(result.duration_secs > 0.0);

        println!("Transcription: {}", result.text);
    }

    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn test_transcribe_with_timestamps() {
        let transcriber = Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .timestamps(true)
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber");

        let result = transcriber
            .transcribe_file(speech_fixture())
            .expect("Transcription failed");

        assert!(!result.segments.is_empty(), "Should have timed segments");

        let joined = result
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        assert!(
            joined.contains(EXPECTED_PHRASE),
            "segments did not reconstruct the expected phrase.\n  expected: {EXPECTED_PHRASE}\n  got: {joined}"
        );

        for seg in &result.segments {
            assert!(seg.end >= seg.start, "Segment end should be >= start");
            assert!(!seg.text.is_empty(), "Segment text should not be empty");
            println!("[{:.2} -> {:.2}] {}", seg.start, seg.end, seg.text);
        }
    }

    /// The opening of the Gettysburg Address, as openai-whisper's whisper-small
    /// transcribes the first 40 seconds of `gettysburg_40s.mp3`.
    const GETTYSBURG_OPENING: &str =
        "four score and seven years ago our fathers brought forth on this continent";

    fn gettysburg_fixture() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gettysburg_40s.mp3")
    }

    async fn whisper_small_en() -> Transcriber {
        Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber")
    }

    /// whisper-small ends the first window of this recording after the
    /// LibriVox notice, five seconds before the window does. Those seconds,
    /// the title and the first sentence, were missing from the transcript.
    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn speech_after_a_window_ends_early_is_transcribed() {
        let result = whisper_small_en()
            .await
            .transcribe_file(gettysburg_fixture())
            .expect("Transcription failed");
        assert!(
            result.text.to_lowercase().contains(GETTYSBURG_OPENING),
            "expected: {GETTYSBURG_OPENING}\n  got: {}",
            result.text
        );
    }

    /// Streamed with timestamps, the stream carries the same decode as above.
    /// Without them a window is one segment that spans it, so none ends early.
    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn streaming_transcribes_speech_after_a_window_ends_early() {
        use futures::StreamExt;
        let transcriber = Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .timestamps(true)
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber");
        let stream = transcriber
            .stream_file(gettysburg_fixture())
            .await
            .expect("Stream failed");
        futures::pin_mut!(stream);
        let mut text = String::new();
        while let Some(token) = stream.next().await {
            let token = token.expect("Token error");
            if !token.is_special {
                text.push_str(&token.text);
            }
        }
        assert!(
            text.to_lowercase().contains(GETTYSBURG_OPENING),
            "expected: {GETTYSBURG_OPENING}\n  got: {text}"
        );
    }

    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn test_stream_file() {
        use futures::StreamExt;

        let transcriber = Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber");

        let stream = transcriber
            .stream_file(speech_fixture())
            .await
            .expect("Stream failed");

        futures::pin_mut!(stream);

        let mut token_count = 0;
        let mut text = String::new();

        while let Some(result) = stream.next().await {
            let token = result.expect("Token error");
            if !token.is_special {
                text.push_str(&token.text);
            }
            token_count += 1;
        }

        assert!(token_count > 0, "Should have received tokens");
        assert!(
            text.to_lowercase().contains(EXPECTED_PHRASE),
            "streamed text did not contain the expected phrase.\n  expected: {EXPECTED_PHRASE}\n  got: {text}"
        );
        println!("Streamed {} tokens: {}", token_count, text);
    }

    #[tokio::test]
    #[ignore = "requires model weights"]
    async fn test_progress_callback() {
        use std::sync::{Arc, Mutex};

        let stages_seen = Arc::new(Mutex::new(Vec::new()));
        let stages_clone = stages_seen.clone();

        let transcriber = Transcriber::builder("whisper-small")
            .cpu()
            .language("en")
            .quiet()
            .on_progress(move |progress, _msg| {
                stages_clone.lock().unwrap().push(progress.stage);
            })
            .build()
            .await
            .expect("Failed to build transcriber");

        let _ = transcriber
            .transcribe_file(speech_fixture())
            .expect("Transcription failed");

        let stages = stages_seen.lock().unwrap();
        assert!(!stages.is_empty(), "Should have received progress updates");
        assert!(
            stages.contains(&TranscriptionStage::Encoding),
            "Should see Encoding stage"
        );
        assert!(
            stages.contains(&TranscriptionStage::Decoding),
            "Should see Decoding stage"
        );
    }

    /// whisper-large-v3 ships half-precision weights only. The expected text is
    /// transformers' greedy output for this clip on the same weights, as f32.
    #[tokio::test]
    #[ignore = "needs a GPU and whisper-large-v3 (3 GB) in the local model cache"]
    async fn large_v3_matches_transformers_on_both_devices() {
        const EXPECTED: &str = " And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
        let path = speech_fixture();
        let on_cpu = Transcriber::builder("whisper-large-v3")
            .language("en")
            .cpu()
            .quiet()
            .build()
            .await
            .unwrap()
            .transcribe_file(&path)
            .unwrap();
        assert_eq!(on_cpu.text, EXPECTED);

        // Streaming decodes with timestamps off, which needs `<|notimestamps|>`.
        let mut stream = Transcriber::builder("whisper-large-v3")
            .language("en")
            .cpu()
            .quiet()
            .build()
            .await
            .unwrap()
            .stream_file(&path)
            .await
            .unwrap();
        let mut streamed = String::new();
        while let Some(token) = futures::StreamExt::next(&mut stream).await {
            streamed.push_str(&token.unwrap().text);
        }
        assert_eq!(streamed, EXPECTED);

        let on_gpu = Transcriber::builder("whisper-large-v3")
            .language("en")
            .gpu()
            .quiet()
            .build()
            .await
            .unwrap()
            .transcribe_file(&path)
            .unwrap();
        assert_eq!(on_gpu.text, EXPECTED);
    }

    #[tokio::test]
    async fn a_panic_feeding_the_stream_reaches_the_reader_as_an_error() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TranscriberResult<u32>>(1);
        let job = tokio::task::spawn_blocking(|| panic!("boom"));

        super::super::model::report_panic(job, tx).await;

        let error = rx.recv().await.expect("an error, not a closed channel");
        assert!(matches!(
            error,
            Err(TranscriberError::TranscriptionFailed(_))
        ));
    }

    /// The whole path on each device: mel, encoder, decoder, timestamps and text. They
    /// differ only in the encoder and decoder kernels, so a transcript that changes
    /// means one of them does.
    const KENNEDY: &str = "And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.";

    async fn qwen3_asr(timestamps: bool) -> Transcriber {
        Transcriber::builder("qwen3-asr-0.6b")
            .cpu()
            .timestamps(timestamps)
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber")
    }

    /// The transcript transformers gives, as one segment, with the language
    /// as a code like Whisper's.
    #[tokio::test]
    #[ignore = "downloads qwen3-asr-0.6b"]
    async fn qwen3_asr_transcribes_a_file() {
        let result = qwen3_asr(false)
            .await
            .transcribe_file(speech_fixture())
            .unwrap();
        assert_eq!(result.text, KENNEDY);
        assert_eq!(result.language, "en");
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.segments[0].start, 0.0);
        assert!((result.segments[0].end - 11.0).abs() < 0.01);

        let stream = qwen3_asr(false)
            .await
            .stream_file(speech_fixture())
            .await
            .unwrap();
        futures::pin_mut!(stream);
        let mut text = String::new();
        while let Some(token) = futures::StreamExt::next(&mut stream).await {
            text.push_str(&token.unwrap().text);
        }
        assert_eq!(text.trim(), KENNEDY);
    }

    /// With timestamps, the audio is cut at pauses into pieces of at most 15
    /// seconds, each a segment, end to end.
    #[tokio::test]
    #[ignore = "downloads qwen3-asr-0.6b"]
    async fn qwen3_asr_segments_are_the_pieces_it_heard() {
        let result = qwen3_asr(true)
            .await
            .transcribe_file(gettysburg_fixture())
            .unwrap();
        assert!(result.segments.len() >= 3, "{:?}", result.segments);
        assert_eq!(result.segments[0].start, 0.0);
        for pair in result.segments.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "{:?}", result.segments);
        }
        for s in &result.segments {
            assert!(s.end - s.start <= 15.0, "{s:?}");
        }
        assert!((result.segments.last().unwrap().end - result.duration_secs).abs() < 0.01);
        let words = |t: &str| {
            t.to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric() || c.is_whitespace())
                .collect::<String>()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert!(
            words(&result.text).contains(GETTYSBURG_OPENING),
            "{}",
            result.text
        );
    }

    /// Settings Qwen3-ASR cannot honour fail before anything downloads.
    #[tokio::test]
    async fn qwen3_asr_refuses_translation_and_unknown_languages() {
        for builder in [
            Transcriber::builder("qwen3-asr-0.6b").translate(),
            Transcriber::builder("qwen3-asr-0.6b").language("is"),
        ] {
            match builder.quiet().build().await {
                Err(TranscriberError::InvalidConfig(message)) => {
                    assert!(message.contains("Qwen3-ASR"), "{message}")
                }
                Err(other) => panic!("expected InvalidConfig, got {other}"),
                Ok(_) => panic!("expected a refusal"),
            }
        }
    }

    #[tokio::test]
    #[ignore = "needs a GPU and whisper-small in the local model cache"]
    async fn gpu_transcript_matches_cpu_word_for_word() {
        let path = speech_fixture();
        let on_cpu = Transcriber::builder("whisper-small")
            .language("en")
            .cpu()
            .quiet()
            .build()
            .await
            .unwrap()
            .transcribe_file(&path)
            .unwrap();
        let on_gpu = Transcriber::builder("whisper-small")
            .language("en")
            .gpu()
            .quiet()
            .build()
            .await
            .unwrap()
            .transcribe_file(&path)
            .unwrap();
        assert!(!on_cpu.text.trim().is_empty());
        assert_eq!(on_cpu.text, on_gpu.text);
    }

    const KYUTAI_KENNEDY: &str = "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";

    async fn kyutai(gpu: bool) -> Transcriber {
        let builder = Transcriber::builder("kyutai-stt-1b-en-fr")
            .timestamps(true)
            .quiet();
        let builder = if gpu { builder.gpu() } else { builder.cpu() };
        builder.build().await.expect("Failed to build transcriber")
    }

    /// Kyutai's reference transcript of the fixture, timed from the first
    /// word, on each device, whole and streamed.
    #[tokio::test]
    #[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB) and needs a GPU"]
    async fn kyutai_transcribes_english() {
        let sample = speech_fixture();
        for gpu in [false, true] {
            let transcriber = kyutai(gpu).await;
            let result = transcriber.transcribe_file(&sample).unwrap();
            assert_eq!(result.text, KYUTAI_KENNEDY, "gpu {gpu}");
            // The model does not say which of its two languages it heard.
            assert_eq!(result.language, "");
            assert_eq!(result.segments.len(), 2);
            assert!((result.segments[0].start - 0.56).abs() < 1e-3);
            assert!((result.segments[1].end - result.duration_secs).abs() < 1e-3);

            let stream = transcriber.stream_file(&sample).await.unwrap();
            futures::pin_mut!(stream);
            let mut text = String::new();
            while let Some(token) = futures::StreamExt::next(&mut stream).await {
                text.push_str(&token.unwrap().text);
            }
            assert_eq!(text, KYUTAI_KENNEDY, "gpu {gpu}");
        }
    }

    #[tokio::test]
    #[ignore = "downloads kyutai-stt-1b-en-fr (2.4 GB)"]
    async fn kyutai_takes_its_languages_and_refuses_others() {
        let french = Transcriber::builder("kyutai-stt-1b-en-fr")
            .language("fr")
            .quiet()
            .build()
            .await
            .expect("French is one of its languages");
        let result = french.transcribe_file(speech_fixture()).unwrap();
        assert_eq!(result.language, "fr");

        let error = french
            .with_settings(Some("de"), Task::Transcribe, false)
            .err()
            .expect("German refused");
        assert!(error.to_string().contains("en and fr"), "{error}");
        let error = french
            .with_settings(None, Task::Translate, false)
            .err()
            .expect("translation refused");
        assert!(error.to_string().contains("does not translate"), "{error}");
    }

    /// Miðeind's model is not in the registry; it loads from its folder,
    /// laid out as Kyutai's server reads it.
    #[tokio::test]
    #[ignore = "downloads mideind/kyutai-stt-1b-is-en (2 GB)"]
    async fn kyutai_loads_a_server_config_folder() {
        let dir = kjarni_transformers::models::registry::get_default_cache_dir()
            .join("mideind_kyutai-stt-1b-is-en");
        let base = "https://huggingface.co/mideind/kyutai-stt-1b-is-en/resolve/main/";
        std::fs::create_dir_all(dir.join("model")).unwrap();
        for file in [
            "model/config-moshi-server.toml",
            "model/model-moshi-server.safetensors",
            "model/mimi.safetensors",
            "model/tokenizer.model",
            "sample.wav",
        ] {
            kjarni_transformers::models::registry::download_file(
                &dir,
                file,
                &format!("{base}{file}"),
                true,
            )
            .await
            .unwrap();
        }
        let transcriber = Transcriber::builder("kyutai")
            .model_path(&dir)
            .timestamps(true)
            .cpu()
            .quiet()
            .build()
            .await
            .expect("Failed to build transcriber");
        let result = transcriber.transcribe_file(dir.join("sample.wav")).unwrap();
        assert_eq!(
            result.text,
            "Therefore she often sees icons with her eyes on a plate."
        );
        assert!((result.segments[0].start - 0.68).abs() < 1e-3);
    }

    #[test]
    fn kyutai_segments_end_at_sentences_and_run_to_the_next() {
        use kjarni_models::models::kyutai_stt::KyutaiWord;
        let word = |text: &str, start: f64| KyutaiWord {
            text: text.to_string(),
            start,
        };
        let words = [
            word("Hello", 0.5),
            word("there.", 0.9),
            word("How", 2.0),
            word("are", 2.2),
            word("you", 2.4),
        ];
        let segments = super::super::model::kyutai_segments(&words, 4.0);
        let got: Vec<(f32, f32, &str)> = segments
            .iter()
            .map(|s| (s.start, s.end, s.text.as_str()))
            .collect();
        assert_eq!(got, [(0.5, 2.0, "Hello there."), (2.0, 4.0, "How are you")]);
    }

    /// Transcriptions running at once on one model on the GPU each finish
    /// with the transcript one alone gives. Two at once used to fail in wgpu,
    /// both copying their logits into one staging buffer while it was mapped.
    #[tokio::test]
    #[ignore = "downloads qwen3-asr-0.6b (1.6 GB) and needs a GPU"]
    async fn parallel_gpu_transcriptions_share_a_model() {
        let transcriber = std::sync::Arc::new(
            Transcriber::builder("qwen3-asr-0.6b")
                .gpu()
                .quiet()
                .build()
                .await
                .expect("Failed to build transcriber"),
        );
        let alone = transcriber.transcribe_file(speech_fixture()).unwrap().text;
        let jobs: Vec<_> = (0..4)
            .map(|_| {
                let transcriber = transcriber.clone();
                std::thread::spawn(move || {
                    (0..2)
                        .map(|_| transcriber.transcribe_file(speech_fixture()).unwrap().text)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for job in jobs {
            for text in job.join().expect("a parallel transcription panicked") {
                assert_eq!(text, alone);
            }
        }
    }
}
