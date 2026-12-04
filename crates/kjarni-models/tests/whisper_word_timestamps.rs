//! Whisper word times against transformers 5.25.1 (`generate` with
//! `return_token_timestamps=True`, whisper-small, f32 on the CPU) on the
//! first 30 seconds of `two_speakers.flac`, decoded as one window.

use std::path::{Path, PathBuf};

use kjarni_models::models::whisper::{AudioChunk, WhisperModel, WhisperTranscriberConfig};
use kjarni_transformers::audio::{AudioLoaderConfig, compute_mel_spectrogram, load_audio};
use kjarni_transformers::models::registry::ModelType;
use kjarni_transformers::traits::Device;

fn samples(name: &str) -> Vec<f32> {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni/tests/fixtures")
        .join(name);
    let config = AudioLoaderConfig {
        target_sample_rate: 16_000,
        mono: true,
        normalize: false,
        max_duration_secs: None,
        target_duration_secs: None,
    };
    load_audio(path, &config).unwrap().samples
}

#[tokio::test]
#[ignore = "requires model weights"]
async fn word_times_match_transformers() {
    word_times_match_transformers_on(Device::Cpu).await;
}

/// The GPU reads the same heads' attention in one pass over the batch.
#[tokio::test]
#[ignore = "needs a GPU and model weights"]
async fn word_times_match_transformers_on_the_gpu() {
    word_times_match_transformers_on(Device::Wgpu).await;
}

async fn word_times_match_transformers_on(device: Device) {
    let model = WhisperModel::from_registry(ModelType::WhisperSmall, None, device, None, None)
        .await
        .unwrap();
    let mut audio = samples("two_speakers.flac");
    audio.truncate(30 * 16_000);
    let chunk = AudioChunk {
        samples: audio,
        start_secs: 0.0,
        duration_secs: 30.0,
    };
    let mel = compute_mel_spectrogram(&chunk.samples, &model.expected_mel_config()).unwrap();
    let encoded = model.encode_mel(&mel).unwrap();
    let config = WhisperTranscriberConfig {
        language: Some("en".into()),
        timestamps: true,
        word_timestamps: true,
        ..Default::default()
    };
    let result = model.decode_chunk(&encoded, &config, &chunk, None).unwrap();
    let words: Vec<_> = result.segments.iter().flat_map(|s| &s.words).collect();
    assert_eq!(words.len(), 53, "{words:?}");

    // transformers' token times, grouped into words by
    // `_combine_tokens_into_words`: a word runs from its first token's time
    // to the time of the token after it. Then, as OpenAI's transcribe does,
    // a word longer than twice the median (0.4 s here) is cut to 0.8 s if it
    // ends a sentence, or if the word before it did: " country." ran to
    // 11.54 and " 1863" from 12.00.
    let want = [
        (0, " And", 0.52, 0.88),
        (4, " Americans,", 2.08, 3.70),
        (6, " not", 4.24, 5.54),
        (13, " you.", 7.38, 8.10),
        (14, " Ask", 8.50, 8.78),
        (21, " country.", 10.34, 11.14),
        (22, " 1863", 14.50, 15.30),
        (23, " Four", 15.70, 16.30),
        (38, " nation", 21.98, 23.06),
        (46, " proposition", 26.32, 27.30),
        (52, " equal.", 29.08, 29.44),
    ];
    for (i, text, start, end) in want {
        let w = words[i];
        assert_eq!(w.text, text);
        assert!(
            (w.start - start).abs() < 0.015,
            "{text} starts at {}",
            w.start
        );
        assert!((w.end - end).abs() < 0.015, "{text} ends at {}", w.end);
    }
    for pair in words.windows(2) {
        assert!(pair[0].start <= pair[0].end && pair[0].end <= pair[1].start + 1e-4);
    }
}

/// A window decoded second in a batch reads its own row of the batch's
/// keys and values: its words are the same as when it is decoded alone.
#[tokio::test]
#[ignore = "requires model weights"]
async fn batched_windows_time_their_own_words() {
    batched_windows_time_their_own_words_on(Device::Cpu).await;
}

/// On the GPU the batch is timed in one pass, its shorter rows padded.
#[tokio::test]
#[ignore = "needs a GPU and model weights"]
async fn batched_windows_time_their_own_words_on_the_gpu() {
    batched_windows_time_their_own_words_on(Device::Wgpu).await;
}

async fn batched_windows_time_their_own_words_on(device: Device) {
    let model = WhisperModel::from_registry(ModelType::WhisperSmall, None, device, None, None)
        .await
        .unwrap();
    let audio = samples("two_speakers.flac");
    let window = |from: usize, secs: usize| AudioChunk {
        samples: audio[from * 16_000..(from + secs) * 16_000].to_vec(),
        start_secs: from as f32,
        duration_secs: secs as f32,
    };
    let chunks = [window(15, 14), window(0, 11)];
    let mel_config = model.expected_mel_config();
    let encoded: Vec<_> = chunks
        .iter()
        .map(|c| {
            let mel = compute_mel_spectrogram(&c.samples, &mel_config).unwrap();
            model.encode_mel(&mel).unwrap()
        })
        .collect();
    let config = WhisperTranscriberConfig {
        language: Some("en".into()),
        timestamps: true,
        word_timestamps: true,
        ..Default::default()
    };
    let words = |r: &kjarni_models::models::whisper::WhisperChunkResult| -> Vec<_> {
        r.segments.iter().flat_map(|s| s.words.clone()).collect()
    };
    let batched = model.decode_chunks(&encoded, &config, &chunks).unwrap();
    for (i, chunk) in chunks.iter().enumerate() {
        let alone = model
            .decode_chunk(&encoded[i], &config, chunk, None)
            .unwrap();
        let (a, b) = (words(&alone), words(&batched[i]));
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len(), "window {i}: {a:?} vs {b:?}");
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.text, y.text);
            assert!(
                (x.start - y.start).abs() < 0.021 && (x.end - y.end).abs() < 0.021,
                "{x:?} vs {y:?}"
            );
        }
    }
}

/// whisper-large-v3-turbo, f32 on the CPU, and the same pass on the GPU. Its
/// text is transformers 5.24.1's greedy output for this window, and every
/// word starts within 0.02 s of the time transformers gives its first token
/// (`return_token_timestamps=True`), but for " 1863": it runs from the end of
/// one sentence to the start of the next, and is cut to twice the median
/// word, as OpenAI's transcribe does.
#[tokio::test]
#[ignore = "requires whisper-large-v3-turbo (1.6 GB)"]
async fn turbo_times_its_words() {
    turbo_times_its_words_on(Device::Cpu).await;
}

#[tokio::test]
#[ignore = "needs a GPU and whisper-large-v3-turbo (1.6 GB)"]
async fn turbo_times_its_words_on_the_gpu() {
    turbo_times_its_words_on(Device::Wgpu).await;
}

async fn turbo_times_its_words_on(device: Device) {
    const TEXT: &str = " And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country. 1863 Four score and seven years ago, our fathers brought forth on this continent a new nation, conceived in liberty and dedicated to the proposition that all men are created equally.";
    let model =
        WhisperModel::from_registry(ModelType::WhisperLargeV3Turbo, None, device, None, None)
            .await
            .unwrap();
    let mut audio = samples("two_speakers.flac");
    audio.truncate(30 * 16_000);
    let chunk = AudioChunk {
        samples: audio,
        start_secs: 0.0,
        duration_secs: 30.0,
    };
    let mel = compute_mel_spectrogram(&chunk.samples, &model.expected_mel_config()).unwrap();
    let encoded = model.encode_mel(&mel).unwrap();
    let config = WhisperTranscriberConfig {
        language: Some("en".into()),
        timestamps: true,
        word_timestamps: true,
        ..Default::default()
    };
    let result = model.decode_chunk(&encoded, &config, &chunk, None).unwrap();
    assert_eq!(result.text, TEXT);
    let words: Vec<_> = result.segments.iter().flat_map(|s| &s.words).collect();
    assert_eq!(words.len(), 53, "{words:?}");
    let want = [
        (0, " And", 0.52, 0.86),
        (4, " Americans,", 2.10, 3.76),
        (6, " not", 4.24, 5.54),
        (13, " you,", 7.42, 8.52),
        (21, " country.", 10.38, 11.22),
        (22, " 1863", 12.50, 13.34),
        (23, " Four", 15.72, 16.30),
        (38, " nation,", 22.06, 23.14),
        (46, " proposition", 26.48, 27.30),
        (52, " equally.", 29.22, 29.98),
    ];
    for (i, text, start, end) in want {
        let w = words[i];
        assert_eq!(w.text, text);
        assert!(
            (w.start - start).abs() < 0.015 && (w.end - end).abs() < 0.015,
            "{text} is {}..{}",
            w.start,
            w.end
        );
    }
}

/// The GPU decoder takes the inference pool's tokio lock once a token. Inside
/// a tokio task, as `kjarni transcribe --gpu --timestamps` runs, each take
/// spends the task's cooperative budget, which blocking on the decode never
/// gives back, and past about 128 tokens the lock spun as pending for good.
/// Three passes over a 30-second window are some 300 tokens.
#[test]
#[ignore = "needs a GPU and whisper-small in the local model cache"]
fn decoding_inside_a_tokio_task_does_not_spin_on_the_gpu() {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let texts = runtime.block_on(async {
            let model = WhisperModel::from_registry(
                ModelType::WhisperSmall,
                None,
                Device::Wgpu,
                None,
                None,
            )
            .await
            .unwrap();
            let mut audio = samples("two_speakers.flac");
            audio.truncate(30 * 16_000);
            let chunk = AudioChunk {
                samples: audio,
                start_secs: 0.0,
                duration_secs: 30.0,
            };
            let mel =
                compute_mel_spectrogram(&chunk.samples, &model.expected_mel_config()).unwrap();
            let encoded = model.encode_mel(&mel).unwrap();
            let config = WhisperTranscriberConfig {
                language: Some("en".into()),
                timestamps: true,
                ..Default::default()
            };
            (0..3)
                .map(|_| {
                    model
                        .decode_chunk(&encoded, &config, &chunk, None)
                        .unwrap()
                        .text
                })
                .collect::<Vec<_>>()
        });
        let _ = done.send(texts);
    });
    let texts = finished
        .recv_timeout(std::time::Duration::from_secs(180))
        .expect("decoding did not finish: the GPU lock spun");
    assert!(
        texts[0].contains("ask not what your country can do for you"),
        "{}",
        texts[0]
    );
    assert!(texts.iter().all(|t| t == &texts[0]));
}
