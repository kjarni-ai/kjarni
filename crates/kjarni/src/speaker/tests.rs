use std::path::PathBuf;

use super::DEFAULT_MODEL;
use super::model::Speaker;
use super::types::{SpeakOptions, SpeakerError, Speech};

/// The tiny random Kokoro kjarni-models tests with, which has no
/// dictionaries: enough to speak phonemes without a download.
fn tiny() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../kjarni-models/src/models/kokoro/testdata")
}

async fn tiny_speaker() -> Speaker {
    Speaker::builder("")
        .model_path(tiny())
        .voice("tiny_a")
        .fallback(false)
        .quiet()
        .build()
        .await
        .unwrap()
}

#[tokio::test]
async fn a_model_that_does_not_speak_is_refused_before_any_download() {
    let err = Speaker::builder("minilm-l6-v2")
        .offline()
        .build()
        .await
        .err()
        .unwrap();
    assert!(
        matches!(err, SpeakerError::IncompatibleModel { .. }),
        "{err}"
    );
    let err = Speaker::builder("kokoro-83m")
        .offline()
        .build()
        .await
        .err()
        .unwrap();
    assert!(err.to_string().contains("kokoro-82m"), "{err}");
}

#[tokio::test]
async fn phonemes_speak_in_any_voice_from_a_folder() {
    let speaker = tiny_speaker().await;
    assert_eq!(speaker.voices(), ["tiny_a", "tiny_b"]);
    let speech = speaker
        .speak_phonemes("həlˈO wˈɜɹld.", &SpeakOptions::default())
        .unwrap();
    assert_eq!(speech.sample_rate, 24_000);
    assert!(speech.duration() > 0.0);
    assert_eq!(speech.to_wav().len(), 44 + 2 * speech.samples.len());

    // The same seed gives the same audio; a faster speed, shorter audio.
    let again = speaker
        .speak_phonemes("həlˈO wˈɜɹld.", &SpeakOptions::default())
        .unwrap();
    assert_eq!(speech, again);
    let fast = SpeakOptions {
        speed: Some(2.0),
        ..Default::default()
    };
    assert!(
        speaker
            .speak_phonemes("həlˈO wˈɜɹld.", &fast)
            .unwrap()
            .samples
            .len()
            < speech.samples.len()
    );

    let other = SpeakOptions {
        voice: Some("tiny_b".into()),
        ..Default::default()
    };
    assert_ne!(
        speaker.speak_phonemes("həlˈO wˈɜɹld.", &other).unwrap(),
        speech
    );
}

#[tokio::test]
async fn bad_voices_speeds_and_text_are_errors() {
    let speaker = tiny_speaker().await;
    let voice = SpeakOptions {
        voice: Some("af_nobody".into()),
        ..Default::default()
    };
    let err = speaker.speak_phonemes("ɐ", &voice).unwrap_err();
    assert!(
        matches!(err, SpeakerError::UnknownVoice { .. }) && err.to_string().contains("tiny_a"),
        "{err}"
    );
    for speed in [0.0, -1.0, f32::NAN] {
        let options = SpeakOptions {
            speed: Some(speed),
            ..Default::default()
        };
        assert!(matches!(
            speaker.speak_phonemes("ɐ", &options),
            Err(SpeakerError::InvalidSpeed(_))
        ));
    }
    assert!(matches!(
        speaker.speak_phonemes("  ", &SpeakOptions::default()),
        Err(SpeakerError::EmptyText)
    ));
    // Text needs a voice in a language Kjarni reads, and the dictionaries.
    assert!(matches!(
        speaker.speak("Hello."),
        Err(SpeakerError::UnsupportedLanguage(_))
    ));
    let american = SpeakOptions {
        voice: Some("af_heart".into()),
        ..Default::default()
    };
    assert!(speaker.speak_with("Hello.", &american).is_err());

    let err = Speaker::builder("")
        .model_path(tiny())
        .voice("af_nobody")
        .fallback(false)
        .quiet()
        .build()
        .await
        .err()
        .unwrap();
    assert!(matches!(err, SpeakerError::UnknownVoice { .. }), "{err}");
}

/// A Kokoro folder downloaded before the tagger was published beside it
/// gets the tagger the next time a Speaker is built.
#[tokio::test]
#[ignore = "downloads the English tagger (6.5 MB)"]
async fn the_tagger_is_fetched_for_an_older_download() {
    let dir = tempfile::tempdir().unwrap();
    super::model::fetch_tagger(
        dir.path(),
        kjarni_transformers::models::ModelType::Kokoro82M,
        true,
    )
    .await;
    let path = kjarni_models::tts::g2p::tagger_file(dir.path());
    assert!(
        path.ends_with("tagger_en.safetensors"),
        "{}",
        path.display()
    );
    let tagger = kjarni_models::tts::g2p::tagger::Tagger::from_file(&path).unwrap();
    assert_eq!(
        tagger.tag(&[
            ("Close", true),
            ("the", true),
            ("door", false),
            (".", false)
        ]),
        ["VB", "DT", "NN", "."]
    );
}

mod kokoro_82m {
    use super::*;

    fn available() -> bool {
        crate::registry::is_model_downloaded(DEFAULT_MODEL).unwrap_or(false)
    }

    async fn load() -> Speaker {
        Speaker::builder(DEFAULT_MODEL)
            .fallback(false)
            .offline()
            .quiet()
            .build()
            .await
            .unwrap()
    }

    /// With spaCy's tagger beside the weights, a heteronym is read by its
    /// part of speech, as misaki reads it: "close" here is the adjective.
    #[tokio::test]
    async fn heteronyms_are_read_by_part_of_speech() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let dir = kjarni_transformers::models::ModelType::Kokoro82M
            .cache_dir(&kjarni_transformers::models::registry::get_default_cache_dir());
        if !kjarni_models::tts::g2p::tagger_file(&dir).exists() {
            eprintln!("skipping: the English tagger is not downloaded");
            return;
        }
        let speaker = load().await;
        assert_eq!(
            speaker
                .phonemes("Keep your friends close.", Some("af_heart"))
                .unwrap(),
            "kˈip jʊɹ fɹˈɛndz klˈOs."
        );
        assert_eq!(
            speaker
                .phonemes("Please close the door.", Some("bf_emma"))
                .unwrap(),
            "plˈiːz klˈQz ðə dˈɔː."
        );
    }

    /// Kokoro is not in misaki's dictionaries; tomato is, as `təmˈATO`.
    #[tokio::test]
    async fn words_are_read_as_the_user_says() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let dir = std::env::temp_dir().join(format!("kjarni-lexicon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("names.txt");
        std::fs::write(
            &file,
            "# names\nKokoro  /kˈOkəɹO/\nNguyen  win\ntomato /təmˈɑtO/\n",
        )
        .unwrap();
        let mut speaker = Speaker::builder(DEFAULT_MODEL)
            .fallback(false)
            .offline()
            .quiet()
            .lexicon(&file)
            .pronounce("Kjarni", "/kjˈɑɹni/")
            .build()
            .await
            .unwrap();
        std::fs::remove_file(&file).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        let text = "Kokoro's voice reads Kjarni and Nguyen.";
        assert_eq!(
            speaker.phonemes(text, None).unwrap(),
            "kˈOkəɹOz vˈYs ɹˈidz kjˈɑɹni ænd wˈɪn."
        );
        let built_in = load().await;
        assert_eq!(built_in.phonemes("tomato", None).unwrap(), "təmˈATO");
        assert_eq!(built_in.phonemes("Kokoro", None).unwrap(), "");
        assert_eq!(speaker.phonemes("tomato", None).unwrap(), "təmˈɑtO");
        // Added after the first use, and in a British voice too.
        speaker.pronounce("Kokoro", "/kəkˈɔːɹəʊ/").unwrap();
        assert_eq!(
            speaker.phonemes("Kokoro.", Some("bf_emma")).unwrap(),
            "kəkˈɔːɹəʊ."
        );
        // The markup, where a word is used, as misaki 0.9.4 reads it.
        assert_eq!(
            speaker
                .phonemes("I [read](+2) about [Kokoro](/kˈOkəɹO/).", None)
                .unwrap(),
            "ˌI ɹˈɛd əbˈWt kˈOkəɹO."
        );

        for (word, how, says) in [
            ("Kjarni", "/kjˈɑɹnʏ/", "'ʏ'"),
            ("New York", "/nu jɔɹk/", "single word"),
            ("Kjarni", "", "needs /phonemes/"),
        ] {
            let err = speaker.pronounce(word, how).unwrap_err();
            assert!(
                matches!(&err, SpeakerError::Pronunciation(m) if m.contains(says)),
                "{err}"
            );
        }
        let err = speaker.phonemes("[Kjarni](/kjˈɑɹnʏ/)", None).unwrap_err();
        assert!(matches!(err, SpeakerError::Pronunciation(_)), "{err}");
        let err = speaker.load_lexicon(dir.join("missing.txt")).unwrap_err();
        assert!(matches!(err, SpeakerError::Pronunciation(_)), "{err}");
    }

    #[tokio::test]
    async fn speaks_english_in_american_and_british_voices() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        assert_eq!(speaker.voices().len(), 54);
        assert_eq!(speaker.default_voice(), "af_heart");
        assert_eq!(
            speaker.phonemes("Hello world.", None).unwrap(),
            "həlˈO wˈɜɹld."
        );
        assert_eq!(
            speaker.phonemes("Hello world.", Some("bm_george")).unwrap(),
            "həlˈQ wˈɜːld."
        );
        let speech = speaker.speak("Hello world.").unwrap();
        assert!(
            (1.0..3.0).contains(&speech.duration()),
            "{}",
            speech.duration()
        );
        let british = SpeakOptions {
            voice: Some("bm_george".into()),
            ..Default::default()
        };
        assert_ne!(
            speaker.speak_with("Hello world.", &british).unwrap(),
            speech
        );
        // A voice in a language Kjarni reads no text in speaks phonemes.
        let japanese = SpeakOptions {
            voice: Some("jf_alpha".into()),
            ..Default::default()
        };
        assert!(matches!(
            speaker.speak_with("こんにちは。", &japanese),
            Err(SpeakerError::UnsupportedLanguage(_))
        ));
        assert!(
            speaker
                .speak_phonemes("koɲɲiʧiwa.", &japanese)
                .unwrap()
                .duration()
                > 0.0
        );
    }

    #[tokio::test]
    async fn speaks_spanish_in_spanish_voices() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let spanish = SpeakOptions {
            voice: Some("ef_dora".into()),
            ..Default::default()
        };
        assert_eq!(
            speaker
                .phonemes("Hola, ¿cómo estás?", Some("ef_dora"))
                .unwrap(),
            "ˈola, ¿kˈomo estˈas?"
        );
        // The same as the phonemes spoken directly.
        let text = speaker.speak_with("Hola, ¿cómo estás?", &spanish).unwrap();
        let phonemes = speaker
            .speak_phonemes("ˈola, ¿kˈomo estˈas?", &spanish)
            .unwrap();
        assert_eq!(text, phonemes);
        assert!((0.8..4.0).contains(&text.duration()), "{}", text.duration());
        // Words given a pronunciation are read so in Spanish too.
        let mut speaker = speaker;
        speaker.pronounce("Kjarni", "/kjˈaɾni/").unwrap();
        assert_eq!(
            speaker.phonemes("Kjarni", Some("em_alex")).unwrap(),
            "kjˈaɾni"
        );
        // Timed words in Spanish.
        let timed = speaker.speak_timed("Buenos días.", &spanish).unwrap();
        let words: Vec<&str> = timed.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["Buenos", "días", "."]);
    }

    #[tokio::test]
    async fn speaks_portuguese_in_brazilian_voices() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let portuguese = SpeakOptions {
            voice: Some("pf_dora".into()),
            ..Default::default()
        };
        assert_eq!(
            speaker.phonemes("Olá, tudo bem?", Some("pf_dora")).unwrap(),
            "olˈa, tˈudʊ bˈAŋ?"
        );
        // The same as the phonemes spoken directly.
        let text = speaker.speak_with("Olá, tudo bem?", &portuguese).unwrap();
        let phonemes = speaker
            .speak_phonemes("olˈa, tˈudʊ bˈAŋ?", &portuguese)
            .unwrap();
        assert_eq!(text, phonemes);
        assert!((0.8..4.0).contains(&text.duration()), "{}", text.duration());
        // Words given a pronunciation are read so in Portuguese too.
        let mut speaker = speaker;
        speaker.pronounce("Kjarni", "/kjˈaɾni/").unwrap();
        assert_eq!(
            speaker.phonemes("Kjarni", Some("pm_alex")).unwrap(),
            "kjˈaɾni"
        );
        let timed = speaker
            .speak_timed("Bom dia a todos.", &portuguese)
            .unwrap();
        let words: Vec<&str> = timed.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["Bom", "dia", "a", "todos", "."]);
    }

    #[tokio::test]
    async fn speaks_italian_in_italian_voices() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let italian = SpeakOptions {
            voice: Some("if_sara".into()),
            ..Default::default()
        };
        assert_eq!(
            speaker
                .phonemes("Ciao, come stai?", Some("if_sara"))
                .unwrap(),
            "ʧˈao, kˌome stˈaj?"
        );
        // The same as the phonemes spoken directly.
        let text = speaker.speak_with("Ciao, come stai?", &italian).unwrap();
        let phonemes = speaker
            .speak_phonemes("ʧˈao, kˌome stˈaj?", &italian)
            .unwrap();
        assert_eq!(text, phonemes);
        assert!((0.8..4.0).contains(&text.duration()), "{}", text.duration());
        // Words given a pronunciation are read so in Italian too.
        let mut speaker = speaker;
        speaker.pronounce("Kjarni", "/kjˈarni/").unwrap();
        assert_eq!(
            speaker.phonemes("Kjarni", Some("im_nicola")).unwrap(),
            "kjˈarni"
        );
        let timed = speaker
            .speak_timed("Buongiorno a tutti.", &italian)
            .unwrap();
        let words: Vec<&str> = timed.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["Buongiorno", "a", "tutti", "."]);
    }

    #[tokio::test]
    async fn speaks_french_in_the_french_voice() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let french = SpeakOptions {
            voice: Some("ff_siwis".into()),
            ..Default::default()
        };
        assert_eq!(
            speaker
                .phonemes("Bonjour, comment allez-vous ?", Some("ff_siwis"))
                .unwrap(),
            "bɔ̃ʒˈuʁ, kɔmˌɑ̃ alˈevˈu ?"
        );
        // The same as the phonemes spoken directly.
        let text = speaker
            .speak_with("Bonjour, comment allez-vous ?", &french)
            .unwrap();
        let phonemes = speaker
            .speak_phonemes("bɔ̃ʒˈuʁ, kɔmˌɑ̃ alˈevˈu ?", &french)
            .unwrap();
        assert_eq!(text, phonemes);
        assert!((0.8..4.0).contains(&text.duration()), "{}", text.duration());
        // Words given a pronunciation are read so in French too.
        let mut speaker = speaker;
        speaker.pronounce("Kjarni", "/kjˈaʁni/").unwrap();
        assert_eq!(
            speaker.phonemes("Kjarni", Some("ff_siwis")).unwrap(),
            "kjˈaʁni"
        );
        let timed = speaker.speak_timed("Les enfants jouent.", &french).unwrap();
        let words: Vec<&str> = timed.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["Les", "enfants", "jouent", "."]);
    }

    #[tokio::test]
    async fn speaks_hindi_in_hindi_voices() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let hindi = SpeakOptions {
            voice: Some("hf_alpha".into()),
            ..Default::default()
        };
        assert_eq!(
            speaker
                .phonemes("नमस्ते, आप कैसे हैं?", Some("hf_alpha"))
                .unwrap(),
            "nəmˈʌsteː, ˌaːp kˈɛːseː hɛ\u{303}?"
        );
        // The same as the phonemes spoken directly.
        let text = speaker.speak_with("नमस्ते, आप कैसे हैं?", &hindi).unwrap();
        let phonemes = speaker
            .speak_phonemes("nəmˈʌsteː, ˌaːp kˈɛːseː hɛ\u{303}?", &hindi)
            .unwrap();
        assert_eq!(text, phonemes);
        assert!((0.8..4.0).contains(&text.duration()), "{}", text.duration());
        // Words given a pronunciation are read so in Hindi too.
        let mut speaker = speaker;
        speaker.pronounce("Kjarni", "/kjˈaːɾni/").unwrap();
        assert_eq!(
            speaker.phonemes("Kjarni", Some("hm_omega")).unwrap(),
            "kjˈaːɾni"
        );
        let timed = speaker.speak_timed("मेरा नाम राम है।", &hindi).unwrap();
        let words: Vec<&str> = timed.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["मेरा", "नाम", "राम", "है"]);
    }

    #[tokio::test]
    async fn hindi_reads_latin_words_in_british_english() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        // Kokoro's pipeline, misaki's EspeakG2P("hi"), for the same text.
        for (text, kokoro) in [
            ("मेरा laptop नया है।", "mˌeːɾaː lˈaptɒp nˈʌjaː hɛː"),
            ("मेरा computer और phone", "mˌeːɾaː kəmpjˈuːtə ɔːɾ fˈQn"),
            ("Google पर देखो", "ɡˈuːɡᵊl pˈʌɾ dˈeːkʰoː"),
        ] {
            assert_eq!(speaker.phonemes(text, Some("hf_alpha")).unwrap(), kokoro);
        }
        let hindi = SpeakOptions {
            voice: Some("hf_alpha".into()),
            ..Default::default()
        };
        let ok = speaker.speak_with("Ok", &hindi).unwrap();
        assert!(ok.duration() > 0.2, "{}", ok.duration());
    }

    #[tokio::test]
    async fn long_text_is_spoken_in_pieces() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(20);
        let pieces: Vec<_> = speaker.stream(&text).unwrap().map(Result::unwrap).collect();
        assert!(pieces.len() > 1, "{} pieces", pieces.len());
        let whole = speaker.speak(&text).unwrap();
        let total: usize = pieces.iter().map(|p| p.samples.len()).sum();
        // Each join overlaps by 10 ms.
        assert_eq!(whole.samples.len(), total - 240 * (pieces.len() - 1));
    }

    #[derive(serde::Deserialize)]
    struct WordTimes {
        cases: Vec<WordTimesCase>,
    }

    #[derive(serde::Deserialize)]
    struct WordTimesCase {
        voice: String,
        text: String,
        tokens: Vec<TimedToken>,
    }

    #[derive(serde::Deserialize)]
    struct TimedToken {
        text: String,
        start: Option<f64>,
        end: Option<f64>,
    }

    /// The parity sentences spoken with times: the same audio as without,
    /// and each token's time Kokoro's pipeline's for the same durations
    /// (`tests/parity/kokoro-82m-word-times.json`), to rounding to f32.
    #[tokio::test]
    async fn word_times_are_kokoros_pipelines() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/parity/kokoro-82m-word-times.json");
        let r: WordTimes = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut checked = 0;
        for case in &r.cases {
            // Without byt5-g2p, a word the dictionaries lack is left out, so
            // that sentence is read differently; the rest are read as misaki.
            if case.tokens.iter().any(|t| t.text == "Kjarni") {
                continue;
            }
            let options = SpeakOptions {
                voice: Some(case.voice.clone()),
                ..Default::default()
            };
            let timed = speaker.speak_timed(&case.text, &options).unwrap();
            assert_eq!(
                timed.speech,
                speaker.speak_with(&case.text, &options).unwrap()
            );
            let got: Vec<(&str, f32, f32)> = timed
                .words
                .iter()
                .map(|w| (w.text.as_str(), w.start, w.end))
                .collect();
            let want: Vec<(&str, f32, f32)> = case
                .tokens
                .iter()
                .map(|t| {
                    (
                        t.text.as_str(),
                        t.start.unwrap() as f32,
                        t.end.unwrap() as f32,
                    )
                })
                .collect();
            assert_eq!(got, want, "{} in {}", case.text, case.voice);
            assert!(timed.words.last().unwrap().end <= timed.speech.duration());
            checked += 1;
        }
        assert_eq!(checked, 8);
    }

    /// Where the audio itself starts again after each pause of 120 ms or
    /// more, a word starts within 100 ms: the times are of the audio made,
    /// across pieces. (They start a little early by design, halfway into
    /// the space before the word.)
    #[tokio::test]
    async fn words_start_where_the_audio_does() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let text = "Text to speech turns written words into sound. A small model like this one \
            can read a document aloud, voice the subtitles of a film, or describe a picture for \
            someone who cannot see it, all on an ordinary laptop. On the third of March, the \
            temperature fell to minus twelve degrees; nobody seemed surprised! The quick brown \
            fox jumps over the lazy dog, and then it runs back into the forest before anyone \
            notices.";
        let timed = speaker.speak_timed(text, &SpeakOptions::default()).unwrap();
        let rate = timed.speech.sample_rate as usize;
        let win = rate / 200;
        let loud: Vec<bool> = timed
            .speech
            .samples
            .chunks(win)
            .map(|c| c.iter().fold(0.0f32, |m, s| m.max(s.abs())) >= 0.01)
            .collect();
        let mut onsets = Vec::new();
        let mut quiet = 0;
        for (i, &l) in loud.iter().enumerate() {
            if l {
                if quiet * win >= rate * 12 / 100 {
                    onsets.push((i * win) as f32 / rate as f32);
                }
                quiet = 0;
            } else {
                quiet += 1;
            }
        }
        assert!(onsets.len() >= 8, "{onsets:?}");
        for t in onsets {
            let nearest = timed
                .words
                .iter()
                .filter(|w| w.is_word())
                .map(|w| (w.start - t).abs())
                .fold(f32::MAX, f32::min);
            assert!(
                nearest <= 0.1,
                "speech resumes at {t:.2} s, the nearest word {nearest:.3} s off"
            );
        }
    }

    /// Lines given less time than they take, about what they take, and
    /// more: each lasts its time to 50 ms at a speed between 0.8 and 1.3, or
    /// is reported too long (at 1.3) or short (at 0.8); the length known
    /// before the audio is the audio's.
    #[tokio::test]
    async fn lines_are_spoken_in_the_time_they_are_given() {
        use crate::speaker::{Fit, FitOptions};
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let fit = FitOptions::default();
        let lines = [
            "Hello world.",
            "The quick brown fox jumps over the lazy dog.",
            "On the third of March, the temperature fell to minus twelve degrees; nobody seemed surprised!",
            "“Wait,” she said. “Not yet.”",
        ];
        let mut outcomes = Vec::new();
        for line in lines {
            let natural = speaker
                .predict_length(line, &SpeakOptions::default())
                .unwrap();
            for factor in [0.6, 0.85, 1.0, 1.15, 1.5] {
                let target = natural * factor;
                let out = speaker
                    .speak_to_fit(line, target, &SpeakOptions::default(), &fit)
                    .unwrap();
                let took = out.speech.duration();
                assert!(
                    (0.8..=1.3).contains(&out.speed),
                    "{line} {factor}: {}",
                    out.speed
                );
                match out.fit {
                    Fit::Fits => assert!(
                        (took - target).abs() <= 0.05,
                        "{line} {factor}: {took} for {target}"
                    ),
                    Fit::TooLong => assert!(out.speed == 1.3 && took > target, "{line} {factor}"),
                    Fit::Short => assert!(out.speed == 0.8 && took < target, "{line} {factor}"),
                }
                let options = SpeakOptions {
                    speed: Some(out.speed),
                    ..Default::default()
                };
                let predicted = speaker.predict_length(line, &options).unwrap();
                assert!(
                    (predicted - took).abs() < 2.0 / 24_000.0,
                    "{line}: {predicted} vs {took}"
                );
                let first = out.words.first().unwrap();
                assert_eq!(first.start, 0.0);
                assert!(out.words.iter().all(|w| w.end <= took + 1e-6));
                outcomes.push(out.fit);
            }
        }
        // At 1.5 times the time each line is short, at 0.6 too long; the rest fit.
        assert_eq!(
            outcomes.iter().filter(|f| **f == Fit::Fits).count(),
            12,
            "{outcomes:?}"
        );
    }

    /// Captions with two speakers: each is spoken at its own start in its
    /// speaker's voice, within its time, or into the gap after it when it
    /// is too long; a caption of sounds alone is not spoken; the track
    /// lasts to the last caption's end. A speech alone in the track is the
    /// fitted line's, sample for sample.
    #[tokio::test]
    async fn captions_are_spoken_in_place_by_their_speakers() {
        use crate::speaker::{CaptionOptions, Fit, FitOptions, parse_captions};
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let srt = "1\n00:00:00,500 --> 00:00:02,500\nSpeaker 1: Good morning, everyone.\n\n\
            2\n00:00:03,000 --> 00:00:04,000\nSpeaker 2: Thanks for having me here today, it is a real pleasure.\n\n\
            3\n00:00:07,000 --> 00:00:08,000\n[applause]\n\n\
            4\n00:00:08,000 --> 00:00:10,500\nSpeaker 1: Let us begin.\n";
        let cues = parse_captions(srt).unwrap();
        let options = CaptionOptions {
            voices: vec![("Speaker 2".into(), "bm_george".into())],
            ..Default::default()
        };
        let track = speaker.speak_captions(&cues, &options).unwrap();
        assert_eq!(
            track.voices,
            [
                ("Speaker 1".to_string(), "af_heart".to_string()),
                ("Speaker 2".to_string(), "bm_george".to_string())
            ]
        );
        assert_eq!(
            track.cues.iter().map(|c| c.index).collect::<Vec<_>>(),
            [0, 1, 3]
        );
        let rate = track.speech.sample_rate as f32;
        assert_eq!(track.speech.samples.len(), (10.5 * rate) as usize);
        let fit = FitOptions::default();
        for spoken in &track.cues {
            let cue = &cues[spoken.index];
            assert_eq!(spoken.start, cue.start);
            assert!(matches!(spoken.fit, Fit::Fits | Fit::Short), "{spoken:?}");
            let limit = if spoken.ran_on { 7.0 } else { cue.end };
            assert!(spoken.end <= limit + fit.tolerance, "{spoken:?}");
        }
        // The long line runs into the gap; the others keep to their times.
        assert!(track.cues[1].ran_on && track.cues[1].end > 4.0);
        assert!(!track.cues[0].ran_on && !track.cues[2].ran_on);
        assert_eq!(track.cues[1].voice, "bm_george");
        // Silence where nothing is spoken.
        let quiet = |a: f32, b: f32| {
            track.speech.samples[(a * rate) as usize..(b * rate) as usize]
                .iter()
                .all(|s| *s == 0.0)
        };
        assert!(quiet(0.0, 0.5));
        assert!(quiet(track.cues[1].end + 0.01, 8.0));
        // The first line is the fitted line itself, placed at 0.5 s.
        let alone = speaker
            .speak_to_fit(
                "Good morning, everyone.",
                2.0,
                &SpeakOptions::default(),
                &fit,
            )
            .unwrap();
        let at = (0.5 * rate) as usize;
        assert_eq!(
            &track.speech.samples[at..at + alone.speech.samples.len()],
            &alone.speech.samples[..]
        );
    }

    /// Over several pieces, each piece's times move by where its audio
    /// starts, so the words run in order to the end of the audio.
    #[tokio::test]
    async fn word_times_run_on_across_pieces() {
        if !available() {
            eprintln!("skipping: kokoro-82m is not downloaded");
            return;
        }
        let speaker = load().await;
        let sentence = "The quick brown fox jumps over the lazy dog.";
        let text = format!("{sentence} ").repeat(20);
        let timed = speaker
            .speak_timed(&text, &SpeakOptions::default())
            .unwrap();
        assert_eq!(timed.words.len(), 20 * 10);
        assert!(timed.words.iter().filter(|w| w.is_word()).count() == 20 * 9);
        for pair in timed.words.windows(2) {
            assert!(pair[0].start < pair[0].end, "{:?}", pair[0]);
            assert!(
                pair[0].end <= pair[1].start + 1e-6,
                "{:?} then {:?}",
                pair[0],
                pair[1]
            );
        }
        let duration = timed.speech.duration();
        let last = timed.words.last().unwrap();
        assert!(
            last.end <= duration && last.end > duration - 0.5,
            "{} of {duration}",
            last.end
        );
    }
}

/// On the GPU only the decoder moves; each piece of a longer text gets the
/// noise it has on the CPU, so the audio is the CPU's to rounding. The CPU
/// path is the one checked against PyTorch.
#[tokio::test]
#[ignore = "GPU required"]
async fn tiny_speaker_on_the_gpu_speaks_as_on_the_cpu() {
    let cpu = tiny_speaker().await;
    let gpu = Speaker::builder("")
        .model_path(tiny())
        .voice("tiny_a")
        .fallback(false)
        .gpu()
        .quiet()
        .build()
        .await
        .unwrap();
    assert!(gpu.is_gpu() && !cpu.is_gpu());

    let (_, voice, speed) = cpu.resolve(&SpeakOptions::default()).unwrap();
    let phonemes = "həlˈO wˈɜɹld.";
    let mut first = Vec::new();
    // Each piece of a longer text has its own noise.
    for piece in 0..3 {
        let a = cpu.synthesize(phonemes, &voice, speed, piece).unwrap();
        let b = gpu.synthesize(phonemes, &voice, speed, piece).unwrap();
        assert_eq!(a.len(), b.len());
        let peak = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        let off = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(peak > 0.0);
        assert!(
            off < 1e-5,
            "piece {piece}: GPU differs from CPU by {off} (peak {peak})"
        );
        if piece == 0 {
            first = a;
        } else {
            assert_ne!(a, first, "piece {piece} has the first piece's noise");
        }
    }

    let spoken = gpu
        .speak_phonemes(phonemes, &SpeakOptions::default())
        .unwrap();
    assert_eq!(spoken.samples.len(), first.len());
}

#[tokio::test]
async fn speech_is_written_in_the_format_its_file_name_says() {
    use super::types::AudioFormat;
    let speech = tiny_speaker()
        .await
        .speak_phonemes("həlˈO wˈɜɹld.", &SpeakOptions::default())
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let magic: [(&str, &[u8]); 6] = [
        ("a.wav", b"RIFF"),
        ("a.flac", b"fLaC"),
        ("a.opus", b"OggS"),
        ("a.OGG", b"OggS"),
        ("a.mp3", b"\xff"),
        ("a.audio", b"RIFF"),
    ];
    for (name, start) in magic {
        let path = dir.path().join(name);
        speech.write(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(start), "{name}: {:02x?}", &bytes[..4]);
    }
    let pcm = dir.path().join("a.pcm");
    speech.write(&pcm).unwrap();
    assert_eq!(std::fs::read(&pcm).unwrap(), speech.to_pcm16());
    assert_eq!(speech.encode(AudioFormat::Wav).unwrap(), speech.to_wav());
}

/// Words a transcriber heard against the words spoken: substitutions,
/// insertions and deletions over the words spoken, ignoring case and
/// punctuation.
fn word_error_rate(said: &[String], heard: &[String]) -> f64 {
    let words = |s: &String| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    };
    let (mut errors, mut total) = (0, 0);
    for (s, h) in said.iter().zip(heard) {
        let (s, h) = (words(s), words(h));
        let mut row: Vec<usize> = (0..=h.len()).collect();
        for (i, a) in s.iter().enumerate() {
            let mut next = vec![i + 1; h.len() + 1];
            for (j, b) in h.iter().enumerate() {
                next[j + 1] = (row[j] + usize::from(a != b))
                    .min(row[j + 1] + 1)
                    .min(next[j] + 1);
            }
            row = next;
        }
        errors += row[h.len()];
        total += s.len();
    }
    errors as f64 / total as f64
}

#[test]
fn word_error_rate_counts_edits_over_words_said() {
    let said = vec!["El gato duerme.".to_string()];
    assert_eq!(word_error_rate(&said, &["el gato duerme".into()]), 0.0);
    assert_eq!(
        word_error_rate(&said, &["el perro duerme mucho".into()]),
        2.0 / 3.0
    );
}

/// Spanish speech from Kjarni's phonemes is heard by Whisper as well as
/// speech from the phonemes Kokoro's own pipeline gives, on the held-out
/// sentences.
#[tokio::test]
#[ignore = "downloads kokoro-82m and whisper-large-v3-turbo"]
async fn whisper_hears_spanish_speech() {
    use crate::transcriber::Transcriber;
    #[derive(serde::Deserialize)]
    struct Sentence {
        text: String,
        phonemes: String,
    }
    #[derive(serde::Deserialize)]
    struct Reference {
        held_out: Vec<Sentence>,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/tts/g2p/testdata/espeak_es.json");
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let sentences = &reference.held_out[..30];

    let speaker = Speaker::builder("kokoro-82m")
        .voice("ef_dora")
        .quiet()
        .build()
        .await
        .unwrap();
    let whisper = Transcriber::builder("whisper-large-v3-turbo")
        .language("es")
        .quiet()
        .build()
        .await
        .unwrap();
    let options = SpeakOptions::default();
    let hear = |speech: Speech| {
        whisper
            .transcribe_audio(&speech.samples, speech.sample_rate)
            .unwrap()
            .text
    };
    let said: Vec<String> = sentences.iter().map(|s| s.text.clone()).collect();
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for s in sentences {
        ours.push(hear(speaker.speak_with(&s.text, &options).unwrap()));
        theirs.push(hear(speaker.speak_phonemes(&s.phonemes, &options).unwrap()));
    }
    for ((s, o), t) in said.iter().zip(&ours).zip(&theirs) {
        println!("{s}\n   kjarni: {o}\n   kokoro: {t}");
    }
    let (wer, reference_wer) = (
        word_error_rate(&said, &ours),
        word_error_rate(&said, &theirs),
    );
    println!(
        "word error rate: {:.1}% from Kjarni's phonemes, {:.1}% from Kokoro's pipeline's",
        wer * 100.0,
        reference_wer * 100.0
    );
    assert!(wer <= reference_wer + 0.02, "{wer} against {reference_wer}");
    assert!(wer < 0.1, "{wer}");
}

/// Brazilian Portuguese speech from Kjarni's phonemes is heard by Whisper as well as
/// speech from the phonemes Kokoro's own pipeline gives, on the held-out
/// sentences.
#[tokio::test]
#[ignore = "downloads kokoro-82m and whisper-large-v3-turbo"]
async fn whisper_hears_portuguese_speech() {
    use crate::transcriber::Transcriber;
    #[derive(serde::Deserialize)]
    struct Sentence {
        text: String,
        phonemes: String,
    }
    #[derive(serde::Deserialize)]
    struct Reference {
        held_out: Vec<Sentence>,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/tts/g2p/testdata/espeak_pt.json");
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let sentences = &reference.held_out[..30];

    let speaker = Speaker::builder("kokoro-82m")
        .voice("pf_dora")
        .quiet()
        .build()
        .await
        .unwrap();
    let whisper = Transcriber::builder("whisper-large-v3-turbo")
        .language("pt")
        .quiet()
        .build()
        .await
        .unwrap();
    let options = SpeakOptions::default();
    let hear = |speech: Speech| {
        whisper
            .transcribe_audio(&speech.samples, speech.sample_rate)
            .unwrap()
            .text
    };
    let said: Vec<String> = sentences.iter().map(|s| s.text.clone()).collect();
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for s in sentences {
        ours.push(hear(speaker.speak_with(&s.text, &options).unwrap()));
        theirs.push(hear(speaker.speak_phonemes(&s.phonemes, &options).unwrap()));
    }
    for ((s, o), t) in said.iter().zip(&ours).zip(&theirs) {
        println!("{s}\n   kjarni: {o}\n   kokoro: {t}");
    }
    let (wer, reference_wer) = (
        word_error_rate(&said, &ours),
        word_error_rate(&said, &theirs),
    );
    println!(
        "word error rate: {:.1}% from Kjarni's phonemes, {:.1}% from Kokoro's pipeline's",
        wer * 100.0,
        reference_wer * 100.0
    );
    assert!(wer <= reference_wer + 0.02, "{wer} against {reference_wer}");
    assert!(wer < 0.1, "{wer}");
}

/// Italian speech from Kjarni's phonemes is heard by Whisper as well as
/// speech from the phonemes Kokoro's own pipeline gives, on the held-out
/// sentences.
#[tokio::test]
#[ignore = "downloads kokoro-82m and whisper-large-v3-turbo"]
async fn whisper_hears_italian_speech() {
    use crate::transcriber::Transcriber;
    #[derive(serde::Deserialize)]
    struct Sentence {
        text: String,
        phonemes: String,
    }
    #[derive(serde::Deserialize)]
    struct Reference {
        held_out: Vec<Sentence>,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/tts/g2p/testdata/espeak_it.json");
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let sentences = &reference.held_out[..30];

    let speaker = Speaker::builder("kokoro-82m")
        .voice("if_sara")
        .quiet()
        .build()
        .await
        .unwrap();
    let whisper = Transcriber::builder("whisper-large-v3-turbo")
        .language("it")
        .quiet()
        .build()
        .await
        .unwrap();
    let options = SpeakOptions::default();
    let hear = |speech: Speech| {
        whisper
            .transcribe_audio(&speech.samples, speech.sample_rate)
            .unwrap()
            .text
    };
    let said: Vec<String> = sentences.iter().map(|s| s.text.clone()).collect();
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for s in sentences {
        ours.push(hear(speaker.speak_with(&s.text, &options).unwrap()));
        theirs.push(hear(speaker.speak_phonemes(&s.phonemes, &options).unwrap()));
    }
    for ((s, o), t) in said.iter().zip(&ours).zip(&theirs) {
        println!("{s}\n   kjarni: {o}\n   kokoro: {t}");
    }
    let (wer, reference_wer) = (
        word_error_rate(&said, &ours),
        word_error_rate(&said, &theirs),
    );
    println!(
        "word error rate: {:.1}% from Kjarni's phonemes, {:.1}% from Kokoro's pipeline's",
        wer * 100.0,
        reference_wer * 100.0
    );
    assert!(wer <= reference_wer + 0.02, "{wer} against {reference_wer}");
    assert!(wer < 0.1, "{wer}");
}

/// French speech from Kjarni's phonemes is heard by Whisper as well as
/// speech from the phonemes Kokoro's own pipeline gives, on the held-out
/// sentences.
#[tokio::test]
#[ignore = "downloads kokoro-82m and whisper-large-v3-turbo"]
async fn whisper_hears_french_speech() {
    use crate::transcriber::Transcriber;
    #[derive(serde::Deserialize)]
    struct Sentence {
        text: String,
        phonemes: String,
    }
    #[derive(serde::Deserialize)]
    struct Reference {
        held_out: Vec<Sentence>,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/tts/g2p/testdata/espeak_fr.json");
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let sentences = &reference.held_out[..30];

    let speaker = Speaker::builder("kokoro-82m")
        .voice("ff_siwis")
        .quiet()
        .build()
        .await
        .unwrap();
    let whisper = Transcriber::builder("whisper-large-v3-turbo")
        .language("fr")
        .quiet()
        .build()
        .await
        .unwrap();
    let options = SpeakOptions::default();
    let hear = |speech: Speech| {
        whisper
            .transcribe_audio(&speech.samples, speech.sample_rate)
            .unwrap()
            .text
    };
    let said: Vec<String> = sentences.iter().map(|s| s.text.clone()).collect();
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for s in sentences {
        ours.push(hear(speaker.speak_with(&s.text, &options).unwrap()));
        theirs.push(hear(speaker.speak_phonemes(&s.phonemes, &options).unwrap()));
    }
    for ((s, o), t) in said.iter().zip(&ours).zip(&theirs) {
        println!("{s}\n   kjarni: {o}\n   kokoro: {t}");
    }
    let (wer, reference_wer) = (
        word_error_rate(&said, &ours),
        word_error_rate(&said, &theirs),
    );
    println!(
        "word error rate: {:.1}% from Kjarni's phonemes, {:.1}% from Kokoro's pipeline's",
        wer * 100.0,
        reference_wer * 100.0
    );
    assert!(wer <= reference_wer + 0.02, "{wer} against {reference_wer}");
    assert!(wer < 0.1, "{wer}");
}

/// Hindi speech from Kjarni's phonemes is heard by Whisper as well as
/// speech from the phonemes Kokoro's own pipeline gives, on the held-out
/// sentences.
#[tokio::test]
#[ignore = "downloads kokoro-82m and whisper-large-v3-turbo"]
async fn whisper_hears_hindi_speech() {
    use crate::transcriber::Transcriber;
    #[derive(serde::Deserialize)]
    struct Sentence {
        text: String,
        phonemes: String,
    }
    #[derive(serde::Deserialize)]
    struct Reference {
        held_out: Vec<Sentence>,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../kjarni-models/src/tts/g2p/testdata/espeak_hi.json");
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let sentences = &reference.held_out[..30];

    let speaker = Speaker::builder("kokoro-82m")
        .voice("hf_alpha")
        .quiet()
        .build()
        .await
        .unwrap();
    let whisper = Transcriber::builder("whisper-large-v3-turbo")
        .language("hi")
        .quiet()
        .build()
        .await
        .unwrap();
    let options = SpeakOptions::default();
    let hear = |speech: Speech| {
        whisper
            .transcribe_audio(&speech.samples, speech.sample_rate)
            .unwrap()
            .text
    };
    let said: Vec<String> = sentences.iter().map(|s| s.text.clone()).collect();
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for s in sentences {
        ours.push(hear(speaker.speak_with(&s.text, &options).unwrap()));
        theirs.push(hear(speaker.speak_phonemes(&s.phonemes, &options).unwrap()));
    }
    for ((s, o), t) in said.iter().zip(&ours).zip(&theirs) {
        println!("{s}\n   kjarni: {o}\n   kokoro: {t}");
    }
    let (wer, reference_wer) = (
        word_error_rate(&said, &ours),
        word_error_rate(&said, &theirs),
    );
    println!(
        "word error rate: {:.1}% from Kjarni's phonemes, {:.1}% from Kokoro's pipeline's",
        wer * 100.0,
        reference_wer * 100.0
    );
    assert!(wer <= reference_wer + 0.02, "{wer} against {reference_wer}");
    // Whisper hears Hindi less well than Spanish, writing many words with
    // another spelling, so the bar is set by Kokoro's own pipeline (17.7%).
    assert!(wer < 0.25, "{wer}");
}
