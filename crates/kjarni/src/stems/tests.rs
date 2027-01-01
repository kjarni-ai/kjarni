use super::*;

fn stems() -> Stems {
    Stems {
        stems: ["vocals", "drums"]
            .iter()
            .enumerate()
            .map(|(i, n)| Stem {
                name: n.to_string(),
                channels: [vec![i as f32 * 0.25; 100], vec![-0.5; 100]],
            })
            .collect(),
        sample_rate: 50,
    }
}

#[test]
fn stems_are_found_by_name_and_know_their_length() {
    let s = stems();
    assert_eq!(s.get("drums").unwrap().channels[0][0], 0.25);
    assert!(s.get("bass").is_none());
    assert_eq!(s.duration_secs(), 2.0);
}

/// Each stem becomes a 32-bit float stereo WAV that reads back the same.
#[test]
fn stems_write_as_stereo_wavs() {
    let dir = std::env::temp_dir().join(format!("kjarni-stems-{}", std::process::id()));
    let paths = stems().write_wavs(&dir).unwrap();
    assert_eq!(paths, [dir.join("vocals.wav"), dir.join("drums.wav")]);
    let (channels, rate) = load_audio_channels(&paths[1]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(rate, 50);
    assert_eq!(channels, [vec![0.25; 100], vec![-0.5; 100]]);
}

/// A 12 s mono loop at 22,050 Hz comes back as four stereo stems at 22,050
/// Hz, each exactly as long, with the drums much louder than the vocals;
/// returning false from the progress callback cancels after one chunk.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "downloads kjarni-ai/stem-fission-small (1.8 GB)"]
async fn a_file_splits_into_four_stems_of_its_length() {
    let separator = StemSeparator::builder().quiet().build().await.unwrap();
    assert_eq!(separator.stem_names(), ["vocals", "drums", "bass", "other"]);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/drums_120bpm.wav");
    let mut calls = 0;
    let cancelled = separator.separate_file_with_progress(&path, |_, _| {
        calls += 1;
        false
    });
    assert!(matches!(cancelled, Err(TranscriberError::Cancelled)));
    assert_eq!(calls, 1);

    let song = separator.separate_file(&path).unwrap();
    assert_eq!(song.sample_rate, 22_050);
    assert_eq!(song.stems.len(), 4);
    let rms = |name: &str| {
        let c = &song.get(name).unwrap().channels[0];
        (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()
    };
    for s in &song.stems {
        assert_eq!(s.channels[0].len(), 12 * 22_050, "{}", s.name);
        assert_eq!(s.channels[1].len(), 12 * 22_050, "{}", s.name);
    }
    assert!(
        rms("drums") > 100.0 * rms("vocals"),
        "{} {}",
        rms("drums"),
        rms("vocals")
    );
}
