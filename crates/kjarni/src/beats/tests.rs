use super::*;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

async fn small() -> BeatTracker {
    BeatTracker::builder()
        .small(true)
        .quiet()
        .build()
        .await
        .expect("Beat This! loads")
}

/// beat_this 1.1.0's own times for drums_120bpm.wav with the small model
/// (`crates/kjarni-models/tests/beat_this_reference.py`): a beat every half
/// second from 0.26 s and a bar every four beats.
#[tokio::test]
async fn a_file_gives_beat_this_s_own_beats() {
    let song = small()
        .await
        .track_file(fixture("drums_120bpm.wav"))
        .unwrap();
    let want: Vec<f64> = (0..24).map(|i| ((26 + 50 * i) as f64) / 100.0).collect();
    assert_eq!(song.beats, want);
    assert_eq!(song.downbeats, vec![0.26, 2.26, 4.26, 6.26, 8.26, 10.26]);
    assert_eq!(song.duration_secs, 12.0);
    assert_eq!(song.tempo_bpm(), Some(120.0));
    assert_eq!(song.beats_per_bar(), vec![4; 5]);
}

/// The recording upsampled to 44.1 kHz is resampled back and gives
/// beat_this 1.1.0's own beats for the same 44.1 kHz audio (torchaudio's
/// kaiser_best upsample, the same as `resample`): the 22,050 Hz beats but
/// for the last, which lands a frame earlier, at 11.74 s.
#[tokio::test]
async fn another_sample_rate_finds_beat_this_s_beats() {
    let tracker = small().await;
    let samples = load(&fixture("drums_120bpm.wav")).unwrap();
    let upsampled = kjarni_transformers::audio::resample(&samples, 22_050, 44_100);
    let at_44k = tracker.track(&upsampled, 44_100).unwrap();
    let mut want: Vec<f64> = (0..24).map(|i| ((26 + 50 * i) as f64) / 100.0).collect();
    want[23] = 11.74;
    assert_eq!(at_44k.beats, want);
    assert_eq!(at_44k.downbeats, vec![0.26, 2.26, 4.26, 6.26, 8.26, 10.26]);
}

#[tokio::test]
async fn silence_and_empty_input_have_no_beats() {
    let tracker = small().await;
    let quiet = tracker.track(&vec![0.0; 22_050 * 2], 22_050).unwrap();
    assert!(quiet.beats.is_empty() && quiet.downbeats.is_empty());
    assert_eq!(quiet.tempo_bpm(), None);
    let empty = tracker.track(&[], 22_050).unwrap();
    assert!(empty.beats.is_empty());
    assert!(tracker.frames(&[], 22_050).unwrap().is_empty());
    assert!(matches!(
        tracker.track(&[0.0; 10], 0),
        Err(TranscriberError::InvalidConfig(_))
    ));
}

#[test]
fn tempo_is_the_median_gap() {
    let track = BeatTrack {
        // Gaps 0.5, 0.5, 0.6, 0.5: the stray gap does not move the median.
        beats: vec![0.0, 0.5, 1.0, 1.6, 2.1],
        downbeats: vec![0.0, 1.6],
        duration_secs: 3.0,
    };
    assert_eq!(track.tempo_bpm(), Some(120.0));
    assert_eq!(track.beats_per_bar(), vec![3]);
}
