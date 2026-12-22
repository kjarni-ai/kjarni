//! Speakers' voices: an embedding per speaker, to recognise them in another
//! recording, and an exact number of speakers by telling voices apart within
//! what the diarizer heard as one.
//!
//! Both read the stretches where the diarizer hears one speaker alone, so
//! overlapping speech does not blur a voice.

use kjarni_models::models::ecapa::{SpeakerEncoder, cosine_similarity};
use ndarray::Array2;

use super::speakers::ACTIVE;
use super::{TranscriberError, TranscriberResult};

/// Audio samples per frame of the diarizer's probabilities (16 kHz, 100
/// frames a second).
const SAMPLES_PER_FRAME: usize = 160;

/// Cosine similarity of two voice embeddings above which they are taken for
/// the same speaker. Measured on LibriSpeech test-clean (40 speakers, 12
/// recordings each): 1% of different speakers' 3 s clips score above it, and
/// 2.7% of the same speaker's fall below; on whole recordings, 1.6%. That is
/// read speech; noisy rooms and far microphones will do worse.
pub const SAME_SPEAKER_THRESHOLD: f32 = 0.30;

/// A speaker's embedding is taken from at most this much of their speech.
const VOICE_SECS: f32 = 30.0;
/// A speaker needs this much speech heard alone for an embedding.
const MIN_VOICE_SECS: f32 = 1.0;

/// Windows of one speaker's speech compared when splitting voices.
const WINDOW_FRAMES: usize = 150;
const WINDOW_HOP: usize = 75;
/// The most windows embedded for an exact count, spread evenly over each
/// speaker's speech.
const MAX_WINDOWS: usize = 480;

/// A speaker's voice in a transcript or diarization.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerVoice {
    /// The speaker, as numbered in the result.
    pub speaker: usize,
    /// ECAPA-TDNN's 192 numbers for the voice; compare two with
    /// [`voice_similarity`].
    pub embedding: Vec<f32>,
    /// Seconds of the speaker's speech, heard alone, the embedding was taken
    /// from.
    pub speech_secs: f32,
    /// The [`KnownVoice`] this voice matched, if the transcriber was given
    /// any and one is above [`SAME_SPEAKER_THRESHOLD`].
    pub name: Option<String>,
}

/// A voice to recognise: a name and an embedding from an earlier
/// transcript's [`SpeakerVoice`].
#[derive(Debug, Clone, PartialEq)]
pub struct KnownVoice {
    pub name: String,
    pub embedding: Vec<f32>,
}

/// Names `voices` after `known`: the most alike pairs first, each name used
/// once, and only above [`SAME_SPEAKER_THRESHOLD`].
pub(crate) fn name_voices(voices: &mut [SpeakerVoice], known: &[KnownVoice]) {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (v, voice) in voices.iter().enumerate() {
        for (k, known) in known.iter().enumerate() {
            let sim = cosine_similarity(&voice.embedding, &known.embedding);
            if sim > SAME_SPEAKER_THRESHOLD {
                pairs.push((sim, v, k));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut used = vec![false; known.len()];
    for (_, v, k) in pairs {
        if voices[v].name.is_none() && !used[k] {
            voices[v].name = Some(known[k].name.clone());
            used[k] = true;
        }
    }
}

/// How alike two voices are, from -1 to 1; above [`SAME_SPEAKER_THRESHOLD`]
/// they are taken for the same speaker.
pub fn voice_similarity(a: &[f32], b: &[f32]) -> f32 {
    cosine_similarity(a, b)
}

/// The frames where `speaker` is heard and nobody else is, as runs
/// `[start, end)`.
fn alone(probs: &Array2<f32>, speaker: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for (f, row) in probs.rows().into_iter().enumerate() {
        let solo = row[speaker] > ACTIVE
            && row
                .iter()
                .enumerate()
                .all(|(s, &p)| s == speaker || p <= ACTIVE);
        match (solo, start) {
            (true, None) => start = Some(f),
            (false, Some(s)) => {
                runs.push((s, f));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push((s, probs.nrows()));
    }
    runs
}

fn heard(probs: &Array2<f32>) -> Vec<usize> {
    (0..probs.ncols())
        .filter(|&s| probs.column(s).iter().any(|&p| p > ACTIVE))
        .collect()
}

fn embed(encoder: &SpeakerEncoder, audio: &[f32]) -> TranscriberResult<Vec<f32>> {
    encoder
        .embed(audio)
        .map_err(TranscriberError::TranscriptionFailed)
}

/// The voices of the speakers in `probs` (16 kHz `audio`, 100 frames a
/// second), for those heard alone for at least a second. `order[i]` is the
/// column of the speaker numbered `i` in the result.
pub(crate) fn voices(
    encoder: &SpeakerEncoder,
    probs: &Array2<f32>,
    audio: &[f32],
    order: &[usize],
) -> TranscriberResult<Vec<SpeakerVoice>> {
    let mut out = Vec::new();
    for (speaker, &column) in order.iter().enumerate() {
        let limit = (VOICE_SECS * 16_000.0) as usize;
        let mut clip = Vec::new();
        for (a, b) in alone(probs, column) {
            let (a, b) = (
                a * SAMPLES_PER_FRAME,
                (b * SAMPLES_PER_FRAME).min(audio.len()),
            );
            if a >= b {
                continue;
            }
            let take = (b - a).min(limit - clip.len());
            clip.extend_from_slice(&audio[a..a + take]);
            if clip.len() >= limit {
                break;
            }
        }
        let secs = clip.len() as f32 / 16_000.0;
        if secs < MIN_VOICE_SECS {
            continue;
        }
        out.push(SpeakerVoice {
            speaker,
            embedding: embed(encoder, &clip)?,
            speech_secs: secs,
            name: None,
        });
    }
    Ok(out)
}

/// `probs` with `n` speakers when the diarizer heard fewer: windows of each
/// speaker's solo speech are embedded and clustered, never joining windows of
/// speakers the diarizer told apart, until there are `n` groups; each frame
/// of a split speaker goes to the group of the window nearest it. When fewer
/// than `n` groups can be formed (too little solo speech), the result has as
/// many as can.
pub(crate) fn split_speakers(
    encoder: &SpeakerEncoder,
    probs: Array2<f32>,
    audio: &[f32],
    n: usize,
) -> TranscriberResult<Array2<f32>> {
    let speakers = heard(&probs);
    if speakers.len() >= n {
        return Ok(probs);
    }
    // Windows (speaker, first frame) over each speaker's solo runs.
    let mut windows: Vec<(usize, usize)> = Vec::new();
    for &s in &speakers {
        for (a, b) in alone(&probs, s) {
            let mut f = a;
            while f + WINDOW_FRAMES <= b {
                windows.push((s, f));
                f += WINDOW_HOP;
            }
        }
    }
    if windows.len() > MAX_WINDOWS {
        let step = windows.len() as f32 / MAX_WINDOWS as f32;
        windows = (0..MAX_WINDOWS)
            .map(|i| windows[(i as f32 * step) as usize])
            .collect();
    }
    let mut embeddings = Vec::with_capacity(windows.len());
    for &(_, f) in &windows {
        let a = f * SAMPLES_PER_FRAME;
        let b = ((f + WINDOW_FRAMES) * SAMPLES_PER_FRAME).min(audio.len());
        embeddings.push(embed(encoder, &audio[a..b])?);
    }
    let group = cluster(&windows, &embeddings, &speakers, n);

    // Group columns: speakers without windows keep one group of their own.
    let mut columns: Vec<(usize, Option<usize>)> = Vec::new(); // (speaker, group)
    for &s in &speakers {
        let mut groups: Vec<usize> = windows
            .iter()
            .zip(&group)
            .filter(|((w, _), _)| *w == s)
            .map(|(_, &g)| g)
            .collect();
        groups.sort_unstable();
        groups.dedup();
        if groups.is_empty() {
            columns.push((s, None));
        }
        for g in groups {
            columns.push((s, Some(g)));
        }
    }
    let mut out = Array2::zeros((probs.nrows(), columns.len()));
    for (c, &(s, g)) in columns.iter().enumerate() {
        let mine: Vec<usize> = windows
            .iter()
            .zip(&group)
            .filter(|((w, _), wg)| *w == s && Some(**wg) == g)
            .map(|((_, f), _)| f + WINDOW_FRAMES / 2)
            .collect();
        let theirs: Vec<(usize, usize)> = windows
            .iter()
            .zip(&group)
            .filter(|((w, _), _)| *w == s)
            .map(|((_, f), &wg)| (f + WINDOW_FRAMES / 2, wg))
            .collect();
        for f in 0..probs.nrows() {
            let p = probs[[f, s]];
            if p == 0.0 {
                continue;
            }
            let keep = match g {
                None => true,
                Some(_) if mine.len() == theirs.len() => true,
                Some(g) => theirs
                    .iter()
                    .min_by_key(|(centre, _)| centre.abs_diff(f))
                    .is_some_and(|&(_, wg)| wg == g),
            };
            if keep {
                out[[f, c]] = p;
            }
        }
    }
    Ok(out)
}

/// Average-linkage clustering of window embeddings into `n` groups (fewer
/// if it cannot), joining only windows of the same diarizer speaker, and
/// each speaker's windows at least into one group. Returns each window's
/// group.
fn cluster(
    windows: &[(usize, usize)],
    embeddings: &[Vec<f32>],
    speakers: &[usize],
    n: usize,
) -> Vec<usize> {
    let count = windows.len();
    let mut members: Vec<Vec<usize>> = (0..count).map(|i| vec![i]).collect();
    let mut alive: Vec<bool> = vec![true; count];
    let mut sim = vec![vec![0.0f32; count]; count];
    for i in 0..count {
        for j in i + 1..count {
            let v = cosine_similarity(&embeddings[i], &embeddings[j]);
            sim[i][j] = v;
            sim[j][i] = v;
        }
    }
    // Speakers with no windows still count as one group each.
    let without = speakers
        .iter()
        .filter(|s| !windows.iter().any(|(w, _)| w == *s))
        .count();
    let mut groups = count + without;
    while groups > n {
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..count {
            if !alive[i] {
                continue;
            }
            for j in i + 1..count {
                if alive[j]
                    && windows[members[i][0]].0 == windows[members[j][0]].0
                    && best.is_none_or(|(_, _, b)| sim[i][j] > b)
                {
                    best = Some((i, j, sim[i][j]));
                }
            }
        }
        let Some((i, j, _)) = best else { break };
        let (ni, nj) = (members[i].len() as f32, members[j].len() as f32);
        for k in 0..count {
            if alive[k] && k != i && k != j {
                let v = (ni * sim[i][k] + nj * sim[j][k]) / (ni + nj);
                sim[i][k] = v;
                sim[k][i] = v;
            }
        }
        let moved = std::mem::take(&mut members[j]);
        members[i].extend(moved);
        alive[j] = false;
        groups -= 1;
    }
    let mut group = vec![0; count];
    for (g, m) in members.iter().filter(|m| !m.is_empty()).enumerate() {
        for &w in m {
            group[w] = g;
        }
    }
    group
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probs(rows: &[[f32; 2]]) -> Array2<f32> {
        Array2::from_shape_fn((rows.len(), 2), |(f, s)| rows[f][s])
    }

    fn voice(speaker: usize, embedding: [f32; 2]) -> SpeakerVoice {
        SpeakerVoice {
            speaker,
            embedding: embedding.to_vec(),
            speech_secs: 5.0,
            name: None,
        }
    }

    #[test]
    fn known_voices_name_the_closest_speaker_once() {
        let mut voices = [
            voice(0, [1.0, 0.1]),
            voice(1, [0.9, 0.3]),
            voice(2, [0.0, 1.0]),
        ];
        let known = [
            KnownVoice {
                name: "Anna".into(),
                embedding: vec![1.0, 0.0],
            },
            KnownVoice {
                name: "Bjorn".into(),
                embedding: vec![-1.0, 0.0],
            },
        ];
        name_voices(&mut voices, &known);
        // Both 0 and 1 are like Anna; 0 is more so. Nobody is like Bjorn.
        assert_eq!(voices[0].name.as_deref(), Some("Anna"));
        assert_eq!(voices[1].name, None);
        assert_eq!(voices[2].name, None);
    }

    #[test]
    fn solo_runs_leave_out_overlap() {
        let p = probs(&[[0.9, 0.0], [0.9, 0.0], [0.9, 0.8], [0.9, 0.1], [0.1, 0.9]]);
        assert_eq!(alone(&p, 0), [(0, 2), (3, 4)]);
        assert_eq!(alone(&p, 1), [(4, 5)]);
    }

    #[test]
    fn clustering_never_joins_speakers_the_diarizer_told_apart() {
        // Speaker 0's windows are two clear voices; speaker 1's is like the
        // first of them, but the diarizer said it was someone else.
        let windows = [(0, 0), (0, 75), (0, 150), (0, 225), (1, 300)];
        let e = |a: f32, b: f32| vec![a, b];
        let embeddings = [
            e(1.0, 0.0),
            e(0.99, 0.1),
            e(0.0, 1.0),
            e(0.1, 0.99),
            e(1.0, 0.0),
        ];
        let group = cluster(&windows, &embeddings, &[0, 1], 3);
        assert_eq!(group[0], group[1]);
        assert_eq!(group[2], group[3]);
        assert_ne!(group[0], group[2]);
        assert_ne!(group[4], group[0]);
        assert_ne!(group[4], group[2]);
    }

    #[test]
    fn clustering_stops_when_only_other_speakers_are_left_to_join() {
        let windows = [(0, 0), (1, 75)];
        let embeddings = [vec![1.0, 0.0], vec![1.0, 0.0]];
        let group = cluster(&windows, &embeddings, &[0, 1], 1);
        assert_ne!(group[0], group[1]);
    }

    /// `two_speakers.flac` with the diarizer's turns taken away, as if it had
    /// heard one voice throughout: split in two, Kennedy (0 to 11 s and from
    /// 29.5 s) and the LibriVox reader (11 to 29 s) come apart again.
    #[tokio::test]
    #[ignore = "downloads nemotron-diarization and ecapa-voxceleb"]
    async fn one_voice_heard_as_one_splits_into_the_two_speakers() {
        use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/two_speakers.flac");
        let config = AudioLoaderConfig {
            target_sample_rate: 16_000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        };
        let audio = load_audio(path, &config).unwrap().samples;
        let frames = audio.len() / SAMPLES_PER_FRAME;
        let encoder = SpeakerEncoder::from_registry(None, true).await.unwrap();
        let one = Array2::from_elem((frames, 1), 0.9);
        let split = split_speakers(&encoder, one, &audio, 2).unwrap();
        assert_eq!(split.ncols(), 2);
        let column = |f: usize| (split[[f, 1]] > split[[f, 0]]) as usize;
        let kennedy = column(500);
        let reader = 1 - kennedy;
        let right = (0..frames)
            .filter(|&f| {
                let secs = f as f32 / 100.0;
                let want = if (11.0..29.2).contains(&secs) {
                    reader
                } else {
                    kennedy
                };
                column(f) == want
            })
            .count();
        // 3330 of 3500 measured: frames near each change of speaker go to
        // the window nearest them, which can be the other speaker's.
        assert!(
            right.abs_diff(3330) <= 10,
            "{right} of {frames} frames right, not 3330"
        );
    }
}
