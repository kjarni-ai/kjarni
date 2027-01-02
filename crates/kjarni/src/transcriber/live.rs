//! Transcribing audio as it arrives, such as from a microphone.

use std::sync::Arc;

use kjarni_models::models::kyutai_stt::{KyutaiWord, mimi::SAMPLE_RATE};

use kjarni_models::models::nemotron_diarization::NemotronDiarizer;

use super::kyutai_engine::{KyutaiEngine, KyutaiSession};
use super::speakers::{LiveSpeakers, Timed};
use super::windowed::{self, Heard, Windowed};

use super::types::{TranscriberError, TranscriberResult};

/// A word heard in a live transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveWord {
    /// The word, with any punctuation the model wrote after it.
    pub text: String,
    /// When it was spoken, in seconds from the start of the session.
    pub start: f32,
    /// Whether the word stays as it is. A word that is not final may still
    /// change: each push gives the words not yet final again, as they now
    /// stand, in place of those the push before gave.
    pub is_final: bool,
    /// Who said it, with speakers on: numbered from 0 in the order the
    /// session's words first name them. A final word always has its label,
    /// `None` when no one was heard speaking; a word not final has one once
    /// the diarizer has heard to its end.
    pub speaker: Option<usize>,
}

impl From<KyutaiWord> for Timed {
    fn from(word: KyutaiWord) -> Self {
        Self {
            word: LiveWord {
                text: word.text,
                start: word.start as f32,
                is_final: true,
                speaker: None,
            },
            end: None,
        }
    }
}

impl Timed {
    fn heard(word: Heard, is_final: bool) -> Self {
        Self {
            word: LiveWord {
                text: word.text,
                start: word.start,
                is_final,
                speaker: None,
            },
            end: Some(word.end),
        }
    }
}

/// A transcription fed audio as it arrives, from
/// [`Transcriber::live`](super::Transcriber::live).
///
/// Each [`push`](Self::push) returns the words the audio so far has
/// completed; [`finish`](Self::finish) returns the rest.
///
/// With Kyutai STT, which streams, every word is final when it is given,
/// about half a second behind the speech. Each session is a stream of its own
/// on the transcriber's model: sessions and other jobs on the same
/// transcriber run side by side, stepped together. On the GPU the model has
/// room for a set number of streams, [`TranscriberBuilder::max_streams`](super::TranscriberBuilder::max_streams);
/// starting a session when they are all in use is an error.
///
/// Whisper and Qwen3-ASR hear a whole piece of audio at a time, so the
/// session hears the speech since the last pause again each second. A push
/// gives the words that became final, then the words after them that are not
/// final yet ([`LiveWord::is_final`]); the next push gives those again, as
/// they then stand. At a pause every word becomes final. A push that hears
/// the audio again takes as long as the model needs for it, and silence is
/// not heard at all.
///
/// With speakers on ([`TranscriberBuilder::speakers`](super::TranscriberBuilder::speakers)),
/// the diarizer hears the audio as it arrives too, in chunks that each wait
/// for about a second of audio, and each word gets a
/// [`speaker`](LiveWord::speaker). A word stays not final until the diarizer
/// has heard to its end, so with Kyutai STT words are given first as not
/// final, then again as final with their speaker, up to about a second
/// later. A speaker once given does not change. Unlike a whole recording,
/// a word or two heard as another speaker inside someone's turn are not
/// given to that turn's speaker, and with
/// [`max_speakers`](super::TranscriberBuilder::max_speakers) the speakers
/// kept are the first heard, not those heard longest.
pub struct LiveTranscription {
    inner: Inner,
    resampler: StreamResampler,
    samples_in: u64,
    sample_rate: u32,
    speakers: Option<LiveSpeakers>,
}

enum Inner {
    Kyutai(KyutaiSession),
    Windowed(Windowed),
}

impl LiveTranscription {
    pub(super) fn start(engine: &Arc<KyutaiEngine>, sample_rate: u32) -> TranscriberResult<Self> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "the sample rate must be more than 0".into(),
            ));
        }
        let stt = engine
            .session(false)
            .map_err(TranscriberError::TranscriptionFailed)?;
        Ok(Self {
            inner: Inner::Kyutai(stt),
            resampler: StreamResampler::new(sample_rate, SAMPLE_RATE as u32),
            samples_in: 0,
            sample_rate,
            speakers: None,
        })
    }

    pub(super) fn start_windowed(ear: windowed::Ear, sample_rate: u32) -> TranscriberResult<Self> {
        if sample_rate == 0 {
            return Err(TranscriberError::InvalidConfig(
                "the sample rate must be more than 0".into(),
            ));
        }
        Ok(Self {
            inner: Inner::Windowed(Windowed::new(ear)),
            resampler: StreamResampler::new(sample_rate, windowed::RATE),
            samples_in: 0,
            sample_rate,
            speakers: None,
        })
    }

    /// The session saying who speaks with `diarizer`.
    pub(super) fn with_speakers(
        mut self,
        diarizer: &Arc<NemotronDiarizer>,
        max_speakers: Option<usize>,
    ) -> TranscriberResult<Self> {
        self.speakers = Some(LiveSpeakers::new(diarizer, self.sample_rate, max_speakers)?);
        Ok(self)
    }

    /// The session telling speech from silence with `vad` (Silero VAD) instead
    /// of by loudness, so steady noise, music and clicks are not taken for
    /// speech. Kyutai STT hears all audio as it comes and has no use for it;
    /// for that model this changes nothing.
    pub fn with_voice_detector(mut self, vad: &crate::vad::VoiceDetector) -> Self {
        if let Inner::Windowed(w) = &mut self.inner {
            w.set_gate(windowed::Gate::silero(vad.model().clone(), vad.threshold()));
        }
        self
    }

    /// Adds mono samples at the session's sample rate, any number at a time,
    /// and returns the words they complete.
    pub fn push(&mut self, samples: &[f32]) -> TranscriberResult<Vec<LiveWord>> {
        self.samples_in += samples.len() as u64;
        let pcm = self.resampler.push(samples);
        let (settled, tentative) = match &mut self.inner {
            Inner::Kyutai(stt) => (Self::words(stt.push(pcm))?, Vec::new()),
            Inner::Windowed(w) => {
                let update = w
                    .push(&pcm)
                    .map_err(TranscriberError::TranscriptionFailed)?;
                (
                    update
                        .finals
                        .into_iter()
                        .map(|h| Timed::heard(h, true))
                        .collect(),
                    update
                        .tentative
                        .into_iter()
                        .map(|h| Timed::heard(h, false))
                        .collect(),
                )
            }
        };
        match &mut self.speakers {
            Some(speakers) => {
                speakers.hear(samples)?;
                Ok(speakers.label(settled, tentative, false))
            }
            None => Ok(settled
                .into_iter()
                .chain(tentative)
                .map(|t| t.word)
                .collect()),
        }
    }

    /// Ends the session: the words still to come after the last of the audio,
    /// all final.
    pub fn finish(mut self) -> TranscriberResult<Vec<LiveWord>> {
        let pcm = self.resampler.finish();
        let settled = match &mut self.inner {
            Inner::Kyutai(stt) => Self::words(stt.finish(pcm))?,
            Inner::Windowed(w) => {
                let mut finals = w
                    .push(&pcm)
                    .map_err(TranscriberError::TranscriptionFailed)?
                    .finals;
                finals.extend(w.finish().map_err(TranscriberError::TranscriptionFailed)?);
                finals.into_iter().map(|h| Timed::heard(h, true)).collect()
            }
        };
        match &mut self.speakers {
            Some(speakers) => {
                speakers.finish()?;
                Ok(speakers.label(settled, Vec::new(), true))
            }
            None => Ok(settled.into_iter().map(|t| t.word).collect()),
        }
    }

    /// Seconds of audio pushed so far.
    pub fn duration_secs(&self) -> f32 {
        (self.samples_in as f64 / self.sample_rate as f64) as f32
    }

    fn words(words: anyhow::Result<Vec<KyutaiWord>>) -> TranscriberResult<Vec<Timed>> {
        let words = words.map_err(TranscriberError::TranscriptionFailed)?;
        Ok(words.into_iter().map(Timed::from).collect())
    }
}

/// Band-limited resampling of a stream that arrives in pieces: the pieces
/// together give what resampling the whole would.
pub(crate) use kjarni_transformers::audio::Resampler as StreamResampler;
