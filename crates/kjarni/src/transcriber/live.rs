//! Transcribing audio as it arrives, such as from a microphone.

use std::sync::Arc;

use kjarni_models::models::kyutai_stt::{KyutaiWord, mimi::SAMPLE_RATE};

use super::kyutai_engine::{KyutaiEngine, KyutaiSession};

use super::types::{TranscriberError, TranscriberResult};

/// A word heard in a live transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveWord {
    /// The word, with any punctuation the model wrote after it.
    pub text: String,
    /// When it was spoken, in seconds from the start of the session.
    pub start: f32,
}

impl From<KyutaiWord> for LiveWord {
    fn from(word: KyutaiWord) -> Self {
        Self {
            text: word.text,
            start: word.start as f32,
        }
    }
}

/// A transcription fed audio as it arrives, from
/// [`Transcriber::live`](super::Transcriber::live).
///
/// Each [`push`](Self::push) returns the words the audio so far has
/// completed, about half a second behind the speech; [`finish`](Self::finish)
/// returns the rest. Each session is a stream of its own on the
/// transcriber's model: sessions and other jobs on the same transcriber run
/// side by side, stepped together. On the GPU the model has room for a set
/// number of streams, [`TranscriberBuilder::max_streams`](super::TranscriberBuilder::max_streams);
/// starting a session when they are all in use is an error.
pub struct LiveTranscription {
    stt: KyutaiSession,
    resampler: StreamResampler,
    samples_in: u64,
    sample_rate: u32,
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
            stt,
            resampler: StreamResampler::new(sample_rate, SAMPLE_RATE as u32),
            samples_in: 0,
            sample_rate,
        })
    }

    /// Adds mono samples at the session's sample rate, any number at a time,
    /// and returns the words they complete.
    pub fn push(&mut self, samples: &[f32]) -> TranscriberResult<Vec<LiveWord>> {
        self.samples_in += samples.len() as u64;
        let pcm = self.resampler.push(samples);
        Self::words(self.stt.push(pcm))
    }

    /// Ends the session: the words still to come after the last of the audio.
    pub fn finish(mut self) -> TranscriberResult<Vec<LiveWord>> {
        let pcm = self.resampler.finish();
        Self::words(self.stt.finish(pcm))
    }

    /// Seconds of audio pushed so far.
    pub fn duration_secs(&self) -> f32 {
        (self.samples_in as f64 / self.sample_rate as f64) as f32
    }

    fn words(words: anyhow::Result<Vec<KyutaiWord>>) -> TranscriberResult<Vec<LiveWord>> {
        let words = words.map_err(TranscriberError::TranscriptionFailed)?;
        Ok(words.into_iter().map(LiveWord::from).collect())
    }
}

/// Linear resampling of a stream that arrives in pieces: the pieces together
/// give what resampling the whole would.
pub(super) struct StreamResampler {
    from: u64,
    to: u64,
    /// Input not yet used up, starting at input sample `base`.
    pending: Vec<f32>,
    base: u64,
    /// The next output sample to write.
    next: u64,
    total_in: u64,
}

impl StreamResampler {
    pub(super) fn new(from: u32, to: u32) -> Self {
        Self {
            from: from as u64,
            to: to as u64,
            pending: Vec::new(),
            base: 0,
            next: 0,
            total_in: 0,
        }
    }

    pub(super) fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if self.from == self.to {
            return input.to_vec();
        }
        self.total_in += input.len() as u64;
        self.pending.extend_from_slice(input);
        let available = self.base + self.pending.len() as u64;
        let mut out = Vec::new();
        loop {
            // Output sample `next` sits at input position next * from / to.
            let lo = self.next * self.from / self.to;
            if lo + 1 >= available {
                break;
            }
            out.push(self.sample(lo, lo + 1));
            self.next += 1;
        }
        let keep_from = (self.next * self.from / self.to).min(available);
        self.pending.drain(..(keep_from - self.base) as usize);
        self.base = keep_from;
        out
    }

    /// The last output samples, which have no input sample after them.
    pub(super) fn finish(&mut self) -> Vec<f32> {
        if self.from == self.to || self.total_in == 0 {
            return Vec::new();
        }
        let last = self.total_in - 1;
        let total_out = (self.total_in * self.to).div_ceil(self.from);
        let mut out = Vec::new();
        while self.next < total_out {
            let lo = (self.next * self.from / self.to).min(last);
            out.push(self.sample(lo, (lo + 1).min(last)));
            self.next += 1;
        }
        out
    }

    fn sample(&self, lo: u64, hi: u64) -> f32 {
        let a = self.pending[(lo - self.base) as usize];
        let b = self.pending[(hi - self.base) as usize];
        let frac = (self.next * self.from % self.to) as f32 / self.to as f32;
        a + (b - a) * frac
    }
}
