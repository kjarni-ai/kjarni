//! Captions of a live transcription, translated as they are finished.

use std::time::{Duration, Instant};

use crate::transcriber::LiveWord;

use super::Translator;
use super::types::TranslatorResult;
use kjarni_models::text::sentences::ends_with_sentence;

/// The most words a caption takes before it is translated without a
/// sentence end, so speech with no full stops is still translated: about 25
/// seconds of speech. Only a caption cut here is translated otherwise than
/// in the finished transcript, where the sentence is whole.
pub const MAX_CAPTION_WORDS: usize = 60;

/// A caption of a live transcription and its translation.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedCaption {
    /// When its first word was spoken, in seconds from the start of the
    /// session.
    pub start: f32,
    /// When its last word was spoken.
    pub end: f32,
    /// Who said it, with speakers on.
    pub speaker: Option<usize>,
    /// What was said: the final words, joined by spaces.
    pub text: String,
    /// `text` in the target language.
    pub translation: String,
    /// How long the translation took.
    pub took: Duration,
}

/// Translates the captions of a live transcription
/// ([`Transcriber::live`](crate::transcriber::Transcriber::live)) as they are
/// finished, from [`Translator::live`].
///
/// [`push`](Self::push) takes each push's words. Words not yet final are left
/// alone, so a translation never changes once given. Final words make up a
/// caption until one ends a sentence, the speaker changes, or it reaches
/// [`MAX_CAPTION_WORDS`]; the caption is then translated on its own, as
/// [`Translator::translate`] translates each sentence of a whole text, so the
/// captions' translations are the finished transcript's.
/// [`finish`](Self::finish) translates what is left.
pub struct LiveTranslation {
    translator: Translator,
    from: String,
    to: String,
    words: Vec<LiveWord>,
}

impl Translator {
    /// Captions of a live transcription in `from`, translated into `to` as
    /// they are finished. Languages are checked now. It shares this
    /// translator's model.
    pub fn live(&self, from: &str, to: &str) -> TranslatorResult<LiveTranslation> {
        Ok(LiveTranslation {
            translator: self.clone(),
            from: self.language(from)?,
            to: self.language(to)?,
            words: Vec::new(),
        })
    }
}

impl LiveTranslation {
    /// The captions a push's `words` finish, translated.
    pub async fn push(&mut self, words: &[LiveWord]) -> TranslatorResult<Vec<TranslatedCaption>> {
        let mut out = Vec::new();
        for word in words.iter().filter(|w| w.is_final) {
            if self
                .words
                .last()
                .is_some_and(|last| last.speaker != word.speaker)
            {
                out.extend(self.close().await?);
            }
            self.words.push(word.clone());
            if self.words.len() >= MAX_CAPTION_WORDS || ends_with_sentence(&self.text()) {
                out.extend(self.close().await?);
            }
        }
        Ok(out)
    }

    /// The caption still open, translated: for when the transcription ends.
    pub async fn finish(&mut self) -> TranslatorResult<Vec<TranslatedCaption>> {
        Ok(self.close().await?.into_iter().collect())
    }

    /// The words of the caption still open.
    pub fn pending(&self) -> &[LiveWord] {
        &self.words
    }

    fn text(&self) -> String {
        let words: Vec<&str> = self.words.iter().map(|w| w.text.trim()).collect();
        words.join(" ")
    }

    async fn close(&mut self) -> TranslatorResult<Option<TranslatedCaption>> {
        let text = self.text();
        let words = std::mem::take(&mut self.words);
        let (Some(first), Some(last)) = (words.first(), words.last()) else {
            return Ok(None);
        };
        if text.trim().is_empty() {
            return Ok(None);
        }
        let started = Instant::now();
        let translation = self
            .translator
            .translate(&text, &self.from, &self.to)
            .await?;
        Ok(Some(TranslatedCaption {
            start: first.start,
            end: last.start,
            speaker: first.speaker,
            text,
            translation,
            took: started.elapsed(),
        }))
    }
}
