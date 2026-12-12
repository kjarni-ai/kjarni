//! Types for pronunciation.

use thiserror::Error;

use crate::seq2seq::Seq2SeqError;

/// Errors that can occur during pronunciation.
#[derive(Debug, Error)]
pub enum PronouncerError {
    /// Unknown model name.
    #[error("{0}")]
    UnknownModel(String),

    /// Model incompatible with pronunciation.
    #[error("Model '{model}' incompatible for pronunciation: {reason}")]
    IncompatibleModel { model: String, reason: String },

    /// A language code that is empty or not a single code.
    #[error(
        "Invalid language: '{0}'. Use a CharsiuG2P language code such as eng-us, eng-uk, ice or ger."
    )]
    InvalidLanguage(String),

    /// A word that is empty or only whitespace.
    #[error("Nothing to pronounce: the word is empty.")]
    EmptyWord,

    /// Underlying seq2seq error.
    #[error(transparent)]
    Seq2Seq(#[from] Seq2SeqError),
}

/// Result type for pronunciation operations.
pub type PronouncerResult<T> = Result<T, PronouncerError>;
