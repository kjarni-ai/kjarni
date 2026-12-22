//! Validation helpers for transcription inputs and configuration.

use std::path::Path;

use super::types::{TranscriberError, TranscriberResult};

use kjarni_transformers::audio::AUDIO_EXTENSIONS as SUPPORTED_EXTENSIONS;

/// Validate that a path points to a readable audio file with a supported format.
pub fn validate_audio_path(path: &Path) -> TranscriberResult<()> {
    if !path.exists() {
        return Err(TranscriberError::InvalidAudioPath(path.to_path_buf()));
    }

    if !path.is_file() {
        return Err(TranscriberError::InvalidAudioPath(path.to_path_buf()));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    if !SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        return Err(TranscriberError::UnsupportedFormat(ext));
    }

    Ok(())
}

/// A speaker limit needs speakers, and at least one of them.
pub fn validate_speakers(speakers: bool, max_speakers: Option<usize>) -> TranscriberResult<()> {
    match max_speakers {
        Some(0) => Err(TranscriberError::InvalidConfig(
            "max_speakers must be at least 1".into(),
        )),
        Some(_) if !speakers => Err(TranscriberError::InvalidConfig(
            "max_speakers needs speakers turned on".into(),
        )),
        _ => Ok(()),
    }
}

/// `num_speakers` is at least 1, has speakers on, and is not given with
/// `max_speakers`.
pub fn validate_num_speakers(
    speakers: bool,
    max_speakers: Option<usize>,
    num_speakers: Option<usize>,
) -> TranscriberResult<()> {
    match num_speakers {
        Some(0) => Err(TranscriberError::InvalidConfig(
            "num_speakers must be at least 1".into(),
        )),
        Some(_) if !speakers => Err(TranscriberError::InvalidConfig(
            "num_speakers needs speakers turned on".into(),
        )),
        Some(_) if max_speakers.is_some() => Err(TranscriberError::InvalidConfig(
            "give num_speakers or max_speakers, not both".into(),
        )),
        _ => Ok(()),
    }
}

/// Every known voice has a name and a 192-number embedding.
pub fn validate_known_voices(voices: &[super::KnownVoice]) -> TranscriberResult<()> {
    for v in voices {
        if v.name.trim().is_empty() {
            return Err(TranscriberError::InvalidConfig(
                "a known voice needs a name".into(),
            ));
        }
        let dim = kjarni_models::models::ecapa::EMBEDDING_DIM;
        if v.embedding.len() != dim || v.embedding.iter().any(|x| !x.is_finite()) {
            return Err(TranscriberError::InvalidConfig(format!(
                "the known voice {:?} needs {dim} finite numbers, as a transcript's voices have",
                v.name
            )));
        }
    }
    Ok(())
}

/// Sanity-check transcription configuration values.
pub fn validate_config(language: Option<&str>, max_tokens: usize) -> TranscriberResult<()> {
    if let Some(lang) = language {
        if lang.is_empty() {
            return Err(TranscriberError::InvalidConfig(
                "Language code cannot be empty".into(),
            ));
        }
        if lang.len() > 10 {
            return Err(TranscriberError::InvalidConfig(format!(
                "Language code too long: '{}'",
                lang
            )));
        }
    }

    if max_tokens == 0 {
        return Err(TranscriberError::InvalidConfig(
            "max_tokens_per_chunk must be > 0".into(),
        ));
    }

    if max_tokens > 4096 {
        return Err(TranscriberError::InvalidConfig(format!(
            "max_tokens_per_chunk too large: {} (max 4096)",
            max_tokens
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_speaker_limit_needs_speakers_and_one_at_least() {
        assert!(validate_speakers(true, Some(2)).is_ok());
        assert!(validate_speakers(false, None).is_ok());
        assert!(validate_speakers(true, Some(0)).is_err());
        assert!(validate_speakers(false, Some(2)).is_err());
    }

    #[test]
    fn test_validate_missing_path() {
        let result = validate_audio_path(Path::new("/nonexistent/audio.wav"));
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_bad_extension() {
        // Create a temp file with wrong extension (would need fs in real test)
        // For now just test config validation
    }

    #[test]
    fn test_validate_config_ok() {
        assert!(validate_config(Some("en"), 448).is_ok());
        assert!(validate_config(None, 224).is_ok());
    }

    #[test]
    fn test_validate_config_bad_lang() {
        assert!(validate_config(Some(""), 448).is_err());
    }

    #[test]
    fn test_validate_config_bad_tokens() {
        assert!(validate_config(Some("en"), 0).is_err());
        assert!(validate_config(Some("en"), 10_000).is_err());
    }
}
