//! Text to speech with Kokoro-82M.
//!
//! English text becomes the phonemes Kokoro was trained on, with misaki's
//! dictionaries, spaCy's tagger for heteronyms ("close", "lead", "bass")
//! and byt5-g2p for words they lack, and Kokoro speaks them at
//! 24 kHz in one of its voices: `af_heart` and the other `a…` voices in
//! American English, the `b…` voices in British. Spanish text, for the `e…`
//! voices (`ef_dora`, `em_alex`, `em_santa`), Brazilian Portuguese, for the
//! `p…` voices (`pf_dora`, `pm_alex`, `pm_santa`), Italian, for the `i…`
//! voices (`if_sara`, `im_nicola`), French, for the `ff_siwis` voice, and
//! Hindi, for the `h…` voices (`hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`),
//! are read by Kjarni's own rules, which need no dictionaries.
//!
//! # Quick Start
//!
//! ```ignore
//! use kjarni::speaker::{self, Speaker};
//!
//! // One-liner
//! speaker::speak("Hello from Kjarni.").await?.write_wav("hello.wav")?;
//!
//! // Reusable instance
//! let speaker = Speaker::builder("kokoro-82m").voice("bm_george").build().await?;
//! let speech = speaker.speak("The train leaves at 6:45.")?;
//! for piece in speaker.stream("A long text, spoken as it is made.")? {
//!     play(&piece?.samples);
//! }
//! ```

mod builder;
mod captions;
mod model;
mod text;
mod types;

pub use builder::SpeakerBuilder;
pub use captions::{
    CAPTION_VOICES, CaptionOptions, CaptionTrack, Cue, SpokenCue, assign_voices, parse_captions,
    spoken_text,
};
pub use model::{Speaker, SpeechStream};
pub use text::MAX_PHONEMES;
pub use types::{
    AudioFormat, Fit, FitOptions, FittedSpeech, SpeakOptions, SpeakerError, SpeakerResult, Speech,
    SpokenWord, TimedSpeech,
};

/// The model a Speaker loads when none is named.
pub const DEFAULT_MODEL: &str = "kokoro-82m";

/// The voice a Speaker speaks in when none is named: Kokoro's best rated.
pub const DEFAULT_VOICE: &str = "af_heart";

/// `text` spoken with the default model and voice.
pub async fn speak(text: &str) -> SpeakerResult<Speech> {
    Speaker::new(DEFAULT_MODEL).await?.speak(text)
}

#[cfg(test)]
mod tests;
