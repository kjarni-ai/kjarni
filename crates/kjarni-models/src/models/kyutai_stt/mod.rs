//! Kyutai's streaming speech to text: Mimi encodes 24 kHz audio to one frame
//! every 80 ms, and a causal transformer writes text a fixed delay behind it.
//! Runs Kyutai's own models, such as `stt-1b-en_fr`, whose language model
//! reads Mimi's codes, and models that read Mimi's continuous latent, such as
//! Miðeind's `kyutai-stt-1b-is-en` (Icelandic speech to English text).

pub mod config;
pub mod gpu;
pub mod lm;
pub mod mimi;
pub mod model;
pub mod stream;

pub use config::{KyutaiConfig, KyutaiFiles};
pub use model::{KyutaiModel, KyutaiOptions, KyutaiStream, KyutaiStt, KyutaiWord};
