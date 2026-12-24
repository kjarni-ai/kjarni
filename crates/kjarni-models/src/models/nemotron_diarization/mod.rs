//! Speaker diarization with NVIDIA's Nemotron 3 Diarization (Streaming
//! Sortformer): who speaks when, for up to eight speakers.

pub mod cache;
pub mod config;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
mod gpu;
pub mod model;
pub mod stream;

pub use config::NemotronDiarizationConfig;
pub use model::{FRAME_SECONDS, NemotronDiarizer, SAMPLE_RATE, SpeakerSegment, segments};
pub use stream::{DiarizationStream, StreamSettings};
