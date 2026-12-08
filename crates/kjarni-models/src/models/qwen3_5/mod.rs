//! Qwen 3.5: a hybrid decoder of gated attention and Gated DeltaNet layers.

pub mod cache;
pub mod config;
pub mod cpu_decoder;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub mod gpu_decoder;
pub mod layers;
pub mod model;
pub mod mtp;
#[cfg(test)]
mod tests;
// Reuses CLIP's image resize, which the browser build leaves out.
#[cfg(not(target_arch = "wasm32"))]
pub mod vision;

pub use config::Qwen3_5Config;
pub use model::Qwen3_5Model;
#[cfg(not(target_arch = "wasm32"))]
pub use vision::{ImagePatches, ImageProcessorConfig, Qwen3_5Vision};
