pub mod cpu_decoder;
pub mod cpu_encoder;
pub mod decoder_cross_attn;
pub mod decoder_cross_attn_layer;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub mod gpu_decoder;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub mod gpu_encoder;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
mod gpu_parts;
pub use crate::cpu::relative_position_bias;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub use gpu_encoder::Seq2SeqGPUEncoder;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
pub use gpu_decoder::Seq2SeqGPUDecoder;

pub use cpu_decoder::{DecoderOutput, Seq2SeqCPUDecoder};

pub use cpu_encoder::{EncoderOutput, Seq2SeqCPUEncoder};

pub use decoder_cross_attn::DecoderCrossAttention;

pub use decoder_cross_attn_layer::CrossDecoderLayer;
