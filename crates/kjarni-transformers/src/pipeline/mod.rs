//! High-level inference pipelines for transformer models.

// The encoder path is available everywhere, including wasm32. The decoder and
// encoder-decoder pipelines are not yet: they are wired to the GPU backend, which
// has no wasm build. Splitting the module this way is what lets a browser build
// use the real engine for embeddings, classification and reranking instead of a
// parallel implementation.
mod cpu_factory;
mod encoder;

mod audio;
mod decoder;
mod encoder_decoder;
mod encoder_decoder_builder;
mod encoder_decoder_loader;
mod seq2seq_cpu_factory;

pub use cpu_factory::CpuLayerFactory;

#[cfg(not(target_arch = "wasm32"))]
pub use decoder::load_build;
pub use decoder::{
    DecoderLoader, DecoderModelFactory, DecoderPipeline, DecoderPipelineBuilder,
    DecoderPipelineConfig,
};
pub use encoder_decoder::{EncoderDecoderPipeline, EncoderDecoderPipelineConfig};
pub use encoder_decoder_builder::EncoderDecoderPipelineBuilder;
pub use encoder_decoder_loader::{EncoderDecoderModelFactory, Seq2SeqLoader};
pub use seq2seq_cpu_factory::Seq2SeqFactory;

pub use encoder::{
    EncoderLoader, EncoderModelFactory, EncoderPipeline, EncoderPipelineBuilder,
    EncoderPipelineConfig,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
