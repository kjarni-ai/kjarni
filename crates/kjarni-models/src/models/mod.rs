// Decoder models build for wasm; the CPU decoder path and its pipeline are
// available on every target. The encoder-decoder models (Whisper, T5, BART and
// Marian) build for wasm, on the CPU and, with wasm-gpu, the GPU. Nemotron
// diarization builds for wasm, its transformer on WebGPU with `wasm-gpu`.
pub mod llama;
// GPT-2 keeps GPU types in its struct fields rather than behind the trait, so it
// needs more than cfg attributes to build for wasm. It is also not a chat model, so
// it earns nothing in a browser. Left native-only.
pub mod bart;
pub mod basic_pitch;
pub mod beat_this;
pub mod ecapa;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpt2;
pub mod kokoro;
#[cfg(not(target_arch = "wasm32"))]
pub mod kyutai_stt;
pub mod mistral;
// GPT-2 underneath, which is native-only.
#[cfg(not(target_arch = "wasm32"))]
pub mod music_transformer;
pub mod nemotron_diarization;
pub mod note_onsets;
#[cfg(not(target_arch = "wasm32"))]
pub mod parakeet;
pub mod phi;
pub mod qwen;
pub mod qwen3_5;
#[cfg(not(target_arch = "wasm32"))]
pub mod qwen3_asr;
pub mod silero_vad;
#[cfg(not(target_arch = "wasm32"))]
pub mod stem_fission;
pub mod t5;
#[cfg(test)]
pub(crate) mod tiny_fixture;
pub mod whisper;

pub mod clip;
pub mod cross_encoder;
pub mod sentence_encoder;
pub mod sequence_classifier;
pub mod token_classifier;
