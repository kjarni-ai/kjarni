// Decoder models build for wasm; the CPU decoder path and its pipeline are
// available on every target. Of the encoder-decoder models, Whisper and T5
// build for wasm, on the CPU (T5 for byt5-g2p in the browser); BART does not
// yet. Nemotron diarization builds for wasm, its transformer on WebGPU with
// `wasm-gpu`.
pub mod llama;
// GPT-2 keeps GPU types in its struct fields rather than behind the trait, so it
// needs more than cfg attributes to build for wasm. It is also not a chat model, so
// it earns nothing in a browser. Left native-only.
#[cfg(not(target_arch = "wasm32"))]
pub mod bart;
pub mod basic_pitch;
pub mod ecapa;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpt2;
pub mod kokoro;
#[cfg(not(target_arch = "wasm32"))]
pub mod kyutai_stt;
pub mod mistral;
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
pub mod t5;
#[cfg(test)]
pub(crate) mod tiny_fixture;
pub mod whisper;

#[cfg(not(target_arch = "wasm32"))]
pub mod clip;
pub mod cross_encoder;
pub mod sentence_encoder;
pub mod sequence_classifier;
pub mod token_classifier;
