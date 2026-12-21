//! Real model files the unit tests read, pinned to one revision and downloaded
//! once through [`golden`]. A failed download fails the test.

#[path = "../../../tests/support/golden.rs"]
pub mod golden;

use std::path::PathBuf;

/// Llama 3.2 3B Instruct in Q4_K_M: Q4_K, Q6_K and f32 tensors in one file.
pub fn llama32_3b_q4km() -> PathBuf {
    golden::file(
        "kjarni-ai/Llama-3.2-3B-Instruct",
        "11b829ff34ea3c8b5f6c6ab7fff8976bcdb26e1b",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    )
}

/// Phi-3.5-mini, whose attention keeps Q, K and V in one fused tensor.
pub fn phi35_mini() -> PathBuf {
    golden::model(
        "microsoft/Phi-3.5-mini-instruct",
        "2fe192450127e6a83f7441aef6e3ca586c338b77",
        &[
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
        ],
    )
}

/// distilbart-cnn-12-6, as the registry ships it.
pub fn distilbart_cnn() -> PathBuf {
    golden::model(
        "olafuraron/distilbart-cnn-12-6",
        "d563546ad1b16d82314874d19427fc717538fed8",
        &["config.json", "model.safetensors", "tokenizer.json"],
    )
}

/// Llama 3.2 1B Instruct as safetensors, from the same repo as its GGUF.
pub fn llama32_1b() -> PathBuf {
    golden::model(
        "kjarni-ai/Llama-3.2-1B-Instruct",
        "eb8fecc288f73f88230a4b64ded07847404ccec6",
        &["config.json", "model.safetensors", "tokenizer.json"],
    )
}

/// Llama 3.2 1B Instruct in Q4_K_M.
pub fn llama32_1b_q4km() -> PathBuf {
    golden::file(
        "kjarni-ai/Llama-3.2-1B-Instruct",
        "eb8fecc288f73f88230a4b64ded07847404ccec6",
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    )
}
