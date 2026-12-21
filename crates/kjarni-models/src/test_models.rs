//! Real model files the unit tests read, pinned to one revision and downloaded
//! once through [`golden`]. A failed download fails the test.

#[path = "../../../tests/support/golden.rs"]
pub mod golden;
#[path = "../../../tests/support/registry.rs"]
pub mod registry;

use std::path::PathBuf;

const LLAMA_1B: (&str, &str) = (
    "kjarni-ai/Llama-3.2-1B-Instruct",
    "eb8fecc288f73f88230a4b64ded07847404ccec6",
);
const LLAMA_3B: (&str, &str) = (
    "kjarni-ai/Llama-3.2-3B-Instruct",
    "11b829ff34ea3c8b5f6c6ab7fff8976bcdb26e1b",
);

/// Llama 3.2 1B Instruct as safetensors, from the same repo as its GGUF.
pub fn llama32_1b() -> PathBuf {
    golden::model(
        LLAMA_1B.0,
        LLAMA_1B.1,
        &[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )
}

/// Llama 3.2 1B Instruct in Q4_K_M.
pub fn llama32_1b_q4km() -> PathBuf {
    golden::file(LLAMA_1B.0, LLAMA_1B.1, "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
}

/// Llama 3.2 3B Instruct as safetensors.
pub fn llama32_3b() -> PathBuf {
    golden::model(
        LLAMA_3B.0,
        LLAMA_3B.1,
        &[
            "config.json",
            "generation_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )
}

/// Llama 3.2 3B Instruct in Q4_K_M.
pub fn llama32_3b_q4km() -> PathBuf {
    golden::file(LLAMA_3B.0, LLAMA_3B.1, "Llama-3.2-3B-Instruct-Q4_K_M.gguf")
}

const QWEN3_5_0_8B: (&str, &str) = (
    "Qwen/Qwen3.5-0.8B",
    "2fc06364715b967f1860aea9cf38778875588b17",
);

/// Qwen 3.5 0.8B's own chat template and image processor settings, from
/// Qwen's repo: the registry download carries neither.
pub fn qwen3_5_0_8b_extras() -> PathBuf {
    golden::model(
        QWEN3_5_0_8B.0,
        QWEN3_5_0_8B.1,
        &[
            "chat_template.jinja",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )
}
