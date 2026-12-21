//! Does Kjarni generate what PyTorch generates, given the same configuration?
//!
//! Three details each make the comparison silently compare two different
//! computations:
//!
//!   1. Qwen ships bf16 weights. Loading with `target_dtype: None` means "detect
//!      from file", so the engine runs bf16 unless torch is too.
//!   2. `generation_config.json` sets `repetition_penalty: 1.1`, and transformers
//!      applies it even under `do_sample=False`, because a repetition penalty is
//!      a logits processor rather than a sampling setting. Kjarni defaults to 1.0.
//!   3. Even matched to bf16 the two still differ, and correctly so: Kjarni keeps
//!      bf16 weights with f32 activations, while torch's bfloat16 mode makes the
//!      activations bf16 as well. Kjarni is the more precise of the two, and exact
//!      token parity between them is unreachable by construction.
//!
//! So parity is only meaningful with both pinned to f32 and a neutral penalty,
//! which is what this asserts.
//!
//! The reference comes from `bench/qwen_f32_parity.py`. Regenerate it if the
//! prompt or token budget changes here.
//!
//!     cargo test --release -p kjarni-models --test qwen_f32_parity -- --nocapture

#[path = "../../../tests/support/registry.rs"]
mod registry;

use kjarni_transformers::models::ModelType;

use kjarni_models::models::qwen::QwenModel;
use kjarni_transformers::WgpuContext;
use kjarni_transformers::common::{DecodingStrategy, GenerationConfig};
use kjarni_transformers::decoder::generator::DecoderGenerator;
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::pipeline::DecoderLoader;
use kjarni_transformers::tensor::DType;
use kjarni_transformers::traits::Device;

const PROMPT: &str = "The capital of Iceland is";
const MAX_NEW_TOKENS: usize = 16;

/// The text PyTorch produces for the same prompt, f32, penalty 1.0.
fn torch_reference() -> String {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/torch_f32_parity.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} is committed: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    v["text"].as_str().unwrap().to_string()
}

#[tokio::test]
#[ignore = "downloads qwen2.5-0.5b-instruct"]
async fn qwen_f32_matches_pytorch() {
    matches_pytorch_on(Device::Cpu).await;
}

/// Attention on the GPU reads the KV cache in place and writes into it directly, a
/// different route from the CPU's: this is what holds it to the same tokens.
#[tokio::test]
#[ignore = "GPU required"]
async fn qwen_f32_matches_pytorch_on_gpu() {
    matches_pytorch_on(Device::Wgpu).await;
}

async fn matches_pytorch_on(device: Device) {
    let dir = registry::ensure(ModelType::Qwen2_5_0_5B_Instruct);
    let reference = torch_reference();

    // f32 explicitly. `None` would mean "detect from file", which is bf16 here.
    let cfg = ModelLoadConfig {
        target_dtype: Some(DType::F32),
        ..Default::default()
    };
    let context = if device == Device::Wgpu {
        Some(WgpuContext::new().await.expect("gpu context"))
    } else {
        None
    };
    let model: QwenModel =
        DecoderLoader::load_from_pretrained(&dir, device, context, Some(cfg), None)
            .expect("load qwen as f32");

    let generator = DecoderGenerator::new(std::sync::Arc::new(model)).expect("generator");
    let gen_cfg = GenerationConfig {
        max_new_tokens: Some(MAX_NEW_TOKENS),
        repetition_penalty: 1.0,
        // Explicitly greedy. `GenerationConfig::default()` is
        // `Sample { temperature: 0.7 }`, so leaving this out does not compare
        // against PyTorch's greedy run at all: it samples, and three runs of this
        // test gave three different completions before the strategy was pinned.
        strategy: DecodingStrategy::Greedy,
        ..Default::default()
    };

    let got = generator
        .generate(PROMPT, &gen_cfg, None)
        .await
        .expect("generate");

    eprintln!("\n  prompt: {PROMPT:?}");
    eprintln!("  torch : {:?}", reference.trim());
    eprintln!("  kjarni: {:?}", got.trim());

    // Compare on the shorter of the two: the reference is a fixed 16 tokens, and
    // Kjarni may stop earlier at an EOS.
    let (a, b) = (reference.trim(), got.trim());
    let n = a.len().min(b.len());
    if a[..n] == b[..n] {
        eprintln!("  match over {n} characters\n");
    } else {
        let diverge = a[..n]
            .char_indices()
            .zip(b[..n].chars())
            .find(|((_, x), y)| x != y)
            .map(|((i, _), _)| i)
            .unwrap_or(n);
        eprintln!("  diverges at character {diverge}\n");
        panic!("f32 greedy output must match PyTorch exactly.\n  torch : {a:?}\n  kjarni: {b:?}");
    }
}
