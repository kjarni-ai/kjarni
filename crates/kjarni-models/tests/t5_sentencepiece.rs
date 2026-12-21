//! flan-t5-base loaded from its `spiece.model`, without tokenizer.json, gives
//! what transformers 4.57 gives for the same folder, pinned to one revision.
//!
//!     cargo test --release -p kjarni-models --test t5_sentencepiece -- --ignored

#[path = "../../../tests/support/golden.rs"]
mod golden;

use std::path::{Path, PathBuf};

use kjarni_models::models::t5::model::T5Model;
use kjarni_transformers::common::{DecodingStrategy, HFGenerationConfig};
use kjarni_transformers::encoder_decoder::{EncoderDecoderGenerator, EncoderDecoderLanguageModel};
use kjarni_transformers::pipeline::Seq2SeqLoader;
use kjarni_transformers::traits::Device;

/// flan-t5-base, pinned, with tokenizer.json left out unless `with_json`.
fn flan_t5(with_json: bool) -> PathBuf {
    let mut files = vec![
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer_config.json",
    ];
    if with_json {
        files.push("tokenizer.json");
    }
    golden::model(
        "google/flan-t5-base",
        "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
        &files,
    )
}

async fn greedy(dir: &Path, prompts: &[&str]) -> Vec<String> {
    let model: T5Model = Seq2SeqLoader::load_from_pretrained(
        dir,
        Device::Cpu,
        None,
        None,
        HFGenerationConfig::load_or_default(dir),
    )
    .unwrap();
    let mut config = model.get_generation_config_for_input(prompts[0]);
    config.strategy = DecodingStrategy::Greedy;
    config.max_new_tokens = Some(40);
    let generator = EncoderDecoderGenerator::new(Box::new(model)).unwrap();
    let mut out = Vec::new();
    for p in prompts {
        out.push(generator.generate(p, Some(&config)).await.unwrap());
    }
    out
}

#[tokio::test]
#[ignore = "downloads flan-t5-base"]
async fn flan_t5_from_spiece_model_generates_what_transformers_does() {
    let dir = flan_t5(false);
    // transformers: T5ForConditionalGeneration.generate(num_beams=1,
    // do_sample=False, max_new_tokens=40) with AutoTokenizer on the same folder.
    let cases = [
        (
            "translate English to German: How old are you?",
            "Wie old sind Sie?",
        ),
        (
            "summarize: Þórður Jónsson moved to Reykjavík in 2019.  He   now works   at the hospital.",
            "órur Jónsson has moved to Reykjavk.",
        ),
        (
            "Answer the question: what is the capital of France?",
            "Paris",
        ),
        // Here transformers' ids differ from the published tokenizer.json's.
        (
            "translate English to French: The <extra_id_0> is red.",
            "Le roi est rouge.",
        ),
    ];
    let prompts: Vec<&str> = cases.iter().map(|(p, _)| *p).collect();
    let got = greedy(&dir, &prompts).await;
    for ((prompt, want), got) in cases.iter().zip(&got) {
        assert_eq!(got.trim(), *want, "{prompt}");
    }

    // On the prompts where both tokenizers agree, so do the generations.
    let with_json = flan_t5(true);
    let published = greedy(&with_json, &prompts[..3]).await;
    assert_eq!(published, got[..3]);
}
