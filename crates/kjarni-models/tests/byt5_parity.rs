//! Greedy CPU outputs from transformers on the same checkpoints.
//! G2P uses the model registry; the other two checkpoints are pinned downloads.

#[path = "../../../tests/support/golden.rs"]
mod golden;

use kjarni_models::models::t5::model::T5Model;
use kjarni_transformers::common::{DecodingStrategy, HFGenerationConfig};
use kjarni_transformers::encoder_decoder::{EncoderDecoderGenerator, EncoderDecoderLanguageModel};
use kjarni_transformers::pipeline::Seq2SeqLoader;
use kjarni_transformers::traits::Device;
use kjarni_transformers::{ModelType, WgpuContext};

/// A pinned checkpoint, downloaded once.
fn load_checkpoint(repo: &str, revision: &str, files: &[&str]) -> T5Model {
    let dir = golden::model(repo, revision, files);
    Seq2SeqLoader::load_from_pretrained(
        &dir,
        Device::Cpu,
        None,
        None,
        HFGenerationConfig::load_or_default(&dir),
    )
    .unwrap()
}

async fn check(model: T5Model, cases: &[(&str, &str)]) {
    assert_eq!(
        model.encode_input("hé\n</s>").unwrap(),
        [107, 198, 172, 13, 1]
    );
    assert_eq!(model.decode_output(&[258, 242, 194, 192, 1]).unwrap(), "�");
    let mut config = model.get_generation_config_for_input(cases[0].0);
    config.strategy = DecodingStrategy::Greedy;
    config.max_length = 28;
    config.no_repeat_ngram_size = 0;
    let generator = EncoderDecoderGenerator::new(Box::new(model)).unwrap();
    for &(prompt, expected) in cases {
        let output = generator.generate(prompt, Some(&config)).await.unwrap();
        assert_eq!(output, expected, "{prompt}");
    }
}

#[tokio::test]
#[ignore = "downloads ufal/byt5-small-multilexnorm2021-en"]
async fn normalize_english() {
    let model = load_checkpoint(
        "ufal/byt5-small-multilexnorm2021-en",
        "b8f5714c7ba4e3aae248d7e8e7bdfabcd42b1742",
        &[
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    );
    check(
        model,
        &[
            ("I<extra_id_124>luv<extra_id_123>this !", "love"),
            ("<extra_id_124>u<extra_id_123>are here", "you"),
        ],
    )
    .await;
}

#[tokio::test]
#[ignore = "downloads google/byt5-small"]
async fn fill_spans() {
    let model = load_checkpoint(
        "google/byt5-small",
        "68377bdc18a2ffec8a0533fef03b1c513a4dd49d",
        &[
            "config.json",
            "generation_config.json",
            "pytorch_model.bin",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    );
    check(
        model,
        &[
            (
                "The capital of France is <extra_id_0>.",
                " France is the capital of ",
            ),
            ("Hello, <extra_id_0>!", "lo, go gelow wallow wallow"),
        ],
    )
    .await;
}

#[tokio::test]
async fn grapheme_to_phoneme() {
    let model = T5Model::from_registry(ModelType::ByT5G2p, None, Device::Cpu, None, None)
        .await
        .unwrap();
    check(model, &[("<eng-us>: barbecued", "ˈbɑɹbɪkˌjud")]).await;
}

/// ByT5's heads are narrower than the model (6 of 64 against 1472), which the
/// GPU attention takes from the config.
#[tokio::test]
#[ignore = "GPU required"]
async fn grapheme_to_phoneme_on_the_gpu() {
    let context = WgpuContext::new().await.unwrap();
    let model = T5Model::from_registry(ModelType::ByT5G2p, None, Device::Wgpu, Some(context), None)
        .await
        .unwrap();
    check(model, &[("<eng-us>: barbecued", "ˈbɑɹbɪkˌjud")]).await;
}
