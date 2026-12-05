//! Greedy CPU outputs from transformers on the same checkpoints.
//! G2P uses the model registry. Provide the other two checkpoints by path.

use std::path::PathBuf;

use kjarni_models::models::t5::model::T5Model;
use kjarni_transformers::common::{DecodingStrategy, HFGenerationConfig};
use kjarni_transformers::encoder_decoder::{EncoderDecoderGenerator, EncoderDecoderLanguageModel};
use kjarni_transformers::pipeline::Seq2SeqLoader;
use kjarni_transformers::traits::Device;
use kjarni_transformers::{ModelType, models::get_default_cache_dir};

/// The checkpoint from `var`, or else from the Hugging Face cache. Neither
/// present: prints a `skipping:` line, which `test-everything.sh` lists in its
/// summary, and returns `None`.
fn load_checkpoint(var: &str, repo: &str) -> Option<T5Model> {
    let dir = std::env::var_os(var)
        .map(PathBuf::from)
        .or_else(|| hf_cached(repo));
    let Some(dir) = dir else {
        eprintln!(
            "skipping: {repo} is not in the Hugging Face cache; \
             download it or set {var} to its directory"
        );
        return None;
    };
    let model = Seq2SeqLoader::load_from_pretrained(
        &dir,
        Device::Cpu,
        None,
        None,
        HFGenerationConfig::load_or_default(&dir),
    )
    .unwrap();
    Some(model)
}

/// A snapshot of `repo` in the Hugging Face cache that holds weights.
fn hf_cached(repo: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface"))
    })?;
    let snapshots = home
        .join("hub")
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|d| {
            ["model.safetensors", "pytorch_model.bin"]
                .iter()
                .any(|w| d.join(w).exists())
        })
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
#[ignore = "requires ufal/byt5-small-multilexnorm2021-en"]
async fn normalize_english() {
    let Some(model) = load_checkpoint(
        "BYT5_MULTILEXNORM_DIR",
        "ufal/byt5-small-multilexnorm2021-en",
    ) else {
        return;
    };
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
#[ignore = "requires google/byt5-small"]
async fn fill_spans() {
    let Some(model) = load_checkpoint("BYT5_SMALL_DIR", "google/byt5-small") else {
        return;
    };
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

    let dir = ModelType::ByT5G2p.cache_dir(&get_default_cache_dir());
    let result = Seq2SeqLoader::load_from_pretrained::<T5Model>(
        &dir,
        Device::Wgpu,
        None,
        None,
        HFGenerationConfig::load_or_default(&dir),
    );
    let err = result.err().expect("non-square T5 on the GPU must fail");
    assert!(
        err.to_string().contains("non-square attention") && err.to_string().contains("CPU only")
    );
}

#[tokio::test]
async fn registry_g2p_rejects_gpu_without_a_checkpoint() {
    let cache = tempfile::tempdir().unwrap();
    let result = T5Model::from_registry(
        ModelType::ByT5G2p,
        Some(cache.path().into()),
        Device::Wgpu,
        None,
        None,
    )
    .await;
    let err = result.err().expect("registry ByT5 on the GPU must fail");
    assert!(
        err.to_string().contains("non-square attention") && err.to_string().contains("CPU only")
    );
    assert!(cache.path().read_dir().unwrap().next().is_none());
}
