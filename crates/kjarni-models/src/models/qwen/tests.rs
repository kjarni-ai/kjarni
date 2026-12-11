//! Qwen2 against transformers, on the tiny checkpoint in `testdata`.
use std::path::PathBuf;

use kjarni_transformers::Device;

use super::QwenModel;
use crate::models::tiny_fixture::assert_matches_transformers;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/models/qwen/testdata")
}

#[test]
fn tiny_logits_and_greedy_decoding_match_transformers() {
    let model = QwenModel::from_pretrained(&dir(), Device::Cpu, None, None, None).unwrap();
    assert_matches_transformers(&model, &dir(), 1e-4);
}

#[tokio::test]
#[ignore = "GPU required"]
async fn tiny_logits_and_greedy_decoding_match_transformers_on_the_gpu() {
    let ctx = kjarni_transformers::WgpuContext::new().await.unwrap();
    let model = QwenModel::from_pretrained(&dir(), Device::Wgpu, Some(ctx), None, None).unwrap();
    crate::models::tiny_fixture::assert_matches_transformers_on_gpu(&model, &dir(), 1e-4).await;
}

/// Sampling with a seed repeats: one seed gives the same tokens on every run,
/// through the plain loop and through prompt-lookup speculation, and another
/// seed gives different ones.
#[tokio::test]
async fn a_seed_makes_sampled_output_repeat() {
    use futures::TryStreamExt;
    use kjarni_transformers::common::{
        DecodingStrategy, GenerationConfig, SamplingParams, SpeculationParams, TokenType,
    };
    use kjarni_transformers::decoder::prelude::DecoderGenerator;
    use std::sync::Arc;

    let model = QwenModel::from_pretrained(&dir(), Device::Cpu, None, None, None).unwrap();
    let generator = DecoderGenerator::new(Arc::new(model)).unwrap();
    // Repeats itself, so prompt lookup has something to propose.
    let prompt: Vec<u32> = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20].to_vec();

    let run = |seed: u64, lookup: bool| {
        let config = GenerationConfig {
            max_new_tokens: Some(24),
            max_length: 512,
            add_bos_token: false,
            strategy: DecodingStrategy::Sample(SamplingParams {
                temperature: 1.5,
                top_k: None,
                top_p: None,
                min_p: None,
            }),
            speculation: lookup.then(|| SpeculationParams {
                num_tokens: 4,
                prompt_lookup: Some(2),
                ..Default::default()
            }),
            seed: Some(seed),
            ..Default::default()
        };
        let generator = &generator;
        let prompt = prompt.clone();
        async move {
            let stream = generator
                .generate_stream_from_tokens(prompt, &config, None)
                .await
                .unwrap();
            let tokens: Vec<_> = stream.try_collect().await.unwrap();
            tokens
                .into_iter()
                .filter(|t| t.token_type == TokenType::Generated)
                .map(|t| t.id)
                .collect::<Vec<u32>>()
        }
    };

    for lookup in [false, true] {
        let first = run(7, lookup).await;
        assert!(first.len() > 4, "too few tokens to compare: {first:?}");
        assert_eq!(first, run(7, lookup).await, "seed 7, lookup {lookup}");
        assert_ne!(
            first,
            run(8, lookup).await,
            "seeds 7 and 8, lookup {lookup}"
        );
    }
}
