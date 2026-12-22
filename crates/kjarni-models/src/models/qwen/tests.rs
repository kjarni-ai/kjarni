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

/// Each prompt's processing is reported: the tokens prefilled, without those
/// a prefix cache already held, and a time.
#[tokio::test]
async fn each_prompt_reports_how_long_it_took() {
    use futures::TryStreamExt;
    use kjarni_transformers::common::GenerationConfig;
    use kjarni_transformers::decoder::generator::PrefillTiming;
    use kjarni_transformers::decoder::prelude::DecoderGenerator;
    use std::sync::{Arc, Mutex};

    let model = QwenModel::from_pretrained(&dir(), Device::Cpu, None, None, None).unwrap();
    let mut generator = DecoderGenerator::new(Arc::new(model)).unwrap();
    generator.enable_prefix_cache(256).unwrap();
    let seen: Arc<Mutex<Vec<PrefillTiming>>> = Arc::default();
    let sink = seen.clone();
    generator.observe_prefill(Arc::new(move |t| sink.lock().unwrap().push(t)));

    let config = GenerationConfig {
        max_new_tokens: Some(3),
        max_length: 256,
        add_bos_token: false,
        ..Default::default()
    };
    let first: Vec<u32> = (10..50).collect();
    // The same 40 tokens and 8 more: the cache holds the first 40.
    let second: Vec<u32> = (10..58).collect();
    for prompt in [first, second] {
        let stream = generator
            .generate_stream_from_tokens(prompt, &config, None)
            .await
            .unwrap();
        let _: Vec<_> = stream.try_collect().await.unwrap();
    }
    let seen = seen.lock().unwrap();
    let tokens: Vec<usize> = seen.iter().map(|t| t.tokens).collect();
    assert_eq!(tokens.len(), 2, "{seen:?}");
    assert_eq!(tokens[0], 40);
    assert!(tokens[1] < 48, "the cached prefix is not counted: {seen:?}");
    assert!(seen.iter().all(|t| t.seconds > 0.0), "{seen:?}");
}
