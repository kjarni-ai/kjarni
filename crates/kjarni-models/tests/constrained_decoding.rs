//! Constrained decoding on a real model: the output must match the schema or
//! grammar asked for, whatever the model would have written on its own.

use kjarni_models::models::qwen::QwenModel;
use kjarni_transformers::common::stream::TokenType;
use kjarni_transformers::common::{DecodingStrategy, GenerationConfig, SamplingParams};
use kjarni_transformers::constraint::OutputConstraint;
use kjarni_transformers::decoder::backend::AnyDecoderBackend;
use kjarni_transformers::decoder::generator::run_generation_loop;
use kjarni_transformers::models::registry::ModelType;
use kjarni_transformers::{Device, LanguageModel};
use serde_json::{Value, json};
use std::sync::Arc;

async fn load() -> Arc<QwenModel> {
    Arc::new(
        QwenModel::from_registry(
            ModelType::Qwen2_5_0_5B_Instruct,
            None,
            Device::Cpu,
            None,
            None,
        )
        .await
        .expect("load qwen2.5-0.5b"),
    )
}

fn chat_prompt(user: &str) -> String {
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )
}

async fn generate(
    model: Arc<QwenModel>,
    prompt: &str,
    strategy: DecodingStrategy,
    constraint: Option<OutputConstraint>,
    seed: u64,
) -> String {
    let tokens: Vec<u32> = model
        .tokenizer()
        .encode(prompt, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let cfg = GenerationConfig {
        max_new_tokens: Some(80),
        strategy,
        constraint,
        seed: Some(seed),
        ..Default::default()
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let m: Arc<dyn kjarni_transformers::decoder::traits::DecoderLanguageModel + Send + Sync> =
        model.clone();
    let run = run_generation_loop(m, AnyDecoderBackend::cpu(), tokens, cfg, tx, None);
    let collect = async {
        let mut out = String::new();
        while let Some(t) = rx.recv().await {
            let t = t.expect("token");
            if t.token_type != TokenType::Prompt {
                out.push_str(&t.text);
            }
        }
        out
    };
    let (res, text) = tokio::join!(run, collect);
    res.expect("generation");
    text
}

fn city_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string", "enum": ["France", "Germany", "Spain"]},
            "population_millions": {"type": "number"}
        },
        "required": ["city", "country", "population_millions"],
        "additionalProperties": false
    })
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn greedy_output_follows_the_schema() {
    let model = load().await;
    let prompt = chat_prompt("Tell me about the capital of France in one sentence.");

    // On its own the model answers in prose, so the schema is what makes it JSON.
    let free = generate(model.clone(), &prompt, DecodingStrategy::Greedy, None, 0).await;
    assert!(
        serde_json::from_str::<Value>(&free).is_err(),
        "unconstrained: {free}"
    );

    let out = generate(
        model,
        &prompt,
        DecodingStrategy::Greedy,
        Some(OutputConstraint::JsonSchema(city_schema())),
        0,
    )
    .await;
    let value: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
    assert_eq!(value["country"], "France", "{out}");
    assert!(value["city"].is_string(), "{out}");
    assert!(value["population_millions"].is_number(), "{out}");
    assert_eq!(value.as_object().unwrap().len(), 3, "{out}");
    // Written with Python json.dumps spacing.
    assert!(out.starts_with("{\"city\": \""), "{out}");
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn sampled_outputs_follow_the_schema() {
    let model = load().await;
    let prompt = chat_prompt("Describe any European capital.");
    // Hot sampling wanders, and every output must still parse. The bounds on
    // the string and the number make the schema finish within the token
    // budget; without them a sampled string, or a number's decimals, can run on
    // past the budget and stop unclosed. JSON Schema can't cap a number's
    // digits, but an integer with a range is a bounded pattern.
    let hot = DecodingStrategy::Sample(SamplingParams {
        temperature: 1.5,
        top_k: None,
        top_p: None,
        min_p: None,
    });
    let mut schema = city_schema();
    schema["properties"]["city"]["maxLength"] = json!(20);
    schema["properties"]["population_millions"] =
        json!({"type": "integer", "minimum": 0, "maximum": 100});
    for seed in 0..5 {
        let out = generate(
            model.clone(),
            &prompt,
            hot.clone(),
            Some(OutputConstraint::JsonSchema(schema.clone())),
            seed,
        )
        .await;
        let value: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
        assert!(
            ["France", "Germany", "Spain"].contains(&value["country"].as_str().unwrap()),
            "{out}"
        );
        assert!(
            value["city"].as_str().unwrap().chars().count() <= 20,
            "{out}"
        );
        assert!(
            value["population_millions"]
                .as_u64()
                .is_some_and(|n| n <= 100),
            "{out}"
        );
    }
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn any_json_object() {
    let model = load().await;
    let prompt = chat_prompt("Give me a color and its hex code.");
    let out = generate(
        model,
        &prompt,
        DecodingStrategy::Greedy,
        Some(OutputConstraint::JsonObject),
        0,
    )
    .await;
    let value: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"));
    assert!(value.is_object(), "{out}");
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn lark_grammar_limits_the_answer() {
    let model = load().await;
    let prompt = chat_prompt("Is Paris the capital of France? Answer yes or no.");
    let out = generate(
        model,
        &prompt,
        DecodingStrategy::Greedy,
        Some(OutputConstraint::Lark(r#"start: "Yes" | "No""#.into())),
        0,
    )
    .await;
    assert_eq!(out, "Yes");
}
