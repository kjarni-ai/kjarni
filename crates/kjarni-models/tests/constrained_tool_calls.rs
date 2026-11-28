//! Forced tool calls on real models: with the call constrained, the model
//! writes a well-formed call in its template's format, to the tool asked for,
//! with arguments of the right types, even when it would otherwise answer in
//! prose.

use kjarni_models::models::qwen::QwenModel;
use kjarni_models::models::qwen3_5::Qwen3_5Model;
use kjarni_transformers::chat::jinja::JinjaChatTemplate;
use kjarni_transformers::common::stream::TokenType;
use kjarni_transformers::common::{DecodingStrategy, GenerationConfig};
use kjarni_transformers::constraint::OutputConstraint;
use kjarni_transformers::decoder::backend::AnyDecoderBackend;
use kjarni_transformers::decoder::generator::run_generation_loop;
use kjarni_transformers::decoder::traits::DecoderLanguageModel;
use kjarni_transformers::models::registry::ModelType;
use kjarni_transformers::{
    ChatTemplate, Conversation, Device, ParsedReply, RequiredCall, ToolCallFormat, ToolSpec,
    parse_tool_calls, tool_call_constraint,
};
use serde_json::json;
use std::sync::Arc;

type Model = Arc<dyn DecoderLanguageModel + Send + Sync>;

async fn qwen3_5() -> Model {
    Arc::new(
        Qwen3_5Model::from_registry(ModelType::Qwen3_5_0_8B, None, Device::Cpu, None, None)
            .await
            .expect("load qwen3.5-0.8b"),
    )
}

async fn qwen2_5() -> Model {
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

fn tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec::new(
            "get_weather",
            "Weather forecast for a city.",
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city", "days"]
            }),
        ),
        ToolSpec::new(
            "send_email",
            "Send an email.",
            json!({
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "body": {"type": "string"}
                },
                "required": ["to", "body"]
            }),
        ),
    ]
}

/// Qwen 2.5's own chat template, from Qwen/Qwen2.5-0.5B-Instruct's
/// tokenizer_config.json: the one a folder model brings, and the format the
/// built-in ChatML template lacks.
fn qwen2_5_template() -> JinjaChatTemplate {
    let config = json!({"eos_token": "<|im_end|>"});
    JinjaChatTemplate::new(
        include_str!("fixtures/qwen2_5_chat_template.jinja"),
        config.as_object().unwrap(),
    )
    .expect("template")
}

async fn reply(
    model: Model,
    user: &str,
    thinking: bool,
    constraint: Option<OutputConstraint>,
) -> String {
    let template = model.chat_template().expect("chat template");
    reply_with(model.clone(), template, user, thinking, constraint).await
}

async fn reply_with(
    model: Model,
    template: &dyn ChatTemplate,
    user: &str,
    thinking: bool,
    constraint: Option<OutputConstraint>,
) -> String {
    let mut conversation = Conversation::new();
    conversation.set_tools(tools());
    conversation.set_thinking(Some(thinking));
    conversation.push_user(user);
    let prompt = template.try_apply(&conversation).expect("prompt");
    let tokens: Vec<u32> = model
        .tokenizer()
        .encode(prompt.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let cfg = GenerationConfig {
        max_new_tokens: Some(if thinking { 400 } else { 120 }),
        strategy: DecodingStrategy::Greedy,
        constraint,
        ..Default::default()
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(512);
    let run = run_generation_loop(model, AnyDecoderBackend::cpu(), tokens, cfg, tx, None);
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

fn forced(model: &Model, name: &str, thinking: bool) -> OutputConstraint {
    let format = model.chat_template().unwrap().tool_call_format();
    tool_call_constraint(
        &tools(),
        &RequiredCall::Function(name.into()),
        format,
        thinking,
    )
    .unwrap()
}

fn one_call(out: &str) -> ParsedReply {
    let parsed = parse_tool_calls(out, &tools());
    assert_eq!(parsed.tool_calls.len(), 1, "{out}");
    assert!(parsed.malformed.is_empty(), "{out}");
    parsed
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn qwen3_5_writes_the_forced_xml_call() {
    let model = qwen3_5().await;
    assert_eq!(
        model.chat_template().unwrap().tool_call_format(),
        ToolCallFormat::QwenXml
    );
    let question = "Write me a haiku about autumn.";

    // Left alone, it writes the haiku and calls nothing.
    let free = reply(model.clone(), question, false, None).await;
    assert!(
        parse_tool_calls(&free, &tools()).tool_calls.is_empty(),
        "{free}"
    );

    let out = reply(
        model.clone(),
        question,
        false,
        Some(forced(&model, "get_weather", false)),
    )
    .await;
    let call = &one_call(&out).tool_calls[0];
    assert_eq!(call.name, "get_weather", "{out}");
    assert!(call.arguments["city"].is_string(), "{out}");
    let days = call.arguments["days"]
        .as_i64()
        .unwrap_or_else(|| panic!("{out}"));
    assert!((1..=7).contains(&days), "{out}");
    if let Some(unit) = call.arguments.get("unit") {
        assert!(
            ["celsius", "fahrenheit"].contains(&unit.as_str().unwrap()),
            "{out}"
        );
    }
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn qwen3_5_may_think_before_a_required_call() {
    let model = qwen3_5().await;
    let format = model.chat_template().unwrap().tool_call_format();
    let constraint = tool_call_constraint(&tools(), &RequiredCall::Any, format, true).unwrap();
    let out = reply(
        model,
        "Email bob@example.com that the meeting moved to 3pm.",
        true,
        Some(constraint),
    )
    .await;
    let (thought, calls) = out
        .split_once("</think>")
        .unwrap_or_else(|| panic!("{out}"));
    assert!(!thought.trim().is_empty(), "{out}");
    let parsed = parse_tool_calls(calls, &tools());
    assert!(
        !parsed.tool_calls.is_empty() && parsed.malformed.is_empty(),
        "{out}"
    );
    assert_eq!(parsed.tool_calls[0].name, "send_email", "{out}");
    assert_eq!(
        parsed.tool_calls[0].arguments["to"], "bob@example.com",
        "{out}"
    );
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn qwen2_5_writes_the_forced_json_call() {
    let model = qwen2_5().await;
    let template = qwen2_5_template();
    assert!(template.supports_tools());
    assert_eq!(template.tool_call_format(), ToolCallFormat::JsonBlock);
    let constraint = tool_call_constraint(
        &tools(),
        &RequiredCall::Function("send_email".into()),
        ToolCallFormat::JsonBlock,
        false,
    )
    .unwrap();
    let out = reply_with(
        model,
        &template,
        "Write me a haiku about autumn.",
        false,
        Some(constraint),
    )
    .await;
    assert!(
        out.starts_with("<tool_call>\n{\"name\": \"send_email\", \"arguments\": {"),
        "{out}"
    );
    let call = &one_call(&out).tool_calls[0];
    assert_eq!(call.name, "send_email", "{out}");
    assert!(call.arguments["to"].is_string(), "{out}");
    assert!(call.arguments["body"].is_string(), "{out}");
}

#[tokio::test]
#[ignore = "loads a real model from the local cache"]
async fn an_unknown_tool_is_refused() {
    let err = tool_call_constraint(
        &tools(),
        &RequiredCall::Function("delete_everything".into()),
        ToolCallFormat::QwenXml,
        false,
    )
    .unwrap_err();
    assert!(err.contains("delete_everything"), "{err}");
}
