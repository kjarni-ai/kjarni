//! Encoders against transformers 4.57, on the tiny random checkpoints in
//! `tests/tiny`. `make.py` there writes them and what transformers computes:
//! every hidden state, mean and CLS pooling, classifier logits and token labels.
//!
//! Each runs on the CPU here, and on the GPU in the `#[ignore]`d tests at the
//! end (`--include-ignored`; CI runs them on lavapipe). Every batch mixes
//! lengths, so padding is exercised, and the `long` batch is over 1,000 tokens.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni_models::{CrossEncoder, SentenceEncoder, SequenceClassifier, TokenClassifier};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::cpu::encoder::prelude::EncoderLanguageModel;
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::tensor::DType;
use kjarni_transformers::traits::Device;
use serde_json::Value;

const TOL: f32 = 1e-4;

fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/tiny")
        .join(name)
}

fn expected(name: &str) -> Value {
    let text = std::fs::read_to_string(dir(name).join("expected.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn f32_config() -> Option<ModelLoadConfig> {
    Some(ModelLoadConfig {
        target_dtype: Some(DType::F32),
        ..Default::default()
    })
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn texts(v: &Value) -> Vec<String> {
    v["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect()
}

fn pairs(v: &Value) -> Vec<(String, String)> {
    v["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p[0].as_str().unwrap().to_string(),
                p[1].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < TOL, "{what}, element {i}: {g} vs {w}");
    }
}

/// The device and, for the GPU, its context.
async fn device(gpu: bool) -> (Device, Option<Arc<WgpuContext>>) {
    if gpu {
        (Device::Wgpu, Some(WgpuContext::new().await.unwrap()))
    } else {
        (Device::Cpu, None)
    }
}

async fn sentence_encoder(name: &str, gpu: bool) {
    let (device, ctx) = device(gpu).await;
    let model = SentenceEncoder::from_pretrained(&dir(name), device, ctx, f32_config(), None)
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let e = expected(name);
    for key in ["short", "long"] {
        let owned = texts(&e[key]);
        let batch: Vec<&str> = owned.iter().map(String::as_str).collect();

        let (hidden, _mask) = model.get_hidden_states_batch(&batch).await.unwrap();
        for (i, rows) in e[key]["hidden"].as_object().unwrap() {
            let i: usize = i.parse().unwrap();
            for (t, row) in rows.as_array().unwrap().iter().enumerate() {
                let got: Vec<f32> = hidden.slice(ndarray::s![i, t, ..]).to_vec();
                assert_close(
                    &got,
                    &floats(row),
                    &format!("{name} {key}: text {i}, token {t}"),
                );
            }
        }

        for pooling in ["mean", "cls"] {
            let got = model
                .encode_batch_with(&batch, Some(pooling), false)
                .await
                .unwrap();
            for (i, want) in e[key][pooling].as_array().unwrap().iter().enumerate() {
                assert_close(
                    &got[i],
                    &floats(want),
                    &format!("{name} {key}: {pooling}, text {i}"),
                );
            }
        }
    }
}

async fn cross_encoder(gpu: bool) {
    let name = "cross-encoder";
    let (device, ctx) = device(gpu).await;
    let model = CrossEncoder::from_pretrained(&dir(name), device, ctx, f32_config(), None)
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let e = expected(name);
    let owned = pairs(&e["pairs"]);
    let batch: Vec<(&str, &str)> = owned
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let got = model.predict_pairs(&batch).await.unwrap();
    let want: Vec<f32> = e["pairs"]["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| floats(row)[0])
        .collect();
    assert_close(&got, &want, "cross-encoder pairs");
}

async fn sequence_classifier(name: &str, gpu: bool) {
    let (device, ctx) = device(gpu).await;
    let model = SequenceClassifier::from_pretrained(&dir(name), device, ctx, f32_config(), None)
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let e = expected(name);
    for (key, v) in e.as_object().unwrap() {
        let got = if key == "pairs" {
            let owned = pairs(v);
            let batch: Vec<(&str, &str)> = owned
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            model.predict_logits_pairs(&batch).await.unwrap()
        } else {
            let owned = texts(v);
            let batch: Vec<&str> = owned.iter().map(String::as_str).collect();
            model.predict_logits(&batch).await.unwrap()
        };
        for (i, want) in v["logits"].as_array().unwrap().iter().enumerate() {
            assert_close(&got[i], &floats(want), &format!("{name} {key}: text {i}"));
        }
    }
}

async fn token_classifier(name: &str, gpu: bool) {
    let (device, ctx) = device(gpu).await;
    let model = TokenClassifier::from_pretrained(&dir(name), device, ctx, f32_config())
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let e = expected(name);
    for key in ["short", "long"] {
        let owned = texts(&e[key]);
        let batch: Vec<&str> = owned.iter().map(String::as_str).collect();
        let got = model.tokens(&batch).await.unwrap();
        for (i, want) in e[key]["tokens"].as_array().unwrap().iter().enumerate() {
            let want = want.as_array().unwrap();
            assert_eq!(
                got[i].len(),
                want.len(),
                "{name} {key}: text {i}, token count"
            );
            for (t, (g, w)) in got[i].iter().zip(want).enumerate() {
                let what = format!("{name} {key}: text {i}, token {t}");
                assert_eq!(g.token, w["token"].as_str().unwrap(), "{what}");
                assert_eq!(g.label, w["label"].as_str().unwrap(), "{what}");
                let score = w["score"].as_f64().unwrap() as f32;
                assert!(
                    (g.score - score).abs() < TOL,
                    "{what}: {} vs {score}",
                    g.score
                );
            }
        }
    }
}

macro_rules! tiny_tests {
    ($($cpu:ident, $gpu:ident => $f:ident($($arg:expr),*);)*) => {$(
        #[tokio::test]
        async fn $cpu() {
            $f($($arg,)* false).await;
        }

        #[tokio::test]
        #[ignore = "GPU required"]
        async fn $gpu() {
            $f($($arg,)* true).await;
        }
    )*};
}

tiny_tests! {
    tiny_bert, tiny_bert_on_the_gpu => sentence_encoder("bert");
    tiny_roberta, tiny_roberta_on_the_gpu => sentence_encoder("roberta");
    tiny_xlm_roberta, tiny_xlm_roberta_on_the_gpu => sentence_encoder("xlm-roberta");
    tiny_distilbert, tiny_distilbert_on_the_gpu => sentence_encoder("distilbert");
    tiny_mpnet, tiny_mpnet_on_the_gpu => sentence_encoder("mpnet");
    tiny_cross_encoder, tiny_cross_encoder_on_the_gpu => cross_encoder();
    tiny_roberta_classifier, tiny_roberta_classifier_on_the_gpu =>
        sequence_classifier("roberta-classifier");
    tiny_distilbert_classifier, tiny_distilbert_classifier_on_the_gpu =>
        sequence_classifier("distilbert-classifier");
    tiny_bert_ner, tiny_bert_ner_on_the_gpu => token_classifier("bert-ner");
    tiny_distilbert_ner, tiny_distilbert_ner_on_the_gpu => token_classifier("distilbert-ner");
}
