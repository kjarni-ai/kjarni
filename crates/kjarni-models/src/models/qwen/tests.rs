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
