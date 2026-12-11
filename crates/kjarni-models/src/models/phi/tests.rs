//! Phi-3 against transformers, on the tiny checkpoint in `testdata`.

use std::path::PathBuf;

use kjarni_transformers::Device;

use super::PhiModel;
use crate::models::tiny_fixture::assert_matches_transformers;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/models/phi/testdata")
}

#[test]
fn reads_fused_projections_and_long_rope_from_the_checkpoint() {
    let model = PhiModel::from_pretrained(&dir(), Device::Cpu, None, None, None).unwrap();
    let c = model.config();
    assert_eq!(c.original_max_position_embeddings, Some(64));
    let scaling = c.rope_scaling.as_ref().expect("rope_scaling");
    assert_eq!(scaling.rope_type, "longrope");
    assert_eq!(scaling.short_factor.as_ref().map(Vec::len), Some(8));
}

/// The short prompt stays inside the 64 positions the model was trained on,
/// where LongRoPE uses its short factors; the long one reaches past them.
#[test]
fn tiny_logits_and_greedy_decoding_match_transformers() {
    let model = PhiModel::from_pretrained(&dir(), Device::Cpu, None, None, None).unwrap();
    assert_matches_transformers(&model, &dir(), 1e-4);
}

#[tokio::test]
#[ignore = "GPU required"]
async fn tiny_logits_and_greedy_decoding_match_transformers_on_the_gpu() {
    let ctx = kjarni_transformers::WgpuContext::new().await.unwrap();
    let model = PhiModel::from_pretrained(&dir(), Device::Wgpu, Some(ctx), None, None).unwrap();
    crate::models::tiny_fixture::assert_matches_transformers_on_gpu(&model, &dir(), 1e-4).await;
}

/// The same checkpoint as llama.cpp's converter lays it out, in
/// `testdata/gguf`; see `make_gguf.py`. Q, K and V stay fused in `attn_qkv`,
/// gate and up in `ffn_up`, and LongRoPE's factor lists are tensors.
mod gguf {
    use super::*;

    fn gguf(file: &str) -> PhiModel {
        PhiModel::from_pretrained(
            &dir().join("gguf").join(file),
            Device::Cpu,
            None,
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn reads_the_same_config_as_config_json() {
        use kjarni_transformers::traits::ModelConfig;
        let json = std::fs::read_to_string(dir().join("config.json")).unwrap();
        let want = crate::models::phi::PhiConfig::from_json(&json).unwrap();
        let model = gguf("tiny.gguf");
        let got = model.config();
        assert_eq!(
            (
                got.hidden_size,
                got.intermediate_size,
                got.num_hidden_layers
            ),
            (
                want.hidden_size,
                want.intermediate_size,
                want.num_hidden_layers
            )
        );
        assert_eq!(
            (
                got.num_attention_heads,
                got.num_key_value_heads,
                got.vocab_size
            ),
            (
                want.num_attention_heads,
                want.num_key_value_heads,
                want.vocab_size
            )
        );
        assert_eq!(got.max_position_embeddings, want.max_position_embeddings);
        assert_eq!(got.original_max_position_embeddings, Some(64));
        assert_eq!((got.bos_token_id, &got.eos_token_id), (1, &vec![2]));
        assert_eq!(got.pad_token_id, Some(0));
        assert!(!got.tie_word_embeddings && !got.attention_bias);
        let (g, w) = (
            got.rope_scaling.as_ref().unwrap(),
            want.rope_scaling.as_ref().unwrap(),
        );
        assert_eq!(g.rope_type, "longrope");
        assert_eq!(g.short_factor, w.short_factor);
        assert_eq!(g.long_factor, w.long_factor);
        // The file's attention factor is the one Kjarni derives from config.json.
        let derived = want
            .metadata()
            .rope_scaling
            .unwrap()
            .attention_factor
            .unwrap();
        let stored = got
            .metadata()
            .rope_scaling
            .unwrap()
            .attention_factor
            .unwrap();
        assert!((derived - stored).abs() < 1e-6, "{derived} vs {stored}");
    }

    #[test]
    fn tiny_logits_and_greedy_decoding_match_transformers() {
        assert_matches_transformers(&gguf("tiny.gguf"), &dir(), 1e-4);
    }

    /// In `tiny_q8.gguf` every matrix but the embeddings is Q8_0, so each
    /// fused projection is split into runs of whole blocks. Q, K, V, gate and
    /// up each match the same rows of the fused tensor dequantized whole.
    #[test]
    fn a_quantized_fused_projection_splits_into_its_rows() {
        use kjarni_transformers::pipeline::CpuLayerFactory;
        use kjarni_transformers::weights::ModelWeights;
        let weights = ModelWeights::new(&dir().join("gguf/tiny_q8.gguf")).unwrap();
        let factory = CpuLayerFactory::new(&weights);
        let x = ndarray::Array2::from_shape_fn((3, 64), |(i, j)| {
            ((i * 5 + j) % 11) as f32 / 11.0 - 0.5
        });
        for (fused, parts) in [
            (
                "model.layers.{}.self_attn.qkv_proj.weight",
                [0, 64, 128, 192].as_slice(),
            ),
            (
                "model.layers.{}.mlp.gate_up_proj.weight",
                [0, 128, 256].as_slice(),
            ),
        ] {
            for layer in 0..2 {
                let name = fused.replace("{}", &layer.to_string());
                assert_eq!(
                    weights.tensor_dtype(&name).unwrap(),
                    kjarni_transformers::tensor::DType::Q8_0
                );
                let whole = weights
                    .get_typed_tensor(&name)
                    .unwrap()
                    .to_array2_f32()
                    .unwrap();
                for r in parts.windows(2) {
                    let part = factory
                        .build_linear(&format!("{fused}[{}:{}]", r[0], r[1]), None, layer)
                        .unwrap();
                    assert_eq!(part.dtype(), kjarni_transformers::tensor::DType::Q8_0);
                    let want = x.dot(&whole.slice(ndarray::s![r[0]..r[1], ..]).t());
                    let got = part.matmul(&x.view());
                    let diff = (&got - &want).mapv(f32::abs).fold(0f32, |a, &b| a.max(b));
                    assert!(diff < 2e-2, "{name}[{}:{}]: {diff}", r[0], r[1]);
                }
            }
        }
    }

    /// The Q8_0 file as a whole: its 8-bit weights move logits by hundredths,
    /// so it is held to the F32 file's greedy tokens on the short prompt.
    #[test]
    fn the_quantized_file_runs_and_follows_the_f32_one() {
        let e = crate::models::tiny_fixture::Expected::read(&dir());
        let short = e.ids("short_ids");
        let greedy = crate::models::tiny_fixture::greedy(&gguf("tiny_q8.gguf"), &short, 12);
        assert_eq!(greedy, e.ids("short_greedy"));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn tiny_logits_and_greedy_decoding_match_transformers_on_the_gpu() {
        let ctx = kjarni_transformers::WgpuContext::new().await.unwrap();
        let model = PhiModel::from_pretrained(
            &dir().join("gguf/tiny.gguf"),
            Device::Wgpu,
            Some(ctx),
            None,
            None,
        )
        .unwrap();
        crate::models::tiny_fixture::assert_matches_transformers_on_gpu(&model, &dir(), 1e-4).await;
    }

    /// Q8_0 row ranges upload packed. The GPU may round activations for its
    /// quantized kernels, so its logits are held close to the CPU's on the
    /// same file rather than equal.
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_quantized_file_matches_the_cpu_on_the_gpu() {
        use kjarni_transformers::decoder::prelude::*;
        use kjarni_transformers::models::LanguageModel;
        use kjarni_transformers::traits::InferenceModel;
        let ctx = kjarni_transformers::WgpuContext::new().await.unwrap();
        let gpu = PhiModel::from_pretrained(
            &dir().join("gguf/tiny_q8.gguf"),
            Device::Wgpu,
            Some(ctx),
            None,
            None,
        )
        .unwrap();
        let cpu = gguf("tiny_q8.gguf");
        let short = crate::models::tiny_fixture::Expected::read(&dir()).ids("short_ids");
        let backend = GpuDecoderBackend::new(gpu.context().unwrap()).unwrap();
        let mut cache = gpu.new_cache(1, 256, 1).unwrap();
        let got = backend
            .forward_batch(&gpu, &short, cache.as_mut())
            .await
            .unwrap();
        let mut cache = cpu.new_cache(1, 256, 1).unwrap();
        let want = crate::models::tiny_fixture::logits(&cpu, &short, cache.as_mut());
        let diff = (&got - &want).mapv(f32::abs).fold(0f32, |a, &b| a.max(b));
        assert!(diff < 2e-2, "{diff}");
    }
}
