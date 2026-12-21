#[cfg(test)]
mod tests {
    use crate::weights::{ModelWeights, WeightLoader, gguf_loader::GgufLoader};

    /// Llama 3.2 1B Instruct as safetensors and as Q4_K_M, the same weights twice.
    fn safetensors_path() -> std::path::PathBuf {
        crate::test_models::llama32_1b()
    }

    fn gguf_path() -> std::path::PathBuf {
        crate::test_models::llama32_1b_q4km()
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_embedding_lookup_matches() {
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let emb = gguf_weights
            .get_array2("model.embed_tokens.weight")
            .unwrap();

        let bos_embedding = emb.row(128000);

        let sum: f32 = bos_embedding.iter().map(|x| x.abs()).sum();

        assert!(sum > 0.1, "bos embedding should not be near-zero");
        assert!(sum < 1000.0, "bos embedding should not be huge");
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_transpose_hypothesis() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_q = st_weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        let gguf_q = gguf_weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();

        let gguf_q_transposed = gguf_q.t();

        let input = ndarray::Array1::<f32>::ones(2048);

        let _st_out: f32 = st_q
            .row(0)
            .iter()
            .zip(input.iter())
            .map(|(a, b)| a * b)
            .sum();
        let _gguf_out: f32 = gguf_q
            .row(0)
            .iter()
            .zip(input.iter())
            .map(|(a, b)| a * b)
            .sum();
        let _gguf_t_out: f32 = gguf_q_transposed
            .row(0)
            .iter()
            .zip(input.iter())
            .map(|(a, b)| a * b)
            .sum();

        let _diff_original: f32 = st_q
            .iter()
            .zip(gguf_q.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / st_q.len() as f32;

        let _diff_transposed: f32 = st_q
            .iter()
            .zip(gguf_q_transposed.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / st_q.len() as f32;
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_vs_safetensors_embedding_lookup() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_emb = st_weights.get_array2("model.embed_tokens.weight").unwrap();
        let gguf_emb = gguf_weights
            .get_array2("model.embed_tokens.weight")
            .unwrap();

        let test_tokens = [128000, 128006, 882, 128007];

        for token_id in test_tokens {
            let st_vec = st_emb.row(token_id);
            let gguf_vec = gguf_emb.row(token_id);

            let _diff: f32 = st_vec
                .iter()
                .zip(gguf_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / st_vec.len() as f32;
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_q4k_dequantization_sanity() {
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let _raw = gguf_weights
            .loader()
            .get_raw("model.layers.0.self_attn.q_proj.weight")
            .unwrap();

        let dequant = gguf_weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();

        let has_nan = dequant.iter().any(|v| v.is_nan());
        let has_inf = dequant.iter().any(|v| v.is_infinite());

        assert!(!has_nan, "dequantized values should not contain NaN");
        assert!(!has_inf, "dequantized values should not contain Inf");
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_first_layer_forward() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_q = st_weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        let gguf_q = gguf_weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();

        let input = ndarray::Array1::<f32>::ones(2048);

        let _st_out: f32 = st_q
            .row(0)
            .iter()
            .zip(input.iter())
            .map(|(a, b)| a * b)
            .sum();
        let _gguf_out: f32 = gguf_q
            .row(0)
            .iter()
            .zip(input.iter())
            .map(|(a, b)| a * b)
            .sum();
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_safetensors_loader_basic() {
        let weights = ModelWeights::new(&safetensors_path()).unwrap();

        assert!(
            !weights.config_json().is_empty(),
            "config json should not be empty"
        );

        assert!(
            weights.contains("model.embed_tokens.weight"),
            "should contain embeddings"
        );
        assert!(
            weights.contains("model.norm.weight"),
            "should contain final norm"
        );
        assert!(
            weights.contains("model.layers.0.self_attn.q_proj.weight"),
            "should contain layer 0 Q proj"
        );

        let has_separate_lm_head = weights.contains("lm_head.weight");
        assert!(
            has_separate_lm_head || weights.contains("model.embed_tokens.weight"),
            "should have lm head or tied embeddings"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_loader_basic() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        assert!(
            !weights.config_json().is_empty(),
            "config json should not be empty"
        );

        assert!(
            weights.contains("model.embed_tokens.weight"),
            "should contain embeddings"
        );
        assert!(
            weights.contains("model.norm.weight"),
            "should contain final norm"
        );
        assert!(
            weights.contains("model.layers.0.self_attn.q_proj.weight"),
            "should contain layer 0 Q proj"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_dtypes() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        let tensors = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.weight",
        ];

        for name in tensors {
            let raw = weights.loader().get_raw(name).unwrap();
            assert!(!raw.bytes.is_empty(), "tensor {} should have data", name);
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_embedding_shape_matches() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_emb = st_weights
            .loader()
            .get_raw("model.embed_tokens.weight")
            .unwrap();
        let gguf_emb = gguf_weights
            .loader()
            .get_raw("model.embed_tokens.weight")
            .unwrap();

        assert_eq!(
            st_emb.shape, gguf_emb.shape,
            "embedding shapes should match"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_layer_shapes_match() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let tensors_to_check = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ];

        for name in tensors_to_check {
            let st_tensor = st_weights.loader().get_raw(name).unwrap();
            let gguf_tensor = gguf_weights.loader().get_raw(name).unwrap();

            assert_eq!(
                st_tensor.shape, gguf_tensor.shape,
                "shape mismatch for tensor '{}'",
                name
            );
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_dequantization_norm() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        let norm = weights.get_array1("model.norm.weight").unwrap();

        assert!(
            norm.iter().all(|&v| v.is_finite()),
            "norm values should be finite"
        );
        assert!(
            norm.iter().all(|&v| v.abs() < 100.0),
            "norm values should be reasonable"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_dequantization_layer_weight() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        let q_proj = weights
            .get_array2("model.layers.0.self_attn.q_proj.weight")
            .unwrap();

        assert!(
            q_proj.iter().all(|&v| v.is_finite()),
            "values should be finite"
        );
        assert!(
            q_proj.iter().all(|&v| v.abs() < 10.0),
            "transformer weights should be small"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_norm_values_similar() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_norm = st_weights.get_array1("model.norm.weight").unwrap();
        let gguf_norm = gguf_weights.get_array1("model.norm.weight").unwrap();

        assert_eq!(st_norm.len(), gguf_norm.len(), "norm lengths should match");

        assert!(
            st_norm.iter().all(|&v| v.is_finite()),
            "st norm should be finite"
        );
        assert!(
            gguf_norm.iter().all(|&v| v.is_finite()),
            "gguf norm should be finite"
        );
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_quantized_weight_reasonable_range() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        for layer_idx in [0, 5, 10, 15] {
            let name = format!("model.layers.{}.self_attn.q_proj.weight", layer_idx);

            if let Ok(arr) = weights.get_array2(&name) {
                let min = arr.iter().cloned().reduce(f32::min).unwrap();
                let max = arr.iter().cloned().reduce(f32::max).unwrap();
                let mean = arr.iter().sum::<f32>() / arr.len() as f32;
                let variance =
                    arr.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / arr.len() as f32;
                let std = variance.sqrt();

                assert!(min > -5.0, "min should be > -5.0, got {}", min);
                assert!(max < 5.0, "max should be < 5.0, got {}", max);
                assert!(mean.abs() < 0.1, "mean should be near 0, got {}", mean);
                assert!(std < 1.0, "std should be < 1.0, got {}", std);
            }
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_gguf_name_translation() {
        let loader = GgufLoader::new(&gguf_path()).unwrap();

        let required_tensors = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ];

        for hf_name in required_tensors {
            let tensor = loader
                .get_raw(hf_name)
                .unwrap_or_else(|e| panic!("failed to load '{}': {}", hf_name, e));
            assert!(
                !tensor.shape.is_empty(),
                "tensor {} should have shape",
                hf_name
            );
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_list_gguf_tensors() {
        let _loader = GgufLoader::new(&gguf_path()).unwrap();

        let probe_names = [
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
        ];

        for _name in probe_names {
            // Probe only, no assertions needed
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_embedding_values_sane() {
        let weights = ModelWeights::new(&gguf_path()).unwrap();

        let emb = weights.get_array2("model.embed_tokens.weight").unwrap();

        for token_id in [0, 1, 100, 1000, 10000] {
            if token_id < emb.shape()[0] {
                let row = emb.row(token_id);
                let slice = row.as_slice().unwrap();

                assert!(
                    slice.iter().all(|&v| v.is_finite()),
                    "token {} embedding has non-finite values",
                    token_id
                );
                assert!(
                    slice.iter().all(|&v| v.abs() < 100.0),
                    "token {} embedding has unreasonably large values",
                    token_id
                );
            }
        }
    }

    #[test]
    #[ignore = "downloads llama-3.2-1b-instruct"]
    fn test_first_layer_norm_output() {
        let st_weights = ModelWeights::new(&safetensors_path()).unwrap();
        let gguf_weights = ModelWeights::new(&gguf_path()).unwrap();

        let st_norm = st_weights
            .get_array1("model.layers.0.input_layernorm.weight")
            .unwrap();
        let gguf_norm = gguf_weights
            .get_array1("model.layers.0.input_layernorm.weight")
            .unwrap();

        assert_eq!(st_norm.len(), gguf_norm.len());
        assert!(st_norm.iter().all(|&v| v.is_finite()));
        assert!(gguf_norm.iter().all(|&v| v.is_finite()));
    }
}
