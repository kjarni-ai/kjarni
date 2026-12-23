use kjarni_transformers::{
    activations::Activation,
    encoder_decoder::TaskSpecificParams,
    traits::{
        AttentionLayout, DecoderLayerLayout, DecoderLayout, EncoderLayerLayout, EncoderLayout,
        FeedForwardLayout, ModelConfig, ModelLayout, ModelMetadata, NormalizationStrategy,
    },
};
use serde::{Deserialize, Serialize};

fn default_layer_norm_eps() -> f32 {
    1e-6
}

fn default_token_embedding() -> String {
    "shared.weight".to_string()
}

fn default_relative_attention_num_buckets() -> usize {
    32
}

fn default_relative_attention_max_distance() -> usize {
    128
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct T5Config {
    pub d_model: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_decoder_layers: Option<usize>,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub model_type: String,

    #[serde(default = "default_relative_attention_num_buckets")]
    pub relative_attention_num_buckets: usize,

    #[serde(default = "default_relative_attention_max_distance")]
    pub relative_attention_max_distance: usize,

    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_epsilon: f32,

    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub pad_token_id: u32,

    #[serde(default)]
    pub is_encoder_decoder: bool,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    /// The token embedding's name in the weights: `shared.weight`, or in a file
    /// saved without it, as MADLAD-400's is, the decoder's or the encoder's
    /// copy, which transformers ties to it. Set from the weights when loading.
    #[serde(skip, default = "default_token_embedding")]
    pub token_embedding: String,

    /// The FFN kind: `"relu"` for T5, `"gated-gelu"` for Flan-T5 and ByT5.
    pub feed_forward_proj: Option<String>,

    /// The activation alone, which transformers writes next to `feed_forward_proj`.
    /// Read only when `feed_forward_proj` is missing.
    #[serde(default)]
    pub dense_act_fn: Option<String>,

    #[serde(default)]
    pub task_specific_params: Option<TaskSpecificParams>,
}

impl T5Config {
    fn ffn_kind(&self) -> Option<&str> {
        self.feed_forward_proj
            .as_deref()
            .or(self.dense_act_fn.as_deref())
    }

    pub fn is_gated(&self) -> bool {
        matches!(self.ffn_kind(), Some("gated-gelu") | Some("gated-silu"))
    }
    pub fn activation(&self) -> Activation {
        match self.ffn_kind() {
            Some("gated-gelu") | Some("gelu") => Activation::Gelu,
            _ => Activation::SilU, // Default for Flan-T5 is SiLU (Swish)
        }
    }
}

impl ModelConfig for T5Config {
    fn model_type(&self) -> &str {
        &self.model_type
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn metadata(&self) -> ModelMetadata {
        let activation = match self.ffn_kind() {
            Some("gated-gelu") => Activation::GeluNew,
            Some("gated-silu") | Some("gated-swish") => Activation::SilU,
            Some("relu") => Activation::Relu,
            Some("gelu") => Activation::Gelu,
            _ => Activation::Relu,
        };

        ModelMetadata {
            hidden_size: self.d_model,
            num_layers: self.num_layers,
            num_attention_heads: self.num_heads,
            num_kv_heads: self.num_heads,
            head_dim: self.d_kv,
            vocab_size: self.vocab_size,
            max_seq_len: 2048,
            norm_eps: self.layer_norm_epsilon,
            activation,
            rope_theta: None,
            rope_scaling: None,
            scale_embeddings: false,
            normalize_embedding: false,
            extra_pos_embeddings: 0,
            is_prenorm: true,
            transpose_ffn_weights: false,
            transpose_attention_weights: false,
            normalization_strategy: NormalizationStrategy::RMSNorm,
            no_scale_qk: true,
            problem_type: None,
            decoder_layers: self.num_decoder_layers,
            intermediate_size: 0,
        }
    }

    fn layout(&self) -> ModelLayout {
        let is_gated = self.is_gated();

        let build_ffn_layout = |prefix: &str| {
            if is_gated {
                FeedForwardLayout {
                    // wi_0 is the GATE, wi_1 is the UP
                    gate_weight: Some(format!(
                        "{}.block.{{}}.layer.1.DenseReluDense.wi_0.weight",
                        prefix
                    )),
                    gate_bias: None,
                    up_weight: format!("{}.block.{{}}.layer.1.DenseReluDense.wi_1.weight", prefix),
                    up_bias: None,
                    down_weight: format!("{}.block.{{}}.layer.1.DenseReluDense.wo.weight", prefix),
                    down_bias: None,
                    norm_weight: format!("{}.block.{{}}.layer.1.layer_norm.weight", prefix),
                    norm_bias: None,
                }
            } else {
                FeedForwardLayout {
                    gate_weight: None,
                    gate_bias: None,
                    up_weight: format!("{}.block.{{}}.layer.1.DenseReluDense.wi.weight", prefix),
                    up_bias: None,
                    down_weight: format!("{}.block.{{}}.layer.1.DenseReluDense.wo.weight", prefix),
                    down_bias: None,
                    norm_weight: format!("{}.block.{{}}.layer.1.layer_norm.weight", prefix),
                    norm_bias: None,
                }
            }
        };

        ModelLayout {
            token_embedding: self.token_embedding.clone(),
            lm_head: if self.tie_word_embeddings {
                self.token_embedding.clone()
            } else {
                "lm_head.weight".to_string()
            },
            encoder: Some(EncoderLayout {
                position_embedding: None,
                token_type_embedding: None,
                embedding_norm_weight: None,
                embedding_norm_bias: None,
                final_norm_weight: Some("encoder.final_layer_norm.weight".to_string()),
                final_norm_bias: None,
                layer: EncoderLayerLayout {
                    self_attn: AttentionLayout {
                        q_weight: "encoder.block.{}.layer.0.SelfAttention.q.weight".to_string(),
                        q_bias: None,
                        k_weight: "encoder.block.{}.layer.0.SelfAttention.k.weight".to_string(),
                        k_bias: None,
                        v_weight: "encoder.block.{}.layer.0.SelfAttention.v.weight".to_string(),
                        v_bias: None,
                        o_weight: "encoder.block.{}.layer.0.SelfAttention.o.weight".to_string(),
                        o_bias: None,
                        norm_weight: "encoder.block.{}.layer.0.layer_norm.weight".to_string(),
                        norm_bias: None,
                    },
                    ffn: build_ffn_layout("encoder"),
                },
            }),
            decoder: Some(DecoderLayout {
                position_embedding: None,
                token_type_embedding: None,
                embedding_norm_weight: None,
                embedding_norm_bias: None,
                // Final norm for decoder
                final_norm_weight: Some("decoder.final_layer_norm.weight".to_string()),
                final_norm_bias: None,
                layer: DecoderLayerLayout {
                    self_attn: AttentionLayout {
                        q_weight: "decoder.block.{}.layer.0.SelfAttention.q.weight".to_string(),
                        q_bias: None,
                        k_weight: "decoder.block.{}.layer.0.SelfAttention.k.weight".to_string(),
                        k_bias: None,
                        v_weight: "decoder.block.{}.layer.0.SelfAttention.v.weight".to_string(),
                        v_bias: None,
                        o_weight: "decoder.block.{}.layer.0.SelfAttention.o.weight".to_string(),
                        o_bias: None,
                        norm_weight: "decoder.block.{}.layer.0.layer_norm.weight".to_string(),
                        norm_bias: None,
                    },
                    cross_attn: Some(AttentionLayout {
                        q_weight: "decoder.block.{}.layer.1.EncDecAttention.q.weight".to_string(),
                        q_bias: None,
                        k_weight: "decoder.block.{}.layer.1.EncDecAttention.k.weight".to_string(),
                        k_bias: None,
                        v_weight: "decoder.block.{}.layer.1.EncDecAttention.v.weight".to_string(),
                        v_bias: None,
                        o_weight: "decoder.block.{}.layer.1.EncDecAttention.o.weight".to_string(),
                        o_bias: None,
                        norm_weight: "decoder.block.{}.layer.1.layer_norm.weight".to_string(),
                        norm_bias: None,
                    }),
                    ffn: {
                        let mut ffn = build_ffn_layout("decoder");
                        ffn.up_weight = ffn.up_weight.replace("layer.1", "layer.2");
                        ffn.down_weight = ffn.down_weight.replace("layer.1", "layer.2");
                        ffn.norm_weight = ffn.norm_weight.replace("layer.1", "layer.2");
                        if let Some(ref mut g) = ffn.gate_weight {
                            *g = g.replace("layer.1", "layer.2");
                        }
                        ffn
                    },
                },
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAN_T5_BASE_JSON: &str = r#"{
      "architectures": [ "T5ForConditionalGeneration" ],
      "d_ff": 2048,
      "d_kv": 64,
      "d_model": 768,
      "decoder_start_token_id": 0,
      "dropout_rate": 0.1,
      "eos_token_id": 1,
      "feed_forward_proj": "gated-gelu",
      "initializer_factor": 1.0,
      "is_encoder_decoder": true,
      "layer_norm_epsilon": 1e-06,
      "model_type": "t5",
      "n_positions": 512,
      "num_decoder_layers": 12,
      "num_heads": 12,
      "num_layers": 12,
      "output_past": true,
      "pad_token_id": 0,
      "relative_attention_max_distance": 128,
      "relative_attention_num_buckets": 32,
      "tie_word_embeddings": false,
      "vocab_size": 32128
    }"#;

    const T5_BASE_JSON: &str = r#"{
      "architectures": [ "T5ForConditionalGeneration" ],
      "d_ff": 3072,
      "d_kv": 64,
      "d_model": 768,
      "decoder_start_token_id": 0,
      "eos_token_id": 1,
      "feed_forward_proj": null, 
      "layer_norm_epsilon": 1e-06,
      "model_type": "t5",
      "num_heads": 12,
      "num_layers": 12,
      "pad_token_id": 0,
      "tie_word_embeddings": true, 
      "vocab_size": 32128
    }"#;

    #[test]
    fn test_flan_t5_metadata() {
        let config: T5Config = serde_json::from_str(FLAN_T5_BASE_JSON).unwrap();
        let meta = config.metadata();
        let layout = config.layout();

        // Check Metadata
        assert_eq!(meta.activation, Activation::GeluNew); // gated-gelu -> GeluNew
        assert_eq!(meta.normalization_strategy, NormalizationStrategy::RMSNorm);
        assert!(!meta.scale_embeddings);

        // Check Layout (Gated)
        let ffn = layout.encoder.unwrap().layer.ffn;
        println!("{:?}", ffn);
        assert!(
            ffn.gate_weight.is_some(),
            "Flan-T5 should have a gate weight"
        );
        assert!(
            ffn.up_weight
                .contains("encoder.block.{}.layer.1.DenseReluDense.wi_1.weight")
        );
        assert!(
            ffn.gate_weight
                .unwrap()
                .contains("encoder.block.{}.layer.1.DenseReluDense.wi_0.weight")
        );
    }

    #[test]
    fn test_t5_base_metadata() {
        let config: T5Config = serde_json::from_str(T5_BASE_JSON).unwrap();
        let meta = config.metadata();
        let layout = config.layout();

        // Check Metadata
        assert_eq!(meta.activation, Activation::Relu); // Default -> Relu
        assert_eq!(meta.normalization_strategy, NormalizationStrategy::RMSNorm);

        // Check Layout (Standard)
        let ffn = layout.encoder.unwrap().layer.ffn;
        assert!(
            ffn.gate_weight.is_none(),
            "Standard T5 should NOT have a gate weight"
        );
        assert!(ffn.up_weight.contains(".wi.weight"));
    }

    /// transformers writes both keys when it saves a T5 config; `feed_forward_proj`
    /// says whether the FFN is gated, `dense_act_fn` only names the activation.
    #[test]
    fn test_config_with_both_ffn_keys() {
        let json = FLAN_T5_BASE_JSON.replace(
            r#""feed_forward_proj": "gated-gelu","#,
            r#""feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu_new", "is_gated_act": true,"#,
        );
        let config: T5Config = serde_json::from_str(&json).unwrap();
        assert!(config.is_gated());
        assert_eq!(config.metadata().activation, Activation::GeluNew);
        assert!(
            config
                .layout()
                .encoder
                .unwrap()
                .layer
                .ffn
                .gate_weight
                .is_some()
        );
    }

    #[test]
    fn test_config_with_only_dense_act_fn() {
        let json = T5_BASE_JSON.replace(
            r#""feed_forward_proj": null,"#,
            r#""dense_act_fn": "gelu","#,
        );
        let config: T5Config = serde_json::from_str(&json).unwrap();
        assert!(!config.is_gated());
        assert_eq!(config.metadata().activation, Activation::Gelu);
    }
}
