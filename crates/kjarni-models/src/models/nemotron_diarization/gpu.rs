//! Nemotron 3 Diarization's transformer on the GPU: the input LayerNorm, the
//! layers with rotary positions and a padding mask, and the final LayerNorm,
//! the same computation as the CPU path in [`super::model`]. The head after
//! it is small and stays on the CPU, which also keeps the speaker cache.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use kjarni_transformers::{
    WgpuContext,
    activations::Activation,
    cpu::rope::RoPE,
    gpu::{
        GpuFrameContext, GpuTensor,
        normalization::{
            GpuLayerNorm, GpuLayerNormWeights, GpuNormalization, GpuNormalizationWeights,
        },
    },
    gpu_ops::blocks::{
        GpuFeedForwardWeights, GpuFeedForwardWeightsStd, attention::GpuAttentionWeights,
        encoder::GpuEncoderLayer, rope::GpuRoPE,
    },
    tensor::DType,
    traits::{ModelMetadata, NormalizationStrategy},
    weights::ModelWeights,
};
use ndarray::{Array2, Array3};

use super::config::NemotronDiarizationConfig;

/// The most frames one pass takes: room for the speaker cache, the FIFO, a
/// chunk and its context in any of the model's settings.
const MAX_FRAMES: usize = 4096;

pub(super) struct GpuDiarizationEncoder {
    context: Arc<WgpuContext>,
    norm: GpuNormalization,
    input_norm: GpuNormalizationWeights,
    final_norm: GpuNormalizationWeights,
    layers: Vec<GpuEncoderLayer>,
    rope: GpuRoPE,
    meta: ModelMetadata,
}

impl GpuDiarizationEncoder {
    pub(super) fn load(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        config: &NemotronDiarizationConfig,
        eps: f32,
    ) -> Result<Self> {
        let a = &config.audio_config;
        let f32 = Some(DType::F32);
        let load = |name: &str| {
            GpuTensor::from_model_weights(context, weights, name, f32, name)
                .with_context(|| format!("loading {name}"))
        };
        let layer_norm = |name: &str| -> Result<GpuNormalizationWeights> {
            Ok(GpuNormalizationWeights::LayerNorm(
                GpuLayerNormWeights::new(
                    load(&format!("{name}.weight"))?,
                    load(&format!("{name}.bias"))?,
                )?,
            ))
        };

        let heads = a.num_attention_heads;
        let head_dim = a.hidden_size / heads;
        let theta = a.rope_parameters.rope_theta as f32;
        let meta = ModelMetadata {
            hidden_size: a.hidden_size,
            num_layers: a.num_hidden_layers,
            num_attention_heads: heads,
            num_kv_heads: heads,
            head_dim,
            vocab_size: 0,
            max_seq_len: MAX_FRAMES,
            norm_eps: eps,
            activation: Activation::Gelu,
            rope_theta: Some(theta),
            rope_scaling: None,
            scale_embeddings: false,
            extra_pos_embeddings: 0,
            transpose_ffn_weights: false,
            transpose_attention_weights: false,
            is_prenorm: true,
            normalize_embedding: false,
            normalization_strategy: NormalizationStrategy::LayerNorm,
            no_scale_qk: false,
            decoder_layers: None,
            intermediate_size: a.intermediate_size,
            problem_type: None,
        };

        let p = "model.audio_tower.";
        let layers = (0..a.num_hidden_layers)
            .map(|i| {
                let l = format!("{p}layers.{i}.");
                let w = |n: &str| load(&format!("{l}{n}.weight"));
                let b = |n: &str| load(&format!("{l}{n}.bias"));
                let attention = GpuAttentionWeights::new(
                    w("self_attn.q_proj")?,
                    None,
                    w("self_attn.k_proj")?,
                    None,
                    w("self_attn.v_proj")?,
                    None,
                    w("self_attn.o_proj")?,
                    Some(b("self_attn.o_proj")?),
                )?;
                let ffn = GpuFeedForwardWeightsStd::new(
                    w("mlp.fc1")?,
                    b("mlp.fc1")?,
                    w("mlp.fc2")?,
                    b("mlp.fc2")?,
                )?;
                GpuEncoderLayer::new(
                    context,
                    attention,
                    layer_norm(&format!("{l}layer_norm1"))?,
                    GpuFeedForwardWeights::Standard(ffn),
                    layer_norm(&format!("{l}layer_norm2"))?,
                    Activation::Gelu,
                    &meta,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            norm: GpuNormalization::LayerNorm(GpuLayerNorm::new(context, eps)),
            input_norm: layer_norm(&format!("{p}input_layer_norm"))?,
            final_norm: layer_norm(&format!("{p}layer_norm"))?,
            layers,
            rope: GpuRoPE::from_cpu_rope(context, &RoPE::new(head_dim, MAX_FRAMES, theta))?,
            meta,
            context: context.clone(),
        })
    }

    /// The transformer over one chunk's input, `[frames, hidden]`; keys where
    /// `mask` is false are not attended to. Returns the final LayerNorm's
    /// output, `[frames, hidden]`.
    pub(super) async fn forward(&self, input: &Array2<f32>, mask: &[bool]) -> Result<Array2<f32>> {
        let (frames, hidden) = input.dim();
        ensure!(
            frames <= MAX_FRAMES,
            "{frames} frames in one pass; the GPU path takes at most {MAX_FRAMES}"
        );
        let input = input
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((1, frames, hidden))?;
        let mask = Array2::from_shape_vec(
            (1, frames),
            mask.iter()
                .map(|&keep| if keep { 1.0 } else { 0.0 })
                .collect(),
        )?;
        let input = GpuTensor::from_ndarray(&self.context, &input)?;
        let mask = GpuTensor::from_ndarray(&self.context, &mask)?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);
        let (cmd, pool) = frame.resources();

        let mut current = pool.get(vec![1, frames, hidden]);
        self.norm.encode(cmd, &self.input_norm, &input, &current);
        let checkpoint = pool.checkpoint();
        for layer in &self.layers {
            current = layer.forward(
                cmd,
                &current,
                &mask,
                None,
                Some(&self.rope),
                &self.meta,
                pool,
            )?;
            pool.release_since(&checkpoint, &[&current]);
        }
        let out = pool.get(vec![1, frames, hidden]);
        self.norm.encode(cmd, &self.final_norm, &current, &out);
        frame.finish();

        let out: Array3<f32> = out.to_ndarray_3d::<f32>().await?;
        Ok(out.into_shape_with_order((frames, hidden))?)
    }
}
