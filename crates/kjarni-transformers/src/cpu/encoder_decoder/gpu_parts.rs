//! Pieces the GPU seq2seq encoder and decoder build the same way: a norm as the
//! model's metadata asks (LayerNorm, or T5's RMSNorm), the feed-forward its
//! layout names (two matrices, or a gated pair), and T5's relative position
//! bias as the attention adds it.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};

use crate::{
    WgpuContext,
    activations::Activation,
    cpu::relative_position_bias::T5RelativePositionBias,
    gpu::{
        GpuTensor,
        normalization::{
            GpuLayerNorm, GpuLayerNormWeights, GpuNormalization, GpuNormalizationWeights,
            GpuRMSNorm, GpuRMSNormWeights,
        },
    },
    gpu_ops::blocks::{
        GpuFeedForward, GpuFeedForwardStd, GpuFeedForwardWeights, GpuFeedForwardWeightsStd,
        GpuSwiGLUFFN, GpuSwiGLUFFNWeights,
    },
    tensor::DType,
    traits::{FeedForwardLayout, ModelMetadata, NormalizationStrategy},
    weights::ModelWeights,
};

/// The norm `weight` (and `bias`, if any) names: a LayerNorm with its bias; an
/// RMSNorm when the model uses one (T5, which has no bias); otherwise a
/// LayerNorm with a zero bias.
pub(crate) fn norm(
    context: &Arc<WgpuContext>,
    weights: &ModelWeights,
    meta: &ModelMetadata,
    weight: &str,
    bias: Option<&str>,
    target_dt: Option<DType>,
) -> Result<(GpuNormalization, GpuNormalizationWeights)> {
    let w = norm_weights(context, weights, meta, weight, bias, target_dt)?;
    let kernel = match &w {
        GpuNormalizationWeights::RMSNorm(_) => {
            GpuNormalization::RMSNorm(GpuRMSNorm::new(context, meta.norm_eps))
        }
        GpuNormalizationWeights::LayerNorm(_) => {
            GpuNormalization::LayerNorm(GpuLayerNorm::new(context, meta.norm_eps))
        }
    };
    Ok((kernel, w))
}

/// The weights of [`norm`] alone, for layers that build their own kernel.
pub(crate) fn norm_weights(
    context: &Arc<WgpuContext>,
    weights: &ModelWeights,
    meta: &ModelMetadata,
    weight: &str,
    bias: Option<&str>,
    target_dt: Option<DType>,
) -> Result<GpuNormalizationWeights> {
    let gamma = GpuTensor::from_model_weights(context, weights, weight, target_dt, weight)?;
    if bias.is_none() && meta.normalization_strategy == NormalizationStrategy::RMSNorm {
        return Ok(GpuNormalizationWeights::RMSNorm(GpuRMSNormWeights::new(
            gamma,
        )?));
    }
    let beta = match bias {
        Some(b) => GpuTensor::from_model_weights(context, weights, b, target_dt, b)?,
        None => GpuTensor::zeros(
            context,
            vec![meta.hidden_size],
            target_dt.unwrap_or(DType::F32),
            "zero norm bias",
        )?,
    };
    Ok(GpuNormalizationWeights::LayerNorm(
        GpuLayerNormWeights::new(gamma, beta)?,
    ))
}

/// Layer `i`'s feed-forward. A layout with a gate weight is gated: SiLU on the
/// gate (SwiGLU) or GELU's tanh form (T5 v1.1's gated-gelu).
pub(crate) fn feed_forward(
    context: &Arc<WgpuContext>,
    weights: &ModelWeights,
    meta: &ModelMetadata,
    ffn: &FeedForwardLayout,
    i: usize,
    target_dt: Option<DType>,
) -> Result<(GpuFeedForward, GpuFeedForwardWeights)> {
    let w = feed_forward_weights(context, weights, ffn, i, target_dt)?;
    let kernel = match (&w, meta.activation) {
        (GpuFeedForwardWeights::Standard(_), act) => {
            GpuFeedForward::Standard(GpuFeedForwardStd::new(context, act)?)
        }
        (GpuFeedForwardWeights::SwiGLU(_), Activation::SilU) => {
            GpuFeedForward::SwiGLU(GpuSwiGLUFFN::new(context)?)
        }
        (GpuFeedForwardWeights::SwiGLU(_), Activation::GeluNew) => {
            GpuFeedForward::SwiGLU(GpuSwiGLUFFN::geglu(context)?)
        }
        (_, other) => bail!("no GPU kernel for a gated {other:?} feed-forward"),
    };
    Ok((kernel, w))
}

/// The weights of [`feed_forward`] alone, for layers that build their own
/// kernel.
pub(crate) fn feed_forward_weights(
    context: &Arc<WgpuContext>,
    weights: &ModelWeights,
    ffn: &FeedForwardLayout,
    i: usize,
    target_dt: Option<DType>,
) -> Result<GpuFeedForwardWeights> {
    let Some(gate) = &ffn.gate_weight else {
        return Ok(GpuFeedForwardWeights::Standard(
            GpuFeedForwardWeightsStd::from_layout(context, weights, ffn, i, target_dt)?,
        ));
    };
    if ffn.gate_bias.is_some() || ffn.up_bias.is_some() || ffn.down_bias.is_some() {
        bail!("a gated feed-forward with biases has no GPU kernel");
    }
    let load = |name: &str| {
        let name = name.replace("{}", &i.to_string());
        GpuTensor::from_model_weights(context, weights, &name, target_dt, &name)
    };
    Ok(GpuFeedForwardWeights::SwiGLU(GpuSwiGLUFFNWeights::new(
        load(gate)?,
        load(&ffn.up_weight)?,
        load(&ffn.down_weight)?,
    )?))
}

/// T5's relative position bias for `queries` new positions starting at
/// `offset`, over `keys` positions from 0, shaped as
/// [`crate::gpu_ops::blocks::attention::AttentionOps::attention`] adds it:
/// `[heads * queries, keys]`. Every layer adds the first layer's table. The
/// attention takes its bias divided by its score scale, which for T5 is 1.
pub(crate) fn relative_bias(
    context: &Arc<WgpuContext>,
    bias: &T5RelativePositionBias,
    queries: usize,
    keys: usize,
    offset: usize,
) -> Result<GpuTensor> {
    let table = bias.compute_with_offset(queries, keys, offset)?;
    let heads = table.shape()[1];
    let flat = table
        .into_shape_with_order((heads * queries, keys))
        .map_err(|e| anyhow!("relative bias shape: {e}"))?;
    GpuTensor::from_ndarray(context, &flat)
}
