//! Qwen 3.5's multi-token-prediction head: one attention layer that, from the
//! model's final hidden state at a position and the token after it, predicts
//! the token after that. It shares the model's embeddings and output layer,
//! and drafts for speculative decoding with no second model.
//!
//! The token's embedding and the hidden state are normalised apart, joined,
//! and projected back to the model's width by `fc`; the layer and a final norm
//! follow. Its output stands in for the model's hidden state to draft further.

use anyhow::{Context, Result};
use kjarni_transformers::{
    cache::{Cache, CpuKVCache},
    linear_layer::LinearLayer,
    normalization::RMSNorm,
    rope::RoPE,
    tensor::DType,
    weights::ModelWeights,
};
use ndarray::{Array2, Axis, concatenate};

use super::config::{LayerKind, Qwen3_5Config};
use super::cpu_decoder::{Mixer, Qwen3_5Layer, build_layer};
use super::layers::{Positions, offset_norm};

/// Where the head's tensors are in a Hugging Face checkpoint.
const PREFIX: &str = "mtp.";

pub struct Qwen3_5Mtp {
    fc: LinearLayer,
    pre_fc_norm_embedding: RMSNorm,
    pre_fc_norm_hidden: RMSNorm,
    layer: Qwen3_5Layer,
    norm: RMSNorm,
}

impl Qwen3_5Mtp {
    /// The head, if the checkpoint has one.
    pub fn load(
        weights: &ModelWeights,
        c: &Qwen3_5Config,
        target_dtype: Option<DType>,
    ) -> Result<Option<Self>> {
        let name = |n: &str| format!("{PREFIX}{n}");
        if !weights.contains(&name("fc.weight")) {
            return Ok(None);
        }
        let norm = |n: &str| -> Result<RMSNorm> {
            let weight = weights
                .get_array1(&name(n))
                .with_context(|| format!("loading {}", name(n)))?;
            Ok(if c.norm_offset {
                offset_norm(weight, c.rms_norm_eps)
            } else {
                RMSNorm::new(weight, c.rms_norm_eps)
            })
        };
        let fc = LinearLayer::builder(weights, &name("fc.weight"))
            .with_target_dtype(target_dtype)
            .build()
            .context("loading mtp.fc.weight")?;
        let layer = build_layer(
            weights,
            c,
            LayerKind::FullAttention,
            &|n: &str| name(&format!("layers.0.{n}")),
            0,
            target_dtype,
        )?;
        Ok(Some(Self {
            fc,
            pre_fc_norm_embedding: norm("pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: norm("pre_fc_norm_hidden.weight")?,
            layer,
            norm: norm("norm.weight")?,
        }))
    }

    /// A cache for the head's attention layer.
    pub fn new_cache(c: &Qwen3_5Config, capacity: usize) -> Box<dyn Cache> {
        Box::new(CpuKVCache::new(
            1,
            1,
            capacity,
            c.num_key_value_heads * c.head_dim,
        ))
    }

    /// Runs `embedded`, the tokens' embeddings, each with `hidden`, the
    /// model's final hidden state at the position before it (both
    /// `[tokens, hidden]`), on from where `cache` ends. Returns the head's
    /// normalised output for each, `[tokens, hidden]`.
    pub fn forward(
        &self,
        embedded: &Array2<f32>,
        hidden: &Array2<f32>,
        cache: &mut dyn Cache,
        rope: &RoPE,
    ) -> Result<Array2<f32>> {
        let kv = cache
            .as_any_mut()
            .downcast_mut::<CpuKVCache>()
            .context("the head needs its own KV cache")?;
        let seq = embedded.nrows();
        let offset = kv.get_seq_length();

        let e = self
            .pre_fc_norm_embedding
            .forward_3d(&embedded.clone().insert_axis(Axis(0)));
        let h = self
            .pre_fc_norm_hidden
            .forward_3d(&hidden.clone().insert_axis(Axis(0)));
        let joined = concatenate(
            Axis(1),
            &[e.index_axis(Axis(0), 0), h.index_axis(Axis(0), 0)],
        )?
        .as_standard_layout()
        .into_owned();
        let mut x = self.fc.matmul(&joined.view()).insert_axis(Axis(0));

        let normed = self.layer.input_norm.forward_3d(&x);
        let Mixer::Attention(attention, slot) = &self.layer.mixer else {
            anyhow::bail!("the head's layer is an attention layer");
        };
        let (k, v) = kv.get_context_view_mut(*slot, seq)?;
        x += &attention.forward(&normed, k, v, Positions::From(offset), rope)?;
        let normed = self.layer.post_norm.forward_3d(&x);
        x += &self.layer.mlp.forward(&normed)?;
        kv.increment_len(seq);

        Ok(self.norm.forward_3d(&x).index_axis_move(Axis(0), 0))
    }
}
