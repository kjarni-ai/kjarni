//! PL-BERT, the ALBERT that reads Kokoro's phonemes: one transformer layer,
//! its weights shared by every pass, over embeddings narrower than it.

use anyhow::Result;
use kjarni_transformers::{
    activations::Activation,
    cpu::{
        embeddings::Embeddings,
        encoder::{
            buffers::EncoderBuffers, encoder_layer::EncoderLayer,
            encoder_self_attention::EncoderSelfAttention,
        },
    },
    feedforward::{FeedForward, StdFeedForwardNew},
    linear_layer::LinearLayer,
    normalization::{LayerNorm, Normalization},
    weights::ModelWeights,
};
use ndarray::{Array2, Axis};

use super::config::PlbertConfig;
use super::layers::linear;

pub struct Albert {
    embeddings: Embeddings,
    embeddings_norm: LayerNorm,
    mapping_in: LinearLayer,
    layer: EncoderLayer,
    passes: usize,
    hidden: usize,
    heads: usize,
    intermediate: usize,
}

fn layer_norm(weights: &ModelWeights, name: &str, eps: f32) -> Result<LayerNorm> {
    LayerNorm::from_weights(
        weights,
        &format!("{name}.weight"),
        &format!("{name}.bias"),
        eps,
    )
}

impl Albert {
    /// `prefix` is where `embeddings.` and `encoder.` are, such as
    /// `bert.module.`.
    pub fn load(weights: &ModelWeights, prefix: &str, config: &PlbertConfig) -> Result<Self> {
        let eps = config.layer_norm_eps;
        let e = format!("{prefix}embeddings.");
        let l = format!("{prefix}encoder.albert_layer_groups.0.albert_layers.0.");
        let attention = EncoderSelfAttention::new(
            config.hidden_size,
            config.num_attention_heads,
            linear(weights, &format!("{l}attention.query"))?,
            linear(weights, &format!("{l}attention.key"))?,
            linear(weights, &format!("{l}attention.value"))?,
            linear(weights, &format!("{l}attention.dense"))?,
        );
        let feedforward = FeedForward::StandardNew(StdFeedForwardNew::new(
            linear(weights, &format!("{l}ffn"))?,
            linear(weights, &format!("{l}ffn_output"))?,
            Activation::GeluNew,
        ));
        Ok(Self {
            embeddings: Embeddings::from_weights(
                weights,
                &format!("{e}word_embeddings.weight"),
                Some(&format!("{e}position_embeddings.weight")),
                Some(&format!("{e}token_type_embeddings.weight")),
                None,
            )?,
            embeddings_norm: layer_norm(weights, &format!("{e}LayerNorm"), eps)?,
            mapping_in: linear(
                weights,
                &format!("{prefix}encoder.embedding_hidden_mapping_in"),
            )?,
            layer: EncoderLayer::new(
                attention,
                Normalization::LayerNorm(layer_norm(
                    weights,
                    &format!("{l}attention.LayerNorm"),
                    eps,
                )?),
                feedforward,
                Normalization::LayerNorm(layer_norm(
                    weights,
                    &format!("{l}full_layer_layer_norm"),
                    eps,
                )?),
            ),
            passes: config.num_hidden_layers,
            hidden: config.hidden_size,
            heads: config.num_attention_heads,
            intermediate: config.intermediate_size,
        })
    }

    /// The last hidden state for token ids, `[tokens, hidden]`.
    pub fn forward(&self, ids: &[u32]) -> Result<Array2<f32>> {
        let ids = Array2::from_shape_vec((1, ids.len()), ids.to_vec())?;
        let embedded = self.embeddings.forward(&ids, None, 0, false);
        let embedded = self.embeddings_norm.forward(&embedded.view());
        let mut hidden = self
            .mapping_in
            .matmul(&embedded.index_axis(Axis(0), 0))
            .insert_axis(Axis(0));
        let mask = Array2::<f32>::ones((1, ids.len()));
        let mut buffers =
            EncoderBuffers::new_auto(1, ids.len(), self.hidden, self.heads, self.intermediate);
        for _ in 0..self.passes {
            self.layer
                .forward_noalloc(&mut hidden, &mask, None, false, None, &mut buffers)?;
        }
        Ok(hidden.index_axis_move(Axis(0), 0))
    }
}
