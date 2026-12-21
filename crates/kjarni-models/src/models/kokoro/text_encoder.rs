//! The text encoder: phoneme embeddings through convolutions and an LSTM,
//! the features the decoder reads aligned to frames.

use anyhow::Result;
use kjarni_transformers::{normalization::LayerNorm, weights::ModelWeights};
use ndarray::{Array2, Axis};

use super::layers::{BiLstm, Conv1d, leaky_relu};

pub struct TextEncoder {
    embedding: Array2<f32>,
    cnn: Vec<(Conv1d, LayerNorm)>,
    lstm: BiLstm,
}

impl TextEncoder {
    pub fn load(weights: &ModelWeights, prefix: &str, depth: usize, kernel: usize) -> Result<Self> {
        let cnn = (0..depth)
            .map(|i| {
                let c = format!("{prefix}cnn.{i}");
                Ok((
                    Conv1d::load(weights, &format!("{c}.0"), 1, (kernel - 1) / 2, 1)?,
                    LayerNorm::from_weights(
                        weights,
                        &format!("{c}.1.gamma"),
                        &format!("{c}.1.beta"),
                        1e-5,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embedding: weights.get_array2(&format!("{prefix}embedding.weight"))?,
            cnn,
            lstm: BiLstm::load(weights, &format!("{prefix}lstm"))?,
        })
    }

    /// `[tokens, channels]`.
    pub fn forward(&self, ids: &[u32]) -> Array2<f32> {
        let mut x = Array2::<f32>::zeros((ids.len(), self.embedding.ncols()));
        for (mut row, &id) in x.axis_iter_mut(Axis(0)).zip(ids) {
            row.assign(&self.embedding.row(id as usize));
        }
        for (conv, norm) in &self.cnn {
            let h = conv.forward(x.view());
            let mut normed = Array2::<f32>::zeros(h.dim());
            norm.forward_2d_noalloc(&h.view(), &mut normed.view_mut());
            leaky_relu(&mut normed, 0.2);
            x = normed;
        }
        self.lstm.forward(x.view())
    }
}
