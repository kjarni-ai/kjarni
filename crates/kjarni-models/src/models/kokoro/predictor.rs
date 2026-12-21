//! The prosody predictor: how long each phoneme lasts, and the pitch (F0)
//! and energy of every frame.

use anyhow::{Context, Result, ensure};
use kjarni_transformers::{linear_layer::LinearLayer, weights::ModelWeights};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};

use super::decoder::AdainResBlk1d;
use super::layers::{AdaLayerNorm, BiLstm, Conv1d, linear};

/// Each row of `x` with `style` after it.
pub fn with_style(x: ArrayView2<f32>, style: ArrayView1<f32>) -> Array2<f32> {
    let rows = x.nrows();
    let style = style
        .insert_axis(Axis(0))
        .broadcast((rows, style.len()))
        .expect("broadcast")
        .to_owned();
    concatenate(Axis(1), &[x.view(), style.view()]).expect("same length")
}

pub struct ProsodyPredictor {
    /// The duration encoder's layers: an LSTM and a style layer norm each.
    encoder: Vec<(BiLstm, AdaLayerNorm)>,
    lstm: BiLstm,
    duration_proj: LinearLayer,
    shared: BiLstm,
    f0: Vec<AdainResBlk1d>,
    n: Vec<AdainResBlk1d>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
}

impl ProsodyPredictor {
    pub fn load(weights: &ModelWeights, prefix: &str, layers: usize) -> Result<Self> {
        let encoder = (0..layers)
            .map(|i| {
                let l = format!("{prefix}text_encoder.lstms.");
                Ok((
                    BiLstm::load(weights, &format!("{l}{}", 2 * i))?,
                    AdaLayerNorm::load(weights, &format!("{l}{}", 2 * i + 1))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let blocks = |name: &str| -> Result<Vec<AdainResBlk1d>> {
            (0..)
                .map(|i| format!("{prefix}{name}.{i}"))
                .take_while(|b| weights.contains(&format!("{b}.norm1.fc.weight")))
                .map(|b| AdainResBlk1d::load(weights, &b))
                .collect()
        };
        let f0 = blocks("F0")?;
        let n = blocks("N")?;
        ensure!(
            !f0.is_empty() && !n.is_empty(),
            "no F0 or N blocks under {prefix}"
        );
        Ok(Self {
            encoder,
            lstm: BiLstm::load(weights, &format!("{prefix}lstm"))?,
            duration_proj: linear(weights, &format!("{prefix}duration_proj.linear_layer"))
                .context("loading the duration projection")?,
            shared: BiLstm::load(weights, &format!("{prefix}shared"))?,
            f0,
            n,
            f0_proj: Conv1d::load(weights, &format!("{prefix}F0_proj"), 1, 0, 1)?,
            n_proj: Conv1d::load(weights, &format!("{prefix}N_proj"), 1, 0, 1)?,
        })
    }

    /// The duration encoder: `[tokens, hidden]` phoneme features to
    /// `[tokens, hidden + style]`.
    pub fn encode(&self, x: ArrayView2<f32>, style: ArrayView1<f32>) -> Array2<f32> {
        let mut x = with_style(x, style);
        for (lstm, norm) in &self.encoder {
            let mut h = lstm.forward(x.view());
            norm.forward(&mut h, style);
            x = with_style(h.view(), style);
        }
        x
    }

    /// Frames per token, before rounding: the sum of `max_dur` sigmoids,
    /// divided by `speed`.
    pub fn durations(&self, encoded: ArrayView2<f32>, speed: f32) -> Array1<f32> {
        let x = self.lstm.forward(encoded);
        let logits = self.duration_proj.matmul(&x.view());
        logits.map_axis(Axis(1), |row| {
            row.iter().map(|&v| super::layers::sigmoid(v)).sum::<f32>() / speed
        })
    }

    /// F0 and energy, two values per frame of `aligned`.
    pub fn f0_and_energy(
        &self,
        aligned: ArrayView2<f32>,
        style: ArrayView1<f32>,
    ) -> (Array1<f32>, Array1<f32>) {
        let x = self.shared.forward(aligned);
        let run = |blocks: &[AdainResBlk1d], proj: &Conv1d| {
            let mut h = x.clone();
            for block in blocks {
                h = block.forward(h.view(), style);
            }
            proj.forward(h.view()).index_axis_move(Axis(1), 0)
        };
        rayon::join(
            || run(&self.f0, &self.f0_proj),
            || run(&self.n, &self.n_proj),
        )
    }
}
