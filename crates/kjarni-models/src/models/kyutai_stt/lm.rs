//! The Kyutai speech-to-text language model, one step per 80 ms: the audio
//! frame and the previous text token are summed into one input, a causal
//! transformer attends over the last `context` steps, and a linear head
//! gives the next text token.
//!
//! The audio comes in one of two ways. Kyutai's own models read Mimi's codes,
//! one embedding per codebook, summed. Miðeind's `kyutai-stt-1b-is-en` reads
//! Mimi's continuous latent, normalised and projected by a small MLP
//! (`audio_input` in its config).

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use kjarni_transformers::{
    WgpuContext, activations::gelu_scalar, linear_layer::LinearLayer, tensor::DType,
    weights::ModelWeights,
};
use ndarray::{Array1, Array2, s};

use super::config::KyutaiConfig;
use super::gpu::{GpuSlot, GpuTrunk};
use super::stream::{SlidingCache, rope_interleaved};

const RMS_EPS: f32 = 1e-8;

fn vector(weights: &ModelWeights, name: &str) -> Result<Array1<f32>> {
    weights.get_typed_tensor(name)?.to_array1_f32()
}

fn rms_norm(x: &Array2<f32>, alpha: &Array1<f32>) -> Array2<f32> {
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
        let inv = 1.0 / (mean_sq + RMS_EPS).sqrt();
        for (v, a) in row.iter_mut().zip(alpha) {
            *v *= a * inv;
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct Layer {
    norm1: Array1<f32>,
    in_proj: LinearLayer,
    out_proj: LinearLayer,
    norm2: Array1<f32>,
    gate_in: LinearLayer,
    gate_out: LinearLayer,
}

/// What one step hears.
#[derive(Clone, Copy)]
pub enum AudioFrame<'a> {
    /// The first step, before any audio.
    Start,
    /// Mimi's latent, for the continuous input.
    Latent(&'a [f32]),
    /// Mimi's codes, one per codebook.
    Codes(&'a [u32]),
}

enum Audio {
    Continuous(Box<AudioInput>),
    /// `[card + 1, d_model]` per codebook; row `card` is the start token.
    Codes(Vec<Array2<f32>>),
}

/// The continuous audio input.
struct AudioInput {
    mean: Array1<f32>,
    std: Array1<f32>,
    l0: LinearLayer,
    l2: LinearLayer,
    final_gelu: bool,
    /// The audio vector of step 0, before any latent exists.
    initial: Array1<f32>,
}

pub struct KyutaiLm {
    config: KyutaiConfig,
    layers: Vec<Layer>,
    text_emb: Array2<f32>,
    audio: Audio,
    out_norm: Array1<f32>,
    text_linear: Option<LinearLayer>,
    /// The transformer and head on the GPU, in place of `layers`.
    gpu: Option<GpuTrunk>,
}

/// One stream's place in the model: its window of keys and values per layer,
/// on the CPU or in a slot on the GPU, and how many steps it has run.
pub struct LmStream {
    caches: Vec<SlidingCache>,
    slot: Option<GpuSlot>,
    position: usize,
}

/// One stream's step in a batch: the audio it reads and its previous text
/// token.
pub struct LmStep<'a> {
    pub stream: &'a mut LmStream,
    pub text_token: u32,
    pub frame: AudioFrame<'a>,
}

impl KyutaiLm {
    /// `dtype` stores the transformer's weights in another type, such as
    /// `Q8_0` for half the memory traffic per step; `None` keeps the file's.
    /// With `gpu` the transformer and the text head run there, with room for
    /// `gpu_streams` streams at once.
    pub fn load(
        weights: &ModelWeights,
        config: KyutaiConfig,
        dtype: Option<DType>,
        gpu: Option<&Arc<WgpuContext>>,
        gpu_streams: usize,
    ) -> Result<Self> {
        let t = &config.transformer;
        ensure!(
            t.d_model.is_multiple_of(t.num_heads),
            "d_model must split into heads"
        );
        let lin = |name: &str, bias: bool| {
            let b = LinearLayer::builder(weights, name).with_target_dtype(dtype);
            if bias {
                b.with_bias(&name.replace(".weight", ".bias")).build()
            } else {
                b.without_bias().build()
            }
        };
        let gpu = gpu
            .map(|ctx| GpuTrunk::load(ctx, weights, t, dtype, gpu_streams))
            .transpose()?;
        let cpu_layers = if gpu.is_some() { 0 } else { t.num_layers };
        let layers = (0..cpu_layers)
            .map(|i| {
                let l = format!("transformer.layers.{i}.");
                Ok(Layer {
                    norm1: vector(weights, &format!("{l}norm1.alpha"))?,
                    in_proj: lin(&format!("{l}self_attn.in_proj_weight"), false)?,
                    out_proj: lin(&format!("{l}self_attn.out_proj.weight"), false)?,
                    norm2: vector(weights, &format!("{l}norm2.alpha"))?,
                    gate_in: lin(&format!("{l}gating.linear_in.weight"), false)?,
                    gate_out: lin(&format!("{l}gating.linear_out.weight"), false)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let audio = match &config.audio_input {
            Some(input) => Audio::Continuous(Box::new(AudioInput {
                mean: vector(weights, "audio_in_mean")?,
                std: vector(weights, "audio_in_std")?,
                l0: lin("audio_in.0.weight", true)?,
                l2: lin("audio_in.2.weight", input.bias)?,
                final_gelu: input.final_act,
                initial: vector(weights, "audio_initial")?,
            })),
            None => {
                let embs = (0..config.audio_codebooks)
                    .map(|i| weights.get_array2(&format!("emb.{i}.weight")))
                    .collect::<Result<Vec<_>>>()?;
                for e in &embs {
                    ensure!(
                        e.dim() == (config.audio_card + 1, t.d_model),
                        "audio embedding of shape {:?}",
                        e.dim()
                    );
                }
                Audio::Codes(embs)
            }
        };
        Ok(Self {
            layers,
            text_emb: weights.get_array2("text_emb.weight")?,
            audio,
            out_norm: vector(weights, "out_norm.alpha")?,
            text_linear: if gpu.is_some() {
                None
            } else {
                Some(lin("text_linear.weight", false)?)
            },
            gpu,
            config,
        })
    }

    /// A new stream. On the GPU it takes one of the trunk's slots until it
    /// is dropped, and fails when every slot is taken.
    pub fn stream(&self) -> Result<LmStream> {
        let t = &self.config.transformer;
        Ok(match &self.gpu {
            Some(gpu) => LmStream {
                caches: Vec::new(),
                slot: Some(gpu.slot()?),
                position: 0,
            },
            None => LmStream {
                caches: (0..t.num_layers)
                    .map(|_| SlidingCache::new(t.context, t.d_model))
                    .collect(),
                slot: None,
                position: 0,
            },
        })
    }

    /// The token the first step reads.
    pub fn text_start_token(&self) -> u32 {
        self.config.text_in_vocab_size as u32 - 1
    }

    /// Whether the model reads Mimi's codes rather than its latent.
    pub fn reads_codes(&self) -> bool {
        matches!(self.audio, Audio::Codes(_))
    }

    /// The input row for one step's audio.
    fn audio_row(&self, frame: AudioFrame) -> Result<Array2<f32>> {
        let d = self.config.transformer.d_model;
        match (&self.audio, frame) {
            (Audio::Codes(embs), AudioFrame::Start) => {
                let mut h = Array1::<f32>::zeros(d);
                for e in embs {
                    h += &e.row(self.config.audio_card);
                }
                Ok(h.insert_axis(ndarray::Axis(0)))
            }
            (Audio::Codes(embs), AudioFrame::Codes(codes)) => {
                ensure!(
                    codes.len() == embs.len(),
                    "{} codes for {} codebooks",
                    codes.len(),
                    embs.len()
                );
                let mut h = Array1::<f32>::zeros(d);
                for (e, &c) in embs.iter().zip(codes) {
                    ensure!(
                        (c as usize) < self.config.audio_card,
                        "code {c} out of range"
                    );
                    h += &e.row(c as usize);
                }
                Ok(h.insert_axis(ndarray::Axis(0)))
            }
            (Audio::Continuous(a), AudioFrame::Start) => {
                Ok(a.initial.clone().insert_axis(ndarray::Axis(0)))
            }
            (Audio::Continuous(a), AudioFrame::Latent(latent)) => {
                let x: Vec<f32> = latent
                    .iter()
                    .zip(&a.mean)
                    .zip(&a.std)
                    .map(|((x, m), s)| (x - m) / s)
                    .collect();
                let x = Array2::from_shape_vec((1, x.len()), x)?;
                let mut h = a.l0.matmul(&x.view());
                h.mapv_inplace(gelu_scalar);
                let mut h = a.l2.matmul(&h.view());
                if a.final_gelu {
                    h.mapv_inplace(gelu_scalar);
                }
                Ok(h)
            }
            _ => Err(anyhow!(
                "this model reads Mimi's {}",
                if self.reads_codes() {
                    "codes"
                } else {
                    "latent"
                }
            )),
        }
    }

    /// One step of one stream: the audio this step reads and the previous
    /// text token. Returns the text logits.
    pub fn step(
        &self,
        stream: &mut LmStream,
        text_token: u32,
        frame: AudioFrame,
    ) -> Result<Vec<f32>> {
        let mut rows = [LmStep {
            stream,
            text_token,
            frame,
        }];
        Ok(self.step_batch(&mut rows)?.pop().expect("one row"))
    }

    /// One step of each stream in `rows`, run together: every weight is read
    /// once for the whole batch. Returns each stream's text logits, in order.
    /// Each stream gets the logits it would get stepped alone.
    pub fn step_batch(&self, rows: &mut [LmStep]) -> Result<Vec<Vec<f32>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let t = &self.config.transformer;
        let (d, heads) = (t.d_model, t.num_heads);
        let mut h = Array2::<f32>::zeros((rows.len(), d));
        for (i, row) in rows.iter().enumerate() {
            let mut r = h.row_mut(i);
            r.assign(&self.audio_row(row.frame)?.row(0));
            r += &self.text_emb.row(row.text_token as usize);
        }
        if let Some(gpu) = &self.gpu {
            let mut slots = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                let slot =
                    row.stream.slot.as_ref().ok_or_else(|| {
                        anyhow!("a stream made on the CPU cannot step on the GPU")
                    })?;
                slots.push((slot.index(), row.stream.position));
            }
            let logits = gpu.step_batch(&h, &slots)?;
            for row in rows.iter_mut() {
                row.stream.position += 1;
            }
            return Ok(logits);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&h, &layer.norm1);
            let qkv = layer.in_proj.matmul(&normed.view());
            let mut attended = Array2::<f32>::zeros((rows.len(), d));
            for (i, row) in rows.iter_mut().enumerate() {
                let cache =
                    row.stream.caches.get_mut(l).ok_or_else(|| {
                        anyhow!("a stream made on the GPU cannot step on the CPU")
                    })?;
                let offset = cache.next_position();
                let mut q = qkv.slice(s![i..i + 1, ..d]).to_owned();
                let mut k = qkv.slice(s![i..i + 1, d..2 * d]).to_owned();
                let v = qkv.slice(s![i..i + 1, 2 * d..]).to_owned();
                rope_interleaved(&mut q, heads, offset, t.max_period);
                rope_interleaved(&mut k, heads, offset, t.max_period);
                attended
                    .row_mut(i)
                    .assign(&cache.attend(&q, &k, &v, heads).row(0));
            }
            h += &layer.out_proj.matmul(&attended.view());

            let normed = rms_norm(&h, &layer.norm2);
            let both = layer.gate_in.matmul(&normed.view());
            let hidden = both.ncols() / 2;
            let gated = ndarray::Zip::from(both.slice(s![.., ..hidden]))
                .and(both.slice(s![.., hidden..]))
                .map_collect(|g, u| silu(*g) * u);
            h += &layer.gate_out.matmul(&gated.view());
        }
        for row in rows.iter_mut() {
            row.stream.position += 1;
        }
        let normed = rms_norm(&h, &self.out_norm);
        let head = self.text_linear.as_ref().expect("the CPU head");
        let logits = head.matmul(&normed.view());
        Ok(logits.rows().into_iter().map(|r| r.to_vec()).collect())
    }
}
