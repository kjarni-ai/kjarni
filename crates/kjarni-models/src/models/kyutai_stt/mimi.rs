//! Mimi's encoder up to its pre-quantizer latent, as moshi's
//! `_encode_to_unquantized_latent` streams it: a causal SEANet at 24 kHz
//! down to 25 Hz, an 8-layer transformer over a 250-step window, and a
//! strided convolution to 12.5 Hz. 1920 samples (80 ms) give one 512-d frame.

use anyhow::{Result, ensure};
use kjarni_transformers::{
    activations::gelu_scalar, linear_layer::LinearLayer, weights::ModelWeights,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use super::stream::{SlidingCache, StreamingConv, elu, rope_interleaved};

pub const SAMPLE_RATE: usize = 24_000;
/// Samples per latent frame.
pub const FRAME: usize = 1920;
/// SEANet's strides, input to output.
const RATIOS: [usize; 4] = [4, 5, 6, 8];
const D_MODEL: usize = 512;
const HEADS: usize = 8;
const LAYERS: usize = 8;
const CONTEXT: usize = 250;
const MAX_PERIOD: f32 = 10_000.0;
const LAYER_NORM_EPS: f32 = 1e-5;

struct Residual {
    conv1: StreamingConv,
    conv2: StreamingConv,
}

struct LayerNorm {
    weight: Array1<f32>,
    bias: Array1<f32>,
}

impl LayerNorm {
    fn load(weights: &ModelWeights, name: &str) -> Result<Self> {
        Ok(Self {
            weight: weights.get_array1(&format!("{name}.weight"))?,
            bias: weights.get_array1(&format!("{name}.bias"))?,
        })
    }

    fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let mut out = x.clone();
        out.axis_iter_mut(Axis(0)).for_each(|mut row| {
            let n = row.len() as f32;
            let mean = row.sum() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + LAYER_NORM_EPS).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * inv * w + b;
            }
        });
        out
    }
}

struct Layer {
    norm1: LayerNorm,
    in_proj: LinearLayer,
    out_proj: LinearLayer,
    scale1: Array1<f32>,
    norm2: LayerNorm,
    linear1: LinearLayer,
    linear2: LinearLayer,
    scale2: Array1<f32>,
    cache: SlidingCache,
}

/// The parts of the encoder that hold stream state.
struct Parts {
    first: StreamingConv,
    blocks: Vec<(Residual, StreamingConv)>,
    last: StreamingConv,
    layers: Vec<Layer>,
    downsample: StreamingConv,
}

/// The streaming encoder; [`MimiEncoder::reset`] starts a new stream.
pub struct MimiEncoder {
    weights: ModelWeights,
    parts: Parts,
    /// Samples received but not yet a whole frame.
    pending: Vec<f32>,
}

/// SEANet pads with zeros; the downsample to the frame rate replicates its
/// first input, as moshi's `ConvDownsample1d` does.
fn conv(weights: &ModelWeights, name: &str, stride: usize, bias: bool) -> Result<StreamingConv> {
    let w = weights.get_array3(&format!("{name}.weight"))?;
    let b = if bias {
        Some(weights.get_array1(&format!("{name}.bias"))?)
    } else {
        None
    };
    let replicate = name.starts_with("downsample.");
    Ok(StreamingConv::new(w, b, stride, 1, replicate))
}

impl Parts {
    fn load(w: &ModelWeights) -> Result<Self> {
        let blocks = RATIOS
            .iter()
            .enumerate()
            .map(|(i, &ratio)| {
                let r = 1 + 3 * i;
                Ok((
                    Residual {
                        conv1: conv(w, &format!("encoder.model.{r}.block.1.conv.conv"), 1, true)?,
                        conv2: conv(w, &format!("encoder.model.{r}.block.3.conv.conv"), 1, true)?,
                    },
                    conv(
                        w,
                        &format!("encoder.model.{}.conv.conv", r + 2),
                        ratio,
                        true,
                    )?,
                ))
            })
            .collect::<Result<_>>()?;
        let layers = (0..LAYERS)
            .map(|i| {
                let l = format!("encoder_transformer.transformer.layers.{i}.");
                let lin = |n: &str| {
                    LinearLayer::builder(w, &format!("{l}{n}.weight"))
                        .without_bias()
                        .build()
                };
                Ok(Layer {
                    norm1: LayerNorm::load(w, &format!("{l}norm1"))?,
                    in_proj: LinearLayer::builder(w, &format!("{l}self_attn.in_proj_weight"))
                        .without_bias()
                        .build()?,
                    out_proj: lin("self_attn.out_proj")?,
                    scale1: w.get_array1(&format!("{l}layer_scale_1.scale"))?,
                    norm2: LayerNorm::load(w, &format!("{l}norm2"))?,
                    linear1: lin("linear1")?,
                    linear2: lin("linear2")?,
                    scale2: w.get_array1(&format!("{l}layer_scale_2.scale"))?,
                    cache: SlidingCache::new(CONTEXT, D_MODEL),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            first: conv(w, "encoder.model.0.conv.conv", 1, true)?,
            blocks,
            last: conv(w, "encoder.model.14.conv.conv", 1, true)?,
            layers,
            downsample: conv(w, "downsample.conv.conv.conv", 2, false)?,
        })
    }
}

impl MimiEncoder {
    pub fn load(weights: &ModelWeights) -> Result<Self> {
        Ok(Self {
            parts: Parts::load(weights)?,
            weights: weights.clone(),
            pending: Vec::new(),
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.parts = Parts::load(&self.weights)?;
        self.pending.clear();
        Ok(())
    }

    /// Adds `pcm`, 24 kHz mono, and returns the latent frames, `[n, 512]`,
    /// of every whole 80 ms it completes.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Array2<f32>> {
        self.pending.extend_from_slice(pcm);
        let whole = self.pending.len() / FRAME * FRAME;
        if whole == 0 {
            return Ok(Array2::zeros((0, D_MODEL)));
        }
        let samples: Vec<f32> = self.pending.drain(..whole).collect();
        let x = Array2::from_shape_vec((whole, 1), samples)?;
        self.encode_frames(x.view())
    }

    fn encode_frames(&mut self, x: ArrayView2<f32>) -> Result<Array2<f32>> {
        ensure!(x.nrows().is_multiple_of(FRAME), "whole frames only");
        let p = &mut self.parts;
        let mut h = p.first.forward(x);
        for (residual, down) in &mut p.blocks {
            let mut y = h.mapv(elu);
            y = residual.conv1.forward(y.view());
            y.par_mapv_inplace(elu);
            y = residual.conv2.forward(y.view());
            h += &y;
            h.par_mapv_inplace(elu);
            h = down.forward(h.view());
        }
        h.par_mapv_inplace(elu);
        let mut h = p.last.forward(h.view());

        for layer in &mut p.layers {
            let offset = layer.cache.next_position();
            let normed = layer.norm1.forward(&h);
            let qkv = layer.in_proj.matmul(&normed.view());
            let mut q = qkv.slice(s![.., ..D_MODEL]).to_owned();
            let mut k = qkv.slice(s![.., D_MODEL..2 * D_MODEL]).to_owned();
            let v = qkv.slice(s![.., 2 * D_MODEL..]).to_owned();
            rope_interleaved(&mut q, HEADS, offset, MAX_PERIOD);
            rope_interleaved(&mut k, HEADS, offset, MAX_PERIOD);
            let attended = layer.cache.attend(&q, &k, &v, HEADS);
            let mut a = layer.out_proj.matmul(&attended.view());
            a *= &layer.scale1;
            h += &a;

            let normed = layer.norm2.forward(&h);
            let mut up = layer.linear1.matmul(&normed.view());
            up.par_mapv_inplace(gelu_scalar);
            let mut f = layer.linear2.matmul(&up.view());
            f *= &layer.scale2;
            h += &f;
        }
        Ok(p.downsample.forward(h.view()))
    }
}

/// One residual vector quantizer: a projection to the codebook width, then
/// each layer picks the nearest code and passes on what is left.
struct Rvq {
    /// `[width, D_MODEL]`.
    proj: Array2<f32>,
    /// `[codes, width]` each.
    codebooks: Vec<Array2<f32>>,
    /// Each code's squared length.
    norms: Vec<Array1<f32>>,
}

/// Mimi's split quantizer, as moshi's `SplitResidualVectorQuantizer` encodes:
/// the first codebook from its own projection of the latent, the rest from
/// another, each a residual quantizer.
pub struct MimiQuantizer {
    first: Rvq,
    rest: Rvq,
}

/// moshi's `EuclideanCodebook` divides by the usage clamped to this.
const CODEBOOK_EPS: f32 = 1e-5;

impl Rvq {
    fn load(weights: &ModelWeights, name: &str, layers: usize) -> Result<Self> {
        let proj = weights.get_array3(&format!("{name}.input_proj.weight"))?;
        let (out, inp, _) = proj.dim();
        let proj = proj.into_shape_with_order((out, inp))?;
        let mut codebooks = Vec::with_capacity(layers);
        let mut norms = Vec::with_capacity(layers);
        for i in 0..layers {
            let c = format!("{name}.vq.layers.{i}._codebook");
            let sum = weights.get_array2(&format!("{c}.embedding_sum"))?;
            let usage = weights.get_array1(&format!("{c}.cluster_usage"))?;
            let book = &sum / &usage.mapv(|u| u.max(CODEBOOK_EPS)).insert_axis(Axis(1));
            norms.push(book.rows().into_iter().map(|r| r.dot(&r)).collect());
            codebooks.push(book);
        }
        Ok(Self {
            proj,
            codebooks,
            norms,
        })
    }

    fn encode(&self, latent: ArrayView1<f32>, codes: &mut Vec<u32>) {
        let mut residual = self.proj.dot(&latent);
        for (book, norms) in self.codebooks.iter().zip(&self.norms) {
            // |x - e|^2 = |x|^2 - 2 x.e + |e|^2; |x|^2 is the same for every code.
            let scores = book.dot(&residual);
            let (best, _) = scores.iter().zip(norms).enumerate().fold(
                (0, f32::INFINITY),
                |(bi, bd), (i, (s, n))| {
                    let d = n - 2.0 * s;
                    if d < bd { (i, d) } else { (bi, bd) }
                },
            );
            residual -= &book.row(best);
            codes.push(best as u32);
        }
    }
}

impl MimiQuantizer {
    /// The first `codebooks` codebooks: one semantic, the rest acoustic.
    pub fn load(weights: &ModelWeights, codebooks: usize) -> Result<Self> {
        ensure!(codebooks >= 1, "at least one codebook");
        Ok(Self {
            first: Rvq::load(weights, "quantizer.rvq_first", 1)?,
            rest: Rvq::load(weights, "quantizer.rvq_rest", codebooks - 1)?,
        })
    }

    /// The codes of one latent frame, `[D_MODEL]`.
    pub fn encode(&self, latent: ArrayView1<f32>) -> Vec<u32> {
        let mut codes = Vec::with_capacity(1 + self.rest.codebooks.len());
        self.first.encode(latent, &mut codes);
        self.rest.encode(latent, &mut codes);
        codes
    }
}
