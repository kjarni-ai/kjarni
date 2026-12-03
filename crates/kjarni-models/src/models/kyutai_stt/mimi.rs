//! Mimi's encoder up to its pre-quantizer latent, as moshi's
//! `_encode_to_unquantized_latent` streams it: a causal SEANet at 24 kHz
//! down to 25 Hz, an 8-layer transformer over a 250-step window, and a
//! strided convolution to 12.5 Hz. 1920 samples (80 ms) give one 512-d frame.

use anyhow::{Result, ensure};
use kjarni_transformers::{
    activations::gelu_scalar, linear_layer::LinearLayer, weights::ModelWeights,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use std::sync::Arc;

use super::stream::{ConvState, SlidingCache, StreamingConv, elu, rope_interleaved};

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
}

/// The encoder's weights, shared by every stream.
struct Parts {
    first: StreamingConv,
    blocks: Vec<(Residual, StreamingConv)>,
    last: StreamingConv,
    layers: Vec<Layer>,
    downsample: StreamingConv,
}

/// The streaming encoder. Its weights are shared; each stream is a
/// [`MimiStream`] from [`MimiEncoder::stream`].
#[derive(Clone)]
pub struct MimiEncoder {
    parts: Arc<Parts>,
}

/// One stream's state: what each convolution carries over, each layer's
/// window of keys, and samples received but not yet a whole frame.
pub struct MimiStream {
    first: ConvState,
    /// Per block: its residual's two convolutions, then its downsample.
    blocks: Vec<[ConvState; 3]>,
    last: ConvState,
    caches: Vec<SlidingCache>,
    downsample: ConvState,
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
            parts: Arc::new(Parts::load(weights)?),
        })
    }

    /// A new stream, at the start of its audio.
    pub fn stream(&self) -> MimiStream {
        let p = &self.parts;
        MimiStream {
            first: p.first.state(),
            blocks: p
                .blocks
                .iter()
                .map(|(r, down)| [r.conv1.state(), r.conv2.state(), down.state()])
                .collect(),
            last: p.last.state(),
            caches: (0..p.layers.len())
                .map(|_| SlidingCache::new(CONTEXT, D_MODEL))
                .collect(),
            downsample: p.downsample.state(),
            pending: Vec::new(),
        }
    }

    /// Adds `pcm`, 24 kHz mono, to `stream` and returns the latent frames,
    /// `[n, 512]`, of every whole 80 ms it completes.
    pub fn push(&self, stream: &mut MimiStream, pcm: &[f32]) -> Result<Array2<f32>> {
        Ok(self
            .push_many(&mut [stream], &[pcm])?
            .pop()
            .expect("one stream"))
    }

    /// [`Self::push`] for several streams, `pcm[i]` to `streams[i]`: the
    /// convolutions run per stream in parallel, and the transformer once over
    /// every stream's rows, so its weights are read once per call.
    pub fn push_many(
        &self,
        streams: &mut [&mut MimiStream],
        pcm: &[&[f32]],
    ) -> Result<Vec<Array2<f32>>> {
        use rayon::prelude::*;
        ensure!(streams.len() == pcm.len(), "one piece of audio per stream");
        let p = &*self.parts;
        let h: Vec<Array2<f32>> = streams
            .par_iter_mut()
            .zip(pcm)
            .map(|(st, pcm)| {
                st.pending.extend_from_slice(pcm);
                let whole = st.pending.len() / FRAME * FRAME;
                let samples: Vec<f32> = st.pending.drain(..whole).collect();
                let x = Array2::from_shape_vec((whole, 1), samples)?;
                Ok(self.convolutions(st, x.view()))
            })
            .collect::<Result<_>>()?;
        let h = self.transformer(streams, h);
        Ok(streams
            .par_iter_mut()
            .zip(h)
            .map(|(st, h)| p.downsample.forward(&mut st.downsample, h.view()))
            .collect())
    }

    /// The convolutions from audio to the transformer's rows, two per frame.
    fn convolutions(&self, st: &mut MimiStream, x: ArrayView2<f32>) -> Array2<f32> {
        let p = &*self.parts;
        let mut h = p.first.forward(&mut st.first, x);
        for ((residual, down), [s1, s2, sd]) in p.blocks.iter().zip(&mut st.blocks) {
            let mut y = h.mapv(elu);
            y = residual.conv1.forward(s1, y.view());
            y.mapv_inplace(elu);
            y = residual.conv2.forward(s2, y.view());
            h += &y;
            h.mapv_inplace(elu);
            h = down.forward(sd, h.view());
        }
        h.mapv_inplace(elu);
        p.last.forward(&mut st.last, h.view())
    }

    /// The transformer over each stream's rows `h[i]`, stacked: every
    /// product runs once for all of them, attention per stream on its own
    /// window.
    fn transformer(&self, st: &mut [&mut MimiStream], h: Vec<Array2<f32>>) -> Vec<Array2<f32>> {
        use rayon::prelude::*;
        let p = &*self.parts;
        let rows: Vec<usize> = h.iter().map(|x| x.nrows()).collect();
        let starts: Vec<usize> = rows
            .iter()
            .scan(0, |at, n| {
                let start = *at;
                *at += n;
                Some(start)
            })
            .collect();
        let views: Vec<_> = h.iter().map(|x| x.view()).collect();
        let mut h = ndarray::concatenate(Axis(0), &views).expect("same width");
        for (l, layer) in p.layers.iter().enumerate() {
            let normed = layer.norm1.forward(&h);
            let qkv = layer.in_proj.matmul(&normed.view());
            let attended: Vec<Array2<f32>> = st
                .par_iter_mut()
                .zip(starts.par_iter().zip(&rows))
                .map(|(stream, (&at, &t))| {
                    let cache = &mut stream.caches[l];
                    let offset = cache.next_position();
                    let mut q = qkv.slice(s![at..at + t, ..D_MODEL]).to_owned();
                    let mut k = qkv.slice(s![at..at + t, D_MODEL..2 * D_MODEL]).to_owned();
                    let v = qkv.slice(s![at..at + t, 2 * D_MODEL..]).to_owned();
                    rope_interleaved(&mut q, HEADS, offset, MAX_PERIOD);
                    rope_interleaved(&mut k, HEADS, offset, MAX_PERIOD);
                    cache.attend(&q, &k, &v, HEADS)
                })
                .collect();
            let views: Vec<_> = attended.iter().map(|x| x.view()).collect();
            let attended = ndarray::concatenate(Axis(0), &views).expect("same width");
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
        starts
            .iter()
            .zip(&rows)
            .map(|(&at, &t)| h.slice(s![at..at + t, ..]).to_owned())
            .collect()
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

    /// [`Self::encode`] for each row of `latents`, `codes[r]` for row `r`:
    /// one matrix product per codebook for all the rows.
    fn encode_rows(&self, latents: ArrayView2<f32>, codes: &mut [Vec<u32>]) {
        use rayon::prelude::*;
        /// Codes scored per thread.
        const CHUNK: usize = 256;
        let mut residual = latents.dot(&self.proj.t());
        for (book, norms) in self.codebooks.iter().zip(&self.norms) {
            // Each range of codes scored on its own thread; the nearest code
            // of each range, per row, then the nearest of those, in order.
            let nearest: Vec<Vec<(usize, f32)>> = (0..book.nrows().div_ceil(CHUNK))
                .into_par_iter()
                .map(|c| {
                    let lo = c * CHUNK;
                    let hi = (lo + CHUNK).min(book.nrows());
                    let scores = residual.dot(&book.slice(s![lo..hi, ..]).t());
                    scores
                        .rows()
                        .into_iter()
                        .map(|scores| {
                            scores
                                .iter()
                                .zip(&norms.as_slice().unwrap()[lo..hi])
                                .enumerate()
                                .fold((lo, f32::INFINITY), |(bi, bd), (i, (s, n))| {
                                    let d = n - 2.0 * s;
                                    if d < bd { (lo + i, d) } else { (bi, bd) }
                                })
                        })
                        .collect()
                })
                .collect();
            for (r, codes) in codes.iter_mut().enumerate() {
                let (best, _) =
                    nearest
                        .iter()
                        .map(|c| c[r])
                        .fold(
                            (0, f32::INFINITY),
                            |(bi, bd), (i, d)| if d < bd { (i, d) } else { (bi, bd) },
                        );
                let mut row = residual.row_mut(r);
                row -= &book.row(best);
                codes.push(best as u32);
            }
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

    /// [`Self::encode`] for every row of `latents`, `[frames, 512]`, at once.
    pub fn encode_rows(&self, latents: ArrayView2<f32>) -> Vec<Vec<u32>> {
        let mut codes = vec![Vec::with_capacity(1 + self.rest.codebooks.len()); latents.nrows()];
        self.first.encode_rows(latents, &mut codes);
        self.rest.encode_rows(latents, &mut codes);
        codes
    }
}
