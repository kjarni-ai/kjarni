//! Qwen 3.5's vision encoder, written against transformers'
//! `Qwen3_5VisionModel` and `Qwen2VLImageProcessor`.
//!
//! An image is resized so both sides are multiples of 32, cut into 16x16
//! patches, and each patch, repeated over two frames as the encoder takes
//! video, becomes one row. The encoder's blocks attend over all of an image's
//! patches, with a learned position table resampled to the image's grid and a
//! 2-D rotary embedding. Its merger joins each 2x2 block of patches into one
//! row of the text model's width: an image of `h x w` patches is `h * w / 4`
//! tokens in the prompt, which take positions on three axes (see
//! [`image_positions`]).

use anyhow::{Context, Result, anyhow, bail, ensure};
use kjarni_transformers::{
    activations::{Activation, apply_activation_2d},
    linear_layer::LinearLayer,
    normalization::LayerNorm,
    tensor::CpuTensor,
    weights::ModelWeights,
};
use ndarray::{Array2, ArrayView2, Axis, s};
use rayon::prelude::*;
use serde::Deserialize;

/// Queries per block of the encoder's attention.
const QUERY_BLOCK: usize = 512;

/// `vision_config` in a Qwen 3.5 `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
}

fn default_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn default_in_channels() -> usize {
    3
}

/// The token ids an image takes in a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokens {
    /// Repeated once per merged patch.
    pub image: u32,
    pub vision_start: u32,
    pub vision_end: u32,
}

impl VisionConfig {
    /// The vision config and image token ids of a multimodal `config.json`.
    pub fn from_json(config: &str) -> Result<(Self, ImageTokens)> {
        let root: serde_json::Value =
            serde_json::from_str(config).context("parsing config.json")?;
        let vision = root.get("vision_config").ok_or_else(|| {
            anyhow!("config.json has no vision_config; is this a text-only checkpoint?")
        })?;
        let config: Self =
            serde_json::from_value(vision.clone()).context("parsing vision_config")?;
        let id = |name: &str| -> Result<u32> {
            root.get(name)
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32)
                .ok_or_else(|| anyhow!("config.json has no {name}"))
        };
        let tokens = ImageTokens {
            image: id("image_token_id")?,
            vision_start: id("vision_start_token_id")?,
            vision_end: id("vision_end_token_id")?,
        };
        Ok((config, tokens))
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// The width of one patch row: channels x frames x pixels.
    pub fn patch_width(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// `preprocessor_config.json`: how an image becomes patches.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageProcessorConfig {
    #[serde(default = "default_size")]
    pub size: PixelBounds,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub merge_size: usize,
    #[serde(default = "default_half")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_half")]
    pub image_std: [f32; 3],
}

/// The fewest and most pixels a resized image may have.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct PixelBounds {
    pub shortest_edge: usize,
    pub longest_edge: usize,
}

fn default_size() -> PixelBounds {
    PixelBounds {
        shortest_edge: 65_536,
        longest_edge: 16_777_216,
    }
}
fn default_patch_size() -> usize {
    16
}
fn default_temporal_patch_size() -> usize {
    2
}
fn default_merge_size() -> usize {
    2
}
fn default_half() -> [f32; 3] {
    [0.5; 3]
}

impl Default for ImageProcessorConfig {
    fn default() -> Self {
        serde_json::from_str("{}").expect("defaults")
    }
}

/// An image as the encoder takes it.
#[derive(Debug, Clone)]
pub struct ImagePatches {
    /// `[t * h * w, patch_width]`, each 2x2 block of patches together.
    pub patches: Array2<f32>,
    /// Frames, patch rows and patch columns.
    pub grid: [usize; 3],
}

impl ImagePatches {
    /// How many tokens the image takes in a prompt.
    pub fn tokens(&self, merge: usize) -> usize {
        self.grid.iter().product::<usize>() / (merge * merge)
    }
}

impl ImageProcessorConfig {
    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s).context("parsing preprocessor_config.json")
    }

    /// The size an image of `height x width` is resized to: both sides
    /// multiples of `patch_size * merge_size`, the aspect ratio kept as near as
    /// it can be, and the pixel count within bounds. transformers'
    /// `smart_resize`.
    pub fn resized(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let factor = (self.patch_size * self.merge_size) as f64;
        let (h, w) = (height as f64, width as f64);
        ensure!(height > 0 && width > 0, "an image of {width}x{height}");
        ensure!(
            h.max(w) / h.min(w) <= 200.0,
            "an image of {width}x{height} is more than 200 times as long as it is wide"
        );
        let round = |v: f64| (v / factor).round_ties_even() * factor;
        let (mut hb, mut wb) = (round(h), round(w));
        let (min, max) = (
            self.size.shortest_edge as f64,
            self.size.longest_edge as f64,
        );
        if hb * wb > max {
            let beta = (h * w / max).sqrt();
            hb = factor.max((h / beta / factor).floor() * factor);
            wb = factor.max((w / beta / factor).floor() * factor);
        } else if hb * wb < min {
            let beta = (min / (h * w)).sqrt();
            hb = (h * beta / factor).ceil() * factor;
            wb = (w * beta / factor).ceil() * factor;
        }
        Ok((hb as usize, wb as usize))
    }

    /// An RGB image, `[height][width][3]` bytes, as patches: resized with
    /// PIL's bicubic, scaled to 0..1, normalized, and cut into patches in the
    /// order the encoder reads them.
    pub fn preprocess_rgb8(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<ImagePatches> {
        ensure!(
            pixels.len() == width * height * 3,
            "{} bytes for a {width}x{height} RGB image",
            pixels.len()
        );
        let (rh, rw) = self.resized(height, width)?;
        let resized =
            crate::models::clip::preprocess::resize_bicubic(pixels, width, height, rw, rh);
        let (p, m, t) = (self.patch_size, self.merge_size, self.temporal_patch_size);
        let (gh, gw) = (rh / p, rw / p);
        let width_of_row = 3 * t * p * p;
        let mut patches = Array2::<f32>::zeros((gh * gw, width_of_row));
        let mut row = 0;
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (py0, px0) = ((bh * m + mh) * p, (bw * m + mw) * p);
                        let mut out = patches.row_mut(row);
                        let mut i = 0;
                        for c in 0..3 {
                            for _frame in 0..t {
                                for y in 0..p {
                                    for x in 0..p {
                                        let v = resized[((py0 + y) * rw + px0 + x) * 3 + c];
                                        out[i] =
                                            (v / 255.0 - self.image_mean[c]) / self.image_std[c];
                                        i += 1;
                                    }
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        Ok(ImagePatches {
            patches,
            grid: [1, gh, gw],
        })
    }
}

struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: LinearLayer,
    proj: LinearLayer,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

/// Qwen 3.5's vision encoder and the merger that projects into the text
/// model.
pub struct Qwen3_5Vision {
    pub config: VisionConfig,
    pub tokens: ImageTokens,
    patch_embed: LinearLayer,
    /// `[num_position_embeddings, hidden]`, a square grid of positions.
    pos_embed: Array2<f32>,
    blocks: Vec<Block>,
    merger_norm: LayerNorm,
    merger_fc1: LinearLayer,
    merger_fc2: LinearLayer,
    activation: Activation,
}

/// Any float tensor as f32 values, in its own shape.
fn f32_values(tensor: CpuTensor) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape = tensor.shape().to_vec();
    let values = match tensor {
        CpuTensor::F32(a) => a.iter().copied().collect(),
        CpuTensor::F16(a) => a.iter().map(|v| v.to_f32()).collect(),
        CpuTensor::BF16(a) => a.iter().map(|v| v.to_f32()).collect(),
        other => bail!("a {:?} tensor where floats were expected", other.dtype()),
    };
    Ok((shape, values))
}

impl Qwen3_5Vision {
    /// The vision tower of a multimodal checkpoint, its tensors under
    /// `model.visual.`.
    pub fn load(weights: &ModelWeights) -> Result<Self> {
        let (config, tokens) = VisionConfig::from_json(weights.config_json())?;
        let prefix = ["model.visual.", "visual."]
            .into_iter()
            .find(|p| weights.contains(&format!("{p}pos_embed.weight")))
            .ok_or_else(|| anyhow!("the checkpoint has no vision tower"))?;
        let t = |name: &str| format!("{prefix}{name}");
        let linear = |name: String| -> Result<LinearLayer> {
            LinearLayer::builder(weights, &format!("{name}.weight"))
                .with_bias(&format!("{name}.bias"))
                .build()
                .with_context(|| format!("loading {name}"))
        };
        let norm = |name: String| -> Result<LayerNorm> {
            LayerNorm::from_weights(
                weights,
                &format!("{name}.weight"),
                &format!("{name}.bias"),
                1e-6,
            )
            .with_context(|| format!("loading {name}"))
        };
        let activation = match config.hidden_act.as_str() {
            "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluNew,
            "gelu" => Activation::Gelu,
            "silu" => Activation::SilU,
            other => bail!("the vision tower's activation {other} is not supported"),
        };

        let name = t("patch_embed.proj.weight");
        let (shape, values) = f32_values(weights.get_typed_tensor(&name)?)?;
        let width = config.patch_width();
        ensure!(
            shape.first() == Some(&config.hidden_size)
                && shape.iter().product::<usize>() == config.hidden_size * width,
            "{name} is {shape:?}; expected [{}, {width}] in some shape",
            config.hidden_size
        );
        let bias = weights.get_array1(&t("patch_embed.proj.bias"))?;
        let patch_embed = LinearLayer::new_f32(
            Array2::from_shape_vec((config.hidden_size, width), values)?,
            bias,
        );

        let blocks = (0..config.depth)
            .map(|i| {
                let b = |n: &str| t(&format!("blocks.{i}.{n}"));
                Ok(Block {
                    norm1: norm(b("norm1"))?,
                    norm2: norm(b("norm2"))?,
                    qkv: linear(b("attn.qkv"))?,
                    proj: linear(b("attn.proj"))?,
                    fc1: linear(b("mlp.linear_fc1"))?,
                    fc2: linear(b("mlp.linear_fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            pos_embed: weights.get_array2(&t("pos_embed.weight"))?,
            patch_embed,
            blocks,
            merger_norm: norm(t("merger.norm"))?,
            merger_fc1: linear(t("merger.linear_fc1"))?,
            merger_fc2: linear(t("merger.linear_fc2"))?,
            activation,
            config,
            tokens,
        })
    }

    /// Each patch's row and column, in the encoder's order: 2x2 blocks of
    /// patches, row-major within and across blocks, repeated per frame.
    fn patch_coordinates(&self, grid: [usize; 3]) -> Vec<(usize, usize)> {
        let [t, h, w] = grid;
        let m = self.config.spatial_merge_size;
        let mut out = Vec::with_capacity(t * h * w);
        for _ in 0..t {
            for bh in 0..h / m {
                for bw in 0..w / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            out.push((bh * m + mh, bw * m + mw));
                        }
                    }
                }
            }
        }
        out
    }

    /// The learned position table, a square grid, resampled bilinearly with
    /// aligned corners to an image's `h x w` patches.
    fn positions(&self, grid: [usize; 3], coordinates: &[(usize, usize)]) -> Array2<f32> {
        let side = (self.config.num_position_embeddings as f64).sqrt() as usize;
        let [_, h, w] = grid;
        // Source position and the two taps either side, with their weights.
        let taps = |index: usize, size: usize| -> [(usize, f32); 2] {
            let src = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
            let floor = src.floor();
            let d = src - floor;
            let f = floor as usize;
            [(f.min(side - 1), 1.0 - d), ((f + 1).min(side - 1), d)]
        };
        let hidden = self.config.hidden_size;
        let mut out = Array2::<f32>::zeros((coordinates.len(), hidden));
        for (mut row, &(r, c)) in out.axis_iter_mut(Axis(0)).zip(coordinates) {
            for (hr, hw) in taps(r, h) {
                for (wc, ww) in taps(c, w) {
                    let weight = hw * ww;
                    if weight != 0.0 {
                        row.scaled_add(weight, &self.pos_embed.row(hr * side + wc));
                    }
                }
            }
        }
        out
    }

    /// `cos` and `sin` of the 2-D rotary embedding for each patch, `[patches,
    /// head_dim]`: the first half of the frequencies take the patch's row, the
    /// second its column, and the whole repeats once, as `rotate_half` pairs.
    fn rotary(&self, coordinates: &[(usize, usize)]) -> (Array2<f32>, Array2<f32>) {
        let head_dim = self.config.head_dim();
        let dim = head_dim / 2;
        let inv: Vec<f32> = (0..dim / 2)
            .map(|j| 1.0 / 10_000f32.powf((2 * j) as f32 / dim as f32))
            .collect();
        let mut cos = Array2::<f32>::zeros((coordinates.len(), head_dim));
        let mut sin = Array2::<f32>::zeros((coordinates.len(), head_dim));
        for (i, &(r, c)) in coordinates.iter().enumerate() {
            for (j, &f) in inv.iter().enumerate() {
                for (k, angle) in [(j, r as f32 * f), (dim / 2 + j, c as f32 * f)] {
                    let (s, co) = angle.sin_cos();
                    cos[[i, k]] = co;
                    cos[[i, k + dim]] = co;
                    sin[[i, k]] = s;
                    sin[[i, k + dim]] = s;
                }
            }
        }
        (cos, sin)
    }

    /// Multi-head attention over one frame's patches, every patch seeing every
    /// other.
    fn attention(
        &self,
        x: &ArrayView2<f32>,
        block: &Block,
        cos: &Array2<f32>,
        sin: &Array2<f32>,
    ) -> Array2<f32> {
        let (n, hidden) = x.dim();
        let heads = self.config.num_heads;
        let hd = self.config.head_dim();
        let half = hd / 2;
        let qkv = block.qkv.matmul(x);
        let scale = (hd as f32).powf(-0.5);
        let outputs: Vec<Array2<f32>> = (0..heads)
            .into_par_iter()
            .map(|h| {
                let part = |which: usize| -> Array2<f32> {
                    let from = which * hidden + h * hd;
                    qkv.slice(s![.., from..from + hd]).to_owned()
                };
                let rotate = |mut m: Array2<f32>| {
                    for (i, mut row) in m.axis_iter_mut(Axis(0)).enumerate() {
                        let original = row.to_owned();
                        for d in 0..hd {
                            let rotated = if d < half {
                                -original[d + half]
                            } else {
                                original[d - half]
                            };
                            row[d] = original[d] * cos[[i, d]] + rotated * sin[[i, d]];
                        }
                    }
                    m
                };
                let q = rotate(part(0));
                let k = rotate(part(1));
                let v = part(2);
                // A block of queries at a time keeps the scores to
                // `QUERY_BLOCK x n` rather than `n x n`, which for a large
                // image is gigabytes.
                let mut out = Array2::<f32>::zeros((n, hd));
                for from in (0..n).step_by(QUERY_BLOCK) {
                    let to = (from + QUERY_BLOCK).min(n);
                    let mut scores = q.slice(s![from..to, ..]).dot(&k.t()) * scale;
                    for mut row in scores.axis_iter_mut(Axis(0)) {
                        let max = row.fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                        row.mapv_inplace(|v| (v - max).exp());
                        let sum = row.sum();
                        row /= sum;
                    }
                    out.slice_mut(s![from..to, ..]).assign(&scores.dot(&v));
                }
                out
            })
            .collect();
        let mut joined = Array2::<f32>::zeros((n, hidden));
        for (h, o) in outputs.into_iter().enumerate() {
            joined.slice_mut(s![.., h * hd..(h + 1) * hd]).assign(&o);
        }
        block.proj.matmul(&joined.view())
    }

    /// The encoder's output for each patch before merging, `[patches, hidden]`.
    pub fn encode(&self, image: &ImagePatches) -> Result<Array2<f32>> {
        let [t, h, w] = image.grid;
        let m = self.config.spatial_merge_size;
        ensure!(
            h % m == 0 && w % m == 0,
            "an image grid of {h}x{w} patches does not split into {m}x{m} blocks"
        );
        ensure!(
            image.patches.dim() == (t * h * w, self.config.patch_width()),
            "patches of shape {:?} for a grid of {:?}",
            image.patches.dim(),
            image.grid
        );
        let coordinates = self.patch_coordinates(image.grid);
        let mut x = self.patch_embed.matmul(&image.patches.view());
        x += &self.positions(image.grid, &coordinates);
        let (cos, sin) = self.rotary(&coordinates);
        let frame = h * w;
        for block in &self.blocks {
            let normed = norm_rows(&block.norm1, &x);
            let mut attended = Array2::<f32>::zeros(x.dim());
            for f in 0..t {
                let rows = s![f * frame..(f + 1) * frame, ..];
                let out = self.attention(
                    &normed.slice(rows),
                    block,
                    &cos.slice(rows).to_owned(),
                    &sin.slice(rows).to_owned(),
                );
                attended.slice_mut(rows).assign(&out);
            }
            x += &attended;
            let normed = norm_rows(&block.norm2, &x);
            let mut mid = block.fc1.matmul(&normed.view());
            apply_activation_2d(&mut mid, self.activation);
            x += &block.fc2.matmul(&mid.view());
        }
        Ok(x)
    }

    /// The image as rows of the text model's embeddings, one per 2x2 block of
    /// patches: `[tokens, out_hidden_size]`.
    pub fn forward(&self, image: &ImagePatches) -> Result<Array2<f32>> {
        let x = self.encode(image)?;
        let normed = norm_rows(&self.merger_norm, &x);
        let group = self.config.spatial_merge_size.pow(2);
        let (n, hidden) = normed.dim();
        let merged = normed.into_shape_with_order((n / group, hidden * group))?;
        let mut mid = self.merger_fc1.matmul(&merged.view());
        apply_activation_2d(&mut mid, Activation::Gelu);
        Ok(self.merger_fc2.matmul(&mid.view()))
    }
}

fn norm_rows(norm: &LayerNorm, x: &Array2<f32>) -> Array2<f32> {
    let mut out = Array2::<f32>::zeros(x.dim());
    norm.forward_2d_noalloc(&x.view(), &mut out.view_mut());
    out
}

/// Each prompt token's time, height and width position, and the delta later
/// tokens continue with: transformers' `get_rope_index` for one sequence. A
/// text token's three positions are equal and one past the last token's
/// largest. An image's tokens sit on its grid of merged patches, starting one
/// past the text before it, and the text after it starts one past the largest
/// of them, which is fewer positions than the image has tokens.
///
/// `ids` holds a run of `image` tokens for each image, in order, each run
/// as long as that image's merged patches.
pub fn image_positions(
    ids: &[u32],
    image: u32,
    grids: &[[usize; 3]],
    merge: usize,
    start: usize,
) -> Result<Vec<[usize; 3]>> {
    let mut out = Vec::with_capacity(ids.len());
    let mut grids = grids.iter();
    let mut next = start;
    let mut i = 0;
    while i < ids.len() {
        if ids[i] != image {
            out.push([next; 3]);
            next += 1;
            i += 1;
            continue;
        }
        let run = ids[i..].iter().take_while(|&&id| id == image).count();
        let &[t, h, w] = grids
            .next()
            .ok_or_else(|| anyhow!("more runs of image tokens than images"))?;
        let (h, w) = (h / merge, w / merge);
        ensure!(
            run == t * h * w,
            "a run of {run} image tokens for an image of {} tokens",
            t * h * w
        );
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    out.push([next + ti, next + hi, next + wi]);
                }
            }
        }
        next += h.max(w);
        i += run;
    }
    ensure!(
        grids.next().is_none(),
        "fewer runs of image tokens than images"
    );
    Ok(out)
}

/// Puts each image's rows in place of its run of image tokens in `embedded`,
/// `[tokens, hidden]`.
pub fn place_images(
    embedded: &mut Array2<f32>,
    ids: &[u32],
    image: u32,
    rows: &[Array2<f32>],
) -> Result<()> {
    let at: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == image)
        .map(|(i, _)| i)
        .collect();
    let total: usize = rows.iter().map(|r| r.nrows()).sum();
    ensure!(
        at.len() == total,
        "{} image tokens in the prompt for {total} rows of images",
        at.len()
    );
    let mut at = at.into_iter();
    for r in rows {
        for row in r.axis_iter(Axis(0)) {
            let i = at.next().expect("counted");
            embedded.row_mut(i).assign(&row);
        }
    }
    Ok(())
}

/// The prompt text for one image: `<|vision_start|>`, one `<|image_pad|>` per
/// token, `<|vision_end|>`. Chat templates write the same.
pub fn image_placeholder(tokens: usize) -> String {
    format!(
        "<|vision_start|>{}<|vision_end|>",
        "<|image_pad|>".repeat(tokens)
    )
}
