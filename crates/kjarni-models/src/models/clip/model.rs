//! CLIP vision tower: an image to a vector in the shared image/text space.
//!
//! The transformer here is the ordinary encoder stack this crate already runs
//! over tokens. Only the front differs. A text encoder looks a row up in an
//! embedding table; this projects a flattened patch of pixels through one matrix.
//! After that first step the two are the same computation, which is why almost
//! nothing below is new code.

#[cfg(any(not(target_arch = "wasm32"), feature = "image-io"))]
use std::path::Path;

use anyhow::{Context, Result};
use kjarni_transformers::cpu::encoder::CpuTransformerEncoder;
use kjarni_transformers::cpu::encoder::traits::CpuEncoder;
use kjarni_transformers::cpu::normalization::LayerNorm;
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::traits::{CpuTransformerCore, ModelConfig};
use kjarni_transformers::weights::ModelWeights;
use ndarray::{Array1, Array2, Array3, s};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use std::sync::Arc;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use kjarni_transformers::WgpuContext;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use kjarni_transformers::gpu::encoder::GpuTransformerEncoder;

use super::config::ClipConfig;
use super::preprocess::PreprocessorConfig;

/// Where the transformer blocks run. The patch projection before them and the
/// pooling and projection after them are small and stay on the CPU.
enum Blocks {
    Cpu(CpuTransformerEncoder),
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    Gpu {
        encoder: GpuTransformerEncoder,
        context: Arc<WgpuContext>,
    },
}

pub struct ClipVisionModel {
    config: ClipConfig,
    preprocessor: PreprocessorConfig,
    blocks: Blocks,

    /// `[hidden, patch_dim]`. The checkpoint stores this as a `[hidden, 3, p, p]`
    /// conv kernel; with stride equal to patch size the patches never overlap, so
    /// the convolution is exactly a matmul against flattened patches and is
    /// reshaped once here rather than convolved every call.
    patch_projection: Array2<f32>,

    /// Prepended to the patch sequence. Its output row is the image vector: it
    /// attends to every patch and belongs to none.
    class_embedding: Array1<f32>,

    /// `[num_positions, hidden]`, learned. A ViT has no geometric prior, so
    /// without these the patches are an unordered set.
    position_embedding: Array2<f32>,

    /// Applied to the pooled class token only, after the blocks.
    post_layernorm: LayerNorm,

    /// `[projection_dim, hidden]` into the space the text tower also lands in.
    visual_projection: Array2<f32>,
}

impl ClipVisionModel {
    /// Loads from a directory holding `config.json`, `preprocessor_config.json`
    /// and `model.safetensors`, as `kjarni model download` leaves it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::load(dir, |config, preprocessor, weights| {
            Self::from_weights(config, preprocessor, weights)
        })
    }

    /// [`Self::from_dir`], with the transformer blocks on the GPU of `context`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_dir_on_gpu(dir: &Path, context: Arc<WgpuContext>) -> Result<Self> {
        Self::load(dir, |config, preprocessor, weights| {
            Self::from_weights_on_gpu(config, preprocessor, weights, context)
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load(
        dir: &Path,
        build: impl FnOnce(ClipConfig, PreprocessorConfig, &ModelWeights) -> Result<Self>,
    ) -> Result<Self> {
        let config = ClipConfig::from_json(
            &std::fs::read_to_string(dir.join("config.json"))
                .with_context(|| format!("reading config.json in {}", dir.display()))?,
        )?;
        let preprocessor = PreprocessorConfig::from_json(
            &std::fs::read_to_string(dir.join("preprocessor_config.json")).with_context(|| {
                format!("reading preprocessor_config.json in {}", dir.display())
            })?,
        )?;
        let weights = ModelWeights::new(dir)?;
        build(config, preprocessor, &weights)
    }

    pub fn from_weights(
        config: ClipConfig,
        preprocessor: PreprocessorConfig,
        weights: &ModelWeights,
    ) -> Result<Self> {
        let blocks = Blocks::Cpu(CpuTransformerEncoder::new(
            weights,
            config.metadata(),
            config.layout(),
            ModelLoadConfig::default(),
        )?);
        Self::with_blocks(config, preprocessor, weights, blocks)
    }

    /// [`Self::from_weights`], with the transformer blocks on the GPU of
    /// `context`.
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    pub fn from_weights_on_gpu(
        config: ClipConfig,
        preprocessor: PreprocessorConfig,
        weights: &ModelWeights,
        context: Arc<WgpuContext>,
    ) -> Result<Self> {
        let encoder = GpuTransformerEncoder::new(
            weights,
            context.clone(),
            config.metadata(),
            config.layout(),
            ModelLoadConfig::default(),
            None,
        )?;
        let blocks = Blocks::Gpu { encoder, context };
        Self::with_blocks(config, preprocessor, weights, blocks)
    }

    fn with_blocks(
        config: ClipConfig,
        preprocessor: PreprocessorConfig,
        weights: &ModelWeights,
        blocks: Blocks,
    ) -> Result<Self> {
        let hidden = config.vision_config.hidden_size;
        let patch_dim = config.patch_dim();

        // [hidden, channels, p, p] -> [hidden, channels*p*p]. Row-major already
        // groups each output filter's weights contiguously, so this is a view
        // reinterpretation rather than a permutation.
        let name = "vision_model.embeddings.patch_embedding.weight";
        let k = weights.tensor_shape(name).context("CLIP patch_embedding")?;
        anyhow::ensure!(
            k.len() == 4 && k[0] == hidden && k[1] * k[2] * k[3] == patch_dim,
            "patch kernel is {k:?}, expected [{hidden}, c, p, p] flattening to {patch_dim}"
        );
        // Read rank-agnostically and fold the trailing three axes. Row-major
        // already stores each output filter's channel/row/column weights
        // contiguously, so this is a reinterpretation and not a permutation.
        let patch_projection = weights.with_raw_tensor(name, |view| {
            #[allow(deprecated)]
            let dense = view.to_ndarray_f32()?;
            dense
                .into_shape_with_order((hidden, patch_dim))
                .context("flattening the patch kernel")?
                .into_dimensionality::<ndarray::Ix2>()
                .context("patch kernel is not 2D after flattening")
        })?;

        let class_embedding = weights
            .get_array1("vision_model.embeddings.class_embedding")
            .context("CLIP class_embedding")?;
        let position_embedding = weights
            .get_array2("vision_model.embeddings.position_embedding.weight")
            .context("CLIP position_embedding")?;
        anyhow::ensure!(
            position_embedding.shape()[0] == config.num_positions(),
            "checkpoint has {} positions, config implies {}",
            position_embedding.shape()[0],
            config.num_positions()
        );

        let post_layernorm = LayerNorm::new(
            weights.get_array1("vision_model.post_layernorm.weight")?,
            weights.get_array1("vision_model.post_layernorm.bias")?,
            config.vision_config.layer_norm_eps,
        );
        let visual_projection = weights
            .get_array2("visual_projection.weight")
            .context("CLIP visual_projection")?;

        Ok(Self {
            config,
            preprocessor,
            blocks,
            patch_projection,
            class_embedding,
            position_embedding,
            post_layernorm,
            visual_projection,
        })
    }

    pub fn config(&self) -> &ClipConfig {
        &self.config
    }

    pub fn preprocessor(&self) -> &PreprocessorConfig {
        &self.preprocessor
    }

    /// Cuts the image into patches and projects each one, then prepends the class
    /// token and adds the learned positions.
    ///
    /// Returns `[1, num_positions, hidden]`.
    pub fn embed_pixels(&self, pixels: &Array3<f32>) -> Result<Array3<f32>> {
        let hidden = self.config.vision_config.hidden_size;
        let p = self.config.vision_config.patch_size;
        let grid = self.config.patches_per_side();
        let channels = self.config.num_channels();
        let expected = self.config.vision_config.image_size;

        let shape = pixels.shape();
        anyhow::ensure!(
            shape == [channels, expected, expected],
            "expected pixels shaped [{channels}, {expected}, {expected}], got {shape:?}"
        );

        let num_positions = self.config.num_positions();
        let mut out = Array3::<f32>::zeros((1, num_positions, hidden));

        // Row 0 is the class token; patches follow in raster order, which is the
        // order the position table was learned in.
        for (h, &v) in self.class_embedding.iter().enumerate() {
            out[[0, 0, h]] = v;
        }

        // Gather every patch into one row each, then project them all in a single
        // matmul: the same sums as a dot product per patch and output channel,
        // about thirty times faster.
        let mut patches = Array2::<f32>::zeros((grid * grid, self.config.patch_dim()));
        for gy in 0..grid {
            for gx in 0..grid {
                // Channel-major within a patch: c, then row, then column, which is
                // how the conv kernel's own memory is laid out.
                let mut row = patches.row_mut(gy * grid + gx);
                let mut i = 0;
                for c in 0..channels {
                    for y in 0..p {
                        for x in 0..p {
                            row[i] = pixels[[c, gy * p + y, gx * p + x]];
                            i += 1;
                        }
                    }
                }
            }
        }
        out.slice_mut(s![0, 1.., ..])
            .assign(&patches.dot(&self.patch_projection.t()));

        // The patch projection has no bias in CLIP, so positions are added here
        // and nowhere else.
        for r in 0..num_positions {
            for h in 0..hidden {
                out[[0, r, h]] += self.position_embedding[[r, h]];
            }
        }

        Ok(out)
    }

    /// Preprocessed pixels to a projected, L2-normalized image vector.
    ///
    /// Normalized because the only thing these vectors are for is cosine
    /// similarity against text vectors, and doing it here means the index never
    /// has to remember to.
    pub fn embed_image_tensor(&self, pixels: &Array3<f32>) -> Result<Array1<f32>> {
        finish(self.embed_image_tensor_async(pixels))
    }

    /// [`Self::embed_image_tensor`], awaiting the GPU's readback, as the
    /// browser has to.
    pub async fn embed_image_tensor_async(&self, pixels: &Array3<f32>) -> Result<Array1<f32>> {
        let batch = self
            .embed_image_tensors_async(std::slice::from_ref(pixels))
            .await?;
        Ok(batch.row(0).to_owned())
    }

    /// Several preprocessed images to one normalized vector per row.
    ///
    /// The same vectors as `embed_image_tensor` on each, about four times faster
    /// for a photo library. One image is only 50 positions, so every layer's
    /// weights are streamed from memory to do very little work with them; and
    /// running images on separate threads does not help, because then every
    /// thread streams the same weights at once. A batch reads the weights once
    /// for all of its images and gives the matmuls rows enough to use every core.
    pub fn embed_image_tensors(&self, pixels: &[Array3<f32>]) -> Result<Array2<f32>> {
        finish(self.embed_image_tensors_async(pixels))
    }

    /// [`Self::embed_image_tensors`], awaiting the GPU's readback, as the
    /// browser has to.
    pub async fn embed_image_tensors_async(&self, pixels: &[Array3<f32>]) -> Result<Array2<f32>> {
        let n = pixels.len();
        let positions = self.config.num_positions();
        let hidden = self.config.vision_config.hidden_size;
        let mut embedded = Array3::<f32>::zeros((n, positions, hidden));
        for (i, image) in pixels.iter().enumerate() {
            embedded
                .slice_mut(s![i, .., ..])
                .assign(&self.embed_pixels(image)?.slice(s![0, .., ..]));
        }

        // Every image has the same number of patches, so nothing is padded.
        let mask = Array2::<f32>::ones((n, positions));
        let states = self.blocks(&embedded, &mask).await?;

        // Pool the class token, then norm it. CLIP norms after pooling, not
        // before: doing it the other way round changes the result.
        let pooled = states.slice(s![.., 0..1, ..]).to_owned();
        let pooled = self.post_layernorm.forward_3d(&pooled);

        let mut projected = pooled
            .index_axis(ndarray::Axis(1), 0)
            .dot(&self.visual_projection.t());
        for mut row in projected.rows_mut() {
            let norm = row.dot(&row).sqrt();
            if norm > 0.0 {
                row /= norm;
            }
        }
        Ok(projected)
    }

    /// `pre_layrnorm`, then every transformer block, on wherever they run.
    async fn blocks(&self, embedded: &Array3<f32>, mask: &Array2<f32>) -> Result<Array3<f32>> {
        match &self.blocks {
            Blocks::Cpu(encoder) => {
                let normalized = encoder.embed_norm(embedded)?;
                encoder.forward_layers(&normalized, mask, 0, encoder.num_layers())
            }
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
            Blocks::Gpu { encoder, context } => {
                use kjarni_transformers::cpu::encoder::traits::GpuEncoder;
                use kjarni_transformers::gpu::{GpuFrameContext, GpuTensor};
                let states = {
                    let pool = context.get_inference_pool();
                    let guard = pool.lock().await;
                    let mut frame = GpuFrameContext::new(context, guard);
                    let (cmd, pool) = frame.resources();
                    let input = GpuTensor::from_ndarray(context, embedded)?;
                    let mask = GpuTensor::from_ndarray(context, mask)?;
                    let normalized = encoder.embed_norm(cmd, pool, &input)?;
                    let states = encoder.forward_layers(
                        cmd,
                        pool,
                        &normalized,
                        &mask,
                        0,
                        encoder.num_layers(),
                    )?;
                    frame.finish();
                    states
                };
                states.to_ndarray_3d::<f32>().await
            }
        }
    }

    /// Raw RGB bytes to an image vector, preprocessing included.
    pub fn embed_rgb8(&self, pixels: &[u8], width: usize, height: usize) -> Result<Array1<f32>> {
        finish(self.embed_rgb8_async(pixels, width, height))
    }

    /// [`Self::embed_rgb8`], awaiting the GPU's readback, as the browser has to.
    pub async fn embed_rgb8_async(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Array1<f32>> {
        let tensor = self.preprocessor.preprocess_rgb8(pixels, width, height)?;
        self.embed_image_tensor_async(&tensor).await
    }

    /// Encoded JPEG or PNG bytes to an image vector.
    #[cfg(feature = "image-io")]
    pub fn embed_image_bytes(&self, bytes: &[u8]) -> Result<Array1<f32>> {
        let img = super::image_io::decode(bytes)?;
        self.embed_rgb8(&img.pixels, img.width, img.height)
    }

    /// An image file on disk to an image vector.
    #[cfg(feature = "image-io")]
    pub fn embed_image_file(&self, path: &Path) -> Result<Array1<f32>> {
        self.embed_image_tensor(&self.image_file_pixels(path)?)
    }

    /// An image file on disk, decoded and preprocessed into the tensor
    /// [`Self::embed_image_tensors`] takes.
    #[cfg(feature = "image-io")]
    pub fn image_file_pixels(&self, path: &Path) -> Result<Array3<f32>> {
        let img = super::image_io::decode_file(path)?;
        self.preprocessor
            .preprocess_rgb8(&img.pixels, img.width, img.height)
    }

    /// Whether the transformer blocks run on the GPU, which wants images in
    /// batches rather than one per thread.
    pub fn is_on_gpu(&self) -> bool {
        !matches!(self.blocks, Blocks::Cpu(_))
    }
}

/// Runs the vision tower's async work to the end from synchronous code.
///
/// Natively this blocks, unconstrained so the GPU's readback is not held up by
/// the calling task's cooperative budget, which `block_on` never gives back.
/// The browser cannot block. There, work on the CPU finishes without waiting and
/// work on WebGPU has to be awaited through the `_async` methods.
fn finish<T>(work: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    #[cfg(not(target_arch = "wasm32"))]
    return pollster::block_on(tokio::task::unconstrained(work));
    #[cfg(target_arch = "wasm32")]
    futures::FutureExt::now_or_never(Box::pin(work)).unwrap_or_else(|| {
        Err(anyhow::anyhow!(
            "the CLIP vision tower on WebGPU has to be awaited: call the `_async` methods"
        ))
    })
}
