//! The Qwen3-ASR audio encoder on the GPU, the same computation as
//! [`super::encoder::AudioEncoder`]: the convolutions run as gathered
//! patches times their weights, and the windowed attention as a batch of
//! windows, the last one padded and masked.

use std::sync::Arc;

use anyhow::{Result, ensure};
use kjarni_transformers::{
    WgpuContext,
    activations::Activation,
    gpu::{
        ComputeKernel, GpuFrameContext, GpuTensor, GpuTensorPool,
        normalization::{
            GpuLayerNorm, GpuLayerNormWeights, GpuNormalization, GpuNormalizationWeights,
        },
    },
    gpu_ops::{
        blocks::{
            GpuFeedForwardStd, GpuFeedForwardWeightsStd, attention::GpuAttentionWeights,
            encoder::GpuEncoderLayer,
        },
        primitives::linear::GpuLinearLayer,
    },
    tensor::DType,
    traits::{ModelMetadata, NormalizationStrategy},
    weights::ModelWeights,
};
use ndarray::{Array2, ArrayView2, s};

use super::config::Qwen3AsrAudioConfig;
use super::encoder::{LAYER_NORM_EPS, PREFIX, conv_out_weight, conv_weight, sinusoids, window_len};

/// Chunks through the convolutions at a time. The second convolution's
/// patches take about 14 MB a chunk.
const CHUNKS_PER_PASS: usize = 4;

struct Conv {
    weight: GpuTensor,
    bias: GpuTensor,
    out_channels: usize,
}

struct Kernels {
    im2col: ComputeKernel,
    time_major: ComputeKernel,
    place: ComputeKernel,
}

pub struct GpuAudioEncoder {
    config: Qwen3AsrAudioConfig,
    context: Arc<WgpuContext>,
    convs: [Conv; 3],
    conv_out: GpuTensor,
    /// `[positions per chunk, d_model]`.
    positions: GpuTensor,
    layers: Vec<GpuEncoderLayer>,
    meta: ModelMetadata,
    ln_post: GpuNormalization,
    ln_post_weights: GpuNormalizationWeights,
    projector: GpuFeedForwardWeightsStd,
    /// The projector's inner width.
    projector_width: usize,
    ffn: GpuFeedForwardStd,
    linear: GpuLinearLayer,
    kernels: Kernels,
}

impl GpuAudioEncoder {
    pub fn load(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        config: Qwen3AsrAudioConfig,
    ) -> Result<Self> {
        let f32 = Some(DType::F32);
        let load = |name: &str| GpuTensor::from_model_weights(context, weights, name, f32, name);
        let layer_norm = |name: &str| -> Result<GpuNormalizationWeights> {
            Ok(GpuNormalizationWeights::LayerNorm(
                GpuLayerNormWeights::new(
                    load(&format!("{name}.weight"))?,
                    load(&format!("{name}.bias"))?,
                )?,
            ))
        };
        let conv = |name: &str| -> Result<Conv> {
            let (w, b, _) = conv_weight(weights, name)?;
            Ok(Conv {
                out_channels: w.nrows(),
                weight: GpuTensor::from_ndarray(context, &w)?,
                bias: GpuTensor::from_ndarray(context, &b)?,
            })
        };

        let heads = config.encoder_attention_heads;
        let meta = ModelMetadata {
            hidden_size: config.d_model,
            num_layers: config.encoder_layers,
            num_attention_heads: heads,
            num_kv_heads: heads,
            head_dim: config.d_model / heads,
            vocab_size: 0,
            max_seq_len: config.max_position_embeddings,
            norm_eps: LAYER_NORM_EPS,
            activation: Activation::Gelu,
            rope_theta: None,
            rope_scaling: None,
            scale_embeddings: false,
            extra_pos_embeddings: 0,
            transpose_ffn_weights: false,
            transpose_attention_weights: false,
            is_prenorm: true,
            normalize_embedding: false,
            normalization_strategy: NormalizationStrategy::LayerNorm,
            no_scale_qk: false,
            decoder_layers: None,
            intermediate_size: config.encoder_ffn_dim,
            problem_type: None,
        };

        let layers = (0..config.encoder_layers)
            .map(|i| {
                let l = format!("{PREFIX}layers.{i}.");
                let w = |n: &str| load(&format!("{l}{n}.weight"));
                let b = |n: &str| load(&format!("{l}{n}.bias"));
                let attention = GpuAttentionWeights::new(
                    w("self_attn.q_proj")?,
                    Some(b("self_attn.q_proj")?),
                    w("self_attn.k_proj")?,
                    Some(b("self_attn.k_proj")?),
                    w("self_attn.v_proj")?,
                    Some(b("self_attn.v_proj")?),
                    w("self_attn.out_proj")?,
                    Some(b("self_attn.out_proj")?),
                )?;
                let ffn =
                    GpuFeedForwardWeightsStd::new(w("fc1")?, b("fc1")?, w("fc2")?, b("fc2")?)?;
                GpuEncoderLayer::new(
                    context,
                    attention,
                    layer_norm(&format!("{l}self_attn_layer_norm"))?,
                    kjarni_transformers::gpu_ops::blocks::GpuFeedForwardWeights::Standard(ffn),
                    layer_norm(&format!("{l}final_layer_norm"))?,
                    Activation::Gelu,
                    &meta,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let projector = "model.multi_modal_projector.";
        let projector_width = weights.tensor_shape(&format!("{projector}linear_1.weight"))?[0];
        let projector = GpuFeedForwardWeightsStd::new(
            load(&format!("{projector}linear_1.weight"))?,
            load(&format!("{projector}linear_1.bias"))?,
            load(&format!("{projector}linear_2.weight"))?,
            load(&format!("{projector}linear_2.bias"))?,
        )?;

        let per_chunk = Qwen3AsrAudioConfig::positions_for(config.chunk_frames());
        let positions = sinusoids(config.max_position_embeddings, config.d_model)
            .slice(s![..per_chunk, ..])
            .to_owned();

        let device = &context.device;
        let kernels = Kernels {
            im2col: ComputeKernel::new(
                device,
                "Qwen3-ASR conv patches",
                wgpu::include_wgsl!("gpu/im2col.wgsl"),
                &[true, false],
            ),
            time_major: ComputeKernel::new(
                device,
                "Qwen3-ASR time major",
                wgpu::include_wgsl!("gpu/time_major.wgsl"),
                &[true, false],
            ),
            place: ComputeKernel::new(
                device,
                "Qwen3-ASR place",
                wgpu::include_wgsl!("gpu/place.wgsl"),
                &[true, true, false],
            ),
        };

        Ok(Self {
            convs: [conv("conv2d1")?, conv("conv2d2")?, conv("conv2d3")?],
            conv_out: GpuTensor::from_ndarray(context, &conv_out_weight(weights, &config)?)?,
            positions: GpuTensor::from_ndarray(context, &positions)?,
            layers,
            meta,
            ln_post: GpuNormalization::LayerNorm(GpuLayerNorm::new(context, LAYER_NORM_EPS)),
            ln_post_weights: layer_norm(&format!("{PREFIX}ln_post"))?,
            projector,
            projector_width,
            ffn: GpuFeedForwardStd::new(context, Activation::Gelu)?,
            linear: GpuLinearLayer::new(context),
            kernels,
            context: context.clone(),
            config,
        })
    }

    /// Encodes `mel`, `[n_mels, frames]`, to `[audio tokens, output_dim]`.
    pub async fn forward(&self, mel: &ArrayView2<'_, f32>) -> Result<Array2<f32>> {
        let c = &self.config;
        let (n_mels, frames) = mel.dim();
        ensure!(
            n_mels == c.num_mel_bins,
            "the encoder takes {} mel bins, not {n_mels}",
            c.num_mel_bins
        );
        ensure!(frames > 0, "no audio to encode");
        let chunk = c.chunk_frames();
        let n_chunks = frames.div_ceil(chunk);
        let per_chunk = Qwen3AsrAudioConfig::positions_for(chunk);
        let last = frames - (n_chunks - 1) * chunk;
        let valid = (n_chunks - 1) * per_chunk + Qwen3AsrAudioConfig::positions_for(last);
        let window = window_len(c, frames);
        let n_windows = valid.div_ceil(window);
        let total = n_windows * window;
        let d = c.d_model;

        // Each chunk zero-padded to a whole second, channel-last `[freq, time, 1]`.
        let mut chunks = Array2::<f32>::zeros((n_chunks * n_mels, chunk));
        for i in 0..n_chunks {
            let start = i * chunk;
            let len = (frames - start).min(chunk);
            chunks
                .slice_mut(s![i * n_mels..(i + 1) * n_mels, ..len])
                .assign(&mel.slice(s![.., start..start + len]));
        }
        let mut mask = Array2::<f32>::zeros((n_windows, window));
        mask.as_slice_mut().unwrap()[..valid].fill(1.0);
        let mask = GpuTensor::from_ndarray(&self.context, &mask)?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);
        let (cmd, pool) = frame.resources();

        let hidden = pool.get(vec![n_windows, window, d]);
        let mut done = 0;
        while done < n_chunks {
            let n = CHUNKS_PER_PASS.min(n_chunks - done);
            let checkpoint = pool.checkpoint();
            let input = chunks.slice(s![done * n_mels..(done + n) * n_mels, ..]);
            let mut x = GpuTensor::from_ndarray(&self.context, &input.to_owned())?;
            let (mut h, mut w, mut channels) = (n_mels, chunk, 1);
            for conv in &self.convs {
                x = self.conv(cmd, pool, conv, &x, n, h, w, channels);
                (h, w, channels) = ((h - 1) / 2 + 1, (w - 1) / 2 + 1, conv.out_channels);
            }
            debug_assert_eq!(w, per_chunk);
            let rows = pool.get(vec![n * w, h * channels]);
            let info = [n as u32, h as u32, w as u32, channels as u32];
            self.kernels.time_major.encode(
                &self.context,
                cmd,
                &self.context.uniform_buffer(&info),
                &[&x, &rows],
                rows.num_elements(),
                256,
            );
            let steps = pool.get(vec![n * w, d]);
            self.linear.encode(cmd, &rows, &self.conv_out, &steps);
            self.place(cmd, &steps, done * per_chunk, n * w, valid, total, &hidden);
            pool.release_since(&checkpoint, &[&hidden]);
            done += n;
        }
        // The windows' padding past the last chunk.
        if n_chunks * per_chunk < total {
            let tail = total - n_chunks * per_chunk;
            // Every row placed is past `valid`, so `positions` stands in for
            // the steps, which are never read.
            let start = n_chunks * per_chunk;
            self.place(cmd, &self.positions, start, tail, valid, total, &hidden);
        }

        let checkpoint = pool.checkpoint();
        let mut current = hidden.clone();
        for layer in &self.layers {
            current = layer.forward(cmd, &current, &mask, None, None, &self.meta, pool)?;
            pool.release_since(&checkpoint, &[&current]);
        }
        let normed = pool.get(current.shape().to_vec());
        self.ln_post
            .encode(cmd, &self.ln_post_weights, &current, &normed);
        let up = pool.get(vec![n_windows, window, self.projector_width]);
        let out = pool.get(vec![n_windows, window, c.output_dim]);
        self.ffn.forward(cmd, &self.projector, &normed, &up, &out);
        frame.finish();

        let out = out.to_ndarray_3d::<f32>().await?;
        let out = out.into_shape_with_order((total, c.output_dim))?;
        Ok(out.slice(s![..valid, ..]).to_owned())
    }

    /// One convolution of `n` channel-last images, `[h, w, in_channels]`,
    /// with GELU: `[n, (h+1)/2, (w+1)/2, out]`.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        cmd: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        conv: &Conv,
        x: &GpuTensor,
        n: usize,
        h: usize,
        w: usize,
        in_channels: usize,
    ) -> GpuTensor {
        let (oh, ow) = ((h - 1) / 2 + 1, (w - 1) / 2 + 1);
        let rows = n * oh * ow;
        let patches = pool.get(vec![1, rows, 9 * in_channels]);
        let info = [
            n as u32,
            h as u32,
            w as u32,
            in_channels as u32,
            oh as u32,
            ow as u32,
            0,
            0,
        ];
        self.kernels.im2col.encode(
            &self.context,
            cmd,
            &self.context.uniform_buffer(&info),
            &[x, &patches],
            patches.num_elements(),
            256,
        );
        let out = pool.get(vec![1, rows, conv.out_channels]);
        self.ffn
            .encode_up(cmd, &conv.weight, &conv.bias, &patches, &out);
        out
    }

    /// See `gpu/place.wgsl`.
    #[allow(clippy::too_many_arguments)]
    fn place(
        &self,
        cmd: &mut kjarni_transformers::gpu::GpuEncoder,
        steps: &GpuTensor,
        offset: usize,
        count: usize,
        valid: usize,
        total: usize,
        hidden: &GpuTensor,
    ) {
        let d = self.config.d_model;
        let per_chunk = Qwen3AsrAudioConfig::positions_for(self.config.chunk_frames());
        let info = [
            offset as u32,
            count as u32,
            valid as u32,
            total as u32,
            d as u32,
            per_chunk as u32,
            0,
            0,
        ];
        self.kernels.place.encode(
            &self.context,
            cmd,
            &self.context.uniform_buffer(&info),
            &[steps, &self.positions, hidden],
            count * d,
            256,
        );
    }
}
