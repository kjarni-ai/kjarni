use kjarni_transformers::LoadedEmbeddings;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use kjarni_transformers::Device;
use ndarray::{Array1, Array2, Array3};
use tokenizers::Tokenizer;

use kjarni_transformers::{
    ChatTemplate, WgpuContext,
    cache::Cache,
    common::{DecodingStrategy, GenerationConfig, HFGenerationDefaults, SamplingParams},
    decoder::prelude::*,
    loaders::LoadedRoPE,
    models::base::{AutoregressiveLoop, ModelLoadConfig},
    models::{LanguageModel, ModelType},
    pipeline::{DecoderModelFactory, DecoderPipeline},
    traits::{InferenceModel, ModelConfig, ModelLayout, ModelMetadata},
    weights::ModelWeights,
};

use super::cache::HybridCache;
use super::config::Qwen3_5Config;
use super::cpu_decoder::Qwen3_5CpuDecoder;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use super::gpu_decoder::Qwen3_5GpuDecoder;
use super::mtp::Qwen3_5Mtp;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
use kjarni_transformers::gpu::{GpuFrameContext, GpuTensor};

/// Qwen 3.5: Qwen's hybrid decoder, three Gated DeltaNet layers to every
/// attention layer. Text only; a multimodal checkpoint loads its decoder.
pub struct Qwen3_5Model {
    pipeline: DecoderPipeline,
    tokenizer: Tokenizer,
    config: Arc<Qwen3_5Config>,
    chat_template: Option<Box<dyn ChatTemplate>>,
    generation_defaults: Option<HFGenerationDefaults>,
}

impl DecoderModelFactory for Qwen3_5Model {
    type Config = Qwen3_5Config;

    fn load_config(weights: &ModelWeights) -> Result<Arc<Self::Config>> {
        Qwen3_5Config::from_weights(weights)
    }

    fn rope_metadata(config: &Self::Config) -> ModelMetadata {
        ModelMetadata {
            head_dim: config.rotary_dim,
            ..config.metadata()
        }
    }

    fn build_backends(
        weights: &ModelWeights,
        _meta: &ModelMetadata,
        _layout: &ModelLayout,
        rope: &LoadedRoPE,
        load_config: ModelLoadConfig,
        context: Option<&Arc<WgpuContext>>,
        device: Device,
        embeddings: &LoadedEmbeddings,
    ) -> Result<(Option<Box<dyn CpuDecoder>>, Option<Box<dyn GpuDecoder>>)> {
        let config = Qwen3_5Config::from_weights(weights)?;
        // The browser's CPU build has no GPU decoder to share them with.
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-gpu")))]
        let _ = embeddings;
        if device.is_gpu() {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
            {
                let context =
                    context.ok_or_else(|| anyhow!("Qwen 3.5 on the GPU needs a GPU context"))?;
                let rope = rope
                    .gpu
                    .clone()
                    .ok_or_else(|| anyhow!("Qwen 3.5 on the GPU needs the rotary tables there"))?;
                let decoder = Qwen3_5GpuDecoder::new(
                    context,
                    weights,
                    config,
                    rope,
                    &load_config,
                    embeddings,
                )?;
                return Ok((None, Some(Box::new(decoder))));
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "wasm-gpu")))]
            {
                let _ = context;
                return Err(anyhow!("GPU decoding is not available in WebAssembly"));
            }
        }
        let decoder = Qwen3_5CpuDecoder::new(
            weights,
            config,
            rope.cpu.clone(),
            load_config.target_dtype,
            load_config.multi_token_prediction,
        )?;
        Ok((Some(Box::new(decoder)), None))
    }

    fn new_from_pipeline(
        pipeline: DecoderPipeline,
        tokenizer: Tokenizer,
        config: Arc<Qwen3_5Config>,
        _model_type: Option<ModelType>,
        generation_defaults: Option<HFGenerationDefaults>,
        chat_template: Option<Box<dyn ChatTemplate>>,
    ) -> Self {
        Self {
            pipeline,
            tokenizer,
            config,
            chat_template,
            generation_defaults,
        }
    }
}

impl Qwen3_5Model {
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_registry(
        model_type: ModelType,
        cache_dir: Option<PathBuf>,
        device: Device,
        context: Option<Arc<WgpuContext>>,
        load_config: Option<ModelLoadConfig>,
    ) -> Result<Self> {
        kjarni_transformers::pipeline::DecoderLoader::load_from_registry::<Self>(
            model_type,
            cache_dir,
            device,
            context,
            load_config,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(
        model_path: &Path,
        device: Device,
        context: Option<Arc<WgpuContext>>,
        load_config: Option<ModelLoadConfig>,
        model_type: Option<ModelType>,
    ) -> Result<Self> {
        kjarni_transformers::pipeline::DecoderLoader::load_from_pretrained::<Self>(
            model_path,
            device,
            context,
            load_config,
            model_type,
        )
    }

    pub fn config(&self) -> &Arc<Qwen3_5Config> {
        &self.config
    }
    pub fn pipeline(&self) -> &DecoderPipeline {
        &self.pipeline
    }

    /// Runs a prompt that holds images through the model on the CPU, adding
    /// it to `cache`, and returns the logits of each of its tokens, `[tokens,
    /// vocab]`. Each image is a run of `<|image_pad|>` tokens in `ids`, as long
    /// as the image's rows from `vision`
    /// ([`image_placeholder`](super::vision::image_placeholder) writes it), and
    /// takes those rows in place of the tokens' embeddings. The tokens take
    /// positions on the image's grid, and later tokens, this prompt's or the
    /// ones decoded after it with the same cache, continue past them.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_with_images(
        &self,
        vision: &super::vision::Qwen3_5Vision,
        ids: &[u32],
        images: &[super::vision::ImagePatches],
        cache: &mut dyn Cache,
    ) -> Result<Array2<f32>> {
        use super::vision::{image_positions, place_images};
        let ops: &dyn CpuDecoderOps = self;
        let past = cache.get_seq_length();
        let hybrid = cache
            .as_any_mut()
            .downcast_mut::<HybridCache>()
            .ok_or_else(|| anyhow!("images run on the CPU, with the model's CPU cache"))?;
        let merge = vision.config.spatial_merge_size;
        let grids: Vec<[usize; 3]> = images.iter().map(|i| i.grid).collect();
        let positions = image_positions(
            ids,
            vision.tokens.image,
            &grids,
            merge,
            hybrid.position_of(past),
        )?;
        let rows = images
            .iter()
            .map(|image| vision.forward(image))
            .collect::<Result<Vec<_>>>()?;

        let tokens = Array2::from_shape_vec((1, ids.len()), ids.to_vec())?;
        let embedded = ops.embed(&tokens, past)?;
        let mut embedded = embedded.index_axis_move(ndarray::Axis(0), 0);
        place_images(&mut embedded, ids, vision.tokens.image, &rows)?;
        hybrid.set_positions(positions);

        let hidden = embedded.insert_axis(ndarray::Axis(0));
        let mask = ops.get_attention_mask(ids.len(), past)?;
        let out = ops.decoder().forward_layers(
            &hidden,
            &mask,
            past,
            Some(cache),
            0,
            ops.decoder().num_layers(),
        )?;
        let out = ops.decoder().final_norm(&out)?;
        Ok(ops
            .project_to_logits(&out)?
            .index_axis_move(ndarray::Axis(0), 0))
    }
}

impl InferenceModel for Qwen3_5Model {
    fn device(&self) -> Device {
        self.pipeline.plan().layers
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    fn context(&self) -> Option<Arc<WgpuContext>> {
        self.pipeline.context().cloned()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl LanguageModel for Qwen3_5Model {
    fn new_cache(
        &self,
        batch_size: usize,
        max_len: usize,
        _beams: usize,
    ) -> Result<Box<dyn Cache>> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        if self.pipeline.gpu_decoder().is_some() {
            let context = self
                .context()
                .ok_or_else(|| anyhow!("GPU context required"))?;
            let kv_dtype = self
                .pipeline
                .gpu_decoder()
                .map_or(kjarni_transformers::gpu::DType::F32, |d| d.kv_cache_dtype());
            return Ok(Box::new(Qwen3_5GpuDecoder::new_cache(
                &context,
                &self.config,
                batch_size,
                max_len,
                kv_dtype,
            )?));
        }
        Ok(Box::new(HybridCache::new(
            &Qwen3_5CpuDecoder::cache_dims(&self.config),
            batch_size,
            max_len,
        )))
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
    fn num_heads(&self) -> usize {
        self.config.num_attention_heads
    }
    fn bos_token_id(&self) -> Option<u32> {
        self.config.bos_token_id
    }
    fn eos_token_ids(&self) -> Option<Vec<u32>> {
        Some(self.config.eos_token_id.clone())
    }
    fn eos_token_id(&self) -> Option<u32> {
        self.config.eos_token_id.first().copied()
    }
    fn pad_token_id(&self) -> Option<u32> {
        self.config.pad_token_id
    }
    fn kv_bytes_per_token(&self) -> Option<usize> {
        let meta = self.config.metadata();
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        let element = self
            .pipeline
            .gpu_decoder()
            .map_or(4, |d| d.kv_cache_dtype().size_of());
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-gpu")))]
        let element = 4;
        Some(
            2 * self.config.num_full_attention_layers()
                * meta.num_kv_heads
                * meta.head_dim
                * element,
        )
    }
    fn context_size(&self) -> usize {
        self.config.max_position_embeddings
    }
    fn forced_bos_token_id(&self) -> Option<u32> {
        None
    }
    fn forced_eos_token_id(&self) -> Option<u32> {
        None
    }
    fn stop_token_ids(&self) -> std::collections::HashSet<u32> {
        let mut set: std::collections::HashSet<u32> =
            self.config.eos_token_id.iter().copied().collect();
        if let Some(im_end) = self.tokenizer.token_to_id("<|im_end|>") {
            set.insert(im_end);
        }
        set
    }
}

#[async_trait]
impl DecoderLanguageModel for Qwen3_5Model {
    fn decoder_cpu_ops(&self) -> Option<&dyn CpuDecoderOps> {
        self.pipeline
            .cpu_decoder()
            .map(|_| self as &dyn CpuDecoderOps)
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    fn decoder_gpu_ops(&self) -> Option<&dyn GpuDecoderOps> {
        self.pipeline
            .gpu_decoder()
            .map(|_| self as &dyn GpuDecoderOps)
    }
    fn multi_token_prediction(&self) -> Option<&dyn MultiTokenPrediction> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        if self.gpu_decoder().is_some_and(|d| d.has_mtp()) {
            return Some(self);
        }
        self.cpu_decoder()?.mtp.as_ref()?;
        Some(self)
    }

    fn autoregressive_loop(&self) -> AutoregressiveLoop {
        AutoregressiveLoop::Pipelined
    }
    fn chat_template(&self) -> Option<&dyn ChatTemplate> {
        self.chat_template.as_deref()
    }
    /// The model card's settings for its default, non-thinking mode.
    fn get_default_generation_config(&self) -> GenerationConfig {
        if let Some(d) = &self.generation_defaults {
            return d
                .clone()
                .into_generation_config(self.config.max_position_embeddings);
        }
        GenerationConfig {
            max_new_tokens: Some(512),
            max_length: self.config.max_position_embeddings,
            min_length: 0,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: 0,
            add_bos_token: false,
            strategy: DecodingStrategy::Sample(SamplingParams {
                temperature: 0.7,
                top_k: Some(20),
                top_p: Some(0.8),
                min_p: None,
            }),
            speculation: None,
            constraint: None,
            seed: None,
        }
    }
}

impl Qwen3_5Model {
    fn cpu_decoder(&self) -> Option<&Qwen3_5CpuDecoder> {
        self.pipeline
            .cpu_decoder()
            .and_then(|d| d.as_any().downcast_ref::<Qwen3_5CpuDecoder>())
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    fn gpu_decoder(&self) -> Option<&Qwen3_5GpuDecoder> {
        self.pipeline
            .gpu_decoder()
            .and_then(|d| d.as_any().downcast_ref::<Qwen3_5GpuDecoder>())
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
    async fn gpu_mtp_forward(
        &self,
        decoder: &Qwen3_5GpuDecoder,
        hidden: &Array2<f32>,
        tokens: &[u32],
        cache: &mut dyn Cache,
    ) -> Result<(Array1<f32>, Array1<f32>)> {
        use kjarni_transformers::gpu::GpuKVCache;
        use kjarni_transformers::models::base::ModelInput;
        let cache = cache
            .as_any_mut()
            .downcast_mut::<GpuKVCache>()
            .ok_or_else(|| anyhow!("the head on the GPU needs a GPU cache"))?;
        let context = self
            .context()
            .ok_or_else(|| anyhow!("GPU context required"))?;
        let n = tokens.len();
        let width = hidden.ncols();
        let ids = Array2::from_shape_vec((1, n), tokens.to_vec())?;
        let hidden = GpuTensor::from_ndarray(&context, &hidden.as_standard_layout().to_owned())?;

        let pool = context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&context, pool_guard);
        let key_len = cache.get_seq_length() + n;
        let mask = GpuDecoderOps::get_attention_mask(self, &mut frame, key_len, key_len)?;
        let (encoder, pool) = frame.resources();
        let out = decoder.mtp_forward(
            encoder,
            pool,
            ModelInput::TokensCpu(ids.view()),
            &hidden,
            &mask,
            cache,
        )?;
        let last = pool.get(vec![1, 1, width]);
        let f32_size = std::mem::size_of::<f32>() as u64;
        encoder.copy_buffer_to_buffer(
            out.buffer(),
            ((n - 1) * width) as u64 * f32_size,
            last.buffer(),
            0,
            width as u64 * f32_size,
        );
        let logits = GpuDecoderOps::project_to_logits(self, &mut frame, &last)?;
        frame.finish();
        cache.increment_len(n);
        let logits = logits.to_ndarray_3d::<f32>().await?;
        let last = last.to_ndarray_3d::<f32>().await?;
        Ok((
            logits.into_shape_with_order(self.vocab_size())?,
            last.into_shape_with_order(width)?,
        ))
    }
}

#[async_trait]
impl MultiTokenPrediction for Qwen3_5Model {
    fn new_mtp_cache(&self, capacity: usize) -> Result<Box<dyn Cache>> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        if let Some(decoder) = self.gpu_decoder() {
            return Ok(Box::new(decoder.new_mtp_cache(capacity)?));
        }
        Ok(Qwen3_5Mtp::new_cache(&self.config, capacity))
    }

    async fn mtp_forward(
        &self,
        hidden: &Array2<f32>,
        tokens: &[u32],
        cache: &mut dyn Cache,
    ) -> Result<(Array1<f32>, Array1<f32>)> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
        if let Some(decoder) = self.gpu_decoder() {
            return self.gpu_mtp_forward(decoder, hidden, tokens, cache).await;
        }
        let decoder = self
            .cpu_decoder()
            .ok_or_else(|| anyhow!("the multi-token-prediction head runs on the CPU"))?;
        let head = decoder
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow!("the multi-token-prediction head is not loaded"))?;
        let ids = Array2::from_shape_vec((1, tokens.len()), tokens.to_vec())?;
        let embedded = CpuDecoderOps::embed(self, &ids, cache.get_seq_length())?
            .index_axis_move(ndarray::Axis(0), 0);
        let out = head.forward(&embedded, hidden, cache, &decoder.rope)?;
        let last = out.row(out.nrows() - 1).to_owned();
        let logits = CpuDecoderOps::project_to_logits(
            self,
            &last
                .clone()
                .insert_axis(ndarray::Axis(0))
                .insert_axis(ndarray::Axis(0)),
        )?;
        Ok((logits.into_shape_with_order(self.vocab_size())?, last))
    }
}

impl CpuDecoderOps for Qwen3_5Model {
    fn decoder(&self) -> &dyn CpuDecoder {
        self.pipeline
            .cpu_decoder()
            .expect("decoder_cpu_ops only hands this out with a CPU decoder")
    }
    fn project_to_logits(&self, h: &Array3<f32>) -> Result<Array3<f32>> {
        self.pipeline.lm_head().forward_cpu(h)
    }
    fn get_attention_mask(&self, seq: usize, past: usize) -> Result<Array2<f32>> {
        Ok(kjarni_transformers::utils::create_causal_mask(
            seq,
            seq + past,
        ))
    }
    fn embed(&self, tokens: &Array2<u32>, pos: usize) -> Result<Array3<f32>> {
        self.pipeline.embeddings().embed_cpu(tokens, None, pos)
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-gpu"))]
impl GpuDecoderOps for Qwen3_5Model {
    fn decoder(&self) -> &dyn GpuDecoder {
        self.pipeline
            .gpu_decoder()
            .expect("decoder_gpu_ops only hands this out with a GPU decoder")
    }
    /// A padding mask: the attention kernels add causality themselves.
    fn get_attention_mask(
        &self,
        ctx: &mut GpuFrameContext,
        seq: usize,
        max: usize,
    ) -> Result<GpuTensor> {
        let mask: Vec<f32> = (0..max).map(|i| if i < seq { 1.0 } else { 0.0 }).collect();
        GpuTensor::create(ctx.context, &mask, vec![1, max], "AttentionMask")
    }
    fn project_to_logits(&self, ctx: &mut GpuFrameContext, h: &GpuTensor) -> Result<GpuTensor> {
        let lm = self.pipeline.lm_head();
        anyhow::ensure!(
            lm.has_gpu(),
            "Qwen 3.5 on the GPU needs its LM head there too"
        );
        let (encoder, pool) = ctx.resources();
        lm.forward_gpu(encoder, pool, h)
    }
}
