//! GPU-accelerated decoder generation backend.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use ndarray::{Array1, Array2, s};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, MapMode};

use crate::WgpuContext;
use crate::cache::Cache;
use crate::decoder::prelude::*;
use crate::gpu::cache::GpuKVCache;
use crate::gpu::{GpuFrameContext, GpuTensor};
use crate::gpu_ops::primitives::layout::slice_last_token::GpuLastTokenSlice;
use crate::gpu_ops::timeout::{GpuTimeoutConfig, GpuTimeoutError};
pub use crate::models::base::AutoregressiveLoop;
use crate::models::base::ModelInput;

/// Tokens a prefill sends to the GPU at a time, each piece finished before the
/// next is sent. On an RTX A2000, 512 tokens of Qwen3.5-4B take about 3 s;
/// 7,000 at once take 110 s, past the readback timeout, and no less in total.
const PREFILL_PIECE: usize = 512;

pub struct GpuDecoderBackend {
    context: Arc<WgpuContext>,
    last_token_slicer: GpuLastTokenSlice,
    /// The buffer logits are read back through, reused while its size fits.
    /// Held from the copy into it until it is read and unmapped: a second job
    /// on the same model copying into it while mapped is a wgpu error.
    staging: tokio::sync::Mutex<Option<Buffer>>,
    timeout_config: GpuTimeoutConfig,
}

impl GpuDecoderBackend {
    pub fn new(context: Arc<WgpuContext>) -> Result<Self> {
        Ok(Self {
            last_token_slicer: GpuLastTokenSlice::new(&context),
            context,
            staging: tokio::sync::Mutex::new(None),
            timeout_config: GpuTimeoutConfig::default(),
        })
    }

    pub fn with_timeout(
        context: Arc<WgpuContext>,
        timeout_config: GpuTimeoutConfig,
    ) -> Result<Self> {
        Ok(Self {
            last_token_slicer: GpuLastTokenSlice::new(&context),
            context,
            staging: tokio::sync::Mutex::new(None),
            timeout_config,
        })
    }

    pub fn context(&self) -> &Arc<WgpuContext> {
        &self.context
    }

    async fn forward_and_project(
        &self,
        model: &dyn DecoderLanguageModel,
        input: ModelInput<'_>,
        cache: &mut dyn Cache,
    ) -> Result<Array1<f32>> {
        let input_len = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        let ops = model
            .decoder_gpu_ops()
            .ok_or_else(|| anyhow!("model does not support gpu execution"))?;

        let gpu_cache = cache
            .as_any_mut()
            .downcast_mut::<GpuKVCache>()
            .ok_or_else(|| anyhow!("expected GpuKVCache for gpu backend"))?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);

        let cache_len = gpu_cache.get_seq_length();
        let logical_key_len = cache_len + input_len;

        let mask_size = match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => logical_key_len,
            AutoregressiveLoop::Legacy => gpu_cache.max_seq_len(),
        };

        let attention_mask = ops.get_attention_mask(&mut frame, logical_key_len, mask_size)?;

        let (encoder, pool) = frame.resources();

        let hidden_states = ops.decoder().forward(
            encoder,
            pool,
            input,
            &attention_mask,
            cache_len,
            Some(gpu_cache),
            None,
        )?;

        let (batch, _, hidden_dim) = hidden_states.dims3();
        let last_hidden = frame.pool_guard.get(vec![batch, 1, hidden_dim]);

        let (encoder, _pool) = frame.resources();
        self.last_token_slicer
            .encode(encoder, &hidden_states, &last_hidden);

        let logits = ops.project_to_logits(&mut frame, &last_hidden)?;

        let size = logits.buffer().size();
        let staging = self.lock_staging_buffer(size as usize).await;

        let (encoder, _pool) = frame.resources();
        encoder.copy_buffer_to_buffer(logits.buffer(), 0, &staging, 0, size);

        frame.finish();

        gpu_cache.increment_len(input_len);

        self.read_logits_from_staging(&staging).await
    }

    /// Runs `hidden`, `[1, rows, hidden]` rows that take the place of token
    /// embeddings (audio or image features spliced into a prompt), through the
    /// decoder after whatever the cache already holds, and returns the logits
    /// after its last row. In pieces, as [`DecoderGenerationBackend::prefill`]
    /// runs a long prompt.
    pub async fn prefill_hidden(
        &self,
        model: &dyn DecoderLanguageModel,
        hidden: ndarray::ArrayView3<'_, f32>,
        cache: &mut dyn Cache,
    ) -> Result<Array1<f32>> {
        let rows = hidden.shape()[1];
        if rows == 0 {
            return Err(anyhow!("cannot prefill with no rows"));
        }
        let mut logits = None;
        let mut start = 0;
        while start < rows {
            let end = (start + PREFILL_PIECE).min(rows);
            let piece = ModelInput::HiddenCpu(hidden.slice(s![.., start..end, ..]));
            logits = Some(self.forward_and_project(model, piece, cache).await?);
            start = end;
        }
        Ok(logits.expect("at least one row"))
    }

    async fn forward_all_positions(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &[u32],
        cache: &mut dyn Cache,
    ) -> Result<Array2<f32>> {
        let ops = model
            .decoder_gpu_ops()
            .ok_or_else(|| anyhow!("model does not support gpu execution"))?;

        let gpu_cache = cache
            .as_any_mut()
            .downcast_mut::<GpuKVCache>()
            .ok_or_else(|| anyhow!("expected GpuKVCache for gpu backend"))?;

        let tokens_array = Array2::from_shape_vec((1, tokens.len()), tokens.to_vec())?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);

        let cache_len = gpu_cache.get_seq_length();
        let logical_key_len = cache_len + tokens.len();

        let mask_size = match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => logical_key_len,
            AutoregressiveLoop::Legacy => gpu_cache.max_seq_len(),
        };

        let attention_mask = ops.get_attention_mask(&mut frame, logical_key_len, mask_size)?;

        let (encoder, pool) = frame.resources();
        let hidden_states = ops.decoder().forward(
            encoder,
            pool,
            ModelInput::TokensCpu(tokens_array.view()),
            &attention_mask,
            cache_len,
            Some(gpu_cache),
            None,
        )?;

        let logits = ops.project_to_logits(&mut frame, &hidden_states)?;
        let vocab = logits.shape()[2];

        // A pooled buffer can be larger than the tensor it holds.
        let size = (tokens.len() * vocab * std::mem::size_of::<f32>()) as u64;
        let staging = self.lock_staging_buffer(size as usize).await;

        let (encoder, _pool) = frame.resources();
        encoder.copy_buffer_to_buffer(logits.buffer(), 0, &staging, 0, size);

        frame.finish();

        gpu_cache.increment_len(tokens.len());

        let flat = self.read_logits_from_staging(&staging).await?;
        Ok(flat.into_shape_with_order((tokens.len(), vocab))?)
    }

    /// [`forward_all_positions`](Self::forward_all_positions), also reading
    /// back every position's final hidden state, with logits for only the
    /// last `logit_rows` positions.
    async fn forward_with_hidden(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &[u32],
        cache: &mut dyn Cache,
        logit_rows: usize,
    ) -> Result<(Array2<f32>, Array2<f32>)> {
        let ops = model
            .decoder_gpu_ops()
            .ok_or_else(|| anyhow!("model does not support gpu execution"))?;
        let gpu_cache = cache
            .as_any_mut()
            .downcast_mut::<GpuKVCache>()
            .ok_or_else(|| anyhow!("expected GpuKVCache for gpu backend"))?;
        let n = tokens.len();
        let rows = logit_rows.clamp(1, n);
        let tokens_array = Array2::from_shape_vec((1, n), tokens.to_vec())?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);

        let cache_len = gpu_cache.get_seq_length();
        let logical_key_len = cache_len + n;
        let mask_size = match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => logical_key_len,
            AutoregressiveLoop::Legacy => gpu_cache.max_seq_len(),
        };
        let attention_mask = ops.get_attention_mask(&mut frame, logical_key_len, mask_size)?;

        let (encoder, pool) = frame.resources();
        let hidden_states = ops.decoder().forward(
            encoder,
            pool,
            ModelInput::TokensCpu(tokens_array.view()),
            &attention_mask,
            cache_len,
            Some(gpu_cache),
            None,
        )?;
        let width = hidden_states.shape()[2];
        let f32_size = std::mem::size_of::<f32>() as u64;
        // The last rows are contiguous at the end of the hidden states.
        let tail = pool.get(vec![1, rows, width]);
        encoder.copy_buffer_to_buffer(
            hidden_states.buffer(),
            ((n - rows) * width) as u64 * f32_size,
            tail.buffer(),
            0,
            (rows * width) as u64 * f32_size,
        );
        let logits = ops.project_to_logits(&mut frame, &tail)?;
        let vocab = logits.shape()[2];

        let logit_bytes = (rows * vocab) as u64 * f32_size;
        let hidden_bytes = (n * width) as u64 * f32_size;
        let staging = self
            .lock_staging_buffer((logit_bytes + hidden_bytes) as usize)
            .await;
        let (encoder, _pool) = frame.resources();
        encoder.copy_buffer_to_buffer(logits.buffer(), 0, &staging, 0, logit_bytes);
        encoder.copy_buffer_to_buffer(
            hidden_states.buffer(),
            0,
            &staging,
            logit_bytes,
            hidden_bytes,
        );
        frame.finish();
        gpu_cache.increment_len(n);

        let flat = self.read_logits_from_staging(&staging).await?;
        let split = rows * vocab;
        let logits = flat
            .slice(s![..split])
            .to_owned()
            .into_shape_with_order((rows, vocab))?;
        let hidden = flat
            .slice(s![split..])
            .to_owned()
            .into_shape_with_order((n, width))?;
        Ok((logits, hidden))
    }

    async fn forward_only(
        &self,
        model: &dyn DecoderLanguageModel,
        input: ModelInput<'_>,
        cache: &mut dyn Cache,
    ) -> Result<()> {
        let input_len = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        let ops = model
            .decoder_gpu_ops()
            .ok_or_else(|| anyhow!("model does not support gpu execution"))?;

        let gpu_cache = cache
            .as_any_mut()
            .downcast_mut::<GpuKVCache>()
            .ok_or_else(|| anyhow!("expected GpuKVCache for gpu backend"))?;

        let pool = self.context.get_inference_pool();
        let pool_guard = pool.lock().await;
        let mut frame = GpuFrameContext::new(&self.context, pool_guard);

        let cache_len = gpu_cache.get_seq_length();
        let logical_key_len = cache_len + input_len;

        let mask_size = match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => logical_key_len,
            AutoregressiveLoop::Legacy => gpu_cache.max_seq_len(),
        };

        let attention_mask = ops.get_attention_mask(&mut frame, logical_key_len, mask_size)?;

        let (encoder, pool) = frame.resources();
        let _ = ops.decoder().forward(
            encoder,
            pool,
            input,
            &attention_mask,
            cache_len,
            Some(gpu_cache),
            None,
        )?;

        frame.finish();
        gpu_cache.increment_len(input_len);

        Ok(())
    }

    /// The staging buffer, `required_bytes` long, locked until the guard is
    /// dropped. A buffer of another size is replaced.
    async fn lock_staging_buffer(
        &self,
        required_bytes: usize,
    ) -> tokio::sync::MappedMutexGuard<'_, Buffer> {
        let mut guard = self.staging.lock().await;
        if guard
            .as_ref()
            .is_none_or(|b| b.size() != required_bytes as u64)
        {
            *guard = Some(self.context.device.create_buffer(&BufferDescriptor {
                label: Some("logits staging buffer"),
                size: required_bytes as u64,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        tokio::sync::MutexGuard::map(guard, |b| b.as_mut().expect("just set"))
    }

    async fn read_logits_from_staging(&self, buffer: &Buffer) -> Result<Array1<f32>> {
        let slice = buffer.slice(..);

        let (tx, mut rx) = tokio::sync::oneshot::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        let start = crate::utils::time::Instant::now();
        let map_result;

        loop {
            // Native blocks in the driver until the GPU signals, so the result is
            // picked up the moment it exists. A browser cannot block: it polls,
            // and yields to the event loop that completes the mapping.
            #[cfg(not(target_arch = "wasm32"))]
            let poll = wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(self.timeout_config.timeout.saturating_sub(start.elapsed())),
            };
            #[cfg(target_arch = "wasm32")]
            let poll = wgpu::PollType::Poll;

            match self.context.device.poll(poll) {
                Ok(_) | Err(wgpu::PollError::Timeout) => {}
                Err(e) => {
                    return Err(anyhow!("gpu poll failed: {:?}", e));
                }
            }

            match rx.try_recv() {
                Ok(result) => {
                    map_result = Some(result);
                    break;
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {}
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    return Err(anyhow!("buffer mapping channel closed unexpectedly"));
                }
            }

            let elapsed = start.elapsed();
            if elapsed >= self.timeout_config.timeout {
                return Err(GpuTimeoutError {
                    operation: "buffer_map_read".to_string(),
                    elapsed,
                    timeout: self.timeout_config.timeout,
                }
                .into());
            }

            #[cfg(target_arch = "wasm32")]
            tokio::time::sleep(self.timeout_config.poll_interval).await;
        }

        map_result
            .ok_or_else(|| anyhow!("buffer mapping did not complete"))?
            .map_err(|e| anyhow!("buffer mapping failed: {:?}", e))?;

        let data = slice.get_mapped_range()?;
        let vec_data: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        buffer.unmap();
        self.context.check_out_of_memory()?;

        Ok(Array1::from_vec(vec_data))
    }
}

#[async_trait]
impl DecoderGenerationBackend for GpuDecoderBackend {
    type DecodeToken = GpuTensor;

    fn new_decode_token(&self) -> Result<Self::DecodeToken> {
        let token_ndarray = Array2::<u32>::zeros((1, 1));
        GpuTensor::from_ndarray(&self.context, &token_ndarray)
    }

    fn update_decode_token(&self, tensor: &mut Self::DecodeToken, new_token_id: u32) -> Result<()> {
        self.context
            .queue
            .write_buffer(tensor.buffer(), 0, bytemuck::cast_slice(&[new_token_id]));
        Ok(())
    }

    async fn prefill(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &Array2<u32>,
        cache: &mut dyn Cache,
    ) -> Result<Array1<f32>> {
        if tokens.is_empty() {
            return Err(anyhow!("cannot prefill with empty tokens"));
        }

        let prompt_len = tokens.shape()[1];

        log::debug!(
            "gpu prefill: {} tokens, strategy={:?}",
            prompt_len,
            model.autoregressive_loop()
        );

        match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => {
                // In pieces, each waited for: one submission for a long prompt can
                // outlast the readback timeout, and costs no less in total.
                let mut logits = None;
                let mut start = 0;
                while start < prompt_len {
                    let end = (start + PREFILL_PIECE).min(prompt_len);
                    let piece = ModelInput::TokensCpu(tokens.slice(s![.., start..end]));
                    logits = Some(self.forward_and_project(model, piece, cache).await?);
                    start = end;
                }
                Ok(logits.expect("a non-empty prompt"))
            }
            AutoregressiveLoop::Legacy => {
                let last_idx = prompt_len - 1;

                // stuff cache with context tokens (no logits needed)
                if last_idx > 0 {
                    let context_tokens = tokens.slice(s![.., 0..last_idx]);
                    let context_input = ModelInput::TokensCpu(context_tokens);
                    self.forward_only(model, context_input, cache).await?;
                }

                // get logits from last token only
                let last_token = tokens.slice(s![.., last_idx..]);
                let last_input = ModelInput::TokensCpu(last_token);
                self.forward_and_project(model, last_input, cache).await
            }
        }
    }

    /// The pipelined prefill already starts where the cache stands, so
    /// continuing from a warm cache is [`prefill`](Self::prefill) on the new
    /// tokens. The legacy loop has no offset path, as on the CPU.
    async fn prefill_at(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &Array2<u32>,
        start_pos: usize,
        cache: &mut dyn Cache,
    ) -> Result<Array1<f32>> {
        if start_pos == 0 {
            return self.prefill(model, tokens, cache).await;
        }
        if cache.get_seq_length() != start_pos {
            return Err(anyhow!(
                "prefill at {start_pos} on a cache holding {} tokens",
                cache.get_seq_length()
            ));
        }
        match model.autoregressive_loop() {
            AutoregressiveLoop::Pipelined => self.prefill(model, tokens, cache).await,
            AutoregressiveLoop::Legacy => Err(anyhow!(
                "prefix reuse is not supported for the legacy autoregressive loop"
            )),
        }
    }

    async fn forward_batch(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &[u32],
        cache: &mut dyn Cache,
    ) -> Result<Array2<f32>> {
        self.forward_all_positions(model, tokens, cache).await
    }

    async fn forward_batch_with_hidden(
        &self,
        model: &dyn DecoderLanguageModel,
        tokens: &[u32],
        cache: &mut dyn Cache,
        logit_rows: usize,
    ) -> Result<(Array2<f32>, Array2<f32>)> {
        self.forward_with_hidden(model, tokens, cache, logit_rows)
            .await
    }

    async fn decode_one(
        &self,
        model: &dyn DecoderLanguageModel,
        token_tensor: &Self::DecodeToken,
        _seq_len: usize,
        cache: &mut dyn Cache,
    ) -> Result<Array1<f32>> {
        let input = ModelInput::TokensGpu(token_tensor);
        self.forward_and_project(model, input, cache).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_ops::timeout::GpuTimeoutConfig;
    use std::time::Duration;
    async fn get_test_context() -> Arc<WgpuContext> {
        WgpuContext::new()
            .await
            .expect("Failed to create WgpuContext")
    }
    #[test]
    fn test_model_input_size_extraction() {
        let tokens = Array2::from_shape_vec((1, 5), vec![1u32, 2, 3, 4, 5]).unwrap();
        let input = ModelInput::TokensCpu(tokens.view());

        let size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            _ => 0,
        };
        assert_eq!(size, 5);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_gpu_decoder_backend_new() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx);

        assert!(backend.is_ok());
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_gpu_decoder_backend_with_timeout() {
        let ctx = get_test_context().await;
        let timeout_config = GpuTimeoutConfig {
            timeout: Duration::from_secs(30),
            poll_interval: Duration::from_millis(5),
        };

        let backend = GpuDecoderBackend::with_timeout(ctx, timeout_config);

        assert!(backend.is_ok());
        let backend = backend.unwrap();
        assert_eq!(backend.timeout_config.timeout, Duration::from_secs(30));
        assert_eq!(
            backend.timeout_config.poll_interval,
            Duration::from_millis(5)
        );
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_gpu_decoder_backend_context_getter() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx.clone()).unwrap();

        assert!(Arc::ptr_eq(&ctx, backend.context()));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_new_decode_token() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let token = backend.new_decode_token();

        assert!(token.is_ok());
        let token = token.unwrap();
        assert_eq!(token.shape(), &[1, 1]);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_new_decode_token_initial_value() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let token = backend.new_decode_token().unwrap();

        let downloaded: Array2<u32> = token.to_ndarray_2d().await.unwrap();
        assert_eq!(downloaded[[0, 0]], 0);
    }
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_update_decode_token() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let mut token = backend.new_decode_token().unwrap();

        let result = backend.update_decode_token(&mut token, 42);
        assert!(result.is_ok());

        // Verify the update
        let downloaded: Array2<u32> = token.to_ndarray_2d().await.unwrap();
        assert_eq!(downloaded[[0, 0]], 42);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_update_decode_token_multiple_times() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let mut token = backend.new_decode_token().unwrap();

        // Update multiple times
        backend.update_decode_token(&mut token, 100).unwrap();
        backend.update_decode_token(&mut token, 200).unwrap();
        backend.update_decode_token(&mut token, 300).unwrap();

        let downloaded: Array2<u32> = token.to_ndarray_2d().await.unwrap();
        assert_eq!(downloaded[[0, 0]], 300);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_update_decode_token_max_value() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let mut token = backend.new_decode_token().unwrap();

        backend.update_decode_token(&mut token, u32::MAX).unwrap();

        let downloaded: Array2<u32> = token.to_ndarray_2d().await.unwrap();
        assert_eq!(downloaded[[0, 0]], u32::MAX);
    }
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn staging_buffer_is_reused_at_one_size_and_replaced_at_another() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let first = backend.lock_staging_buffer(1024).await.clone();
        assert_eq!(first.size(), 1024);
        let again = backend.lock_staging_buffer(1024).await.clone();
        assert!(again == first, "the same buffer is reused");
        let bigger = backend.lock_staging_buffer(2048).await.clone();
        assert_eq!(bigger.size(), 2048);
        assert!(bigger != first, "a new buffer replaces it");
    }

    /// While one job holds the staging buffer, from its copy until its
    /// readback, another waits for it rather than copying into it mapped.
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn staging_buffer_is_held_until_released() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let held = backend.lock_staging_buffer(1024).await;
        let waiting = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            backend.lock_staging_buffer(1024),
        )
        .await;
        assert!(
            waiting.is_err(),
            "a second job got the buffer while it was held"
        );
        drop(held);
        let free = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            backend.lock_staging_buffer(1024),
        )
        .await;
        assert!(free.is_ok());
    }

    #[test]
    fn test_model_input_size_extraction_tokens_cpu() {
        let tokens = Array2::from_shape_vec((1, 5), vec![1u32, 2, 3, 4, 5]).unwrap();
        let input = ModelInput::TokensCpu(tokens.view());

        let size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        assert_eq!(size, 5);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_model_input_size_extraction_tokens_gpu() {
        let ctx = get_test_context().await;
        let tokens = Array2::from_shape_vec((1, 7), vec![1u32, 2, 3, 4, 5, 6, 7]).unwrap();
        let gpu_tokens = GpuTensor::from_ndarray(&ctx, &tokens).unwrap();
        let input = ModelInput::TokensGpu(&gpu_tokens);

        let size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        assert_eq!(size, 7);
    }

    #[test]
    fn test_model_input_size_extraction_hidden_cpu() {
        let hidden = ndarray::Array3::from_shape_vec((1, 10, 64), vec![0.0f32; 640]).unwrap();
        let input = ModelInput::HiddenCpu(hidden.view());

        let size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        assert_eq!(size, 10);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_model_input_size_extraction_hidden_gpu() {
        let ctx = get_test_context().await;
        let hidden = ndarray::Array3::from_shape_vec((1, 12, 64), vec![0.0f32; 768]).unwrap();
        let gpu_hidden = GpuTensor::from_ndarray(&ctx, &hidden).unwrap();
        let input = ModelInput::HiddenGpu(&gpu_hidden);

        let size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[1],
            ModelInput::TokensGpu(t) => t.shape()[1],
            ModelInput::HiddenGpu(t) => t.shape()[1],
            ModelInput::HiddenCpu(t) => t.shape()[1],
        };

        assert_eq!(size, 12);
    }

    #[test]
    fn test_model_input_batch_size() {
        let tokens = Array2::from_shape_vec((4, 5), vec![0u32; 20]).unwrap();
        let input = ModelInput::TokensCpu(tokens.view());

        let batch_size = match &input {
            ModelInput::TokensCpu(t) => t.shape()[0],
            ModelInput::TokensGpu(t) => t.shape()[0],
            ModelInput::HiddenGpu(t) => t.shape()[0],
            ModelInput::HiddenCpu(t) => t.shape()[0],
        };

        assert_eq!(batch_size, 4);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_default_timeout_config() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        // Default config should be reasonable
        assert!(backend.timeout_config.timeout.as_secs() > 0);
        assert!(backend.timeout_config.poll_interval.as_millis() > 0);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_custom_timeout_config_preserved() {
        let ctx = get_test_context().await;
        let config = GpuTimeoutConfig {
            timeout: Duration::from_secs(60),
            poll_interval: Duration::from_millis(10),
        };

        let backend = GpuDecoderBackend::with_timeout(ctx, config).unwrap();

        assert_eq!(backend.timeout_config.timeout, Duration::from_secs(60));
        assert_eq!(
            backend.timeout_config.poll_interval,
            Duration::from_millis(10)
        );
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_staging_buffer_small_size() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let buffer = backend.lock_staging_buffer(4).await;
        assert_eq!(buffer.size(), 4);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_staging_buffer_large_size() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        let buffer = backend.lock_staging_buffer(1024 * 1024).await;
        assert_eq!(buffer.size(), 1024 * 1024);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_multiple_backends_independent() {
        let ctx = get_test_context().await;

        let backend1 = GpuDecoderBackend::new(ctx.clone()).unwrap();
        let backend2 = GpuDecoderBackend::new(ctx.clone()).unwrap();

        // Each has its own buffer: holding one does not block the other.
        let held1 = backend1.lock_staging_buffer(1024).await;
        let held2 = backend2.lock_staging_buffer(2048).await;
        assert_eq!(held1.size(), 1024);
        assert_eq!(held2.size(), 2048);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn test_decode_token_sequence() {
        let ctx = get_test_context().await;
        let backend = GpuDecoderBackend::new(ctx).unwrap();

        // Simulate a decode sequence
        let mut token = backend.new_decode_token().unwrap();

        let sequence = [101u32, 2003, 1037, 3231, 102]; // "this is a test"
        for &tok in &sequence {
            backend.update_decode_token(&mut token, tok).unwrap();

            // Verify each update
            let downloaded: Array2<u32> = token.to_ndarray_2d().await.unwrap();
            assert_eq!(downloaded[[0, 0]], tok);
        }
    }
}
