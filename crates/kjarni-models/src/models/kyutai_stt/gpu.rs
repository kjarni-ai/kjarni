//! The Kyutai language model's transformer on the GPU, one step at a time:
//! the same computation as the CPU layers in [`super::lm`], with each layer's
//! keys and values in a ring of `context` rows that stays on the GPU.

use std::sync::Arc;

use anyhow::{Context, Result};
use kjarni_transformers::{
    WgpuContext,
    gpu::{
        ComputeKernel, GpuFrameContext, GpuTensor, GpuTensorPool,
        normalization::{GpuRMSNorm, GpuRMSNormWeights},
    },
    gpu_ops::primitives::{add::GpuAdd, linear::GpuLinearLayer},
    tensor::DType,
    weights::ModelWeights,
};
use ndarray::Array2;

use super::config::TransformerConfig;

/// Kyutai's RMSNorm epsilon.
const RMS_EPS: f32 = 1e-8;
/// Keys `attend.wgsl` holds scores for.
const MAX_CONTEXT: usize = 1024;

struct Layer {
    norm1: GpuRMSNormWeights,
    in_proj: GpuTensor,
    out_proj: GpuTensor,
    norm2: GpuRMSNormWeights,
    gate_in: GpuTensor,
    gate_out: GpuTensor,
    /// `[context, d_model]`, position `p` in row `p % context`.
    keys: GpuTensor,
    values: GpuTensor,
}

struct Kernels {
    rope_store: ComputeKernel,
    attend: ComputeKernel,
    silu_gate: ComputeKernel,
}

pub struct GpuTrunk {
    context: Arc<WgpuContext>,
    config: TransformerConfig,
    layers: Vec<Layer>,
    out_norm: GpuRMSNormWeights,
    text_linear: GpuTensor,
    /// The gating's inner width.
    hidden: usize,
    /// Positions run so far.
    position: usize,
    pool: tokio::sync::Mutex<GpuTensorPool>,
    norm: GpuRMSNorm,
    linear: GpuLinearLayer,
    add: GpuAdd,
    kernels: Kernels,
}

impl GpuTrunk {
    pub fn load(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        config: &TransformerConfig,
        dtype: Option<DType>,
    ) -> Result<Self> {
        anyhow::ensure!(
            config.context <= MAX_CONTEXT,
            "the GPU attention takes a context of up to {MAX_CONTEXT} steps"
        );
        let d = config.d_model;
        let matrix = |name: &str| {
            GpuTensor::from_model_weights(context, weights, name, dtype, name)
                .with_context(|| format!("loading {name}"))
        };
        let norm = |name: &str| -> Result<GpuRMSNormWeights> {
            let w = weights.get_typed_tensor(name)?.to_array1_f32()?;
            GpuRMSNormWeights::new(GpuTensor::from_ndarray(context, &w)?)
        };
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let l = format!("transformer.layers.{i}.");
            layers.push(Layer {
                norm1: norm(&format!("{l}norm1.alpha"))?,
                in_proj: matrix(&format!("{l}self_attn.in_proj_weight"))?,
                out_proj: matrix(&format!("{l}self_attn.out_proj.weight"))?,
                norm2: norm(&format!("{l}norm2.alpha"))?,
                gate_in: matrix(&format!("{l}gating.linear_in.weight"))?,
                gate_out: matrix(&format!("{l}gating.linear_out.weight"))?,
                keys: GpuTensor::zeros(context, vec![config.context, d], DType::F32, "keys")?,
                values: GpuTensor::zeros(context, vec![config.context, d], DType::F32, "values")?,
            });
        }
        let hidden = layers[0].gate_in.shape()[0] / 2;
        let device = &context.device;
        let kernels = Kernels {
            rope_store: ComputeKernel::new(
                device,
                "Kyutai RoPE and store",
                wgpu::include_wgsl!("gpu/rope_store.wgsl"),
                &[true, false, false, false],
            ),
            attend: ComputeKernel::new(
                device,
                "Kyutai windowed attention",
                wgpu::include_wgsl!("gpu/attend.wgsl"),
                &[true, true, true, false],
            ),
            silu_gate: ComputeKernel::new(
                device,
                "Kyutai SiLU gating",
                wgpu::include_wgsl!("gpu/silu_gate.wgsl"),
                &[true, false],
            ),
        };
        Ok(Self {
            out_norm: norm("out_norm.alpha")?,
            text_linear: matrix("text_linear.weight")?,
            layers,
            hidden,
            position: 0,
            pool: tokio::sync::Mutex::new(GpuTensorPool::new(context.clone())),
            norm: GpuRMSNorm::new(context, RMS_EPS),
            linear: GpuLinearLayer::new(context),
            add: GpuAdd::new(context),
            kernels,
            config: config.clone(),
            context: context.clone(),
        })
    }

    /// Forgets every position; the rings are overwritten before they are read.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Runs `input`, `[1, d_model]`, one position on; returns the text logits.
    pub fn step(&mut self, input: &Array2<f32>) -> Result<Vec<f32>> {
        let c = &self.config;
        let (d, heads) = (c.d_model, c.num_heads);
        let head_dim = d / heads;
        let pos = self.position;
        let count = (pos + 1).min(c.context);
        let ctx = &self.context;

        let pool = self.pool.try_lock().expect("one step at a time");
        let mut frame = GpuFrameContext::new(ctx, pool);
        let (cmd, pool) = frame.resources();
        let mut h = GpuTensor::from_ndarray(ctx, input)?;
        let rope_info = ctx.uniform_buffer(&[
            pos as u32,
            (pos % c.context) as u32,
            heads as u32,
            head_dim as u32,
            c.max_period.ln().to_bits(),
            0,
            0,
            0,
        ]);
        let attend_info = ctx.uniform_buffer(&[
            count as u32,
            heads as u32,
            head_dim as u32,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
        ]);
        let gate_info = ctx.uniform_buffer(&[self.hidden as u32, 0, 0, 0]);

        for layer in &self.layers {
            let normed = pool.get(vec![1, d]);
            self.norm.encode(cmd, &layer.norm1, &h, &normed);
            let qkv = pool.get(vec![1, 3 * d]);
            self.linear.encode(cmd, &normed, &layer.in_proj, &qkv);
            let q = pool.get(vec![1, d]);
            self.kernels.rope_store.encode(
                ctx,
                cmd,
                &rope_info,
                &[&qkv, &q, &layer.keys, &layer.values],
                d / 2,
                64,
            );
            let attended = pool.get(vec![1, d]);
            self.kernels.attend.encode(
                ctx,
                cmd,
                &attend_info,
                &[&q, &layer.keys, &layer.values, &attended],
                heads * 128,
                128,
            );
            let projected = pool.get(vec![1, d]);
            self.linear
                .encode(cmd, &attended, &layer.out_proj, &projected);
            let sum = pool.get(vec![1, d]);
            let normed = pool.get(vec![1, d]);
            self.norm
                .encode_add(cmd, &layer.norm2, &h, &projected, &sum, &normed);
            let both = pool.get(vec![1, 2 * self.hidden]);
            self.linear.encode(cmd, &normed, &layer.gate_in, &both);
            let gated = pool.get(vec![1, self.hidden]);
            self.kernels
                .silu_gate
                .encode(ctx, cmd, &gate_info, &[&both, &gated], self.hidden, 256);
            let ffn = pool.get(vec![1, d]);
            self.linear.encode(cmd, &gated, &layer.gate_out, &ffn);
            let next = pool.get(vec![1, d]);
            self.add.encode_elementwise(cmd, &sum, &ffn, &next);
            h = next;
        }
        let normed = pool.get(vec![1, d]);
        self.norm.encode(cmd, &self.out_norm, &h, &normed);
        let logits = pool.get(vec![1, self.text_linear.shape()[0]]);
        self.linear.encode(cmd, &normed, &self.text_linear, &logits);
        frame.finish();
        self.position += 1;

        let logits = pollster::block_on(logits.to_ndarray_2d::<f32>())?;
        Ok(logits.into_raw_vec_and_offset().0)
    }
}
