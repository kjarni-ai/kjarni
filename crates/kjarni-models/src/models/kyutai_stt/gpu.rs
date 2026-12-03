//! The Kyutai language model's transformer on the GPU, one step at a time
//! for any number of streams at once: the same computation as the CPU layers
//! in [`super::lm`]. Each stream holds a slot, and each layer keeps a ring of
//! `context` rows of keys and values per slot, on the GPU.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use kjarni_transformers::{
    WgpuContext,
    gpu::{
        ComputeKernel, GpuEncoder, GpuFrameContext, GpuTensor, GpuTensorPool,
        normalization::{GpuRMSNorm, GpuRMSNormWeights},
    },
    gpu_ops::primitives::{add::GpuAdd, linear::GpuLinearLayer},
    tensor::DType,
    weights::ModelWeights,
};
use ndarray::{Array2, Axis};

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
    /// `[slots, heads, head_dim, context]`, transposed so attention reads it
    /// coalesced: slot `s` at position `p` in column `p % context`.
    keys: GpuTensor,
    /// `[slots * context, d_model]`: slot `s` at position `p` in row
    /// `s * context + p % context`.
    values: GpuTensor,
}

struct Kernels {
    rope_store: ComputeKernel,
    attend: ComputeKernel,
    silu_gate: ComputeKernel,
    /// bf16 products for up to 4 rows a dispatch, and up to 32.
    rows4: ComputeKernel,
    rows32: ComputeKernel,
}

/// The rows the larger bf16 product takes in one dispatch.
const ROWS_PER_DISPATCH: usize = 16;

pub struct GpuTrunk {
    context: Arc<WgpuContext>,
    config: TransformerConfig,
    layers: Vec<Layer>,
    out_norm: GpuRMSNormWeights,
    text_linear: GpuTensor,
    /// The gating's inner width.
    hidden: usize,
    /// Slots no stream holds.
    free: Arc<Mutex<Vec<usize>>>,
    /// Held for a whole step, so steps from different threads take turns.
    stepping: Mutex<()>,
    pool: tokio::sync::Mutex<GpuTensorPool>,
    norm: GpuRMSNorm,
    linear: GpuLinearLayer,
    add: GpuAdd,
    kernels: Kernels,
}

/// A stream's slot in the trunk's windows, given back when dropped.
pub struct GpuSlot {
    index: usize,
    free: Arc<Mutex<Vec<usize>>>,
}

impl GpuSlot {
    pub fn index(&self) -> usize {
        self.index
    }
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        if let Ok(mut free) = self.free.lock() {
            free.push(self.index);
        }
    }
}

impl GpuTrunk {
    /// Loads the transformer with windows for `slots` streams at once.
    pub fn load(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        config: &TransformerConfig,
        dtype: Option<DType>,
        slots: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            config.context <= MAX_CONTEXT,
            "the GPU attention takes a context of up to {MAX_CONTEXT} steps"
        );
        anyhow::ensure!(slots >= 1, "room for at least one stream");
        anyhow::ensure!(
            config.d_model / config.num_heads <= 256,
            "the GPU attention takes heads of up to 256 dimensions"
        );
        let ring = vec![slots * config.context, config.d_model];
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
                keys: GpuTensor::zeros(context, ring.clone(), DType::F32, "keys")?,
                values: GpuTensor::zeros(context, ring.clone(), DType::F32, "values")?,
            });
        }
        let hidden = layers[0].gate_in.shape()[0] / 2;
        let device = &context.device;
        let kernels = Kernels {
            rope_store: ComputeKernel::new(
                device,
                "Kyutai RoPE and store",
                wgpu::include_wgsl!("gpu/rope_store.wgsl"),
                &[true, false, false, false, true],
            ),
            attend: ComputeKernel::new(
                device,
                "Kyutai windowed attention",
                wgpu::include_wgsl!("gpu/attend.wgsl"),
                &[true, true, true, false, true],
            ),
            silu_gate: ComputeKernel::new(
                device,
                "Kyutai SiLU gating",
                wgpu::include_wgsl!("gpu/silu_gate.wgsl"),
                &[true, false],
            ),
            rows4: rows_kernel(device, 4),
            rows32: rows_kernel(device, ROWS_PER_DISPATCH),
        };
        Ok(Self {
            out_norm: norm("out_norm.alpha")?,
            text_linear: matrix("text_linear.weight")?,
            layers,
            hidden,
            free: Arc::new(Mutex::new((0..slots).rev().collect())),
            stepping: Mutex::new(()),
            pool: tokio::sync::Mutex::new(GpuTensorPool::new(context.clone())),
            norm: GpuRMSNorm::new(context, RMS_EPS),
            linear: GpuLinearLayer::new(context),
            add: GpuAdd::new(context),
            kernels,
            config: config.clone(),
            context: context.clone(),
        })
    }

    /// A free slot for a new stream. Its rows are overwritten before they
    /// are read, so it needs no clearing.
    pub fn slot(&self) -> Result<GpuSlot> {
        let index = self
            .free
            .lock()
            .map_err(|_| anyhow::anyhow!("the slot list is poisoned"))?
            .pop()
            .ok_or_else(|| anyhow::anyhow!("every GPU stream slot is in use"))?;
        Ok(GpuSlot {
            index,
            free: self.free.clone(),
        })
    }

    /// Runs `input`, `[rows, d_model]`, one position on for each row's
    /// stream, given as its slot and the position it is at. Returns each
    /// row's text logits.
    pub fn step_batch(
        &self,
        input: &Array2<f32>,
        streams: &[(usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.config;
        let (d, heads) = (c.d_model, c.num_heads);
        let head_dim = d / heads;
        let rows = streams.len();
        anyhow::ensure!(input.nrows() == rows, "one input row per stream");
        let ctx = &self.context;

        let _stepping = self
            .stepping
            .lock()
            .map_err(|_| anyhow::anyhow!("a previous step failed"))?;
        let pool = self.pool.try_lock().expect("held only while stepping");
        let mut frame = GpuFrameContext::new(ctx, pool);
        let (cmd, pool) = frame.resources();
        let mut h = GpuTensor::from_ndarray(ctx, input)?;
        let table: Vec<u32> = streams
            .iter()
            .flat_map(|&(slot, pos)| [slot as u32, pos as u32])
            .collect();
        let table = GpuTensor::from_ndarray(ctx, &Array2::from_shape_vec((rows, 2), table)?)?;
        let rope_info = ctx.uniform_buffer(&[
            rows as u32,
            heads as u32,
            head_dim as u32,
            c.max_period.ln().to_bits(),
            c.context as u32,
            0,
            0,
            0,
        ]);
        let attend_info = ctx.uniform_buffer(&[
            rows as u32,
            heads as u32,
            head_dim as u32,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            c.context as u32,
            0,
            0,
            0,
        ]);
        let gate_info = ctx.uniform_buffer(&[self.hidden as u32, rows as u32, 0, 0]);

        for layer in &self.layers {
            let normed = pool.get(vec![rows, d]);
            self.norm.encode(cmd, &layer.norm1, &h, &normed);
            let qkv = pool.get(vec![rows, 3 * d]);
            self.matmul(cmd, &normed, &layer.in_proj, &qkv, rows);
            let q = pool.get(vec![rows, d]);
            self.kernels.rope_store.encode(
                ctx,
                cmd,
                &rope_info,
                &[&qkv, &q, &layer.keys, &layer.values, &table],
                rows * d / 2,
                64,
            );
            let attended = pool.get(vec![rows, d]);
            self.kernels.attend.encode(
                ctx,
                cmd,
                &attend_info,
                &[&q, &layer.keys, &layer.values, &attended, &table],
                rows * heads * 128,
                128,
            );
            let projected = pool.get(vec![rows, d]);
            self.matmul(cmd, &attended, &layer.out_proj, &projected, rows);
            let sum = pool.get(vec![rows, d]);
            let normed = pool.get(vec![rows, d]);
            self.norm
                .encode_add(cmd, &layer.norm2, &h, &projected, &sum, &normed);
            let both = pool.get(vec![rows, 2 * self.hidden]);
            self.matmul(cmd, &normed, &layer.gate_in, &both, rows);
            let gated = pool.get(vec![rows, self.hidden]);
            self.kernels.silu_gate.encode(
                ctx,
                cmd,
                &gate_info,
                &[&both, &gated],
                rows * self.hidden,
                256,
            );
            let ffn = pool.get(vec![rows, d]);
            self.matmul(cmd, &gated, &layer.gate_out, &ffn, rows);
            let next = pool.get(vec![rows, d]);
            self.add.encode_elementwise(cmd, &sum, &ffn, &next);
            h = next;
        }
        let normed = pool.get(vec![rows, d]);
        self.norm.encode(cmd, &self.out_norm, &h, &normed);
        let logits = pool.get(vec![rows, self.text_linear.shape()[0]]);
        self.matmul(cmd, &normed, &self.text_linear, &logits, rows);
        frame.finish();

        let logits = pollster::block_on(logits.to_ndarray_2d::<f32>())?;
        Ok(logits.axis_iter(Axis(0)).map(|r| r.to_vec()).collect())
    }

    /// `out = x w^T` for `rows` rows: the batch-independent bf16 kernel for
    /// bf16 weights, the shared linear layer for any other type.
    fn matmul(
        &self,
        cmd: &mut GpuEncoder,
        x: &GpuTensor,
        w: &GpuTensor,
        out: &GpuTensor,
        rows: usize,
    ) {
        if w.dtype() != DType::BF16 {
            self.linear.encode(cmd, x, w, out);
            return;
        }
        let (n, k) = (w.shape()[0], w.shape()[1]);
        let kernel = if rows <= 4 {
            &self.kernels.rows4
        } else {
            &self.kernels.rows32
        };
        for row0 in (0..rows).step_by(ROWS_PER_DISPATCH) {
            let info = self
                .context
                .uniform_buffer(&[rows as u32, k as u32, n as u32, row0 as u32]);
            kernel.encode(
                &self.context,
                cmd,
                &info,
                &[x, w, out],
                n.div_ceil(16) * 256,
                256,
            );
        }
    }
}

/// The bf16 product kernel compiled for `rows` rows a dispatch.
fn rows_kernel(device: &wgpu::Device, rows: usize) -> ComputeKernel {
    let mut source = String::new();
    for line in include_str!("gpu/rows_bf16.wgsl").lines() {
        if line.contains("// ROWS:") {
            for r in 0..rows {
                source.push_str(
                    &line
                        .replace("_R", &format!("_{r}"))
                        .replace("[R *", &format!("[{r}u *"))
                        .replace("(R,", &format!("({r}u,")),
                );
                source.push('\n');
            }
        } else if line.starts_with("const ROWS: u32") {
            source.push_str(&format!("const ROWS: u32 = {rows}u;\n"));
        } else {
            source.push_str(line);
            source.push('\n');
        }
    }
    ComputeKernel::new(
        device,
        "Kyutai bf16 rows",
        wgpu::ShaderModuleDescriptor {
            label: Some("Kyutai bf16 rows"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        },
        &[true, true, false],
    )
}
