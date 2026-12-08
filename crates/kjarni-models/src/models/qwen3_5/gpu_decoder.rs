//! The Qwen 3.5 decoder on the GPU, layer for layer what the CPU decoder
//! computes: the projections, norms and feed-forward use the shared GPU
//! blocks, and the parts only Qwen 3.5 has run in the kernels beside this file.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::{
    EmbeddingConfig, LoadedEmbeddings, WgpuContext,
    decoder::prelude::*,
    feedforward::MoeFeedForward,
    gpu::{
        ComputeKernel, GpuRoPEAttention, GpuTensor, GpuTensorPool, Kernel,
        cache::{GpuKVCache, GpuRecurrentState, kv_shader},
        normalization::{GpuRMSNorm, GpuRMSNormWeights},
    },
    gpu_ops::{
        blocks::{GpuSwiGLUFFN, GpuSwiGLUFFNWeights, rope::GpuRoPE},
        primitives::{add::GpuAdd, linear::GpuLinearLayer},
    },
    models::base::ModelInput,
    tensor::DType,
    weights::ModelWeights,
};
use ndarray::{Array1, Array2, Axis, concatenate};

use super::cache::SNAPSHOT_TAIL;
use super::config::{LayerKind, Qwen3_5Config};
use super::cpu_decoder::{build_moe, expert_names};
#[cfg(not(target_arch = "wasm32"))]
use kjarni_transformers::feedforward::route;

/// Snapshots of the recurrent state kept on the GPU, as on the CPU.
const SNAPSHOTS: usize = 8;

/// One expert's rows in the layer's token and weight lists, or the rows of
/// the shared expert.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeInfo {
    rows: u32,
    width: u32,
    offset: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct PrepareQInfo {
    rows: u32,
    seq: u32,
    heads: u32,
    head_dim: u32,
    rotary_half: u32,
    position_offset: u32,
    rope_stride: u32,
    eps: f32,
    /// 2 when each head's query is followed by its gate, 1 without a gate.
    q_stride: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct PrepareKvInfo {
    rows: u32,
    seq: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary_half: u32,
    position_offset: u32,
    rope_stride: u32,
    eps: f32,
    write_offset: u32,
    key_stride: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GateInfo {
    rows: u32,
    heads: u32,
    head_dim: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvInfo {
    batch: u32,
    seq: u32,
    channels: u32,
    kernel: u32,
    capture_from: u32,
    capture_count: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct DeltaInfo {
    batch: u32,
    seq: u32,
    k_heads: u32,
    v_heads: u32,
    key_dim: u32,
    value_dim: u32,
    tiled: u32,
    capture_from: u32,
    channels: u32,
    scale: f32,
    capture_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GatedNormInfo {
    rows: u32,
    heads: u32,
    dim: u32,
    eps: f32,
}

/// The largest key head and convolution the kernels hold in private memory.
const MAX_KEY_DIM: usize = 128;
const MAX_CONV_KERNEL: usize = 8;
/// Threads sharing one head of the gated norm.
const GATED_NORM_THREADS: usize = 64;
/// Threads per (row, head) in prepare_q.wgsl and prepare_kv.wgsl.
const PREPARE_THREADS: usize = 64;
/// Value columns per workgroup of the delta rule.
const DELTA_COLS: usize = 32;

struct Kernels {
    prepare_q: ComputeKernel,
    /// For an F32 KV store, and for an F16 one when the context has those.
    prepare_kv: ComputeKernel,
    prepare_kv_f16: Option<ComputeKernel>,
    gate: ComputeKernel,
    conv: ComputeKernel,
    delta: ComputeKernel,
    /// The delta rule for one token per sequence, as in decoding.
    delta_step: ComputeKernel,
    gated_norm: ComputeKernel,
    // The browser build refuses mixture-of-experts models at load.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    moe_gather: ComputeKernel,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    moe_scatter: ComputeKernel,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    moe_shared: ComputeKernel,
}

impl Kernels {
    fn new(device: &wgpu::Device, f16_kv_cache: bool) -> Self {
        let prepare_kv = |dtype| {
            let label = "Qwen 3.5 prepare kv";
            ComputeKernel::new(
                device,
                label,
                kv_shader(label, include_str!("gpu/prepare_kv.wgsl"), dtype),
                &[true, true, true, true, true, false, false],
            )
        };
        Self {
            prepare_q: ComputeKernel::new(
                device,
                "Qwen 3.5 prepare q",
                wgpu::include_wgsl!("gpu/prepare_q.wgsl"),
                &[true, true, true, true, false],
            ),
            prepare_kv: prepare_kv(DType::F32),
            prepare_kv_f16: f16_kv_cache.then(|| prepare_kv(DType::F16)),
            gate: ComputeKernel::new(
                device,
                "Qwen 3.5 output gate",
                wgpu::include_wgsl!("gpu/gate.wgsl"),
                &[true, false],
            ),
            conv: ComputeKernel::new(
                device,
                "Qwen 3.5 conv",
                wgpu::include_wgsl!("gpu/conv.wgsl"),
                &[true, true, false, false, false],
            ),
            delta: ComputeKernel::new(
                device,
                "Qwen 3.5 delta rule",
                wgpu::include_wgsl!("gpu/delta.wgsl"),
                &[true, true, true, true, false, false, false],
            ),
            delta_step: ComputeKernel::new(
                device,
                "Qwen 3.5 delta step",
                wgpu::include_wgsl!("gpu/delta_step.wgsl"),
                &[true, true, true, true, false, false, false],
            ),
            gated_norm: ComputeKernel::new(
                device,
                "Qwen 3.5 gated norm",
                wgpu::include_wgsl!("gpu/gated_norm.wgsl"),
                &[true, true, false],
            ),
            moe_gather: ComputeKernel::new(
                device,
                "Qwen 3.5 expert rows",
                wgpu::include_wgsl!("gpu/moe_gather.wgsl"),
                &[true, true, false],
            ),
            moe_scatter: ComputeKernel::new(
                device,
                "Qwen 3.5 expert outputs",
                wgpu::include_wgsl!("gpu/moe_scatter.wgsl"),
                &[true, true, true, false],
            ),
            moe_shared: ComputeKernel::new(
                device,
                "Qwen 3.5 shared expert gate",
                wgpu::include_wgsl!("gpu/moe_shared.wgsl"),
                &[true, true, false],
            ),
        }
    }
}

struct Attention {
    /// Query, and with a gate the gate after it, per head: `[H * 2D, hidden]`
    /// or `[H * D, hidden]`.
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    o: GpuTensor,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    /// The KV cache layer it uses.
    slot: usize,
}

struct DeltaNet {
    qkv: GpuTensor,
    z: GpuTensor,
    b: GpuTensor,
    a: GpuTensor,
    out: GpuTensor,
    /// `[channels, kernel]`.
    conv: GpuTensor,
    /// `-exp(A_log)` then `dt_bias`, one of each per value head.
    params: GpuTensor,
    norm: GpuTensor,
    /// The first of its two recurrent state buffers, convolution then delta.
    slot: usize,
}

enum Mixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

/// A mixture of experts' shared expert, which every token goes through, and
/// the vector whose dot with a token, through a sigmoid, scales its output.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct GpuSharedExpert {
    ffn: GpuSwiGLUFFNWeights,
    /// `[1, hidden]`.
    gate: GpuTensor,
}

/// A mixture of experts with its experts on the GPU. The router runs there
/// too, and its scores are read back for the CPU to pick each token's
/// experts, the same way it does for experts in RAM.
// The browser build refuses mixture-of-experts models at load.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct GpuExperts {
    /// `[experts, hidden]`.
    router: GpuTensor,
    experts: Vec<GpuSwiGLUFFNWeights>,
    shared: Option<GpuSharedExpert>,
    top_k: usize,
    normalize_top_k: bool,
}

/// A mixture of experts with its routed experts in RAM, run on the CPU
/// between the GPU's layers, and its shared expert on the GPU.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct CpuExperts {
    /// The router and routed experts, with no shared expert.
    routed: MoeFeedForward,
    shared: Option<GpuSharedExpert>,
}

/// A layer's feed-forward. A mixture of experts' experts are most of its size
/// and each token uses a few of them, so they may stay in RAM.
enum Mlp {
    Dense(GpuSwiGLUFFNWeights),
    // The browser build refuses mixture-of-experts models at load.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Experts(Box<GpuExperts>),
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    CpuExperts(Box<CpuExperts>),
}

struct Layer {
    input_norm: GpuRMSNormWeights,
    mixer: Mixer,
    post_norm: GpuRMSNormWeights,
    mlp: Mlp,
}

pub struct Qwen3_5GpuDecoder {
    context: Arc<WgpuContext>,
    config: Arc<Qwen3_5Config>,
    embeddings: LoadedEmbeddings,
    layers: Vec<Layer>,
    final_norm: GpuRMSNormWeights,
    norm: GpuRMSNorm,
    linear: GpuLinearLayer,
    add: GpuAdd,
    ffn: GpuSwiGLUFFN,
    attention: GpuRoPEAttention,
    rope: Arc<GpuRoPE>,
    kernels: Kernels,
    /// The multi-token-prediction head, when asked for and present.
    mtp: Option<GpuMtp>,
}

/// One layer of `kind`, its tensors named by `t`, using KV cache layer `slot`
/// or, for a Gated DeltaNet layer, recurrent states `slot` and `slot + 1`.
fn build_layer(
    context: &Arc<WgpuContext>,
    weights: &ModelWeights,
    c: &Qwen3_5Config,
    kind: LayerKind,
    t: &dyn Fn(&str) -> String,
    slot: usize,
    target_dtype: Option<DType>,
    experts_on_cpu: bool,
) -> Result<Layer> {
    let matrix = |name: String| -> Result<GpuTensor> {
        GpuTensor::from_model_weights(context, weights, &name, target_dtype, &name)
            .with_context(|| format!("loading {name}"))
    };
    let vector = |name: String| -> Result<Array1<f32>> {
        weights
            .get_array1(&name)
            .with_context(|| format!("loading {name}"))
    };
    let upload = |v: &Array1<f32>| GpuTensor::from_ndarray(context, v);
    // A llama.cpp GGUF stores these norms with their +1 already added.
    let norm = |name: String| -> Result<GpuRMSNormWeights> {
        let w = vector(name)?;
        let w = if c.norm_offset { w + 1.0 } else { w };
        GpuRMSNormWeights::new(upload(&w)?)
    };
    let mixer = match kind {
        LayerKind::FullAttention => {
            let head_norm = |name: &str| -> Result<GpuTensor> {
                let w = vector(t(name))?;
                upload(&if c.norm_offset { w + 1.0 } else { w })
            };
            Mixer::Attention(Attention {
                q: matrix(t("self_attn.q_proj.weight"))?,
                k: matrix(t("self_attn.k_proj.weight"))?,
                v: matrix(t("self_attn.v_proj.weight"))?,
                o: matrix(t("self_attn.o_proj.weight"))?,
                q_norm: head_norm("self_attn.q_norm.weight")?,
                k_norm: head_norm("self_attn.k_norm.weight")?,
                slot,
            })
        }
        LayerKind::LinearAttention => {
            let name = t("linear_attn.conv1d.weight");
            let conv: Array2<f32> = if c.llama_cpp_layout {
                weights.get_array2(&name)
            } else {
                weights.get_array3(&name).and_then(|w| {
                    let (channels, _, kernel) = w.dim();
                    Ok(w.into_shape_with_order((channels, kernel))?)
                })
            }
            .with_context(|| format!("loading {name}"))?;
            ensure!(
                conv.dim() == (c.conv_dim(), c.conv_kernel),
                "{name} is {:?}; expected {} channels of {}",
                conv.dim(),
                c.conv_dim(),
                c.conv_kernel
            );
            let a_log = vector(t("linear_attn.A_log"))?;
            let neg_a = if c.llama_cpp_layout {
                a_log
            } else {
                a_log.mapv(|v| -v.exp())
            };
            let params = concatenate![Axis(0), neg_a, vector(t("linear_attn.dt_bias"))?];
            Mixer::DeltaNet(DeltaNet {
                qkv: matrix(t("linear_attn.in_proj_qkv.weight"))?,
                z: matrix(t("linear_attn.in_proj_z.weight"))?,
                b: matrix(t("linear_attn.in_proj_b.weight"))?,
                a: matrix(t("linear_attn.in_proj_a.weight"))?,
                out: matrix(t("linear_attn.out_proj.weight"))?,
                conv: GpuTensor::from_ndarray(context, &conv.as_standard_layout().to_owned())?,
                params: upload(&params)?,
                norm: upload(&vector(t("linear_attn.norm.weight"))?)?,
                slot,
            })
        }
    };
    Ok(Layer {
        input_norm: norm(t("input_layernorm.weight"))?,
        mixer,
        post_norm: norm(t("post_attention_layernorm.weight"))?,
        mlp: match c.moe {
            None => Mlp::Dense(GpuSwiGLUFFNWeights::new(
                matrix(t("mlp.gate_proj.weight"))?,
                matrix(t("mlp.up_proj.weight"))?,
                matrix(t("mlp.down_proj.weight"))?,
            )?),
            Some(moe) => {
                let shared = if moe.shared_size > 0 {
                    let name = t("mlp.shared_expert_gate.weight");
                    // `[1, hidden]`, or `[hidden]` from llama.cpp.
                    let gate = if weights.tensor_shape(&name)?.len() == 2 {
                        weights.get_array2(&name)?.row(0).to_owned()
                    } else {
                        vector(name)?
                    };
                    Some(GpuSharedExpert {
                        ffn: GpuSwiGLUFFNWeights::new(
                            matrix(t("mlp.shared_expert.gate_proj.weight"))?,
                            matrix(t("mlp.shared_expert.up_proj.weight"))?,
                            matrix(t("mlp.shared_expert.down_proj.weight"))?,
                        )?,
                        gate: GpuTensor::from_ndarray(context, &gate.insert_axis(Axis(0)))?,
                    })
                } else {
                    None
                };
                if experts_on_cpu {
                    let mut routed = build_moe(weights, c, t, target_dtype)?;
                    routed.shared = None;
                    Mlp::CpuExperts(Box::new(CpuExperts { routed, shared }))
                } else {
                    let experts = (0..moe.num_experts)
                        .map(|e| {
                            let [gate, up, down] = expert_names(c, t, e, moe.expert_size, weights);
                            GpuSwiGLUFFNWeights::new(matrix(gate)?, matrix(up)?, matrix(down)?)
                                .with_context(|| format!("expert {e} of {}", t("mlp")))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Mlp::Experts(Box::new(GpuExperts {
                        router: matrix(t("mlp.gate.weight"))?,
                        experts,
                        shared,
                        top_k: moe.top_k,
                        normalize_top_k: true,
                    }))
                }
            }
        },
    })
}

/// Qwen 3.5's multi-token-prediction head on the GPU; see the CPU's
/// [`Qwen3_5Mtp`](super::mtp::Qwen3_5Mtp). `fc` is kept as its two halves, the
/// one that takes the embedding and the one that takes the hidden state, so
/// the two are projected and summed with no concatenation.
struct GpuMtp {
    fc_embedding: GpuTensor,
    fc_hidden: GpuTensor,
    pre_fc_norm_embedding: GpuRMSNormWeights,
    pre_fc_norm_hidden: GpuRMSNormWeights,
    layer: Layer,
    norm: GpuRMSNormWeights,
}

impl GpuMtp {
    fn load(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        c: &Qwen3_5Config,
        target_dtype: Option<DType>,
        experts_on_cpu: bool,
    ) -> Result<Option<Self>> {
        if !weights.contains("mtp.fc.weight") {
            return Ok(None);
        }
        let norm = |name: &str| -> Result<GpuRMSNormWeights> {
            let w = weights
                .get_array1(name)
                .with_context(|| format!("loading {name}"))?;
            let w = if c.norm_offset { w + 1.0 } else { w };
            GpuRMSNormWeights::new(GpuTensor::from_ndarray(context, &w)?)
        };
        let fc = weights
            .get_array2("mtp.fc.weight")
            .context("loading mtp.fc.weight")?;
        let h = c.hidden_size;
        ensure!(
            fc.dim() == (h, 2 * h),
            "mtp.fc.weight is {:?}; expected ({h}, {})",
            fc.dim(),
            2 * h
        );
        let half = |from: usize| {
            GpuTensor::from_ndarray(
                context,
                &fc.slice(ndarray::s![.., from..from + h])
                    .as_standard_layout()
                    .to_owned(),
            )
        };
        Ok(Some(Self {
            fc_embedding: half(0)?,
            fc_hidden: half(h)?,
            pre_fc_norm_embedding: norm("mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: norm("mtp.pre_fc_norm_hidden.weight")?,
            layer: build_layer(
                context,
                weights,
                c,
                LayerKind::FullAttention,
                &|n: &str| format!("mtp.layers.0.{n}"),
                0,
                target_dtype,
                experts_on_cpu,
            )?,
            norm: norm("mtp.norm.weight")?,
        }))
    }
}

impl Qwen3_5GpuDecoder {
    pub fn new(
        context: &Arc<WgpuContext>,
        weights: &ModelWeights,
        config: Arc<Qwen3_5Config>,
        rope: Arc<GpuRoPE>,
        load: &ModelLoadConfig,
        shared: &LoadedEmbeddings,
    ) -> Result<Self> {
        let (target_dtype, load_mtp) = (load.target_dtype, load.multi_token_prediction);
        let c = &config;
        ensure!(
            c.moe.is_none() || cfg!(not(target_arch = "wasm32")),
            "Qwen 3.5's mixture-of-experts models need the CPU between layers, which the browser build cannot wait for"
        );
        ensure!(
            c.linear_key_head_dim <= MAX_KEY_DIM && c.conv_kernel <= MAX_CONV_KERNEL,
            "the GPU kernels take key heads of up to {MAX_KEY_DIM} and convolutions of up to {MAX_CONV_KERNEL}"
        );
        let eps = c.rms_norm_eps;
        let vector = |name: String| -> Result<Array1<f32>> {
            weights
                .get_array1(&name)
                .with_context(|| format!("loading {name}"))
        };
        let upload = |v: &Array1<f32>| GpuTensor::from_ndarray(context, v);
        // A llama.cpp GGUF stores these norms with their +1 already added.
        let norm = |name: String| -> Result<GpuRMSNormWeights> {
            let w = vector(name)?;
            let w = if c.norm_offset { w + 1.0 } else { w };
            GpuRMSNormWeights::new(upload(&w)?)
        };

        let (mut attention_slot, mut state_slot) = (0, 0);
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (i, kind) in c.layer_kinds.iter().enumerate() {
            let (slot, step) = match kind {
                LayerKind::FullAttention => (&mut attention_slot, 1),
                LayerKind::LinearAttention => (&mut state_slot, 2),
            };
            layers.push(build_layer(
                context,
                weights,
                c,
                *kind,
                &|name: &str| c.layer_tensor(i, name),
                *slot,
                target_dtype,
                load.experts_on_cpu(i),
            )?);
            *slot += step;
        }
        let mtp = if load_mtp {
            GpuMtp::load(
                context,
                weights,
                c,
                target_dtype,
                load.experts_on_cpu(c.num_hidden_layers),
            )?
        } else {
            None
        };

        // The pipeline's table, not a second copy of it.
        let embeddings = shared.sharing_words(
            weights,
            EmbeddingConfig::new(c.tensor("embed_tokens.weight"), c.hidden_size),
            load.offload_embeddings,
            !load.offload_embeddings,
            target_dtype,
        )?;
        let heads = c.num_attention_heads;
        Ok(Self {
            context: context.clone(),
            embeddings,
            layers,
            final_norm: norm(c.tensor("norm.weight"))?,
            norm: GpuRMSNorm::new(context, eps),
            linear: GpuLinearLayer::new(context),
            add: GpuAdd::new(context),
            ffn: GpuSwiGLUFFN::new(context)?,
            // Its scores, softmax and output read `head_dim` from the width.
            attention: GpuRoPEAttention::new(
                context,
                (heads * c.head_dim) as u32,
                heads as u32,
                c.num_key_value_heads as u32,
            ),
            rope,
            kernels: Kernels::new(&context.device, context.f16_kv_cache),
            config,
            mtp,
        })
    }

    /// A cache for this decoder: K and V for its attention layers, and the
    /// convolution window and delta-rule state of each Gated DeltaNet layer.
    /// `kv_dtype`: the decoder's [`GpuDecoder::kv_cache_dtype`].
    pub fn new_cache(
        context: &Arc<WgpuContext>,
        config: &Qwen3_5Config,
        batch: usize,
        max_len: usize,
        kv_dtype: kjarni_transformers::gpu::DType,
    ) -> Result<GpuKVCache> {
        let linear_layers = config.num_hidden_layers - config.num_full_attention_layers();
        let mut shapes = Vec::with_capacity(2 * linear_layers);
        for _ in 0..linear_layers {
            shapes.push(vec![batch, config.conv_dim(), config.conv_kernel - 1]);
            shapes.push(vec![
                batch,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
            ]);
        }
        let recurrent = GpuRecurrentState::new(context, shapes, SNAPSHOTS)?;
        Ok(GpuKVCache::with_dtype(
            context,
            config.num_full_attention_layers(),
            batch,
            config.num_key_value_heads,
            config.head_dim,
            max_len,
            kv_dtype,
        )?
        .with_recurrent(recurrent))
    }

    /// Whether the multi-token-prediction head is loaded.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// A KV cache for the head's attention layer.
    pub fn new_mtp_cache(&self, capacity: usize) -> Result<GpuKVCache> {
        let c = &self.config;
        GpuKVCache::with_dtype(
            &self.context,
            1,
            1,
            c.num_key_value_heads,
            c.head_dim,
            capacity,
            GpuDecoder::kv_cache_dtype(self),
        )
    }

    /// Runs the head over `tokens`, each with `hidden`, the model's final
    /// hidden state at the position before it (`[tokens, hidden]`), on from
    /// where `cache` ends. Returns the head's normalised output, `[1, tokens,
    /// hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_forward(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        tokens: ModelInput<'_>,
        hidden: &GpuTensor,
        attention_mask: &GpuTensor,
        cache: &mut GpuKVCache,
    ) -> Result<GpuTensor> {
        let head = self
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow!("the multi-token-prediction head is not loaded"))?;
        let offset = cache.get_seq_length();
        let embedded = self.embed(encoder, pool, tokens, offset)?;
        let (batch, seq, width) = embedded.dims3();
        let rows = batch * seq;
        let embedded = embedded.view(vec![rows, width]);

        let normed_embedding = pool.get(vec![rows, width]);
        self.norm.encode(
            encoder,
            &head.pre_fc_norm_embedding,
            &embedded,
            &normed_embedding,
        );
        let normed_hidden = pool.get(vec![rows, width]);
        self.norm
            .encode(encoder, &head.pre_fc_norm_hidden, hidden, &normed_hidden);
        let from_embedding = self.linear(encoder, pool, &normed_embedding, &head.fc_embedding);
        let from_hidden = self.linear(encoder, pool, &normed_hidden, &head.fc_hidden);
        let x = pool.get(vec![rows, width]);
        self.add
            .encode(encoder, &[&from_embedding, &from_hidden], &x);

        let normed = pool.get(vec![rows, width]);
        self.norm
            .encode(encoder, &head.layer.input_norm, &x, &normed);
        let Mixer::Attention(attention) = &head.layer.mixer else {
            return Err(anyhow!("the head's layer is an attention layer"));
        };
        let mixed = self.attention(
            encoder,
            pool,
            attention,
            &normed.view(vec![batch, seq, width]),
            attention_mask,
            batch,
            seq,
            offset,
            cache,
        )?;
        let mixed_in = pool.get(vec![rows, width]);
        let normed = pool.get(vec![rows, width]);
        self.norm.encode_add(
            encoder,
            &head.layer.post_norm,
            &x,
            &mixed.view(vec![rows, width]),
            &mixed_in,
            &normed,
        );
        let mlp = pool.get(vec![rows, width]);
        self.mlp(encoder, pool, &head.layer.mlp, &normed, &mlp)?;
        let summed = pool.get(vec![rows, width]);
        self.add.encode(encoder, &[&mixed_in, &mlp], &summed);
        let out = pool.get(vec![batch, seq, width]);
        self.norm.encode(
            encoder,
            &head.norm,
            &summed.view(vec![batch, seq, width]),
            &out,
        );
        Ok(out)
    }

    /// `out = mlp(normed)`, for `rows` by `hidden` tensors. For experts this
    /// waits for the GPU, runs them on the CPU and writes the result back; the
    /// commands after it are recorded into a fresh encoder.
    fn mlp(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        mlp: &Mlp,
        normed: &GpuTensor,
        out: &GpuTensor,
    ) -> Result<()> {
        match mlp {
            Mlp::Dense(weights) => {
                self.ffn.encode(encoder, weights, normed, out, pool);
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            Mlp::Experts(moe) => self.gpu_experts(encoder, pool, moe, normed, out),
            #[cfg(not(target_arch = "wasm32"))]
            Mlp::CpuExperts(moe) => {
                let (rows, hidden) = normed.dims2();
                // The shared expert goes to the GPU before the read, which
                // submits it; the CPU then does only the routed experts.
                let shared = match &moe.shared {
                    Some(shared) => {
                        let s = pool.get(vec![rows, hidden]);
                        self.shared_expert(encoder, pool, shared, normed, &s);
                        Some(s)
                    }
                    None => None,
                };
                let values =
                    kjarni_transformers::gpu::read_f32_now(&self.context, encoder, normed)?;
                let x = ndarray::Array3::from_shape_vec((1, rows, hidden), values)?;
                let y = moe.routed.forward(&x)?;
                let y = y.as_standard_layout();
                let y = y.as_slice().expect("standard layout");
                match shared {
                    Some(s) => {
                        let routed = pool.get(vec![rows, hidden]);
                        kjarni_transformers::gpu::write_f32(&self.context, &routed, y);
                        self.add.encode_elementwise(encoder, &s, &routed, out);
                    }
                    None => kjarni_transformers::gpu::write_f32(&self.context, out, y),
                }
                Ok(())
            }
            #[cfg(target_arch = "wasm32")]
            Mlp::Experts(_) | Mlp::CpuExperts(_) => {
                Err(anyhow!("a mixture of experts needs a native build"))
            }
        }
    }

    /// The shared expert's output for every row of `normed`, scaled by the
    /// sigmoid of its gate, into `out`.
    #[cfg(not(target_arch = "wasm32"))]
    fn shared_expert(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        shared: &GpuSharedExpert,
        normed: &GpuTensor,
        out: &GpuTensor,
    ) {
        let (rows, hidden) = normed.dims2();
        let s = pool.get(vec![rows, hidden]);
        self.ffn.encode(encoder, &shared.ffn, normed, &s, pool);
        let gate = self.linear(encoder, pool, normed, &shared.gate);
        let info = MoeInfo {
            rows: rows as u32,
            width: hidden as u32,
            offset: 0,
            _pad: 0,
        };
        self.kernels.moe_shared.encode(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[&s, &gate, out],
            rows * hidden,
            64,
        );
    }

    /// A mixture of experts on the GPU. The router's scores come back to pick
    /// each token's experts; every expert used then takes its tokens' rows,
    /// runs them and adds them, weighted, into `out`, which starts as the
    /// shared expert's output.
    #[cfg(not(target_arch = "wasm32"))]
    fn gpu_experts(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        moe: &GpuExperts,
        normed: &GpuTensor,
        out: &GpuTensor,
    ) -> Result<()> {
        let (rows, hidden) = normed.dims2();
        let count = moe.experts.len();
        let scores = self.linear(encoder, pool, normed, &moe.router);
        if let Some(shared) = &moe.shared {
            self.shared_expert(encoder, pool, shared, normed, out);
        }
        // The read submits what is encoded so far, so a write after it lands
        // after the commands above.
        let scores = kjarni_transformers::gpu::read_f32_now(&self.context, encoder, &scores)?;
        if moe.shared.is_none() {
            kjarni_transformers::gpu::write_f32(&self.context, out, &vec![0.0; rows * hidden]);
        }

        let mut chosen: Vec<Vec<(u32, f32)>> = vec![Vec::new(); count];
        for (token, scores) in scores.chunks(count).enumerate() {
            for (e, weight) in route(scores, moe.top_k, moe.normalize_top_k) {
                chosen[e].push((token as u32, weight));
            }
        }
        let (mut ids, mut weights, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        for (e, tokens) in chosen.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            spans.push((e, ids.len(), tokens.len()));
            for &(token, weight) in tokens {
                ids.push(token);
                weights.push(weight);
            }
        }
        let ids = GpuTensor::from_ndarray(&self.context, &Array1::from(ids))?;
        let weights = GpuTensor::from_ndarray(&self.context, &Array1::from(weights))?;
        // Each expert's buffers are free for the next once its outputs are
        // added in; a prefill uses most of the experts.
        let checkpoint = pool.checkpoint();
        for (e, offset, n) in spans {
            let info = self.context.uniform_buffer(&MoeInfo {
                rows: n as u32,
                width: hidden as u32,
                offset: offset as u32,
                _pad: 0,
            });
            let x = pool.get(vec![n, hidden]);
            let y = pool.get(vec![n, hidden]);
            self.kernels.moe_gather.encode(
                &self.context,
                encoder,
                &info,
                &[normed, &ids, &x],
                n * hidden,
                64,
            );
            self.ffn.encode(encoder, &moe.experts[e], &x, &y, pool);
            self.kernels.moe_scatter.encode(
                &self.context,
                encoder,
                &info,
                &[&y, &ids, &weights, out],
                n * hidden,
                64,
            );
            pool.release_since(&checkpoint, &[out]);
        }
        Ok(())
    }

    fn linear(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        input: &GpuTensor,
        weight: &GpuTensor,
    ) -> GpuTensor {
        let rows = input.num_elements() / input.shape().last().unwrap();
        let out = pool.get(vec![rows, weight.shape()[0]]);
        self.linear.encode(encoder, input, weight, &out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        layer: &Attention,
        x: &GpuTensor,
        mask: &GpuTensor,
        batch: usize,
        seq: usize,
        position_offset: usize,
        cache: &GpuKVCache,
    ) -> Result<GpuTensor> {
        let c = &self.config;
        let (heads, kv_heads, d) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rows = batch * seq;
        let qg = self.linear(encoder, pool, x, &layer.q);
        let k = self.linear(encoder, pool, x, &layer.k);
        let v = self.linear(encoder, pool, x, &layer.v);

        let (k_store, v_store) = cache
            .get(layer.slot)
            .ok_or_else(|| anyhow!("the cache has no attention layer {}", layer.slot))?;
        let capacity = k_store.shape()[2];
        ensure!(
            position_offset + seq <= capacity,
            "KV cache holds {capacity} tokens, {position_offset} + {seq} do not fit"
        );
        let (cos, sin) = self.rope.tables(position_offset + seq);
        let rope_stride = cos.shape()[1] as u32;

        let q = pool.get(vec![batch, heads, seq, d]);
        let info = PrepareQInfo {
            rows: rows as u32,
            seq: seq as u32,
            heads: heads as u32,
            head_dim: d as u32,
            rotary_half: (c.rotary_dim / 2) as u32,
            position_offset: position_offset as u32,
            rope_stride,
            eps: c.rms_norm_eps,
            q_stride: if c.attention_gate { 2 } else { 1 },
            _pad: [0; 3],
        };
        self.kernels.prepare_q.encode(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[&qg, &layer.q_norm, cos, sin, &q],
            rows * heads * PREPARE_THREADS,
            PREPARE_THREADS,
        );
        let info = PrepareKvInfo {
            rows: rows as u32,
            seq: seq as u32,
            kv_heads: kv_heads as u32,
            head_dim: d as u32,
            rotary_half: (c.rotary_dim / 2) as u32,
            position_offset: position_offset as u32,
            rope_stride,
            eps: c.rms_norm_eps,
            write_offset: position_offset as u32,
            key_stride: capacity as u32,
            _pad: [0; 2],
        };
        let prepare_kv = match k_store.dtype() {
            DType::F16 => self
                .kernels
                .prepare_kv_f16
                .as_ref()
                .expect("an F16 KV cache on a context without f16 KV caches"),
            _ => &self.kernels.prepare_kv,
        };
        prepare_kv.encode(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[&k, &v, &layer.k_norm, cos, sin, &k_store, &v_store],
            rows * kv_heads * PREPARE_THREADS,
            PREPARE_THREADS,
        );

        let attended = self.attention.attend(
            encoder,
            &q,
            &k_store,
            &v_store,
            mask,
            position_offset,
            position_offset + seq,
            pool,
        );
        if c.attention_gate {
            let info = GateInfo {
                rows: rows as u32,
                heads: heads as u32,
                head_dim: d as u32,
                _pad: 0,
            };
            self.kernels.gate.encode(
                &self.context,
                encoder,
                &self.context.uniform_buffer(&info),
                &[&qg, &attended],
                rows * heads * d,
                64,
            );
        }
        Ok(self.linear(encoder, pool, &attended, &layer.o))
    }

    /// Runs `x` on from the layer's states in `states` (its window, then its
    /// delta-rule state), writing into `captured` as well the states after
    /// each count of tokens in `capture`: from its first, its second of them.
    #[allow(clippy::too_many_arguments)]
    fn delta_net(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        layer: &DeltaNet,
        x: &GpuTensor,
        batch: usize,
        seq: usize,
        states: &[GpuTensor],
        captured: Option<&[GpuTensor]>,
        capture: (usize, usize),
    ) -> GpuTensor {
        let c = &self.config;
        let rows = batch * seq;
        let channels = c.conv_dim();
        let (nk, nv, dk, dv) = (
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
        );
        let (window, recurrent) = (&states[layer.slot], &states[layer.slot + 1]);
        // Without a capture the kernels still bind a buffer there, and never write it.
        let (window_out, recurrent_out) = match captured {
            Some(slots) => (&slots[layer.slot], &slots[layer.slot + 1]),
            None => (window, recurrent),
        };

        let qkv = self.linear(encoder, pool, x, &layer.qkv);
        let z = self.linear(encoder, pool, x, &layer.z);
        let b = self.linear(encoder, pool, x, &layer.b);
        let a = self.linear(encoder, pool, x, &layer.a);

        let convolved = pool.get(vec![rows, channels]);
        let info = ConvInfo {
            batch: batch as u32,
            seq: seq as u32,
            channels: channels as u32,
            kernel: c.conv_kernel as u32,
            capture_from: capture.0 as u32,
            capture_count: capture.1 as u32,
            _pad: [0; 2],
        };
        self.kernels.conv.encode(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[&qkv, &layer.conv, window, window_out, &convolved],
            batch * channels,
            64,
        );

        let core = pool.get(vec![rows, nv * dv]);
        let info = DeltaInfo {
            batch: batch as u32,
            seq: seq as u32,
            k_heads: nk as u32,
            v_heads: nv as u32,
            key_dim: dk as u32,
            value_dim: dv as u32,
            tiled: c.llama_cpp_layout as u32,
            capture_from: capture.0 as u32,
            channels: channels as u32,
            scale: (dk as f32).powf(-0.5),
            capture_count: capture.1 as u32,
            _pad: 0,
        };
        let delta = if seq == 1 {
            &self.kernels.delta_step
        } else {
            &self.kernels.delta
        };
        delta.encode_workgroups(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[
                &convolved,
                &a,
                &b,
                &layer.params,
                recurrent,
                recurrent_out,
                &core,
            ],
            [dv.div_ceil(DELTA_COLS) as u32, nv as u32, batch as u32],
        );

        let info = GatedNormInfo {
            rows: rows as u32,
            heads: nv as u32,
            dim: dv as u32,
            eps: c.rms_norm_eps,
        };
        self.kernels.gated_norm.encode(
            &self.context,
            encoder,
            &self.context.uniform_buffer(&info),
            &[&z, &layer.norm, &core],
            rows * nv * GATED_NORM_THREADS,
            GATED_NORM_THREADS,
        );
        self.linear(encoder, pool, &core, &layer.out)
    }
}

impl GpuDecoder for Qwen3_5GpuDecoder {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn embed(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        input: ModelInput<'_>,
        position_offset: usize,
    ) -> Result<GpuTensor> {
        self.embeddings
            .embed(encoder, pool, input, None, position_offset)
    }

    fn embed_and_normalize(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        input: ModelInput<'_>,
        position_offset: usize,
    ) -> Result<GpuTensor> {
        self.embed(encoder, pool, input, position_offset)
    }

    fn final_norm(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        hidden_states: &GpuTensor,
    ) -> Result<GpuTensor> {
        let out = pool.get(hidden_states.shape().to_vec());
        self.norm
            .encode(encoder, &self.final_norm, hidden_states, &out);
        Ok(out)
    }

    /// Positions are causal by construction in the recurrence, and the
    /// attention layers read the mask as every other GPU decoder does. A pass
    /// over all layers that prefills more than one token leaves snapshots of the
    /// recurrent state at its end and just before, as the CPU decoder does;
    /// with rewind points on, the states after its last few tokens instead.
    fn forward_layers(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        hidden_states: &GpuTensor,
        attention_mask: &GpuTensor,
        position_offset: usize,
        cache: Option<&mut GpuKVCache>,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<GpuTensor> {
        let cache = cache.ok_or_else(|| {
            anyhow!("Qwen 3.5 on the GPU needs its cache; make one with the model's new_cache")
        })?;
        let (batch, seq, hidden) = hidden_states.dims3();
        let whole = start_layer == 0 && end_layer == self.layers.len();

        let recurrent = cache
            .recurrent_mut()
            .ok_or_else(|| anyhow!("Qwen 3.5 needs a cache with recurrent states"))?;
        recurrent.check_usable()?;
        let states = recurrent.states().to_vec();
        // One range of positions is captured per pass: the trail's when the
        // cache keeps rewind points, otherwise the prefill's tail snapshot.
        let rewind = whole.then(|| recurrent.rewind_range(seq)).flatten();
        let tail = (whole && rewind.is_none() && seq > SNAPSHOT_TAIL).then(|| seq - SNAPSHOT_TAIL);
        let (captured, capture) = match (rewind, tail) {
            (Some(range), _) => (Some(recurrent.trail_buffers()?), range),
            (None, Some(at)) => (Some(recurrent.take_slot()?), (at, 1)),
            (None, None) => (None, (0, 0)),
        };

        let rows = batch * seq;
        let mut current = hidden_states.view(vec![rows, hidden]);
        // Each layer leaves its MLP output unsummed; the next layer adds it to
        // the residual inside its input norm.
        let mut pending: Option<GpuTensor> = None;
        let checkpoint = pool.checkpoint();
        for (i, layer) in self
            .layers
            .iter()
            .enumerate()
            .take(end_layer)
            .skip(start_layer)
        {
            let normed = pool.get(vec![rows, hidden]);
            if let Some(mlp) = pending.take() {
                let sum = pool.get(vec![rows, hidden]);
                self.norm
                    .encode_add(encoder, &layer.input_norm, &current, &mlp, &sum, &normed);
                current = sum;
            } else {
                self.norm
                    .encode(encoder, &layer.input_norm, &current, &normed);
            }
            let mixed = match &layer.mixer {
                Mixer::Attention(attention) => self.attention(
                    encoder,
                    pool,
                    attention,
                    &normed.view(vec![batch, seq, hidden]),
                    attention_mask,
                    batch,
                    seq,
                    position_offset,
                    cache,
                )?,
                Mixer::DeltaNet(net) => self.delta_net(
                    encoder,
                    pool,
                    net,
                    &normed,
                    batch,
                    seq,
                    &states,
                    captured.as_deref(),
                    capture,
                ),
            };
            let mixed_in = pool.get(vec![rows, hidden]);
            let normed = pool.get(vec![rows, hidden]);
            self.norm.encode_add(
                encoder,
                &layer.post_norm,
                &current,
                &mixed.view(vec![rows, hidden]),
                &mixed_in,
                &normed,
            );
            let mlp = pool.get(vec![rows, hidden]);
            self.mlp(encoder, pool, &layer.mlp, &normed, &mlp)?;
            current = mixed_in;
            pool.release_since(&checkpoint, &[&current, &mlp]);
            pending = Some(mlp);
            kjarni_transformers::gpu::submit_between_layers(&self.context, encoder, i, end_layer);
        }

        if let Some(mlp) = pending {
            let next = pool.get(vec![rows, hidden]);
            self.add.encode(encoder, &[&current, &mlp], &next);
            current = next;
        }

        if end_layer == self.layers.len() {
            let start = cache.get_seq_length();
            let recurrent = cache
                .recurrent_mut()
                .expect("checked above that the cache has recurrent states");
            match (rewind, captured) {
                (Some((from, count)), _) => recurrent.set_trail(start + from, count),
                (None, Some(slot)) => recurrent.keep(start + capture.0, slot),
                (None, None) => {}
            }
            if seq > 1 {
                recurrent.snapshot(encoder, start + seq)?;
            }
        }
        Ok(current.view(vec![batch, seq, hidden]))
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn kv_cache_dtype(&self) -> kjarni_transformers::gpu::DType {
        let quantized = self.layers.iter().any(|layer| match &layer.mixer {
            Mixer::Attention(a) => [&a.q, &a.k, &a.v, &a.o]
                .iter()
                .any(|t| t.dtype().is_quantized()),
            Mixer::DeltaNet(_) => false,
        });
        kjarni_transformers::gpu::cache::kv_cache_dtype(&self.context, quantized)
    }

    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    fn forward(
        &self,
        encoder: &mut kjarni_transformers::gpu::GpuEncoder,
        pool: &mut GpuTensorPool,
        input: ModelInput<'_>,
        attention_mask: &GpuTensor,
        position_offset: usize,
        cache: Option<&mut GpuKVCache>,
        _encoder_hidden_states: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        let hidden = self.embed(encoder, pool, input, position_offset)?;
        let hidden = self.forward_layers(
            encoder,
            pool,
            &hidden,
            attention_mask,
            position_offset,
            cache,
            0,
            self.layers.len(),
        )?;
        GpuDecoder::final_norm(self, encoder, pool, &hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn random(n: usize, seed: u64) -> Array1<f32> {
        let mut state = seed | 1;
        Array1::from_shape_fn(n, |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 8_388_608.0 - 1.0
        })
    }

    /// The one-token delta rule gives what the general one gives for a sequence
    /// of one: output, state and the captured state, in both head layouts, with
    /// value columns that do not fill the last workgroup.
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_delta_step_matches_the_delta_rule_for_one_token() {
        let ctx = WgpuContext::new().await.unwrap();
        let kernels = Kernels::new(&ctx.device, ctx.f16_kv_cache);
        let (batch, nk, nv, dk, dv) = (2usize, 2usize, 4usize, 128usize, 48usize);
        let channels = 2 * nk * dk + nv * dv;
        let tensor = |a: Array1<f32>| GpuTensor::from_ndarray(&ctx, &a).unwrap();
        let qkv = random(batch * channels, 1);
        let a = random(batch * nv, 2);
        let b = random(batch * nv, 3);
        let mut params = random(2 * nv, 4);
        params
            .slice_mut(ndarray::s![..nv])
            .mapv_inplace(|x| -x.abs() - 0.1);
        let state = random(batch * nv * dk * dv, 5);

        for tiled in [0u32, 1] {
            let run = |kernel: &ComputeKernel| {
                let (qkv, a, b, params) = (
                    tensor(qkv.clone()),
                    tensor(a.clone()),
                    tensor(b.clone()),
                    tensor(params.clone()),
                );
                let state = tensor(state.clone());
                let captured = tensor(Array1::zeros(batch * nv * dk * dv));
                let out = tensor(Array1::zeros(batch * nv * dv));
                let info = DeltaInfo {
                    batch: batch as u32,
                    seq: 1,
                    k_heads: nk as u32,
                    v_heads: nv as u32,
                    key_dim: dk as u32,
                    value_dim: dv as u32,
                    tiled,
                    capture_from: 1,
                    channels: channels as u32,
                    scale: (dk as f32).powf(-0.5),
                    capture_count: 1,
                    _pad: 0,
                };
                let mut encoder = kjarni_transformers::gpu::GpuEncoder::from_encoder(
                    ctx.device.create_command_encoder(&Default::default()),
                );
                kernel.encode_workgroups(
                    &ctx,
                    &mut encoder,
                    &ctx.uniform_buffer(&info),
                    &[&qkv, &a, &b, &params, &state, &captured, &out],
                    [dv.div_ceil(DELTA_COLS) as u32, nv as u32, batch as u32],
                );
                ctx.queue.submit(Some(encoder.finish()));
                async move {
                    (
                        out.to_ndarray_1d::<f32>().await.unwrap(),
                        state.to_ndarray_1d::<f32>().await.unwrap(),
                        captured.to_ndarray_1d::<f32>().await.unwrap(),
                    )
                }
            };
            let want = run(&kernels.delta).await;
            let got = run(&kernels.delta_step).await;
            for (what, g, w) in [
                ("output", &got.0, &want.0),
                ("state", &got.1, &want.1),
                ("captured", &got.2, &want.2),
            ] {
                let worst = g
                    .iter()
                    .zip(w.iter())
                    .map(|(g, w)| (g - w).abs())
                    .fold(0.0f32, f32::max);
                assert!(worst < 1e-5, "{what}, tiled {tiled}: differs by {worst:e}");
            }
            assert!(want.0.iter().any(|x| x.abs() > 1e-3));
        }
    }
}
