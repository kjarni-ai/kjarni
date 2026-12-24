//! A GPU kernel for performing embedding lookups.
//!
//! Supports F32, BF16, packed Q4_K and Q8_0 embedding tables. Output is always
//! F32.

use std::sync::Arc;

use crate::gpu::GpuTensor;
use crate::tensor::DType;
use crate::{WgpuContext, gpu_profile};

/// Uniforms for the lookup shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct LookupUniforms {
    output_size: u32,
    output_batch_stride: u32,
    output_seq_stride: u32,
    input_seq_len: u32,
    vocab_size: u32,
    hidden_size: u32,
    dtype: u32, // 0 = F32, 1 = BF16, 2 = Q4_K, 3 = Q8_0
    _padding: u32,
}

/// A GPU kernel for performing embedding lookups.
///
/// Supports F32, BF16, packed Q4_K and Q8_0 embedding tables. Output is always
/// F32.
pub struct GpuLookup2 {
    pipeline: Arc<wgpu::ComputePipeline>,
    bind_group_layout: Arc<wgpu::BindGroupLayout>,
    context: Arc<WgpuContext>,
}

impl GpuLookup2 {
    /// Creates a new `GpuLookup2` module, compiling the lookup kernel.
    pub fn new(context: &Arc<WgpuContext>) -> Self {
        let (pipeline, bind_group_layout) = compile_lookup_pipeline(context);
        Self {
            pipeline: Arc::new(pipeline),
            bind_group_layout: Arc::new(bind_group_layout),
            context: context.clone(),
        }
    }

    /// Encodes the lookup operation.
    ///
    /// Supports F32, BF16, packed Q4_K (rows a whole number of 256-weight
    /// blocks) and Q8_0 tables in the GPU's 9-word layout (rows a whole number
    /// of 32-weight blocks). Output is always F32.
    ///
    /// output[i, j, k] = embedding_table[input_ids[i, j], k]
    pub fn encode(
        &self,
        encoder: &mut crate::gpu::GpuEncoder,
        embedding_table: &GpuTensor, // [vocab_size, hidden_size], F32, BF16, Q4_K or Q8_0
        input_ids: &GpuTensor,       // [batch_size, seq_len], U32
        output: &GpuTensor,          // [batch_size, seq_len, hidden_size], F32
    ) {
        // Validation
        assert_eq!(embedding_table.rank(), 2, "Embedding table must be 2D");
        assert_eq!(input_ids.rank(), 2, "Input IDs must be 2D");
        assert_eq!(output.rank(), 3, "Output must be 3D");

        let output_shape = output.shape();
        let batch_size = output_shape[0];
        let seq_len = output_shape[1];
        let hidden_size = output_shape[2];

        assert_eq!(
            batch_size,
            input_ids.shape()[0],
            "Batch dimensions must match"
        );
        assert_eq!(seq_len, input_ids.shape()[1], "Sequence length must match");
        assert_eq!(
            hidden_size,
            embedding_table.shape()[1],
            "Hidden size must match"
        );

        let dtype = match embedding_table.dtype() {
            DType::F32 => 0u32,
            DType::BF16 => 1u32,
            DType::Q4_K => {
                assert!(
                    hidden_size.is_multiple_of(256),
                    "a Q4_K embedding row of {hidden_size} is not whole 256-weight blocks"
                );
                2u32
            }
            DType::Q8_0 => {
                assert!(
                    hidden_size.is_multiple_of(32),
                    "a Q8_0 embedding row of {hidden_size} is not whole 32-weight blocks"
                );
                3u32
            }
            other => panic!(
                "Unsupported embedding dtype: {:?}. Expected F32, BF16, Q4_K or Q8_0.",
                other
            ),
        };

        let uniforms = LookupUniforms {
            output_size: output.num_elements() as u32,
            output_batch_stride: (seq_len * hidden_size) as u32,
            output_seq_stride: hidden_size as u32,
            input_seq_len: seq_len as u32,
            vocab_size: embedding_table.shape()[0] as u32,
            hidden_size: hidden_size as u32,
            dtype,
            _padding: 0,
        };

        let uniform_buffer = self.context.uniform_buffer(&uniforms);

        let bind_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lookup Bind Group"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: embedding_table.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: input_ids.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.buffer().as_entire_binding(),
                    },
                ],
            });

        gpu_profile!(
            self.context,
            encoder,
            "EmbeddingLookup",
            |pass: &mut wgpu::ComputePass<'_>| {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let workgroups = uniforms.output_size.div_ceil(256);
                crate::gpu_ops::utils::dispatch_1d(pass, workgroups);
            }
        );
    }
}

fn compile_lookup_pipeline(
    context: &WgpuContext,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let shader = context
        .device
        .create_shader_module(wgpu::include_wgsl!("lookup2.wgsl"));

    let bind_group_layout =
        context
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Lookup Bind Group Layout"),
                entries: &[
                    // Uniforms @binding(0)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // Embedding Table @binding(1) - array<u32> to support both F32 and BF16
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // Input IDs (u32) @binding(2)
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // Output (f32) @binding(3)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

    let pipeline_layout = context
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Lookup Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

    let pipeline = context
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Lookup Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    (pipeline, bind_group_layout)
}

#[cfg(test)]
mod tests;
