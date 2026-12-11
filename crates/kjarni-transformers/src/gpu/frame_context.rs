use crate::WgpuContext;
use crate::gpu::GpuTensorPool;
use std::sync::Arc;
use tokio::sync::MutexGuard;
use wgpu::CommandEncoder;

/// A command encoder that keeps one compute pass open across dispatches.
///
/// wgpu records every compute pass as a command buffer of its own, with its
/// resource transitions worked out when it ends. On an RTX A2000 that costs
/// about 10 us of GPU time and several of CPU per pass, more than most decode
/// kernels take. Dispatches recorded through [`pass`](Self::pass) share one
/// pass; wgpu still places a barrier between two dispatches that depend on
/// each other, so they run in order.
///
/// It dereferences to the `wgpu::CommandEncoder`, for copies and passes of
/// their own. Doing so first ends the shared pass, so commands keep the order
/// they were recorded in.
pub struct GpuEncoder {
    encoder: CommandEncoder,
    pass: Option<wgpu::ComputePass<'static>>,
}

impl GpuEncoder {
    pub fn new(device: &wgpu::Device, label: &str) -> Self {
        Self::from_encoder(
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
        )
    }

    pub fn from_encoder(encoder: CommandEncoder) -> Self {
        Self {
            encoder,
            pass: None,
        }
    }

    /// The shared compute pass, begun if none is open.
    pub fn pass(&mut self) -> &mut wgpu::ComputePass<'static> {
        if self.pass.is_none() {
            let pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("shared compute pass"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            self.pass = Some(pass);
        }
        self.pass.as_mut().expect("just opened")
    }

    /// The wgpu encoder, after ending the shared pass.
    pub fn raw(&mut self) -> &mut CommandEncoder {
        self.pass = None;
        &mut self.encoder
    }

    pub fn finish(mut self) -> wgpu::CommandBuffer {
        self.pass = None;
        self.encoder.finish()
    }
}

impl std::ops::Deref for GpuEncoder {
    type Target = CommandEncoder;

    fn deref(&self) -> &CommandEncoder {
        &self.encoder
    }
}

impl std::ops::DerefMut for GpuEncoder {
    fn deref_mut(&mut self) -> &mut CommandEncoder {
        self.raw()
    }
}

/// Layers recorded between submissions in a decoder's forward pass.
pub const LAYERS_PER_SUBMIT: usize = 4;

/// Submits what `encoder` has recorded and leaves it a fresh encoder, so the
/// GPU starts on those commands while the CPU records the rest. The queue runs
/// submissions in order, so this changes nothing but when the work starts.
pub fn submit_recorded(context: &WgpuContext, encoder: &mut GpuEncoder) {
    let fresh = GpuEncoder::new(&context.device, "GpuFrameContext Encoder");
    let recorded = std::mem::replace(encoder, fresh);
    context.queue.submit(Some(recorded.finish()));
}

/// Runs what `encoder` has recorded, waits for it, and returns `tensor`'s f32
/// values, so the CPU can work on a pass's intermediate result, such as the
/// hidden states a layer's experts take. `encoder` is left fresh.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_f32_now(
    context: &WgpuContext,
    encoder: &mut GpuEncoder,
    tensor: &crate::gpu::GpuTensor,
) -> anyhow::Result<Vec<f32>> {
    read_now(context, encoder, tensor, crate::gpu::DType::F32)
}

/// [`read_f32_now`] for a u32 tensor, such as token ids.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_u32_now(
    context: &WgpuContext,
    encoder: &mut GpuEncoder,
    tensor: &crate::gpu::GpuTensor,
) -> anyhow::Result<Vec<u32>> {
    read_now(context, encoder, tensor, crate::gpu::DType::U32)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_now<T: bytemuck::Pod>(
    context: &WgpuContext,
    encoder: &mut GpuEncoder,
    tensor: &crate::gpu::GpuTensor,
    dtype: crate::gpu::DType,
) -> anyhow::Result<Vec<T>> {
    anyhow::ensure!(
        tensor.dtype() == dtype,
        "reading {dtype:?} values from a {:?} tensor",
        tensor.dtype()
    );
    let bytes = (tensor.num_elements() * std::mem::size_of::<T>()) as u64;
    let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read_now staging"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(tensor.buffer(), 0, &staging, 0, bytes);
    submit_recorded(context, encoder);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    crate::gpu_ops::context::drain(&context.device);
    context.check_out_of_memory()?;
    rx.recv()
        .map_err(|_| anyhow::anyhow!("GPU readback channel closed"))??;
    let values = {
        let view = slice.get_mapped_range()?;
        bytemuck::cast_slice::<u8, T>(&view).to_vec()
    };
    staging.unmap();
    Ok(values)
}

/// Writes `values` into the start of `tensor`. The write lands before any
/// command submitted after this call, and after every one submitted before.
pub fn write_f32(context: &WgpuContext, tensor: &crate::gpu::GpuTensor, values: &[f32]) {
    debug_assert!(values.len() <= tensor.num_elements());
    context
        .queue
        .write_buffer(tensor.buffer(), 0, bytemuck::cast_slice(values));
}

/// After layer `layer` of a pass ending at `end_layer`: submits every
/// LAYERS_PER_SUBMIT layers, except after the last, which the frame submits.
pub fn submit_between_layers(
    context: &WgpuContext,
    encoder: &mut GpuEncoder,
    layer: usize,
    end_layer: usize,
) {
    if submits_after(layer, end_layer) {
        submit_recorded(context, encoder);
    }
}

fn submits_after(layer: usize, end_layer: usize) -> bool {
    (layer + 1).is_multiple_of(LAYERS_PER_SUBMIT) && layer + 1 < end_layer
}

/// A guard that manages the resources for a single frame of GPU work.
pub struct GpuFrameContext<'a> {
    pub encoder: Option<GpuEncoder>,
    pub pool_guard: MutexGuard<'a, GpuTensorPool>,
    pub context: &'a Arc<WgpuContext>,
    submitted: bool,
}

impl<'a> GpuFrameContext<'a> {
    pub fn new(context: &'a Arc<WgpuContext>, pool_guard: MutexGuard<'a, GpuTensorPool>) -> Self {
        let encoder = GpuEncoder::new(&context.device, "GpuFrameContext Encoder");
        Self {
            encoder: Some(encoder),
            pool_guard,
            context,
            submitted: false,
        }
    }

    pub fn resources(&mut self) -> (&mut GpuEncoder, &mut GpuTensorPool) {
        (self.encoder.as_mut().unwrap(), &mut *self.pool_guard)
    }

    pub fn finish(mut self) {
        if let Some(encoder) = self.encoder.take() {
            self.context.queue.submit(Some(encoder.finish()));
        }
        self.pool_guard.next_frame();
        self.submitted = true;
    }
}

impl Drop for GpuFrameContext<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if !self.submitted && self.encoder.is_some() {
            log::warn!("GpuFrameContext dropped without submission. Work discarded.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_are_submitted_in_fours_and_the_last_is_left_to_the_frame() {
        let after: Vec<usize> = (0..12).filter(|&l| submits_after(l, 12)).collect();
        assert_eq!(after, vec![3, 7]);
        let after: Vec<usize> = (0..10).filter(|&l| submits_after(l, 10)).collect();
        assert_eq!(after, vec![3, 7]);
        // A pass over a later range of layers counts from the model's first.
        let after: Vec<usize> = (5..16).filter(|&l| submits_after(l, 16)).collect();
        assert_eq!(after, vec![7, 11]);
        assert!((0..3).all(|l| !submits_after(l, 3)));
    }
}
