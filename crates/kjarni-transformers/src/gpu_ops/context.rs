use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, anyhow};
use tokio::sync::Mutex;
use wgpu::util::DeviceExt;
use wgpu::{
    Adapter, DeviceDescriptor, Features, Instance, InstanceDescriptor, Limits, PowerPreference,
    RequestAdapterOptions,
};

use crate::gpu::GpuTensorPool;
use crate::gpu_ops::profiler::GpuProfiler;
use crate::gpu_ops::uniforms::GpuUniformBuffer;

/// How many uploaded bytes may sit in staging before [`WgpuContext::upload_buffer`]
/// waits for the copies to finish.
const UPLOAD_DRAIN_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct GpuMemoryInfo {
    pub max_buffer_size: u64,
    pub max_texture_dimension_2d: u32,
    pub max_storage_buffer_binding_size: u64,
    pub available_memory: Option<u64>,
    pub reserved_for_kv_cache: u64,
}

impl GpuMemoryInfo {
    pub fn print_summary(&self) {
        log::debug!(
            "gpu memory: max_buffer={:.2}GB, max_binding={:.2}GB, kv_reserved={:.2}GB",
            self.max_buffer_size as f64 / 1_073_741_824.0,
            self.max_storage_buffer_binding_size as f64 / 1_073_741_824.0,
            self.reserved_for_kv_cache as f64 / 1_073_741_824.0
        );
        if let Some(available) = self.available_memory {
            log::debug!(
                "available vram: {:.2}GB",
                available as f64 / 1_073_741_824.0
            );
        }
    }
}

pub struct WgpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter: Adapter,
    pub memory_info: GpuMemoryInfo,
    allocated_memory: AtomicUsize,
    inference_pool: OnceLock<Arc<Mutex<GpuTensorPool>>>,
    pub profiler: GpuProfiler,
    pub uniform_arena: GpuUniformBuffer,
    uniform_buffers: std::sync::Mutex<HashMap<Vec<u8>, wgpu::Buffer>>,
    /// Bytes uploaded through [`Self::upload_buffer`] since its staging was last drained.
    undrained_upload_bytes: AtomicUsize,
    /// The last out-of-memory error the device reported, kept by
    /// [`on_device_error`] until [`Self::upload_buffer`] reports it.
    out_of_memory: Arc<std::sync::Mutex<Option<String>>>,
    /// Quantised GEMVs round their activations to int8 and multiply with
    /// dot4I8Packed. Off when [`GpuConfig::exact_quantized`] is set or the WGSL
    /// implementation lacks packed integer dot products.
    pub int8_activations: bool,
    /// Decoders over quantised weights keep their KV cache in f16. Off when
    /// [`GpuConfig::exact_quantized`] is set or the device lacks
    /// `SHADER_F16`.
    pub f16_kv_cache: bool,
    /// Quantised prefill GEMMs run on tensor cores in f16 (`linear_tc.wgsl`).
    /// Off when [`GpuConfig::exact_quantized`] is set, or the device lacks
    /// 16x16x16 f16 cooperative matrices with f32 accumulators or does not run
    /// 32-lane subgroups, which the kernels' warp layout assumes.
    pub tensor_cores: bool,
}

/// The largest workgroup any shader in the crate declares, `(32, 32, 1)`.
///
/// A device request that asks for less than this succeeds, and the oversized
/// pipelines then fail to build without stopping the dispatch, so the output is
/// silently NaN. Checked up front instead.
const REQUIRED_INVOCATIONS: u32 = 1024;

/// Distinct uniform values kept by [`WgpuContext::uniform_buffer`]. Far more than one
/// token uses, so a decode step finds last step's buffers even with a few new ones.
const MAX_UNIFORM_BUFFERS: usize = 4096;

/// Whether `adapter` can run linear_tc.wgsl: f16 shaders, 16x16x16 cooperative
/// matrices of f16 into f32, and 32-lane subgroups.
fn tensor_cores_usable(adapter: &Adapter) -> bool {
    let needed = Features::SHADER_F16 | Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
    if !adapter.features().contains(needed) {
        return false;
    }
    let info = adapter.get_info();
    if info.subgroup_min_size != 32 || info.subgroup_max_size != 32 {
        return false;
    }
    adapter.cooperative_matrix_properties().iter().any(|p| {
        (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && p.cr_type == wgpu::CooperativeScalarType::F32
    })
}

fn new_instance() -> Instance {
    let mut descriptor = InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::PRIMARY;
    descriptor.flags = wgpu::InstanceFlags::empty();
    Instance::new(descriptor)
}

/// The process's one wgpu instance. NVIDIA's Vulkan driver gives a process about
/// sixteen instances and does not take them back when they are dropped, after
/// which only other adapters remain: the integrated GPU or llvmpipe, a software
/// renderer. Every context shares this one, so any number of contexts, one after
/// another, find the same GPU.
#[cfg(not(target_arch = "wasm32"))]
fn shared_instance() -> Instance {
    static INSTANCE: OnceLock<Instance> = OnceLock::new();
    INSTANCE.get_or_init(new_instance).clone()
}

/// In the browser an instance cannot be kept in a static; each context makes its own.
#[cfg(target_arch = "wasm32")]
fn shared_instance() -> Instance {
    new_instance()
}

impl WgpuContext {
    pub async fn new() -> Result<Arc<Self>> {
        Self::with_config(GpuConfig::default()).await
    }

    pub fn is_available() -> bool {
        true
    }

    /// A buffer initialised with `contents`.
    ///
    /// wgpu copies the contents through a staging buffer that it frees once a
    /// submission carrying the copy completes, and on Vulkan it places staging
    /// in VRAM when the device has host-visible VRAM. A model upload with no
    /// submission in between would hold a second copy of its weights there, so
    /// the staging is drained every [`UPLOAD_DRAIN_BYTES`].
    ///
    /// Fails when the device has no memory left for the buffer, or the buffer is
    /// larger than the device allows. The device stays usable: dropping what was
    /// loaded so far frees its memory.
    pub fn upload_buffer(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer> {
        let max = self.device.limits().max_buffer_size;
        if contents.len() as u64 > max {
            return Err(anyhow!(
                "'{label}' needs a {} buffer, and this GPU's largest is {}",
                human_bytes(contents.len() as u64),
                human_bytes(max)
            ));
        }
        // What create_buffer_init does, except that it panics when the
        // allocation fails, and here that is an error the caller can handle.
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        let size = ((contents.len() as u64 + align - 1) & !(align - 1)).max(align);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: !contents.is_empty(),
        });
        if !contents.is_empty() {
            let Ok(mut mapped) = buffer.get_mapped_range_mut(..) else {
                let cause = self.out_of_memory.lock().unwrap().take();
                return Err(anyhow!(
                    "out of GPU memory: could not allocate {} for '{label}'{}. \
                     Use a quantized build of the model, or run it on the CPU",
                    human_bytes(contents.len() as u64),
                    cause.map(|c| format!(" ({c})")).unwrap_or_default()
                ));
            };
            mapped.slice(..contents.len()).copy_from_slice(contents);
            drop(mapped);
            buffer.unmap();
        }
        let undrained = self
            .undrained_upload_bytes
            .fetch_add(contents.len(), Ordering::Relaxed)
            + contents.len();
        if undrained >= UPLOAD_DRAIN_BYTES {
            self.undrained_upload_bytes.store(0, Ordering::Relaxed);
            self.queue.submit(std::iter::empty());
            // WebGPU cannot block here; the browser manages its staging itself.
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        Ok(buffer)
    }

    /// Whether an out-of-memory error is waiting for [`Self::check_out_of_memory`].
    pub(crate) fn out_of_memory_pending(&self) -> bool {
        self.out_of_memory.lock().unwrap().is_some()
    }

    /// Returns an error if the GPU ran out of memory since the last check.
    ///
    /// Buffers made without [`Self::upload_buffer`], such as the inference
    /// pool's, are not checked when they are created; a failed one makes every
    /// command that uses it a no-op, so whatever is read back is not the result.
    /// Each readback calls this once the GPU is idle, and clears the error, so
    /// the device can be used again once memory is freed.
    pub fn check_out_of_memory(&self) -> Result<()> {
        match self.out_of_memory.lock().unwrap().take() {
            None => Ok(()),
            Some(cause) => Err(anyhow!(
                "out of GPU memory while running the model ({cause}). \
                 Use a quantized build of the model, a shorter input, or run it on the CPU"
            )),
        }
    }

    /// A uniform buffer holding `value`, shared with every other use of the same bytes.
    ///
    /// A token's dispatches repeat the last token's shapes almost exactly, and a buffer
    /// that is never written again can serve them all. Creating one per dispatch costs
    /// an allocation and a staging copy each, several hundred per token.
    pub fn uniform_buffer<T: bytemuck::Pod>(&self, value: &T) -> wgpu::Buffer {
        let bytes = bytemuck::bytes_of(value);
        let mut buffers = self.uniform_buffers.lock().unwrap();
        if let Some(buffer) = buffers.get(bytes) {
            return buffer.clone();
        }
        // Keys that grow with the position would otherwise accumulate forever.
        if buffers.len() >= MAX_UNIFORM_BUFFERS {
            buffers.clear();
        }
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shared uniforms"),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        buffers.insert(bytes.to_vec(), buffer.clone());
        buffer
    }

    pub async fn with_config(config: GpuConfig) -> Result<Arc<Self>> {
        let instance = shared_instance();

        // Requested, never required. A browser exposes timestamp queries only
        // behind a developer flag, and demanding them makes `request_device` fail
        // outright rather than merely losing the profiler.
        // SHADER_F16 lets a KV cache hold f16; cooperative matrices run the
        // tensor-core GEMMs.
        const WANTED: Features = Features::TIMESTAMP_QUERY
            .union(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
            .union(Features::SHADER_F16)
            .union(Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

        let int8_activations = !config.exact_quantized
            && instance
                .wgsl_language_features()
                .contains(wgpu::WgslLanguageFeatures::Packed4x8IntegerDotProduct);

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await?;

        let _adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let required_features = WANTED & adapter.features();
        let timestamps = required_features.contains(Features::TIMESTAMP_QUERY);
        let f16_kv_cache =
            !config.exact_quantized && required_features.contains(Features::SHADER_F16);
        let tensor_cores = !config.exact_quantized && tensor_cores_usable(&adapter);
        let mut required_features = required_features;
        if !tensor_cores {
            required_features.remove(Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
        }
        if !timestamps {
            log::info!("adapter has no timestamp queries; GPU profiling is disabled");
        }

        log::info!(
            "Adapter reported limits: max_storage_buffer_binding_size={} ({:.2}MB), max_buffer_size={} ({:.2}GB)",
            adapter_limits.max_storage_buffer_binding_size,
            adapter_limits.max_storage_buffer_binding_size as f64 / 1_048_576.0,
            adapter_limits.max_buffer_size,
            adapter_limits.max_buffer_size as f64 / 1_073_741_824.0,
        );

        // Five shader entry points declare more than 256 invocations per workgroup:
        // two at (32, 32, 1), two at (512, 1, 1) and one at (8, 8, 8). WebGPU only
        // guarantees 256, and an adapter at that floor does not fail loudly. It
        // produces NaN, which is far worse than refusing, so refuse.
        if adapter_limits.max_compute_invocations_per_workgroup < REQUIRED_INVOCATIONS {
            return Err(anyhow!(
                "adapter grants {} compute invocations per workgroup; kjarni needs {}. \
                 Its shaders cannot run here, so use the CPU backend instead.",
                adapter_limits.max_compute_invocations_per_workgroup,
                REQUIRED_INVOCATIONS,
            ));
        }

        let memory_info = Self::calculate_memory_info(&adapter, &config)?;
        memory_info.print_summary();

        if let Some(available) = memory_info.available_memory {
            let required_min = config.kv_cache_memory_mb * 1_048_576;
            if available < required_min {
                log::warn!(
                    "available vram ({:.2}GB) less than kv cache reservation ({:.2}GB)",
                    available as f64 / 1_073_741_824.0,
                    required_min as f64 / 1_073_741_824.0
                );
            }
        }

        let required_limits = Limits {
            max_buffer_size: memory_info.max_buffer_size,
            max_storage_buffer_binding_size: memory_info.max_storage_buffer_binding_size,
            max_texture_dimension_2d: memory_info.max_texture_dimension_2d,
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x.min(1024),
            max_compute_workgroup_size_y: adapter_limits.max_compute_workgroup_size_y.min(1024),
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup
                .min(1024),
            ..adapter_limits.clone()
        };

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("transformer_gpu"),
                required_features,
                required_limits,
                // SAFETY: the one experimental feature requested is
                // EXPERIMENTAL_COOPERATIVE_MATRIX, used only by linear_tc.wgsl,
                // and only on adapters that report the 16x16x16 configuration
                // it uses (see tensor_cores_usable).
                experimental_features: if tensor_cores {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                // Buffers share memory blocks, and a block is freed only once
                // every buffer in it is. A prompt's attention temporaries grow
                // with its length and the cache snapshots made meanwhile outlive
                // them, so with wgpu's default 256 MB blocks each snapshot held
                // a block of freed temporaries: gigabytes on a long prompt.
                // These hints cap shared blocks at 64 MB and give larger
                // buffers memory of their own.
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            })
            .await?;

        log::info!(
            "device initialized: max_buffer={:.2}GB, max_binding={:.2}GB",
            memory_info.max_buffer_size as f32 / 1_073_741_824.0,
            memory_info.max_storage_buffer_binding_size as f32 / 1_073_741_824.0
        );

        let out_of_memory: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
        let slot = out_of_memory.clone();
        device.on_uncaptured_error(Arc::new(move |e| on_device_error(&slot, e)));

        let device_arc = Arc::new(device.clone());
        let queue_arc = Arc::new(queue);
        let profiler = GpuProfiler::new(&device, 4096, timestamps);
        let uniform_arena = GpuUniformBuffer::new(&device, 1024 * 1024 * 4, "global_uniforms");

        Ok(Arc::new(Self {
            device: device_arc,
            queue: queue_arc,
            adapter,
            memory_info,
            allocated_memory: AtomicUsize::new(0),
            undrained_upload_bytes: AtomicUsize::new(0),
            inference_pool: OnceLock::new(),
            profiler,
            uniform_arena,
            uniform_buffers: std::sync::Mutex::new(HashMap::new()),
            out_of_memory,
            int8_activations,
            f16_kv_cache,
            tensor_cores,
        }))
    }

    pub fn get_inference_pool(self: &Arc<Self>) -> Arc<Mutex<GpuTensorPool>> {
        self.inference_pool
            .get_or_init(|| {
                log::debug!("creating shared inference pool");
                Arc::new(Mutex::new(GpuTensorPool::owned_by(self)))
            })
            .clone()
    }

    fn calculate_memory_info(adapter: &Adapter, config: &GpuConfig) -> Result<GpuMemoryInfo> {
        let limits = adapter.limits();
        let available_memory = Self::query_gpu_memory(adapter);
        let kv_cache_reservation = config.kv_cache_memory_mb * 1_048_576;

        log::debug!(
            "adapter limits: max_buffer={:.2}GB, max_binding={:.2}GB",
            limits.max_buffer_size as f64 / 1_073_741_824.0,
            limits.max_storage_buffer_binding_size as f64 / 1_073_741_824.0
        );

        if let Some(available) = available_memory {
            log::info!("detected vram: {:.2}GB", available as f64 / 1_073_741_824.0);
        } else {
            log::warn!("could not query available vram");
        }

        Ok(GpuMemoryInfo {
            max_buffer_size: limits.max_buffer_size,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            available_memory,
            reserved_for_kv_cache: kv_cache_reservation,
        })
    }

    #[cfg(target_os = "windows")]
    fn query_gpu_memory(_adapter: &Adapter) -> Option<u64> {
        // use windows::core::Interface;
        // use windows::Win32::Graphics::Dxgi::*;

        // unsafe {
        //     if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() {
        //         for i in 0..16 {
        //             if let Ok(dxgi_adapter) = factory.EnumAdapters1(i) {
        //                 let mut video_memory_info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        //                 if dxgi_adapter
        //                     .QueryVideoMemoryInfo(
        //                         0,
        //                         DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        //                         &mut video_memory_info,
        //                     )
        //                     .is_ok()
        //                 {
        //                     if video_memory_info.Budget > 0 {
        //                         return Some(video_memory_info.Budget);
        //                     }
        //                 }
        //             } else {
        //                 break;
        //             }
        //         }
        //     }
        // }

        // log::warn!("failed to query gpu memory via dxgi");
        None
    }

    #[cfg(target_os = "linux")]
    fn query_gpu_memory(_adapter: &Adapter) -> Option<u64> {
        #[cfg(feature = "nvidia")]
        {
            if let Ok(nvml) = nvml_wrapper::Nvml::init() {
                if let Ok(device) = nvml.device_by_index(0) {
                    if let Ok(memory_info) = device.memory_info() {
                        return Some(memory_info.free);
                    }
                }
            }
        }

        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("card"))
                    .unwrap_or(false)
                {
                    let mem_info_path = path.join("device/mem_info_vram_total");
                    if let Ok(contents) = std::fs::read_to_string(&mem_info_path)
                        && let Ok(bytes) = contents.trim().parse::<u64>()
                    {
                        return Some(bytes);
                    }
                }
            }
        }

        if let Ok(output) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .output()
            && let Ok(text) = String::from_utf8(output.stdout)
            && let Ok(mb) = text.trim().parse::<u64>()
        {
            return Some(mb * 1_048_576);
        }

        log::warn!("failed to query gpu memory on linux");
        None
    }

    #[cfg(target_os = "macos")]
    fn query_gpu_memory(_adapter: &Adapter) -> Option<u64> {
        use sysinfo::System;

        let mut sys = System::new_all();
        sys.refresh_memory();

        let total_memory = sys.total_memory() * 1024;
        let gpu_share = (total_memory * 3) / 4;

        Some(gpu_share)
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    fn query_gpu_memory(_adapter: &Adapter) -> Option<u64> {
        log::warn!("gpu memory query not implemented for this platform");
        None
    }

    pub fn track_allocation(&self, bytes: usize) {
        self.allocated_memory.fetch_add(bytes, Ordering::Relaxed);
        log::debug!(
            "allocated {} bytes, total: {:.2}MB",
            bytes,
            self.allocated_memory.load(Ordering::Relaxed) as f64 / 1_048_576.0
        );
    }

    pub fn track_deallocation(&self, bytes: usize) {
        self.allocated_memory.fetch_sub(bytes, Ordering::Relaxed);
        log::debug!(
            "deallocated {} bytes, total: {:.2}MB",
            bytes,
            self.allocated_memory.load(Ordering::Relaxed) as f64 / 1_048_576.0
        );
    }

    pub fn get_allocated_memory(&self) -> usize {
        self.allocated_memory.load(Ordering::Relaxed)
    }

    pub fn print_memory_usage(&self) {
        let allocated = self.get_allocated_memory();
        log::info!(
            "gpu memory: {:.2}MB allocated",
            allocated as f64 / 1_048_576.0
        );

        if let Some(available) = self.memory_info.available_memory {
            let percent = (allocated as f64 / available as f64) * 100.0;
            log::info!("vram usage: {:.1}%", percent);
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuConfig {
    pub kv_cache_memory_mb: u64,
    pub prefer_texture_embeddings: bool,
    pub min_batch_size_for_gpu: usize,
    /// Quantised weights on the GPU give the same results as on the CPU, to
    /// float rounding, instead of rounding activations to int8 for speed.
    /// Defaults to on when the environment sets `KJARNI_GPU_EXACT=1`.
    pub exact_quantized: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            kv_cache_memory_mb: 1024,
            prefer_texture_embeddings: true,
            min_batch_size_for_gpu: 128,
            exact_quantized: std::env::var("KJARNI_GPU_EXACT").is_ok_and(|v| v == "1"),
        }
    }
}

/// Drive the device until queued work completes.
///
/// Native wgpu needs an explicit pump before a `map_async` callback can run. On
/// wasm the browser's event loop owns that, and blocking is not permitted, so
/// this is a no-op and the caller's `.await` is what makes progress.
pub fn drain(device: &wgpu::Device) {
    #[cfg(not(target_arch = "wasm32"))]
    match device.poll(wgpu::PollType::wait_indefinitely()) {
        Ok(status) => log::debug!("GPU poll ok: {:?}", status),
        Err(e) => panic!("GPU poll failed: {:?}", e),
    }
    #[cfg(target_arch = "wasm32")]
    let _ = device;
}

#[cfg(test)]
mod uniform_buffer_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_same_bytes_share_a_buffer_and_different_bytes_do_not() {
        let context = WgpuContext::new().await.unwrap();
        let a = context.uniform_buffer(&[1u32, 2, 3, 4]);
        let again = context.uniform_buffer(&[1u32, 2, 3, 4]);
        let other = context.uniform_buffer(&[1u32, 2, 3, 5]);
        assert_eq!(a, again);
        assert_ne!(a, other);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_cache_does_not_grow_without_bound() {
        let context = WgpuContext::new().await.unwrap();
        for i in 0..MAX_UNIFORM_BUFFERS as u32 + 10 {
            context.uniform_buffer(&[i, 0, 0, 0]);
        }
        assert!(context.uniform_buffers.lock().unwrap().len() <= MAX_UNIFORM_BUFFERS);
    }
}

#[cfg(test)]
mod instance_tests {
    use super::WgpuContext;

    /// Twenty contexts in a row, each dropped before the next, all on the first's
    /// adapter. With an instance per context, NVIDIA's driver ran out after
    /// sixteen and the rest landed on llvmpipe.
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn contexts_past_sixteen_keep_the_same_adapter() {
        let first = WgpuContext::new().await.unwrap().adapter.get_info();
        for i in 1..20 {
            let ctx = WgpuContext::new().await.unwrap();
            let info = ctx.adapter.get_info();
            assert_eq!(
                (info.name.as_str(), info.device_type),
                (first.name.as_str(), first.device_type),
                "context {i} found a different adapter"
            );
        }
    }
}

#[cfg(test)]
mod memory_tests {
    use super::WgpuContext;

    fn storage(context: &WgpuContext, bytes: u64) -> wgpu::Buffer {
        context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("memory test"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    /// A prompt's attention temporaries grow with its length, and the buffers
    /// that outlive it (cache snapshots) are created while they are alive.
    /// The memory the device holds once the temporaries are gone has to stay
    /// close to what is still in use.
    #[tokio::test]
    #[ignore = "GPU required"]
    async fn short_lived_buffers_free_their_memory_around_long_lived_ones() {
        const MB: u64 = 1 << 20;
        let context = WgpuContext::new().await.unwrap();
        let mut kept = Vec::new();
        for i in 0..16 {
            let temporary = storage(&context, 40 * MB + i * 12 * MB);
            kept.push(storage(&context, MB));
            drop(temporary);
        }
        context.queue.submit(std::iter::empty());
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        let Some(report) = context.device.generate_allocator_report() else {
            return; // the backend keeps no allocator report
        };
        let idle = report.total_reserved_bytes - report.total_allocated_bytes;
        assert!(
            idle <= 128 * MB,
            "{} MB reserved and unused around {} MB of live buffers",
            idle / MB,
            report.total_allocated_bytes / MB
        );
        drop(kept);
    }
}

/// Handles an error the device reports outside any error scope.
///
/// wgpu's default ends the process on any such error. Running out of memory is
/// one a caller can recover from, by loading a smaller model or using the CPU, so
/// it is kept in `slot`: [`WgpuContext::upload_buffer`] returns it at once, and
/// a buffer created without a check (the inference pool's) is reported by
/// [`WgpuContext::check_out_of_memory`] at the next readback. A buffer that
/// failed to allocate is invalid, so every command that uses it until then is
/// rejected too; those rejections are expected while an out-of-memory error is
/// kept and are only logged. Any other error is a bug in a shader or in how it
/// is driven, and still panics.
fn on_device_error(slot: &std::sync::Mutex<Option<String>>, error: wgpu::Error) {
    let mut kept = slot.lock().unwrap();
    match error {
        wgpu::Error::OutOfMemory { source } => {
            log::error!("GPU out of memory: {source}");
            kept.get_or_insert_with(|| source.to_string());
        }
        other if kept.is_some() => {
            log::warn!("GPU command rejected after running out of memory: {other}");
        }
        other => panic!("wgpu error: {other}"),
    }
}

fn human_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else {
        format!("{:.1} MB", b / MB)
    }
}

#[cfg(test)]
mod device_error_tests {
    use super::*;

    fn source(msg: &str) -> wgpu::ErrorSource {
        Box::new(std::io::Error::other(msg.to_string()))
    }

    #[test]
    fn out_of_memory_is_kept_not_fatal() {
        let slot = std::sync::Mutex::new(None);
        on_device_error(
            &slot,
            wgpu::Error::OutOfMemory {
                source: source("vkAllocateMemory failed"),
            },
        );
        assert_eq!(
            slot.lock().unwrap().as_deref(),
            Some("vkAllocateMemory failed")
        );
    }

    #[test]
    fn errors_after_running_out_of_memory_are_not_fatal() {
        let slot = std::sync::Mutex::new(None);
        on_device_error(
            &slot,
            wgpu::Error::OutOfMemory {
                source: source("vkAllocateMemory failed"),
            },
        );
        on_device_error(
            &slot,
            wgpu::Error::Validation {
                source: source("Buffer with 'GpuTensorPool' label is invalid"),
                description: "Buffer with 'GpuTensorPool' label is invalid".into(),
            },
        );
        on_device_error(
            &slot,
            wgpu::Error::OutOfMemory {
                source: source("a second allocation failed"),
            },
        );
        // The first cause is the one reported.
        assert_eq!(
            slot.lock().unwrap().as_deref(),
            Some("vkAllocateMemory failed")
        );
    }

    #[test]
    #[should_panic(expected = "wgpu error")]
    fn validation_errors_still_panic() {
        let slot = std::sync::Mutex::new(None);
        on_device_error(
            &slot,
            wgpu::Error::Validation {
                source: source("bad binding"),
                description: "bad binding".into(),
            },
        );
    }

    #[test]
    fn sizes_read_as_mb_or_gb() {
        assert_eq!(human_bytes(512 * 1_048_576), "512.0 MB");
        assert_eq!(human_bytes(3 * 1_073_741_824 / 2), "1.50 GB");
    }

    /// Fills the GPU with 1 GB uploads until one fails, then checks the failure
    /// is an error rather than an abort and that the device still works once the
    /// uploads are dropped. Needs a GPU, and takes all of its memory for a moment.
    #[tokio::test]
    #[ignore = "needs a GPU; fills its memory"]
    async fn running_out_of_memory_is_an_error_and_the_device_recovers() {
        let ctx = WgpuContext::new().await.unwrap();
        let chunk = vec![1u8; (ctx.device.limits().max_buffer_size as usize).min(1 << 30)];
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;

        let mut kept = Vec::new();
        let error = loop {
            match ctx.upload_buffer("fill", &chunk, usage) {
                Ok(buffer) => kept.push(buffer),
                Err(e) => break e,
            }
            assert!(kept.len() < 1024, "never ran out of memory");
        };
        let message = error.to_string();
        assert!(
            message.starts_with("out of GPU memory: could not allocate"),
            "{message}"
        );
        assert!(message.contains("'fill'"), "{message}");

        drop(kept);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let buffer = ctx
            .upload_buffer("after", &chunk, usage)
            .expect("device unusable after OOM");
        assert_eq!(buffer.size(), chunk.len() as u64);
    }

    /// A buffer created without a check, as the inference pool creates its
    /// temporaries, fails on a full GPU; a command that reads it, and the
    /// readback after, give an error instead of a panic, and the device works
    /// once memory is freed.
    #[tokio::test]
    #[ignore = "needs a GPU; fills its memory"]
    async fn a_failed_temporary_is_an_error_at_the_next_readback() {
        use crate::gpu::GpuTensor;
        use crate::tensor::DType;

        let ctx = WgpuContext::new().await.unwrap();
        let out = GpuTensor::zeros(&ctx, vec![1024], DType::F32, "out").unwrap();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let mut kept = Vec::new();
        for piece in [1usize << 30, 1 << 26, 1 << 22] {
            let chunk = vec![1u8; piece.min(ctx.device.limits().max_buffer_size as usize)];
            while let Ok(buffer) = ctx.upload_buffer("fill", &chunk, usage) {
                kept.push(buffer);
            }
        }

        let temp = GpuTensor::uninitialized(&ctx, vec![64 << 20], DType::F32, "temp");
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(temp.buffer(), 0, out.buffer(), 0, 4096);
        ctx.queue.submit(Some(encoder.finish()));
        let error = out.read_raw_data().await.expect_err("read a failed buffer");
        assert!(
            error
                .to_string()
                .starts_with("out of GPU memory while running the model"),
            "{error}"
        );

        drop((temp, kept));
        assert_eq!(out.read_raw_data().await.unwrap(), vec![0u8; 4096]);
    }
}
