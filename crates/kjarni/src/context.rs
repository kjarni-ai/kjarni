//! How many tokens of conversation to keep: the context a chat or an agent
//! works within.
//!
//! The default is the smallest of three limits, and never less than
//! [`MIN_CONTEXT`] unless the model's own limit is smaller:
//!
//! - the model's context length;
//! - on the GPU, what the KV cache can hold in the memory left after the
//!   weights;
//! - what the device can process again within [`GPU_PROMPT_SECONDS`] or
//!   [`CPU_PROMPT_SECONDS`]. A conversation that outgrows its context is
//!   folded or cut and the prompt processed again, so this keeps that wait
//!   short.
//!
//! Prompt speed is measured: the first prompt of at least
//! [`MIN_MEASURED_PROMPT`] tokens a model processes is timed, and its speed
//! kept in `prompt-speed.json` in the cache folder, by model, device and
//! weight size. Until a model has been measured on the machine, the speed is
//! estimated from the size of the weights: prompt processing reads every
//! weight once per batch of tokens and does work in proportion to their
//! number, so speed times weight size stays nearly constant across models on
//! one machine. The constants come from an RTX A2000 and an i7-13700 (see
//! [`GPU_PROMPT_RATE`]). An explicit size overrides both.
//!
//! Free memory is read from the device when the caller does not give it: on
//! the GPU by [`free_vram_bytes`], on the CPU by [`available_ram_bytes`].

use crate::Device;

/// The smallest default context, in tokens.
pub const MIN_CONTEXT: usize = 4096;

/// Seconds the GPU may spend processing the whole context again.
pub const GPU_PROMPT_SECONDS: f64 = 60.0;
/// Seconds the CPU may spend processing the whole context again.
pub const CPU_PROMPT_SECONDS: f64 = 120.0;

/// Prompt tokens per second times bytes of weights on the GPU. Measured on an
/// RTX A2000: 1.3e12 to 1.7e12 for Llama 3.2 1B and 3B and Qwen 3.5 4B and
/// 9B at Q4_K_M; this is a little under, as long prompts run slower.
pub const GPU_PROMPT_RATE: f64 = 1.2e12;
/// The same on the CPU. Measured on an i7-13700: 1.7e11 to 2.1e11 for Llama
/// 3.2 1B and Qwen 3.5 4B and 9B at Q4_K_M.
pub const CPU_PROMPT_RATE: f64 = 1.6e11;

/// The fewest prompt tokens whose processing time is kept as the machine's
/// prompt speed; shorter prompts are dominated by fixed costs.
pub const MIN_MEASURED_PROMPT: usize = 512;

/// The file in the cache folder that keeps measured prompt speeds.
pub const PROMPT_SPEED_FILE: &str = "prompt-speed.json";

/// The key a prompt speed is kept under: the model, the device and the bytes
/// of its weights, which tell its builds apart.
pub fn prompt_speed_key(model: &str, device: Device, weight_bytes: u64) -> String {
    let device = match device {
        Device::Wgpu => "gpu",
        _ => "cpu",
    };
    format!("{model}|{device}|{weight_bytes}")
}

/// The prompt speed measured for `key` in `cache_dir`, in tokens per second.
pub fn measured_prompt_speed(cache_dir: &std::path::Path, key: &str) -> Option<f64> {
    let text = std::fs::read_to_string(cache_dir.join(PROMPT_SPEED_FILE)).ok()?;
    let speeds: std::collections::BTreeMap<String, f64> = serde_json::from_str(&text).ok()?;
    speeds
        .get(key)
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
}

/// Keeps `tokens_per_second` as the prompt speed for `key` in `cache_dir`,
/// in place of any before. A file that cannot be read is started again.
pub fn record_prompt_speed(
    cache_dir: &std::path::Path,
    key: &str,
    tokens_per_second: f64,
) -> std::io::Result<()> {
    if !tokens_per_second.is_finite() || tokens_per_second <= 0.0 {
        return Ok(());
    }
    let path = cache_dir.join(PROMPT_SPEED_FILE);
    let mut speeds: std::collections::BTreeMap<String, f64> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    speeds.insert(key.to_string(), tokens_per_second);
    std::fs::create_dir_all(cache_dir)?;
    // Written beside it and renamed, so a reader never sees half a file.
    let part = path.with_extension(format!("json.{}.part", std::process::id()));
    std::fs::write(&part, serde_json::to_string_pretty(&speeds)?)?;
    std::fs::rename(&part, &path)
}

/// Memory kept free on the GPU for the work of a forward pass beside the
/// weights and the KV cache.
pub const GPU_WORKING_MEMORY: u64 = 768 * 1024 * 1024;

/// VRAM the weights take once loaded, with the buffers that come with them:
/// `weight_bytes` and a fifth more. The KV cache is sized from what is left.
pub fn gpu_weights_footprint(weight_bytes: u64) -> u64 {
    weight_bytes + weight_bytes / 5
}

/// The least free VRAM a model with `weight_bytes` of weights loads in: its
/// [`gpu_weights_footprint`] plus [`GPU_WORKING_MEMORY`]. Above that, the
/// context is sized to fit whatever memory remains.
pub fn gpu_bytes_needed(weight_bytes: u64) -> u64 {
    gpu_weights_footprint(weight_bytes) + GPU_WORKING_MEMORY
}

/// Free memory in bytes on the GPU wgpu picks by default, or `None` when it
/// cannot be read:
///
/// - NVIDIA: `nvidia-smi`, for the first GPU;
/// - Linux, other GPUs: the `amdgpu` driver's counters in sysfs, for the card
///   with the most VRAM;
/// - Windows, other GPUs: DXGI's budget for the adapter with the most
///   dedicated memory, less what is in use; for a GPU without its own memory,
///   the shared memory's;
/// - macOS: the GPU shares the system memory, so the RAM available.
#[cfg(not(target_arch = "wasm32"))]
pub fn free_vram_bytes() -> Option<u64> {
    nvidia_free_vram().or_else(platform_free_vram)
}

#[cfg(not(target_arch = "wasm32"))]
fn nvidia_free_vram() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    // One line per GPU; the first is the one wgpu picks by default.
    let mib: u64 = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()?;
    Some(mib * 1_048_576)
}

#[cfg(target_os = "linux")]
fn platform_free_vram() -> Option<u64> {
    amdgpu_free_vram(std::path::Path::new("/sys/class/drm"))
}

/// Free VRAM of the card under `drm` (`/sys/class/drm`) with the most VRAM,
/// from the `mem_info_vram_total` and `mem_info_vram_used` files the
/// `amdgpu` driver writes.
#[cfg(any(target_os = "linux", test))]
fn amdgpu_free_vram(drm: &std::path::Path) -> Option<u64> {
    let read = |path: std::path::PathBuf| -> Option<u64> {
        std::fs::read_to_string(path).ok()?.trim().parse().ok()
    };
    std::fs::read_dir(drm)
        .ok()?
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            // card0, card1: not the connectors, such as card0-HDMI-A-1.
            name.strip_prefix("card")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .filter_map(|e| {
            let device = e.path().join("device");
            let total = read(device.join("mem_info_vram_total"))?;
            let used = read(device.join("mem_info_vram_used"))?;
            Some((total, total.saturating_sub(used)))
        })
        .max_by_key(|&(total, _)| total)
        .map(|(_, free)| free)
}

#[cfg(target_os = "windows")]
fn platform_free_vram() -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
        IDXGIFactory1,
    };
    use windows::core::Interface;
    // A GPU with less of its own memory than this is integrated, and works
    // from the shared memory.
    const DEDICATED: u64 = 512 * 1024 * 1024;
    // SAFETY: plain COM calls on interfaces DXGI hands out; each result is
    // checked, and `info` is a local the call writes into.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut best: Option<(u64, u64)> = None;
        for i in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(i) else {
                break;
            };
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let Ok(adapter) = adapter.cast::<IDXGIAdapter3>() else {
                continue;
            };
            let dedicated = desc.DedicatedVideoMemory as u64;
            let group = if dedicated >= DEDICATED {
                DXGI_MEMORY_SEGMENT_GROUP_LOCAL
            } else {
                DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL
            };
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            if adapter.QueryVideoMemoryInfo(0, group, &mut info).is_err() {
                continue;
            }
            let free = info.Budget.saturating_sub(info.CurrentUsage);
            if best.is_none_or(|(d, _)| dedicated > d) {
                best = Some((dedicated, free));
            }
        }
        best.map(|(_, free)| free)
    }
}

#[cfg(target_os = "macos")]
fn platform_free_vram() -> Option<u64> {
    available_ram_bytes()
}

#[cfg(not(any(
    target_arch = "wasm32",
    target_os = "linux",
    target_os = "windows",
    target_os = "macos"
)))]
fn platform_free_vram() -> Option<u64> {
    None
}

/// RAM available to a new program, in bytes: free memory plus what the
/// system would give up, such as its file cache. `None` when it cannot be
/// read.
#[cfg(not(target_arch = "wasm32"))]
pub fn available_ram_bytes() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    Some(system.available_memory()).filter(|&bytes| bytes > 0)
}

/// Where a registry model runs when it is allowed to fall back: the build
/// and device it loads with, and why, when that is not what was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitPlan {
    pub build: kjarni_transformers::models::WeightsBuild,
    pub gpu: bool,
    /// Why the plan differs from the request; `None` when it does not.
    pub reason: Option<String>,
}

/// The first of these that fits in `free` bytes of VRAM: `build` on the GPU;
/// the GGUF on the GPU, unless `build` was asked for by name (`explicit`);
/// then the CPU, with the GGUF unless `explicit`. `bytes` is a build's
/// weights, as on disk or as the registry gives their download.
pub fn fit_to_memory(
    model: kjarni_transformers::models::ModelType,
    build: kjarni_transformers::models::WeightsBuild,
    explicit: bool,
    free: u64,
    bytes: impl Fn(kjarni_transformers::models::WeightsBuild) -> u64,
) -> FitPlan {
    use kjarni_transformers::models::WeightsBuild;
    let gb = |b: u64| b as f64 / 1_073_741_824.0;
    let needed = |b| gpu_bytes_needed(bytes(b));
    if needed(build) <= free {
        return FitPlan {
            build,
            gpu: true,
            reason: None,
        };
    }
    let why = format!(
        "{} needs about {:.1} GB of VRAM and {:.1} GB is free",
        model.build_name(build),
        gb(needed(build)),
        gb(free)
    );
    let smaller = (!explicit && build != WeightsBuild::Gguf && model.gguf().is_some())
        .then_some(WeightsBuild::Gguf);
    if let Some(gguf) = smaller
        && needed(gguf) <= free
    {
        return FitPlan {
            build: gguf,
            gpu: true,
            reason: Some(format!("{why}; running the GGUF on the GPU")),
        };
    }
    FitPlan {
        build: smaller.unwrap_or(build),
        gpu: false,
        reason: Some(format!("{why}; running on the CPU, which is slower")),
    }
}

/// What decides a context size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextLimit {
    /// The size was asked for.
    Requested,
    /// The model's context length.
    Model,
    /// The memory left for the KV cache.
    Memory,
    /// How long processing the whole prompt again would take, estimated
    /// from the weights' size.
    PromptTime,
    /// How long processing the whole prompt again would take, from the
    /// prompt speed measured on this machine.
    MeasuredPromptTime,
    /// [`MIN_CONTEXT`]: the other limits came out smaller.
    Minimum,
}

impl std::fmt::Display for ContextLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Requested => "as requested",
            Self::Model => "the model's limit",
            Self::Memory => "limited by free memory",
            Self::PromptTime => "limited by prompt processing time",
            Self::MeasuredPromptTime => "limited by this machine's measured prompt speed",
            Self::Minimum => "the minimum",
        })
    }
}

/// A context size and what decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSize {
    pub tokens: usize,
    pub limit: ContextLimit,
    /// For a requested size: the most that fits in the memory left, when the
    /// request is larger.
    pub fits: Option<usize>,
}

/// What [`choose_context`] decides from.
#[derive(Clone, Copy, Debug)]
pub struct ContextFacts {
    /// The model's context length.
    pub model_limit: usize,
    pub device: Device,
    /// Bytes of the weights the model was loaded from.
    pub weight_bytes: u64,
    /// Bytes the KV cache takes per token, if known.
    pub kv_bytes_per_token: Option<usize>,
    /// Free memory on the device after the weights were loaded, if known.
    pub free_memory: Option<u64>,
    /// Prompt tokens per second measured for this model on this device, if
    /// it has been.
    pub prompt_speed: Option<f64>,
}

impl ContextFacts {
    /// The most tokens the KV cache can hold in the free memory, if known.
    pub fn memory_tokens(&self) -> Option<usize> {
        let per_token = self.kv_bytes_per_token? as u64;
        let free = self.free_memory?;
        (per_token > 0).then(|| (free.saturating_sub(GPU_WORKING_MEMORY) / per_token) as usize)
    }

    /// The most tokens the device can process within its time budget: from
    /// the measured speed when there is one, else estimated from the size of
    /// the weights.
    pub fn prompt_time_tokens(&self) -> Option<usize> {
        let (rate, seconds) = match self.device {
            Device::Wgpu => (GPU_PROMPT_RATE, GPU_PROMPT_SECONDS),
            _ => (CPU_PROMPT_RATE, CPU_PROMPT_SECONDS),
        };
        if let Some(speed) = self.prompt_speed {
            return Some((speed * seconds) as usize);
        }
        if self.weight_bytes == 0 {
            return None;
        }
        Some((rate / self.weight_bytes as f64 * seconds) as usize)
    }
}

/// Bytes of the weights in `path`, a folder or a file, through symlinks: the
/// GGUF files when `prefer_gguf` or when there are no safetensors, else the
/// safetensors.
pub fn weight_bytes(path: &std::path::Path, prefer_gguf: bool) -> u64 {
    let files: Vec<(String, u64)> = if path.is_file() {
        vec![(
            path.to_string_lossy().into_owned(),
            path.metadata().map_or(0, |m| m.len()),
        )]
    } else {
        std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                Some((
                    e.file_name().to_string_lossy().into_owned(),
                    // Followed through symlinks: a cache may link to weights
                    // stored elsewhere.
                    std::fs::metadata(e.path()).ok()?.len(),
                ))
            })
            .collect()
    };
    let total = |suffix: &str| -> u64 {
        files
            .iter()
            .filter(|(name, _)| name.ends_with(suffix))
            .map(|(_, size)| size)
            .sum()
    };
    let (gguf, safetensors) = (total(".gguf"), total(".safetensors"));
    if gguf > 0 && (prefer_gguf || safetensors == 0) {
        gguf
    } else {
        safetensors
    }
}

/// The context to work within: `requested` when given (at most the model's
/// limit), otherwise the default described in the [module docs](self).
pub fn choose_context(facts: &ContextFacts, requested: Option<usize>) -> ContextSize {
    let memory = facts.memory_tokens();
    if let Some(tokens) = requested {
        let tokens = tokens.max(1);
        if tokens > facts.model_limit {
            return ContextSize {
                tokens: facts.model_limit,
                limit: ContextLimit::Model,
                fits: None,
            };
        }
        return ContextSize {
            tokens,
            limit: ContextLimit::Requested,
            fits: memory.filter(|&m| tokens > m),
        };
    }

    let mut size = ContextSize {
        tokens: facts.model_limit,
        limit: ContextLimit::Model,
        fits: None,
    };
    let prompt_time = if facts.prompt_speed.is_some() {
        ContextLimit::MeasuredPromptTime
    } else {
        ContextLimit::PromptTime
    };
    for (limit, tokens) in [
        (ContextLimit::Memory, memory),
        (prompt_time, facts.prompt_time_tokens()),
    ] {
        if let Some(tokens) = tokens.map(|t| t / 1024 * 1024)
            && tokens < size.tokens
        {
            size = ContextSize {
                tokens,
                limit,
                fits: None,
            };
        }
    }
    let floor = MIN_CONTEXT.min(facts.model_limit);
    if size.tokens < floor {
        size = ContextSize {
            tokens: floor,
            limit: ContextLimit::Minimum,
            fits: None,
        };
    }
    size
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    /// Qwen 3.5 9B at Q4_K_M: 5.68 GB, 262,144 tokens, 8 of 32 layers with
    /// 4 KV heads of 256 dimensions, an f16 cache on the GPU (32 KiB per
    /// token) and f32 on the CPU.
    fn qwen_9b(device: Device, free_memory: Option<u64>) -> ContextFacts {
        ContextFacts {
            model_limit: 262_144,
            device,
            weight_bytes: 5_680_000_000,
            kv_bytes_per_token: Some(2 * 8 * 4 * 256 * if device == Device::Wgpu { 2 } else { 4 }),
            free_memory,
            prompt_speed: None,
        }
    }

    #[test]
    fn the_9b_on_the_gpu_is_limited_by_prompt_time() {
        // 1.2e12 / 5.68e9 * 60 = 12,676 tokens: 12,288 in whole thousands.
        let size = choose_context(&qwen_9b(Device::Wgpu, Some(5 * GB)), None);
        assert_eq!(size.tokens, 12_288);
        assert_eq!(size.limit, ContextLimit::PromptTime);
    }

    #[test]
    fn the_9b_on_the_cpu_gets_the_minimum() {
        // 1.6e11 / 5.68e9 * 120 = 3,380 tokens, under the minimum.
        let size = choose_context(&qwen_9b(Device::Cpu, None), None);
        assert_eq!(size.tokens, MIN_CONTEXT);
        assert_eq!(size.limit, ContextLimit::Minimum);
    }

    #[test]
    fn a_model_that_does_not_fit_falls_back_to_the_gguf_then_the_cpu() {
        use kjarni_transformers::models::{ModelType, WeightsBuild};
        let q = ModelType::Qwen3_5_4B;
        let bytes = |b| q.build_download_bytes(b);
        // 9.3 GB of full weights need about 12 GB (11.1 GiB); the 2.7 GB GGUF
        // about 4.1 GB. `GB` here is 10^9 bytes, the message's GB 2^30.
        let plan = |build, explicit, free| fit_to_memory(q, build, explicit, free, bytes);

        assert_eq!(
            plan(WeightsBuild::Full, false, 16 * GB),
            FitPlan {
                build: WeightsBuild::Full,
                gpu: true,
                reason: None
            }
        );
        let gguf_gpu = plan(WeightsBuild::Full, false, 6 * GB);
        assert_eq!((gguf_gpu.build, gguf_gpu.gpu), (WeightsBuild::Gguf, true));
        assert_eq!(
            gguf_gpu.reason.as_deref(),
            Some(
                "qwen3.5-4b-full needs about 11.1 GB of VRAM and 5.6 GB is free; running the GGUF on the GPU"
            )
        );
        let cpu = plan(WeightsBuild::Full, false, 2 * GB);
        assert_eq!((cpu.build, cpu.gpu), (WeightsBuild::Gguf, false));
        assert!(
            cpu.reason
                .unwrap()
                .ends_with("running on the CPU, which is slower")
        );

        // Full weights asked for by name stay full, on the CPU.
        let named = plan(WeightsBuild::Full, true, 6 * GB);
        assert_eq!((named.build, named.gpu), (WeightsBuild::Full, false));
        // The GGUF itself too big: the CPU, still the GGUF.
        let gguf = plan(WeightsBuild::Gguf, false, 2 * GB);
        assert_eq!((gguf.build, gguf.gpu), (WeightsBuild::Gguf, false));
    }

    #[test]
    fn little_free_memory_limits_the_gpu() {
        // 768 MiB of working memory plus 64 MiB is 2,048 tokens of 32 KiB:
        // below the minimum, which still applies.
        let free = GPU_WORKING_MEMORY + 64 * 1024 * 1024;
        let size = choose_context(&qwen_9b(Device::Wgpu, Some(free)), None);
        assert_eq!(size.limit, ContextLimit::Minimum);
        // With 300 MiB for the cache: 9,600 tokens, 9,216 in whole thousands.
        let free = GPU_WORKING_MEMORY + 300 * 1024 * 1024;
        let size = choose_context(&qwen_9b(Device::Wgpu, Some(free)), None);
        assert_eq!((size.tokens, size.limit), (9_216, ContextLimit::Memory));
    }

    #[test]
    fn a_small_model_gets_its_own_limit() {
        // Qwen2.5 0.5B: 0.49 GB, 32,768 tokens.
        let facts = ContextFacts {
            model_limit: 32_768,
            device: Device::Wgpu,
            weight_bytes: 490_000_000,
            kv_bytes_per_token: Some(2 * 24 * 2 * 64 * 2),
            free_memory: Some(10 * GB),
            prompt_speed: None,
        };
        let size = choose_context(&facts, None);
        assert_eq!((size.tokens, size.limit), (32_768, ContextLimit::Model));
        // And a model whose limit is under the minimum keeps its limit.
        let facts = ContextFacts {
            model_limit: 2048,
            ..facts
        };
        assert_eq!(choose_context(&facts, None).tokens, 2048);
    }

    #[test]
    fn unknown_sizes_leave_the_other_limits() {
        let facts = ContextFacts {
            model_limit: 131_072,
            device: Device::Cpu,
            weight_bytes: 0,
            kv_bytes_per_token: None,
            free_memory: None,
            prompt_speed: None,
        };
        let size = choose_context(&facts, None);
        assert_eq!((size.tokens, size.limit), (131_072, ContextLimit::Model));
    }

    #[test]
    fn weight_bytes_counts_the_format_that_loads() {
        let dir = std::env::temp_dir().join("kjarni-context-weight-bytes");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.gguf"), vec![0u8; 300]).unwrap();
        std::fs::write(dir.join("model-1.safetensors"), vec![0u8; 1000]).unwrap();
        std::fs::write(dir.join("model-2.safetensors"), vec![0u8; 500]).unwrap();
        std::fs::write(dir.join("config.json"), vec![0u8; 50]).unwrap();
        assert_eq!(weight_bytes(&dir, true), 300);
        assert_eq!(weight_bytes(&dir, false), 1500);
        assert_eq!(weight_bytes(&dir.join("model.gguf"), false), 300);
        std::fs::remove_file(dir.join("model-1.safetensors")).unwrap();
        std::fs::remove_file(dir.join("model-2.safetensors")).unwrap();
        assert_eq!(weight_bytes(&dir, false), 300, "only a GGUF: the GGUF");
        assert_eq!(weight_bytes(&dir.join("missing"), false), 0);
        #[cfg(unix)]
        {
            let elsewhere = dir.join("elsewhere.bin");
            std::fs::write(&elsewhere, vec![0u8; 700]).unwrap();
            std::fs::remove_file(dir.join("model.gguf")).unwrap();
            std::os::unix::fs::symlink(&elsewhere, dir.join("model.gguf")).unwrap();
            assert_eq!(
                weight_bytes(&dir, false),
                700,
                "a linked GGUF counts its target"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_request_is_kept_and_checked() {
        let facts = qwen_9b(Device::Wgpu, Some(GPU_WORKING_MEMORY + 300 * 1024 * 1024));
        // Within memory: kept as asked.
        let size = choose_context(&facts, Some(8000));
        assert_eq!(
            size,
            ContextSize {
                tokens: 8000,
                limit: ContextLimit::Requested,
                fits: None
            }
        );
        // Past memory: kept, with what fits, for the caller to warn about.
        let size = choose_context(&facts, Some(65_536));
        assert_eq!(size.tokens, 65_536);
        assert_eq!(size.fits, Some(9_600));
        // Past the model: the model's limit.
        let size = choose_context(&facts, Some(1_000_000));
        assert_eq!((size.tokens, size.limit), (262_144, ContextLimit::Model));
    }

    /// A measured prompt speed decides the time limit in place of the
    /// estimate, on either device.
    #[test]
    fn a_measured_prompt_speed_replaces_the_estimate() {
        let mut facts = qwen_9b(Device::Wgpu, Some(20 * GB));
        // 400 tokens/s for 60 s: 24,000, 23,552 in whole thousands.
        facts.prompt_speed = Some(400.0);
        let size = choose_context(&facts, None);
        assert_eq!(
            (size.tokens, size.limit),
            (23_552, ContextLimit::MeasuredPromptTime)
        );
        // A faster CPU than the estimate assumes: 120 s at 100 tokens/s.
        let mut facts = qwen_9b(Device::Cpu, None);
        facts.prompt_speed = Some(100.0);
        let size = choose_context(&facts, None);
        assert_eq!(
            (size.tokens, size.limit),
            (11_264, ContextLimit::MeasuredPromptTime)
        );
        // A slow one still gets the minimum.
        facts.prompt_speed = Some(5.0);
        assert_eq!(choose_context(&facts, None).limit, ContextLimit::Minimum);
    }

    /// On the CPU free RAM limits a request as free VRAM does on the GPU.
    #[test]
    fn a_request_on_the_cpu_is_checked_against_free_ram() {
        // f32 KV on the CPU: 64 KiB a token.
        let facts = qwen_9b(Device::Cpu, Some(GPU_WORKING_MEMORY + 1024 * 1024 * 1024));
        let size = choose_context(&facts, Some(262_144));
        assert_eq!(size.tokens, 262_144);
        assert_eq!(size.fits, Some(16_384));
        assert_eq!(choose_context(&facts, Some(8_000)).fits, None);
    }

    /// Speeds are kept per key, read back, replaced, and survive a file that
    /// cannot be read.
    #[test]
    fn prompt_speeds_are_kept_in_the_cache_folder() {
        let dir = tempfile::tempdir().unwrap();
        let a = prompt_speed_key("qwen3.5-4b", Device::Wgpu, 2_740_000_000);
        let b = prompt_speed_key("qwen3.5-4b", Device::Cpu, 2_740_000_000);
        assert_ne!(a, b);
        assert_eq!(measured_prompt_speed(dir.path(), &a), None);

        record_prompt_speed(dir.path(), &a, 812.5).unwrap();
        record_prompt_speed(dir.path(), &b, 96.0).unwrap();
        assert_eq!(measured_prompt_speed(dir.path(), &a), Some(812.5));
        assert_eq!(measured_prompt_speed(dir.path(), &b), Some(96.0));

        record_prompt_speed(dir.path(), &a, 790.0).unwrap();
        assert_eq!(measured_prompt_speed(dir.path(), &a), Some(790.0));
        // Not a speed: nothing is written.
        record_prompt_speed(dir.path(), &a, f64::NAN).unwrap();
        record_prompt_speed(dir.path(), &a, 0.0).unwrap();
        assert_eq!(measured_prompt_speed(dir.path(), &a), Some(790.0));

        std::fs::write(dir.path().join(PROMPT_SPEED_FILE), "not json").unwrap();
        assert_eq!(measured_prompt_speed(dir.path(), &a), None);
        record_prompt_speed(dir.path(), &a, 800.0).unwrap();
        assert_eq!(measured_prompt_speed(dir.path(), &a), Some(800.0));
        assert_eq!(measured_prompt_speed(dir.path(), &b), None);
    }

    /// The card with the most VRAM gives its free VRAM; connectors and cards
    /// without the counters are skipped.
    #[test]
    fn amdgpu_free_vram_is_read_from_sysfs() {
        let drm = tempfile::tempdir().unwrap();
        let card = |name: &str, total: Option<u64>, used: u64| {
            let device = drm.path().join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            if let Some(total) = total {
                std::fs::write(device.join("mem_info_vram_total"), format!("{total}\n")).unwrap();
                std::fs::write(device.join("mem_info_vram_used"), format!("{used}\n")).unwrap();
            }
        };
        assert_eq!(amdgpu_free_vram(drm.path()), None);
        // An integrated GPU's small carve-out, a discrete card, a connector.
        card("card0", Some(512 * 1024 * 1024), 100 * 1024 * 1024);
        card("card1", Some(16 * GB), 3 * GB);
        card("card1-DP-1", Some(64 * GB), 0);
        card("card2", None, 0);
        assert_eq!(amdgpu_free_vram(drm.path()), Some(13 * GB));
        assert_eq!(amdgpu_free_vram(&drm.path().join("missing")), None);
    }

    /// Whatever the platform, the probes answer without failing, and RAM is
    /// readable where tests run.
    #[test]
    fn free_memory_can_be_asked_for() {
        let _ = free_vram_bytes();
        assert!(available_ram_bytes().is_some_and(|b| b > 0));
    }
}
