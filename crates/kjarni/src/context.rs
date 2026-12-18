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
//! Prompt speed is estimated from the size of the weights: prompt processing
//! reads every weight once per batch of tokens and does work in proportion to
//! their number, so speed times weight size stays nearly constant across
//! models on one machine. The constants come from an RTX A2000 and an
//! i7-13700 (see [`GPU_PROMPT_RATE`]); a faster machine gets a smaller
//! default than it could handle, and an explicit size overrides it.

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

/// Free VRAM in bytes on the first NVIDIA GPU, which wgpu picks by default,
/// from `nvidia-smi`; `None` on other GPUs or when it cannot be read.
#[cfg(not(target_arch = "wasm32"))]
pub fn free_vram_bytes() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mib: u64 = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()?;
    Some(mib * 1_048_576)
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
    /// How long processing the whole prompt again would take.
    PromptTime,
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
}

impl ContextFacts {
    /// The most tokens the KV cache can hold in the free memory, if known.
    pub fn memory_tokens(&self) -> Option<usize> {
        let per_token = self.kv_bytes_per_token? as u64;
        let free = self.free_memory?;
        (per_token > 0).then(|| (free.saturating_sub(GPU_WORKING_MEMORY) / per_token) as usize)
    }

    /// The most tokens the device can process within its time budget.
    pub fn prompt_time_tokens(&self) -> Option<usize> {
        if self.weight_bytes == 0 {
            return None;
        }
        let (rate, seconds) = match self.device {
            Device::Wgpu => (GPU_PROMPT_RATE, GPU_PROMPT_SECONDS),
            _ => (CPU_PROMPT_RATE, CPU_PROMPT_SECONDS),
        };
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
    for (limit, tokens) in [
        (ContextLimit::Memory, memory),
        (ContextLimit::PromptTime, facts.prompt_time_tokens()),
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
}
