use anyhow::{Result, anyhow};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// The `--draft` value that drafts with the model's own multi-token-prediction head.
pub const MTP_DRAFT: &str = "mtp";

/// Why `--draft mtp` cannot run on `model`. A GGUF file never carries the head,
/// even for a model whose original weights do.
pub fn no_mtp_head_error(model: &str, gguf: bool) -> String {
    if gguf {
        format!(
            "the GGUF file for '{model}' has no multi-token-prediction head; drop --gguf to use --draft mtp"
        )
    } else {
        format!(
            "'{model}' has no multi-token-prediction head; --draft mtp needs a model trained with one, such as Qwen 3.5"
        )
    }
}

use kjarni::ModelType;
use kjarni_cli::Placement;

/// Resolve input from: direct text, file path, or stdin
///
/// Rules:
/// - If input is None or "-", read from stdin
/// - If input looks like a file path and exists, read the file (a PDF's text layer)
/// - Otherwise, treat input as literal text
pub fn resolve_input(input: Option<&str>) -> Result<String> {
    resolve_input_with_stdin(input, io::stdin().lock())
}

fn resolve_input_with_stdin<R: Read>(input: Option<&str>, mut stdin: R) -> Result<String> {
    match input {
        Some("-") | None => {
            let mut buffer = String::new();
            stdin.read_to_string(&mut buffer)?;

            if buffer.is_empty() {
                return Err(anyhow!(
                    "No input provided. Pass text as argument, a file path, or pipe via stdin."
                ));
            }

            Ok(buffer)
        }
        Some(text) => {
            let path = Path::new(text);
            if path.exists() && path.is_file() {
                kjarni::read_text(path)
                    .map_err(|e| anyhow!("Failed to read file '{}': {}", text, e))
            } else {
                Ok(text.to_string())
            }
        }
    }
}

/// Resolve one or more text inputs from positional arguments, files, or stdin.
///
/// - When `inputs` is empty, reads stdin one non-empty line per text.
/// - `"-"` reads stdin one non-empty line per text.
/// - A path to an existing file reads the file one non-empty line per text.
/// - Any other non-blank argument is kept as a single literal text, in order.
pub fn resolve_inputs(inputs: &[String]) -> Result<Vec<String>> {
    resolve_inputs_with_stdin(inputs, io::stdin().lock())
}

pub(crate) fn resolve_inputs_with_stdin<R: Read>(
    inputs: &[String],
    mut stdin: R,
) -> Result<Vec<String>> {
    fn push_lines(texts: &mut Vec<String>, content: &str) {
        texts.extend(
            content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_string),
        );
    }

    let mut texts = Vec::new();

    if inputs.is_empty() {
        let mut buffer = String::new();
        stdin.read_to_string(&mut buffer)?;
        push_lines(&mut texts, &buffer);
    } else {
        for arg in inputs {
            if arg == "-" {
                let mut buffer = String::new();
                stdin.read_to_string(&mut buffer)?;
                push_lines(&mut texts, &buffer);
            } else {
                let path = Path::new(arg);
                if path.exists() && path.is_file() {
                    let content = kjarni::read_text(path)
                        .map_err(|e| anyhow!("Failed to read file '{}': {}", arg, e))?;
                    push_lines(&mut texts, &content);
                } else if !arg.trim().is_empty() {
                    texts.push(arg.clone());
                }
            }
        }
    }

    Ok(texts)
}

/// Resolve a CLI model name, or fail with a message that suggests near matches.
///
/// Every command should go through this before building anything. Previously only
/// `generate` validated up front; `chat`, `classify`, `embed`, `translate` and
/// `summarize` passed the name straight to their builder, so a typo surfaced as
/// whatever the builder happened to say. For chat that was
/// `Failed to initialize chat: <name>`, which does not even reveal that the name
/// was the problem, while `generate` offered a "did you mean?" for the same typo.
///
/// `arch_hint` is the `kjarni model list --arch <hint>` value for the command, so
/// the error can point at the right subset of the registry.
pub fn resolve_model(name: &str, arch_hint: Option<&str>) -> anyhow::Result<ModelType> {
    ModelType::from_cli_name(name)
        .ok_or_else(|| anyhow::anyhow!(model_not_found_error(name, arch_hint)))
}

/// Create a helpful error message with "did you mean?" suggestions
pub fn model_not_found_error(name: &str, arch_hint: Option<&str>) -> String {
    let mut msg = format!("Unknown model: '{}'.", name);

    if let Some(arch) = arch_hint {
        msg.push_str(&format!(
            " Run 'kjarni model list --arch {}' to see available models.",
            arch
        ));
    } else {
        msg.push_str(" Run 'kjarni model list' to see available models.");
    }

    let suggestions = ModelType::find_similar(name);
    if !suggestions.is_empty() {
        msg.push_str("\n\nDid you mean?");
        for (suggestion, _) in suggestions {
            msg.push_str(&format!("\n  - {}", suggestion));
        }
    }

    msg
}

/// Refuses a GPU run whose weights cannot fit in free VRAM.
///
/// Without this the loader uploads until the device is lost, which on Linux takes
/// the terminal down with it rather than printing anything. `WgpuContext` has a
/// `GpuMemoryInfo::available_memory` field for exactly this check, but
/// `query_gpu_memory` is stubbed out and always returns `None`, so the library
/// has no number to gate on. Probing the environment belongs up here anyway.
///
/// Best effort by design: if free VRAM cannot be determined the run proceeds, on
/// the grounds that a missing probe should not block a load that would have
/// worked.
///
/// `prefer_gguf` is the `--gguf` flag: the cache can hold both formats, and only the one
/// that will load counts. `placement` is what stays in RAM.
///
pub fn check_gpu_capacity(
    model_type: kjarni::ModelType,
    prefer_gguf: bool,
    placement: Placement,
) -> anyhow::Result<()> {
    let dir = model_type.cache_dir(&kjarni::registry::cache_dir());
    let files: Vec<(String, u64)> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let size = e.metadata().ok()?.len();
            Some((e.file_name().to_string_lossy().into_owned(), size))
        })
        .collect();
    let weights = weights_to_load(&files, prefer_gguf);
    let parts = weight_parts(&dir, &files, &weights);
    gpu_capacity_error(model_type, &weights, parts, placement, free_vram_bytes())
        .map_or(Ok(()), Err)
}

/// Why `parts` cannot load on the GPU with `placement` and `free` bytes of
/// VRAM, and what to add so they can.
fn gpu_capacity_error(
    model_type: kjarni::ModelType,
    weights: &WeightsToLoad,
    parts: WeightParts,
    placement: Placement,
    free: Option<u64>,
) -> Option<anyhow::Error> {
    if let Err(e) = placement.check(model_type) {
        return Some(e);
    }
    let gb = |b: u64| b as f64 / 1_073_741_824.0;
    let name = model_type.cli_name();
    // The loader's own rule: the weights, their buffers and a fixed working
    // set. The KV cache is not counted, because the loader sizes the context to
    // whatever is free after these. An estimate that turns out short ends in an
    // out-of-memory error from the loader rather than a crash.
    let needed = |p: Placement| kjarni::context::gpu_bytes_needed(parts.on_gpu(p));
    let free = free?;
    if parts.on_gpu(placement) == 0 || needed(placement) <= free {
        return None;
    }
    // Experts left on the GPU: the fewest layers whose experts, kept in RAM,
    // make it fit, or all of them.
    let experts_hint = if parts.experts > 0 && !placement.cpu_moe {
        let layers = parts.expert_layers.max(1) as usize;
        let split = |n: usize| Placement {
            n_cpu_moe: Some(n),
            ..placement
        };
        let all = Placement {
            cpu_moe: true,
            n_cpu_moe: None,
            ..placement
        };
        let first = placement.n_cpu_moe.map_or(1, |n| n + 1);
        let cpu_moe = format!(
            "--cpu-moe to keep all of them in RAM, {:.1} GB, with attention and the KV \
             cache on the GPU, about {:.1} GB of VRAM.\n\n",
            gb(parts.experts),
            gb(needed(all)),
        );
        match (first..layers).find(|&n| needed(split(n)) <= free) {
            Some(n) => format!(
                "Add --n-cpu-moe {n} to keep the experts of the first {n} of its {layers} \
                 layers in RAM and the rest on the GPU, about {:.1} GB of VRAM; the \
                 fewer layers in RAM, the faster. Or add {cpu_moe}",
                gb(needed(split(n))),
            ),
            None => format!("Add {cpu_moe}"),
        }
    } else {
        String::new()
    };

    let cpu_embeddings = Placement {
        cpu_embeddings: true,
        ..placement
    };
    let embeddings_hint = if !placement.cpu_embeddings
        && parts.embeddings > 0
        && cpu_embeddings.check(model_type).is_ok()
        && needed(cpu_embeddings) <= free
    {
        format!(
            "Add --cpu-embeddings to keep the embedding table, {:.1} GB, in RAM; it \
             costs almost no speed.\n\n",
            gb(parts.embeddings)
        )
    } else {
        String::new()
    };
    let quantized_hint = if weights.is_gguf {
        String::new()
    } else {
        format!(
            "The quantized build is roughly a quarter the size:\n    \
             kjarni model download {name} --gguf\n\n"
        )
    };
    Some(anyhow::anyhow!(
        "{name} needs about {:.1} GB of VRAM ({:.1} GB of weights plus working \
         memory) and only {:.1} GB is free.\n\n\
         {experts_hint}{embeddings_hint}{quantized_hint}Or run on the CPU by dropping --gpu.",
        gb(needed(placement)),
        gb(parts.on_gpu(placement)),
        gb(free)
    ))
}

/// The weight files a load will upload.
#[derive(Debug, PartialEq, Eq)]
struct WeightsToLoad {
    bytes: u64,
    is_gguf: bool,
}

/// Picks one format from a cache directory's files: GGUF for `--gguf` and otherwise
/// safetensors, or whichever is present when only one is.
fn weights_to_load(files: &[(String, u64)], prefer_gguf: bool) -> WeightsToLoad {
    let total = |suffix: &str| -> u64 {
        files
            .iter()
            .filter(|(name, _)| name.ends_with(suffix))
            .map(|(_, size)| size)
            .sum()
    };
    let (gguf, safetensors) = (total(".gguf"), total(".safetensors"));
    let is_gguf = gguf > 0 && (prefer_gguf || safetensors == 0);
    WeightsToLoad {
        bytes: if is_gguf { gguf } else { safetensors },
        is_gguf,
    }
}

/// Prints the context a chat or agent works within and what decided it, and
/// warns when a requested size was cut to the model's limit or may not fit
/// in free memory.
pub(crate) fn report_context(
    size: kjarni::context::ContextSize,
    requested: Option<usize>,
    quiet: bool,
) {
    use colored::Colorize;
    for line in context_report(size, requested) {
        match line {
            ContextLine::Info(text) if !quiet => eprintln!("{}", text.dimmed()),
            ContextLine::Warning(text) => eprintln!("{}", text.yellow()),
            ContextLine::Info(_) => {}
        }
    }
}

/// Counts a reply's tokens as they stream, for the line printed after it.
pub(crate) struct ReplySpeed {
    start: std::time::Instant,
    first: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
    tokens: usize,
}

impl ReplySpeed {
    /// Starts the clock: call just before asking for the reply.
    pub(crate) fn start() -> Self {
        Self {
            start: std::time::Instant::now(),
            first: None,
            last: None,
            tokens: 0,
        }
    }

    pub(crate) fn token(&mut self) {
        let now = std::time::Instant::now();
        self.first.get_or_insert(now);
        self.last = Some(now);
        self.tokens += 1;
    }

    /// `212 tokens · 23.4 tok/s · first token 0.38 s`; the speed is from the
    /// first token to the last, so the prompt is not counted in it.
    pub(crate) fn line(&self) -> Option<String> {
        speed_line(
            self.tokens,
            self.first.map(|f| f - self.start),
            self.first.zip(self.last).map(|(f, l)| l - f),
        )
    }

    /// Prints [`Self::line`], dimmed, to stderr unless `quiet`.
    pub(crate) fn report(&self, quiet: bool) {
        use colored::Colorize;
        if let (false, Some(line)) = (quiet, self.line()) {
            eprintln!("{}", line.dimmed());
        }
    }
}

fn speed_line(
    tokens: usize,
    first: Option<std::time::Duration>,
    decoding: Option<std::time::Duration>,
) -> Option<String> {
    let first = first?;
    let noun = if tokens == 1 { "token" } else { "tokens" };
    let mut line = format!("{tokens} {noun}");
    if let Some(d) = decoding.filter(|d| tokens > 1 && !d.is_zero()) {
        line += &format!(" · {:.1} tok/s", (tokens - 1) as f64 / d.as_secs_f64());
    }
    line += &format!(" · first token {:.2} s", first.as_secs_f64());
    Some(line)
}

/// The registry model `name` picks and whether the build it loads is the
/// GGUF, for commands that load the GGUF unless `full` (`--full-precision`).
pub(crate) fn registry_build(name: &str, full: bool) -> Option<(ModelType, bool)> {
    let (model, build) = kjarni::registry::resolve_model_build(name, !full).ok()?;
    let (_, named) = ModelType::parse_name(name)?;
    let gguf =
        build == kjarni::WeightsBuild::Gguf && !(full && named == kjarni::WeightsBuild::Auto);
    Some((model, gguf))
}

/// The build `--full-precision` asks for: the original weights, or Kjarni's choice.
pub(crate) fn full_if(full: bool) -> kjarni::WeightsBuild {
    if full {
        kjarni::WeightsBuild::Full
    } else {
        kjarni::WeightsBuild::Auto
    }
}

/// Prints which weights were loaded, dimmed, to stderr unless `quiet`.
pub(crate) fn report_weights(weights: &kjarni::generator::LoadedWeights, quiet: bool) {
    use colored::Colorize;
    if !quiet {
        eprintln!("{}", weights.summary().dimmed());
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum ContextLine {
    Info(String),
    Warning(String),
}

pub(crate) fn context_report(
    size: kjarni::context::ContextSize,
    requested: Option<usize>,
) -> Vec<ContextLine> {
    use kjarni::context::ContextLimit;
    let tokens = thousands(size.tokens);
    let mut lines = Vec::new();
    match (requested, size.limit) {
        (Some(asked), ContextLimit::Model) => lines.push(ContextLine::Warning(format!(
            "--context {} is past the model's limit; using {tokens} tokens.",
            thousands(asked)
        ))),
        (Some(_), _) => lines.push(ContextLine::Info(format!("Context: {tokens} tokens."))),
        (None, limit) => lines.push(ContextLine::Info(format!(
            "Context: {tokens} tokens, {limit}. --context N to change."
        ))),
    }
    if let Some(fits) = size.fits {
        lines.push(ContextLine::Warning(format!(
            "--context {tokens} may not fit in free GPU memory: about {} tokens do.",
            thousands(fits)
        )));
    }
    lines
}

/// `n` with commas between thousands.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Estimate the bytes occupied by the selected weight representation on the GPU.
///
/// Safetensors files store the source dtype, while the loader may widen F16 to F32
/// before uploading it. Read the small safetensors headers so the preflight is based
/// on the tensor representation rather than only on the files' compressed-on-disk
/// sizes. If a header cannot be read, keep the previous file-size estimate and let
/// the working-set allowance provide the safety margin.
fn weight_parts(dir: &Path, files: &[(String, u64)], weights: &WeightsToLoad) -> WeightParts {
    let unread = WeightParts {
        total: weights.bytes,
        ..Default::default()
    };
    let (suffix, read): (&str, fn(&Path) -> Option<WeightParts>) = if weights.is_gguf {
        (".gguf", gguf_parts)
    } else {
        (".safetensors", safetensors_parts)
    };
    let mut parts = WeightParts::default();
    for (name, _) in files.iter().filter(|(name, _)| name.ends_with(suffix)) {
        let Some(file) = read(&dir.join(name)) else {
            return unread;
        };
        parts.total = parts.total.saturating_add(file.total);
        parts.experts += file.experts;
        parts.embeddings += file.embeddings;
        parts.expert_layers = parts.expert_layers.max(file.expert_layers);
    }
    if parts.total == 0 { unread } else { parts }
}

/// A mixture of experts' routed experts, which stay in RAM when the rest of the
/// model runs on the GPU: llama.cpp's stacked `ffn_*_exps`, or transformers'
/// `mlp.experts.*`. The shared expert (`_shexp`, `shared_expert`) goes to the GPU.
fn is_routed_expert(tensor: &str) -> bool {
    tensor.contains("_exps.") || tensor.contains("mlp.experts.") || tensor.ends_with("mlp.experts")
}

/// The layer a tensor belongs to: llama.cpp's `blk.N.`, transformers'
/// `layers.N.`.
fn layer_index(tensor: &str) -> Option<u64> {
    let (_, rest) = tensor
        .split_once("blk.")
        .or_else(|| tensor.split_once("layers."))?;
    rest.split('.').next()?.parse().ok()
}

/// The token embedding table: llama.cpp's `token_embd`, transformers'
/// `embed_tokens`.
fn is_embedding_table(tensor: &str) -> bool {
    tensor == "token_embd.weight" || tensor.ends_with("embed_tokens.weight")
}

/// A model's weight bytes as loaded, and how many of them are routed experts
/// and the embedding table, which can stay in RAM.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct WeightParts {
    total: u64,
    experts: u64,
    embeddings: u64,
    /// The layers that have routed experts, each taken to hold an equal share.
    expert_layers: u64,
}

impl WeightParts {
    fn add(&mut self, tensor: &str, bytes: u64) -> Option<()> {
        self.total = self.total.checked_add(bytes)?;
        if is_routed_expert(tensor) {
            self.experts += bytes;
            if let Some(layer) = layer_index(tensor) {
                self.expert_layers = self.expert_layers.max(layer + 1);
            }
        } else if is_embedding_table(tensor) {
            self.embeddings += bytes;
        }
        Some(())
    }

    /// The bytes a GPU load uploads with `placement`.
    fn on_gpu(&self, placement: Placement) -> u64 {
        let experts = match placement.n_cpu_moe {
            _ if placement.cpu_moe => self.experts,
            Some(n) if self.expert_layers > 0 => {
                self.experts * (n as u64).min(self.expert_layers) / self.expert_layers
            }
            _ => 0,
        };
        let embeddings = if placement.cpu_embeddings {
            self.embeddings
        } else {
            0
        };
        self.total - experts - embeddings
    }
}

/// The bytes of a GGUF's tensors. Reads the file's index only.
fn gguf_parts(path: &Path) -> Option<WeightParts> {
    use kjarni::WeightLoader;
    let loader = kjarni::GgufLoader::new(path).ok()?;
    let mut parts = WeightParts::default();
    for name in loader.tensor_names() {
        parts.add(name, loader.get_raw(name).ok()?.bytes.len() as u64)?;
    }
    Some(parts)
}

/// Read one safetensors header and calculate the loader's in-memory tensor bytes.
fn safetensors_parts(path: &Path) -> Option<WeightParts> {
    let mut file = File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len).ok()?;
    if header_len > 64 * 1024 * 1024 {
        return None;
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header).ok()?;
    let tensors: HashMap<String, serde_json::Value> = serde_json::from_slice(&header).ok()?;

    let mut parts = WeightParts::default();
    for (name, value) in tensors {
        if name == "__metadata__" {
            continue;
        }
        let dtype = value.get("dtype")?.as_str()?;
        let shape = value.get("shape")?.as_array()?;
        let elements = shape
            .iter()
            .try_fold(1u64, |count, dim| count.checked_mul(dim.as_u64()?))?;
        let source_bytes = value.get("data_offsets")?.as_array()?.first()?.as_u64()?;
        let end = value.get("data_offsets")?.as_array()?.get(1)?.as_u64()?;
        let source_bytes = end.checked_sub(source_bytes)?;
        // LinearLayerBuilder widens F16 to F32. Other supported floating
        // dtypes keep their source width unless the caller requests a dtype.
        let bytes = match dtype {
            "F16" => elements.checked_mul(4)?,
            "BF16" => elements.checked_mul(2)?,
            "F32" => elements.checked_mul(4)?,
            _ => source_bytes,
        };
        parts.add(&name, bytes)?;
    }
    Some(parts)
}

/// Free VRAM in bytes, or `None` when it cannot be determined.
pub(crate) fn free_vram_bytes() -> Option<u64> {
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

#[cfg(test)]
mod tests {
    #[test]
    fn the_speed_line_counts_from_the_first_token() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        assert_eq!(
            super::speed_line(212, Some(ms(380)), Some(ms(9000))).as_deref(),
            Some("212 tokens · 23.4 tok/s · first token 0.38 s")
        );
        assert_eq!(
            super::speed_line(1, Some(ms(50)), Some(ms(0))).as_deref(),
            Some("1 token · first token 0.05 s")
        );
        assert_eq!(super::speed_line(0, None, None), None);
    }

    #[test]
    fn a_gguf_without_the_head_is_named_as_the_reason() {
        let gguf = super::no_mtp_head_error("qwen3.5-0.8b", true);
        assert!(
            gguf.contains("GGUF") && gguf.contains("drop --gguf"),
            "{gguf}"
        );
        let other = super::no_mtp_head_error("qwen2.5-0.5b-instruct", false);
        assert!(
            !other.contains("GGUF") && other.contains("trained with one"),
            "{other}"
        );
    }

    use super::*;

    #[test]
    fn a_pdf_given_as_input_is_read_as_its_text() {
        let pdf = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../kjarni-rag/tests/fixtures/pdf/single.pdf"
        );
        assert_eq!(
            resolve_input(Some(pdf)).unwrap(),
            "The kitchen renovation budget is twelve thousand euros.\n\n\
             Page two is about the garden: plant the apple trees in April."
        );
    }

    #[test]
    fn the_context_is_reported_with_what_decided_it() {
        use kjarni::context::{ContextLimit, ContextSize};
        let size = |tokens, limit, fits| ContextSize {
            tokens,
            limit,
            fits,
        };
        assert_eq!(
            context_report(size(12_288, ContextLimit::PromptTime, None), None),
            vec![ContextLine::Info(
                "Context: 12,288 tokens, limited by prompt processing time. --context N to change."
                    .into()
            )]
        );
        assert_eq!(
            context_report(size(8000, ContextLimit::Requested, None), Some(8000)),
            vec![ContextLine::Info("Context: 8,000 tokens.".into())]
        );
        assert_eq!(
            context_report(size(262_144, ContextLimit::Model, None), Some(1_000_000)),
            vec![ContextLine::Warning(
                "--context 1,000,000 is past the model's limit; using 262,144 tokens.".into()
            )]
        );
        assert_eq!(
            context_report(
                size(65_536, ContextLimit::Requested, Some(9_600)),
                Some(65_536)
            )[1],
            ContextLine::Warning(
                "--context 65,536 may not fit in free GPU memory: about 9,600 tokens do.".into()
            )
        );
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1000), "1,000");
    }

    /// The sizes of a cached DeepSeek-R1 8B holding both formats.
    fn both_formats() -> Vec<(String, u64)> {
        vec![
            ("config.json".to_string(), 826),
            (
                "model-00001-of-000002.safetensors".to_string(),
                8_667_826_246,
            ),
            (
                "model-00002-of-000002.safetensors".to_string(),
                7_392_730_108,
            ),
            ("model.gguf".to_string(), 4_920_737_216),
            ("tokenizer.json".to_string(), 9_084_480),
        ]
    }

    #[test]
    fn gguf_flag_counts_only_the_gguf_file() {
        assert_eq!(
            weights_to_load(&both_formats(), true),
            WeightsToLoad {
                bytes: 4_920_737_216,
                is_gguf: true
            }
        );
    }

    #[test]
    fn without_the_flag_only_safetensors_count() {
        assert_eq!(
            weights_to_load(&both_formats(), false),
            WeightsToLoad {
                bytes: 16_060_556_354,
                is_gguf: false
            }
        );
    }

    #[test]
    fn the_only_format_present_counts_whatever_the_flag() {
        let gguf_only = vec![("model.gguf".to_string(), 100)];
        let expected = WeightsToLoad {
            bytes: 100,
            is_gguf: true,
        };
        assert_eq!(weights_to_load(&gguf_only, false), expected);

        let safetensors_only = vec![("model.safetensors".to_string(), 100)];
        let expected = WeightsToLoad {
            bytes: 100,
            is_gguf: false,
        };
        assert_eq!(weights_to_load(&safetensors_only, true), expected);
    }

    #[test]
    fn full_precision_qwen35_4b_fits_a_12gb_card() {
        // 9.32e9 bytes of BF16 weights load and generate on an RTX A2000 with
        // 11.4 GiB free (#237), using 11.99e9 bytes at the peak.
        let free = (11.4 * 1_073_741_824.0) as u64;
        let needed = kjarni::context::gpu_bytes_needed(9_320_000_000);
        assert!(needed <= free, "{needed} > {free}");
        // The 9B's 17.9 GB do not.
        assert!(kjarni::context::gpu_bytes_needed(17_900_000_000) > free);
    }

    #[test]
    fn safetensors_header_accounts_for_loader_widening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let header = serde_json::json!({
            "bf": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]},
            "f16": {"dtype": "F16", "shape": [2, 2], "data_offsets": [16, 24]},
            "f32": {"dtype": "F32", "shape": [1, 2], "data_offsets": [24, 32]},
            "__metadata__": {"format": "pt"}
        });
        let encoded = serde_json::to_vec(&header).unwrap();
        std::fs::write(
            &path,
            [
                &(encoded.len() as u64).to_le_bytes()[..],
                &encoded,
                &[0u8; 32],
            ]
            .concat(),
        )
        .unwrap();

        // BF16 stays 2 bytes, F16 widens to F32 (4 bytes), and F32 stays 4 bytes.
        assert_eq!(safetensors_parts(&path).unwrap().total, 16 + 16 + 8);
    }

    #[test]
    fn routed_experts_do_not_count_toward_gpu_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let header = serde_json::json!({
            "model.layers.0.mlp.experts.3.up_proj.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, 32]},
            "model.layers.1.mlp.experts.gate_up_proj": {"dtype": "F32", "shape": [2, 4], "data_offsets": [32, 64]},
            "model.layers.0.mlp.shared_expert.up_proj.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [64, 72]},
            "model.layers.0.mlp.gate.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [72, 80]}
        });
        let encoded = serde_json::to_vec(&header).unwrap();
        std::fs::write(
            &path,
            [
                &(encoded.len() as u64).to_le_bytes()[..],
                &encoded,
                &[0u8; 80],
            ]
            .concat(),
        )
        .unwrap();
        // Two routed experts; the shared expert and the router are not.
        assert_eq!(
            safetensors_parts(&path),
            Some(WeightParts {
                total: 80,
                experts: 64,
                embeddings: 0,
                expert_layers: 2,
            })
        );
    }

    /// The tiny Qwen 3.5 mixture of experts as llama.cpp lays it out: the
    /// stacked expert tensors of its four layers are left out, and nothing else.
    #[test]
    fn a_gguf_mixture_of_experts_counts_all_but_its_routed_experts() {
        use kjarni::WeightLoader;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni-models/src/models/qwen3_5/testdata/moe/tiny.gguf");
        let loader = kjarni::GgufLoader::new(&path).unwrap();
        let mut experts: Vec<&str> = loader
            .tensor_names()
            .into_iter()
            .filter(|n| is_routed_expert(n))
            .collect();
        experts.sort();
        let want: Vec<String> = (0..4)
            .flat_map(|l| ["down", "gate", "up"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight")))
            .collect();
        assert_eq!(experts, want);

        let size = |n: &str| loader.get_raw(n).unwrap().bytes.len() as u64;
        let all: u64 = loader.tensor_names().into_iter().map(size).sum();
        let routed: u64 = experts.iter().map(|n| size(n)).sum();
        assert!(routed > 0);
        let parts = gguf_parts(&path).unwrap();
        assert_eq!((parts.total, parts.experts), (all, routed));
        assert_eq!(parts.embeddings, size("token_embd.weight"));
        let cpu_moe = Placement {
            cpu_moe: true,
            ..Default::default()
        };
        let split = Placement {
            n_cpu_moe: Some(1),
            ..Default::default()
        };
        assert_eq!(parts.expert_layers, 4);
        assert_eq!(parts.on_gpu(split), all - routed / 4);
        assert_eq!(parts.on_gpu(cpu_moe), all - routed);
        let both = Placement {
            cpu_embeddings: true,
            ..cpu_moe
        };
        assert_eq!(parts.on_gpu(both), all - routed - size("token_embd.weight"));
    }

    #[test]
    fn gpu_weight_bytes_falls_back_to_file_size_when_header_is_invalid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        std::fs::write(&path, b"not a safetensors file").unwrap();
        let files = vec![("model.safetensors".to_string(), 23)];
        let weights = WeightsToLoad {
            bytes: 23,
            is_gguf: false,
        };
        assert_eq!(weight_parts(dir.path(), &files, &weights).total, 23);
    }

    fn gb(n: f64) -> u64 {
        (n * 1_073_741_824.0) as u64
    }

    /// qwen3.5-35b-a3b's Q4_K_M, roughly: 21 GB, 19.5 of them experts.
    fn moe_parts() -> WeightParts {
        WeightParts {
            total: gb(21.0),
            experts: gb(19.5),
            embeddings: gb(0.5),
            expert_layers: 40,
        }
    }

    fn capacity_error(
        model: &str,
        parts: WeightParts,
        cpu_moe: bool,
        cpu_embeddings: bool,
        free: Option<u64>,
    ) -> Option<String> {
        let placement = Placement {
            cpu_moe,
            cpu_embeddings,
            n_cpu_moe: None,
        };
        placed_error(model, parts, placement, free)
    }

    fn placed_error(
        model: &str,
        parts: WeightParts,
        placement: Placement,
        free: Option<u64>,
    ) -> Option<String> {
        let weights = WeightsToLoad {
            bytes: parts.total,
            is_gguf: true,
        };
        let model = kjarni::ModelType::from_cli_name(model).unwrap();
        gpu_capacity_error(model, &weights, parts, placement, free).map(|e| e.to_string())
    }

    /// A mixture of experts loads on the GPU whole when it fits, or when free
    /// VRAM is unknown.
    #[test]
    fn a_mixture_of_experts_that_fits_loads_its_experts_on_the_gpu() {
        for free in [None, Some(gb(48.0))] {
            assert_eq!(
                capacity_error("qwen3.5-35b-a3b", moe_parts(), false, false, free),
                None
            );
        }
    }

    /// When it does not fit, the message names the fewest layers to keep in
    /// RAM that make it fit, and --cpu-moe; with the number given, the next
    /// that fits; and --cpu-moe alone when no split fits.
    #[test]
    fn a_mixture_of_experts_that_does_not_fit_is_pointed_to_n_cpu_moe() {
        let parts = moe_parts();
        let split = |n: usize| Placement {
            n_cpu_moe: Some(n),
            ..Default::default()
        };
        // Room for the rest and 20 of 40 layers' experts: 20 stay in RAM.
        let free = kjarni::context::gpu_bytes_needed(parts.on_gpu(split(20)));
        let error = capacity_error("qwen3.5-35b-a3b", parts, false, false, Some(free)).unwrap();
        assert!(error.contains("Add --n-cpu-moe 20 "), "{error}");
        assert!(error.contains("Or add --cpu-moe to keep all"), "{error}");
        let error = placed_error("qwen3.5-35b-a3b", parts, split(10), Some(free)).unwrap();
        assert!(error.contains("Add --n-cpu-moe 20 "), "{error}");
        assert_eq!(
            placed_error("qwen3.5-35b-a3b", parts, split(20), Some(free)),
            None
        );
        assert_eq!(
            placed_error("qwen3.5-35b-a3b", parts, split(30), Some(free)),
            None
        );

        let all = Placement {
            cpu_moe: true,
            ..Default::default()
        };
        let free = kjarni::context::gpu_bytes_needed(parts.on_gpu(all));
        let error = capacity_error("qwen3.5-35b-a3b", parts, false, false, Some(free)).unwrap();
        assert!(!error.contains("--n-cpu-moe"), "{error}");
        assert!(error.contains("Add --cpu-moe to keep all"), "{error}");
        assert_eq!(
            placed_error("qwen3.5-35b-a3b", parts, all, Some(free)),
            None
        );
    }

    /// When the embedding table is what tips it over, the message says so.
    #[test]
    fn a_model_that_fits_without_its_embeddings_is_pointed_to_cpu_embeddings() {
        let parts = WeightParts {
            total: gb(10.0),
            experts: 0,
            embeddings: gb(1.0),
            expert_layers: 0,
        };
        let needed = kjarni::context::gpu_bytes_needed(parts.total);
        let without = kjarni::context::gpu_bytes_needed(parts.total - parts.embeddings);
        let free = (needed + without) / 2;
        let error = capacity_error("qwen3.5-9b", parts, false, false, Some(free)).unwrap();
        assert!(error.contains("Add --cpu-embeddings"), "{error}");
        assert_eq!(
            capacity_error("qwen3.5-9b", parts, false, true, Some(free)),
            None
        );
        // Not when it would still not fit.
        let error = capacity_error("qwen3.5-9b", parts, false, false, Some(without - 1)).unwrap();
        assert!(!error.contains("--cpu-embeddings"), "{error}");
    }

    /// Only Qwen 3.5 keeps its embeddings on the CPU for now.
    #[test]
    fn cpu_embeddings_is_refused_for_models_that_cannot_follow_it() {
        let parts = WeightParts {
            total: gb(1.0),
            ..Default::default()
        };
        let error = capacity_error("llama3.2-1b-instruct", parts, false, true, None).unwrap();
        assert!(error.contains("Qwen 3.5"), "{error}");
        assert_eq!(
            capacity_error("qwen3.5-0.8b", parts, false, true, None),
            None
        );
    }

    #[test]
    fn resolve_input_reads_dash_from_stdin() {
        let text = resolve_input_with_stdin(Some("-"), "hello from stdin\n".as_bytes()).unwrap();
        assert_eq!(text, "hello from stdin\n");
        assert!(resolve_input_with_stdin(Some("-"), "".as_bytes()).is_err());
    }

    #[test]
    fn no_weights_count_as_nothing() {
        let files = vec![("config.json".to_string(), 826)];
        assert_eq!(weights_to_load(&files, true).bytes, 0);
    }
}
