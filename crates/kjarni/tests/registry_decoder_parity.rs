//! Every chat and text-generation model in the registry against PyTorch in
//! float32, and every GGUF build against llama.cpp on the same file, on the
//! CPU and the GPU.
//!
//! `tests/parity/decoders.py` writes `tests/parity/decoder-<name>.json` from
//! each model's kjarni-ai repository with transformers 5.25.1;
//! `tests/parity/llamacpp.py` writes `tests/parity/gguf-<name>.json` with a
//! llama.cpp build from the GGUF file Kjarni downloads. For each prompt (two
//! plain texts, and for chat models one conversation rendered with the
//! model's chat template) the test checks:
//!
//! - the token ids: a plain text as generation encodes it (BOS first for a
//!   model that starts with one), a conversation through the chat template as
//!   `Chat` builds it;
//! - after the prompt, fed the reference's ids so that a tokenizer difference
//!   cannot hide as a model one: against transformers the 20 largest logits
//!   and 32 fixed ids across the vocabulary, within `LOGIT_TOLERANCE`;
//!   against llama.cpp the log-probabilities of its 20 most likely tokens,
//!   reported only, since llama.cpp rounds activations to 8 bits;
//! - greedy decoding through the generation path users run (prefill, then one
//!   token at a time with the KV cache), up to 32 tokens.
//!
//! Greedy decoding follows Kjarni's own choices. Where it picks a different
//! token from the reference, the test fails only if the reference's choice was
//! clearly ahead of its second one (the near-tie rule, `NEAR_TIE` against
//! transformers, `GGUF_NEAR_TIE` and `GGUF_GPU_NEAR_TIE` against llama.cpp);
//! after a near tie the two runs continue from different histories, so the
//! comparison stops there.
//!
//! Every model either runs or prints a "not tested in ..." line with the
//! reason, which `test-everything.sh` collects into its model table: float32
//! needs about four bytes a parameter of memory, and a model with no float32
//! reference yet (`GGUF_ONLY`) is checked against llama.cpp only. On the GPU,
//! a model the card cannot hold is refused by the memory check and reported
//! the same way. Nothing here names a machine, so on a larger one the same
//! models run.
//!
//! `every_registry_decoder_has_a_reference` runs everywhere. The rest are
//! `#[ignore]`d: they download every model, so they run in
//! `./test-everything.sh`. `KJARNI_PARITY_MODELS=gpt2,qwen3.5-0.8b` limits
//! them to those models.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kjarni::common::{DownloadPolicy, ensure_model_downloaded};
use kjarni::generator::load_decoder;
use kjarni::{DType, Device, ModelLoadConfig, ModelTask, ModelType};
use kjarni_transformers::chat::templates::Conversation;
use kjarni_transformers::decoder::backend::AnyDecoderBackend;
use kjarni_transformers::decoder::traits::{DecoderGenerationBackend, DecoderLanguageModel};
use kjarni_transformers::models::registry::{WeightsFormat, download_model_files};
use ndarray::{Array1, Array2};
use serde_json::Value;

/// No float32 transformers reference yet: generating one needs more memory than
/// the machine that writes the references has. They are checked against
/// llama.cpp, and in float32 as soon as `tests/parity/decoder-<name>.json` exists.
const GGUF_ONLY: [&str; 2] = ["qwen3.5-27b", "qwen3.5-35b-a3b"];

/// The machine's memory in GB, where the system says (Linux).
fn total_memory_gb() -> Option<f64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: f64 = info
        .lines()
        .find(|l| l.starts_with("MemTotal:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kb / 1e6)
}

/// Logits after the prompt, float32 on both sides. Measured differences are
/// listed in the report; these bounds are well above them and well below what
/// a wrong kernel gives.
const LOGIT_TOLERANCE: f32 = 1e-3;

/// A greedy mismatch fails when transformers' choice led its second by more
/// than this many logits.
const NEAR_TIE: f32 = 0.1;

/// The same against llama.cpp on a GGUF, in log-probabilities. On the CPU
/// llama.cpp rounds activations to 8 bits for its quantized dot products, and
/// Kjarni does not, so the two differ by up to about 0.8 after a prompt
/// (measured over the registry's GGUF models); every greedy difference seen
/// was at a margin of 0.21 or less.
const GGUF_NEAR_TIE: f32 = 0.3;

/// The same on the GPU, which runs quantized models at lower precision for
/// speed: there the difference after a prompt reached about 0.8 too, and one
/// greedy difference was at a margin of 0.315.
const GGUF_GPU_NEAR_TIE: f32 = 0.4;

/// GGUF models that do not run on a GPU this size yet, with why.
const GGUF_NOT_ON_THIS_GPU: [(&str, &str); 1] = [(
    "qwen3.5-27b",
    "needs about 38 GB of GPU memory; splitting its layers between GPU and CPU is #202",
)];

/// GGUF files that do not load yet, with the issue that tracks each.
const GGUF_KNOWN_BROKEN: [(&str, &str); 0] = [];

fn decoders() -> impl Iterator<Item = ModelType> {
    ModelType::all().filter(|m| {
        matches!(
            m.info().task,
            ModelTask::Chat | ModelTask::Reasoning | ModelTask::Generation
        )
    })
}

fn reference_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/parity")
        .join(format!("decoder-{name}.json"))
}

fn selected(name: &str) -> bool {
    match std::env::var("KJARNI_PARITY_MODELS") {
        Ok(list) if !list.trim().is_empty() => list.split(',').any(|n| n.trim() == name),
        _ => true,
    }
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn argmax(logits: &Array1<f32>) -> u32 {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[derive(Default)]
struct Report {
    failures: Vec<String>,
    notes: Vec<String>,
    /// Largest difference after the prompt: in logits against transformers,
    /// in log-probabilities against llama.cpp.
    worst: f32,
    /// Greedy tokens that matched.
    greedy_tokens: usize,
}

impl Report {
    fn print(&self, name: &str, what: &str) {
        eprintln!(
            "{name:24} {what}: worst {:.2e}, {} greedy tokens matched, {} failure(s)",
            self.worst,
            self.greedy_tokens,
            self.failures.len()
        );
        for note in &self.notes {
            eprintln!("    note: {note}");
        }
        for failure in &self.failures {
            eprintln!("    FAIL: {failure}");
        }
    }
}

/// The prompt's token ids as Kjarni makes them: a plain text through the
/// tokenizer, a conversation through the chat template as `Chat` builds it
/// (with the template's default system prompt when there is none) and then
/// the tokenizer without special tokens. The rendered conversation is
/// compared with the reference's.
fn check_tokens(
    model: &Arc<dyn DecoderLanguageModel + Send + Sync>,
    prompt: &Value,
    against: &str,
    label: &str,
    transformers_ids: Option<Vec<u32>>,
    report: &mut Report,
) {
    let reference_ids = ids(&prompt["ids"]);
    let ours: Vec<u32> = match prompt["kind"].as_str().unwrap() {
        "chat" => {
            let Some(template) = model.chat_template() else {
                report.failures.push(format!("{label}: no chat template"));
                return;
            };
            let mut conversation = match template.default_system_prompt() {
                Some(system) => Conversation::with_system(system),
                None => Conversation::new(),
            };
            for m in prompt["messages"].as_array().unwrap() {
                assert_eq!(m["role"], "user");
                conversation.push_user(m["content"].as_str().unwrap());
            }
            let reference_text = prompt["text"].as_str().unwrap();
            // Qwen 3.5's 4B and 9B templates think unless told not to, while
            // Kjarni answers directly unless asked to think: ask, where the
            // reference's prompt opens a think block.
            if reference_text.ends_with("<think>\n") {
                conversation.set_thinking(Some(true));
            }
            let mut text = template.apply(&conversation);
            // Llama 3's template writes today's date into the system turn, so
            // a reference made on another day differs there and only there.
            if let (Some(ours), Some(theirs)) = (today_date(&text), today_date(reference_text)) {
                text = text.replacen(ours, theirs, 1);
            }
            if text != reference_text {
                report.failures.push(format!(
                    "{label}: chat template renders\n      {text:?}\n    {against}\n      {:?}",
                    prompt["text"].as_str().unwrap()
                ));
            }
            model
                .tokenizer()
                .encode(text.as_str(), false)
                .unwrap()
                .get_ids()
                .to_vec()
        }
        // As `DecoderGenerator::encode` makes a plain prompt: the tokenizer
        // without special tokens, then BOS for a model that starts with one.
        _ => {
            let mut ids = model
                .tokenizer()
                .encode(prompt["text"].as_str().unwrap(), false)
                .unwrap()
                .get_ids()
                .to_vec();
            if model.prepends_bos()
                && let Some(bos) = model.bos_token_id()
                && ids.first() != Some(&bos)
            {
                ids.insert(0, bos);
            }
            ids
        }
    };
    let bos_only = ours.len() == reference_ids.len() + 1
        && model.bos_token_id() == ours.first().copied()
        && ours[1..] == reference_ids[..];
    if bos_only {
        // DeepSeek R1's tokenizer_config asks for BOS (`add_bos_token`) while
        // its tokenizer.json does not add it; transformers 5 follows the
        // tokenizer.json, and Kjarni, llama.cpp and transformers 4 the config.
        report.notes.push(format!(
            "{label}: Kjarni starts with BOS, as the model's tokenizer_config asks; {against} does not"
        ));
    } else if ours != reference_ids && transformers_ids.as_ref() == Some(&ours) {
        // llama.cpp's own tokenizer differs from transformers' on a few
        // prompts, such as a space after Mistral's `[INST]`.
        report.notes.push(format!(
            "{label}: {against} tokenizes this prompt differently from transformers, which Kjarni matches"
        ));
    } else if ours != reference_ids {
        report.failures.push(format!(
            "{label}: token ids {ours:?}, {against} {reference_ids:?}"
        ));
    }
}

/// The date in Llama 3's "Today Date: 06 Dec 2026" line.
fn today_date(text: &str) -> Option<&str> {
    let start = text.find("Today Date: ")? + "Today Date: ".len();
    let end = start + text[start..].find('\n')?;
    Some(&text[start..end])
}

fn label(prompt: &Value) -> String {
    format!(
        "{} {:?}",
        prompt["kind"].as_str().unwrap(),
        prompt["text"]
            .as_str()
            .unwrap()
            .chars()
            .take(30)
            .collect::<String>()
    )
}

/// Runs the reference's prompt ids through the generation path users run:
/// prefill, then greedy decoding one token at a time with the KV cache.
/// `first` sees the logits after the prompt. Each greedy token is compared
/// with the reference's; a different one fails unless the reference's choice
/// was within `near_tie` of its second.
async fn check_greedy(
    model: &Arc<dyn DecoderLanguageModel + Send + Sync>,
    prompt: &Value,
    ends: &[u32],
    against: &str,
    near_tie: f32,
    report: &mut Report,
    first: impl FnOnce(&Array1<f32>, &mut Report),
) {
    let label = label(prompt);
    let reference_ids = ids(&prompt["ids"]);
    let backend = AnyDecoderBackend::for_model(model.as_ref()).unwrap();
    let mut cache = model.new_cache(1, reference_ids.len() + 64, 1).unwrap();
    let tokens = Array2::from_shape_vec((1, reference_ids.len()), reference_ids.clone()).unwrap();
    let mut logits = match backend
        .prefill(model.as_ref(), &tokens, cache.as_mut())
        .await
    {
        Ok(logits) => logits,
        Err(e) => {
            report
                .failures
                .push(format!("{label}: prefill failed: {e:#}"));
            return;
        }
    };
    first(&logits, report);

    let steps = prompt["greedy"].as_array().unwrap();
    let mut token = backend.new_decode_token().unwrap();
    let mut position = reference_ids.len();
    for (i, step) in steps.iter().enumerate() {
        let expected = step["token"].as_u64().unwrap() as u32;
        let got = argmax(&logits);
        if got != expected {
            let margin = step["margin"].as_f64().unwrap() as f32;
            if margin > near_tie {
                report.failures.push(format!(
                    "{label}: greedy token {i} is {got}, {against} {expected} \
                     (ahead of its second by {margin:.3})"
                ));
            } else {
                report.notes.push(format!(
                    "{label}: near tie at token {i} (margin {margin:.4}); compared up to there"
                ));
            }
            return;
        }
        report.greedy_tokens += 1;
        if ends.contains(&got) || i + 1 == steps.len() {
            break;
        }
        backend.update_decode_token(&mut token, got).unwrap();
        logits = match backend
            .decode_one(model.as_ref(), &token, position + 1, cache.as_mut())
            .await
        {
            Ok(logits) => logits,
            Err(e) => {
                report
                    .failures
                    .push(format!("{label}: decoding token {i} failed: {e:#}"));
                return;
            }
        };
        position += 1;
    }
}

/// The logits after the prompt against transformers': its 20 largest and 32
/// fixed ids across the vocabulary.
fn check_logits(logits: &Array1<f32>, prompt: &Value, report: &mut Report) {
    let mut worst = 0.0f32;
    for entry in prompt["top"]
        .as_array()
        .unwrap()
        .iter()
        .chain(prompt["probes"].as_array().unwrap())
    {
        let id = entry["id"].as_u64().unwrap() as usize;
        let diff = (logits[id] - entry["logit"].as_f64().unwrap() as f32).abs();
        worst = worst.max(if diff.is_nan() { f32::INFINITY } else { diff });
    }
    report.worst = report.worst.max(worst);
    if worst > LOGIT_TOLERANCE {
        report.failures.push(format!(
            "{}: logits after the prompt differ by {worst:.4}",
            label(prompt)
        ));
    }
}

/// The log-probabilities after the prompt against llama.cpp's 20 most likely.
fn check_logprobs(logits: &Array1<f32>, prompt: &Value, report: &mut Report) {
    let max = logits.fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let log_sum = logits.iter().map(|x| (x - max).exp()).sum::<f32>().ln() + max;
    let mut worst = 0.0f32;
    for entry in prompt["greedy"][0]["top"].as_array().unwrap() {
        let id = entry["id"].as_u64().unwrap() as usize;
        let ours = logits[id] - log_sum;
        let diff = (ours - entry["logprob"].as_f64().unwrap() as f32).abs();
        worst = worst.max(if diff.is_nan() { f32::INFINITY } else { diff });
    }
    report.worst = report.worst.max(worst);
}

async fn check(device: Device) {
    let mut failed = BTreeMap::new();
    let config = ModelLoadConfig {
        target_dtype: Some(DType::F32),
        ..Default::default()
    };
    for model_type in decoders() {
        let name = model_type.cli_name();
        if !selected(name) {
            continue;
        }
        // Each "not tested" line names the reason, so the report lists the gap;
        // on a machine that can hold the model, it runs.
        let f32_gb = model_type.info().params_millions as f64 * 4.0 / 1000.0;
        if GGUF_ONLY.contains(&name) && !reference_path(name).exists() {
            eprintln!(
                "{name:24} {device:?}: not tested in float32: no transformers reference \
                 (about {f32_gb:.0} GB in float32; write tests/parity/decoder-{name}.json)"
            );
            continue;
        }
        if let Some(memory) = total_memory_gb()
            && f32_gb * 1.2 > memory
        {
            eprintln!(
                "{name:24} {device:?}: not tested in float32: needs about {f32_gb:.0} GB of \
                 memory, this machine has {memory:.0} GB"
            );
            continue;
        }
        let reference = read(&reference_path(name));
        let dir = ensure_model_downloaded(model_type, None, DownloadPolicy::IfMissing, true)
            .await
            .unwrap();
        let model = match load_decoder(&dir, device, Some(config)).await {
            Ok(model) => model,
            Err(e) => {
                let message = format!("{e:#}");
                if device == Device::Wgpu && fits_message(&message) {
                    eprintln!(
                        "{name:24} {device:?}: not tested in float32: too large for this GPU ({message})"
                    );
                } else {
                    eprintln!("{name:24} {device:?}: does not load: {message}");
                    failed.insert(name, vec![format!("does not load: {message}")]);
                }
                continue;
            }
        };
        let ends = ids(&reference["end_tokens"]);
        let mut report = Report::default();
        for prompt in reference["prompts"].as_array().unwrap() {
            check_tokens(
                &model,
                prompt,
                "transformers",
                &label(prompt),
                None,
                &mut report,
            );
            check_greedy(
                &model,
                prompt,
                &ends,
                "transformers",
                NEAR_TIE,
                &mut report,
                |logits, report| check_logits(logits, prompt, report),
            )
            .await;
        }
        report.print(name, &format!("{device:?} f32 vs transformers"));
        if !report.failures.is_empty() {
            failed.insert(name, report.failures);
        }
    }
    assert!(
        failed.is_empty(),
        "{} model(s) differ: {:?}",
        failed.len(),
        failed.keys()
    );
}

/// Whether a load error is the GPU memory check refusing a model too large
/// for the card, rather than a fault.
fn fits_message(message: &str) -> bool {
    let m = message.to_lowercase();
    m.contains("memory") || m.contains("vram") || m.contains("does not fit")
}

fn gguf_reference_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/parity")
        .join(format!("gguf-{name}.json"))
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

async fn check_gguf(device: Device) {
    let mut failed = BTreeMap::new();
    for model_type in decoders() {
        let name = model_type.cli_name();
        let info = model_type.info();
        if !selected(name) {
            continue;
        }
        if info.paths.gguf_url.is_none() {
            eprintln!("{name:24} {device:?}: not tested in GGUF: the registry has no GGUF for it");
            continue;
        }
        if let Some((_, issue)) = GGUF_KNOWN_BROKEN.iter().find(|(n, _)| *n == name) {
            eprintln!("{name:24} {device:?}: not tested in GGUF: it does not load yet ({issue})");
            continue;
        }
        let reference = read(&gguf_reference_path(name));
        let dir = model_type.cache_dir(&kjarni::common::default_cache_dir());
        // The file llamacpp.py ran, under its own name, where it is still
        // there; otherwise the one Kjarni downloads, from the same repository.
        let named = dir.join(reference["source"]["file"].as_str().unwrap());
        let downloaded = download_model_files(&dir, &info.paths, WeightsFormat::GGUF, true)
            .await
            .unwrap();
        let file = if named.exists() { named } else { downloaded };
        // A mixture of experts too large for the GPU runs with its experts on
        // the CPU and the rest on the GPU, as `--cpu-moe` does.
        let loaded = match load_decoder(&file, device, None).await {
            Err(e) if device == Device::Wgpu && fits_message(&format!("{e:#}")) => {
                let cpu_moe = ModelLoadConfig::default().with_cpu_moe(true);
                match load_decoder(&file, device, Some(cpu_moe)).await {
                    Ok(model) => {
                        eprintln!("{name:24} {device:?}: experts on the CPU, the rest on the GPU");
                        Ok(model)
                    }
                    Err(_) => Err(e),
                }
            }
            other => other,
        };
        let model = match loaded {
            Ok(model) => model,
            Err(e) => {
                let not_here = GGUF_NOT_ON_THIS_GPU.iter().find(|(n, _)| *n == name);
                if let (Device::Wgpu, Some((_, why))) = (device, not_here) {
                    eprintln!("{name:24} {device:?}: not tested in GGUF: {why} ({e:#})");
                    continue;
                }
                eprintln!("{name:24} {device:?}: does not load: {e:#}");
                failed.insert(name, vec![format!("does not load: {e:#}")]);
                continue;
            }
        };
        let ends: Vec<u32> = model.stop_token_ids().into_iter().collect();
        let mut report = Report::default();
        let transformers = reference_path(name)
            .exists()
            .then(|| read(&reference_path(name)));
        for (i, prompt) in reference["prompts"].as_array().unwrap().iter().enumerate() {
            // The same prompt in transformers' reference, written in the same order.
            let transformers_ids = transformers.as_ref().map(|t| ids(&t["prompts"][i]["ids"]));
            check_tokens(
                &model,
                prompt,
                "llama.cpp",
                &label(prompt),
                transformers_ids,
                &mut report,
            );
            let near_tie = if device == Device::Wgpu {
                GGUF_GPU_NEAR_TIE
            } else {
                GGUF_NEAR_TIE
            };
            check_greedy(
                &model,
                prompt,
                &ends,
                "llama.cpp",
                near_tie,
                &mut report,
                |logits, report| check_logprobs(logits, prompt, report),
            )
            .await;
        }
        report.print(name, &format!("{device:?} GGUF vs llama.cpp"));
        if !report.failures.is_empty() {
            failed.insert(name, report.failures);
        }
    }
    assert!(
        failed.is_empty(),
        "{} model(s) differ: {:?}",
        failed.len(),
        failed.keys()
    );
}

#[test]
fn every_registry_decoder_has_a_reference() {
    let missing: Vec<&str> = decoders()
        .map(|m| m.cli_name())
        .filter(|name| !GGUF_ONLY.contains(name) && !reference_path(name).exists())
        .collect();
    let missing_gguf: Vec<&str> = decoders()
        .filter(|m| m.info().paths.gguf_url.is_some())
        .map(|m| m.cli_name())
        .filter(|name| !gguf_reference_path(name).exists())
        .collect();
    assert!(
        missing_gguf.is_empty(),
        "no llama.cpp reference for {missing_gguf:?}: run tests/parity/llamacpp.py"
    );
    assert!(
        missing.is_empty(),
        "no reference for {missing:?}: run tests/parity/decoders.py"
    );
}

#[tokio::test]
#[ignore = "downloads every decoder model; run in test-everything.sh"]
async fn registry_decoders_match_pytorch_on_the_cpu() {
    check(Device::Cpu).await;
}

#[tokio::test]
#[ignore = "downloads every decoder model and needs a GPU; run in test-everything.sh"]
async fn registry_decoders_match_pytorch_on_the_gpu() {
    check(Device::Wgpu).await;
}

#[tokio::test]
#[ignore = "downloads every GGUF model; run in test-everything.sh"]
async fn registry_gguf_models_match_llama_cpp_on_the_cpu() {
    check_gguf(Device::Cpu).await;
}

#[tokio::test]
#[ignore = "downloads every GGUF model and needs a GPU; run in test-everything.sh"]
async fn registry_gguf_models_match_llama_cpp_on_the_gpu() {
    check_gguf(Device::Wgpu).await;
}
