//! Core Generator implementation.

use std::sync::Arc;

use anyhow::anyhow;
use futures::{Stream, StreamExt, pin_mut};
use tokio::sync::mpsc;

use kjarni_transformers::WgpuContext;
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::models::{ModelArchitecture, ModelType, WeightsBuild};
use kjarni_transformers::pipeline::load_build;
use kjarni_transformers::tensor::DType;
use kjarni_transformers::traits::Device;

use crate::common::DownloadPolicy;
use crate::generation::{
    GenerationOverrides, InvalidConstraint, OutputConstraint, ResolvedGenerationConfig,
    resolve_generation_config,
};
use crate::{DecoderGenerator, DecoderLanguageModel, TokenType};

use super::builder::GeneratorBuilder;
use super::types::{GeneratedToken, GeneratorError, GeneratorResult};
use super::validation::validate_for_generation;
use kjarni_transformers::models::get_default_cache_dir;

/// Raw text generator for decoder language models.
///
/// Provides direct access to language model text generation without chat
/// templates, system prompts, or conversation management.
pub struct Generator {
    pub(crate) decoder: Arc<DecoderGenerator>,
    model_type: Option<ModelType>,
    model_name: String,
    generation_config: ResolvedGenerationConfig,
    user_overrides: GenerationOverrides,
    device: Device,
    context: Option<Arc<WgpuContext>>,
    context_size: crate::context::ContextSize,
    weights: super::LoadedWeights,
}

impl Generator {
    /// Creates a Generator with default settings.
    pub async fn new(model: &str) -> GeneratorResult<Self> {
        GeneratorBuilder::new(model).build().await
    }

    /// Creates a builder for custom configuration.
    pub fn builder(model: &str) -> GeneratorBuilder {
        GeneratorBuilder::new(model)
    }

    pub(crate) async fn from_builder(mut builder: GeneratorBuilder) -> GeneratorResult<Self> {
        // A Hugging Face repository named as the model is fetched into the
        // cache and loaded as a folder.
        if let Some(dir) = crate::hub::builder_folder(
            &builder.model,
            &builder.model_path,
            &builder.cache_dir,
            builder.download_policy,
            &builder.load_config,
            builder.quiet,
            Some(decoder_folder_check),
        )
        .await
        .map_err(|source| GeneratorError::DownloadFailed {
            model: builder.model.clone(),
            source,
        })? {
            builder.model_path = Some(dir);
        }
        let cache_dir = builder
            .cache_dir
            .clone()
            .unwrap_or_else(get_default_cache_dir);

        let mut load_config = builder
            .load_config
            .clone()
            .map(|c| c.into_inner())
            .unwrap_or_default();
        // The builder's `quiet` has to reach the loader, which downloads GGUF
        // weights itself and prints progress unless its own config says not to.
        // A caller's load config started from defaults, so `quiet` was dropped.
        load_config.quiet |= builder.quiet;
        load_config.multi_token_prediction |= builder.multi_token_prediction;

        let mut device = builder.device.to_device();
        let fit = if builder.fallback && builder.model_path.is_none() && device == Device::Wgpu {
            fit_registry_model(&builder.model, &cache_dir, load_config, builder.free_memory)
        } else {
            None
        };
        if let Some(plan) = &fit {
            load_config.build = plan.build;
            if !plan.gpu {
                device = Device::Cpu;
            }
        }
        let context = if device == Device::Wgpu {
            if let Some(ctx) = builder.context.clone() {
                Some(ctx)
            } else {
                Some(
                    WgpuContext::new()
                        .await
                        .map_err(|_| GeneratorError::GpuUnavailable)?,
                )
            }
        } else {
            None
        };

        // Free memory before the weights load: the caller's figure, or what
        // the device reports.
        let free_before = builder.free_memory.or_else(|| match device {
            Device::Wgpu => crate::context::free_vram_bytes(),
            _ => crate::context::available_ram_bytes(),
        });

        // A quantized request is served from the GGUF.
        let wants_gguf = load_config.use_gguf
            || matches!(
                load_config.target_dtype,
                Some(DType::Q4_K) | Some(DType::Q6_K) | Some(DType::Q8_0)
            );

        let (model, model_type, model_name): (Arc<dyn DecoderLanguageModel>, _, _) = match &builder
            .model_path
        {
            Some(path) => {
                let name = folder_name(path);
                if !path.exists() {
                    return Err(GeneratorError::InvalidConfig(format!(
                        "model path not found: {}",
                        path.display()
                    )));
                }
                let family = DecoderFamily::of_folder(path)
                    .map_err(|reason| GeneratorError::InvalidModel(name.clone(), reason))?;
                if !builder.quiet {
                    eprintln!("Loading {} from {}...", family.name(), path.display());
                }
                let model = family
                    .load(path, device, context.clone(), load_config)
                    .map_err(|e| GeneratorError::LoadFailed {
                        model: name.clone(),
                        source: e,
                    })?;
                (model, None, name)
            }
            None => {
                let (model_type, named) = ModelType::parse_name(&builder.model)
                    .ok_or_else(|| GeneratorError::UnknownModel(builder.model.clone()))?;
                validate_for_generation(model_type)?;

                // A build in the name wins over the load config's.
                if named != WeightsBuild::Auto {
                    load_config.build = named;
                }
                let model_dir = model_type.cache_dir(&cache_dir);
                let build = model_type.resolve_build(&model_dir, load_build(&load_config));
                load_config.build = build;
                if !model_type.has_build(&model_dir, build)
                    && builder.download_policy == DownloadPolicy::Never
                {
                    return Err(GeneratorError::ModelNotDownloaded(
                        model_type.build_name(build),
                    ));
                }

                // The loader downloads what is missing of `build`.
                let model =
                    Self::load_model(model_type, &cache_dir, device, context.clone(), load_config)
                        .await
                        .map_err(|e| GeneratorError::LoadFailed {
                            model: builder.model.clone(),
                            source: e,
                        })?;
                (model, Some(model_type), builder.model.clone())
            }
        };

        let mut decoder_inner =
            DecoderGenerator::new(model.clone()).map_err(|e| GeneratorError::LoadFailed {
                model: model_name.clone(),
                source: e,
            })?;

        // The draft is loaded before the generator is shared, because attaching
        // one needs &mut. It must share the target's vocabulary; a mismatch is
        // reported here rather than producing proposals that can never be scored.
        let speculation = if builder.multi_token_prediction {
            if model.multi_token_prediction().is_none() {
                return Err(GeneratorError::LoadFailed {
                    model: model_name.clone(),
                    source: anyhow::anyhow!(if load_config.use_gguf {
                        "a GGUF file has no multi-token-prediction head to draft with; load the original weights instead"
                    } else {
                        "this model has no multi-token-prediction head to draft with"
                    }),
                });
            }
            Some(kjarni_transformers::common::SpeculationParams {
                num_tokens: builder.draft_tokens,
                multi_token_prediction: true,
                ..Default::default()
            })
        } else if let Some(ref draft_name) = builder.draft_model {
            let draft_type = ModelType::from_cli_name(draft_name)
                .ok_or_else(|| GeneratorError::UnknownModel(draft_name.clone()))?;
            let draft_model = Self::load_model(
                draft_type,
                &cache_dir,
                device,
                context.clone(),
                Default::default(),
            )
            .await
            .map_err(|e| GeneratorError::LoadFailed {
                model: draft_name.clone(),
                source: e,
            })?;
            decoder_inner.load_draft_model(draft_model).map_err(|e| {
                GeneratorError::LoadFailed {
                    model: draft_name.clone(),
                    source: e,
                }
            })?;
            Some(kjarni_transformers::common::SpeculationParams {
                num_tokens: builder.draft_tokens,
                prompt_lookup: builder.prompt_lookup,
                ..Default::default()
            })
        } else if builder.prompt_lookup.is_some() {
            Some(kjarni_transformers::common::SpeculationParams {
                num_tokens: builder.draft_tokens,
                prompt_lookup: builder.prompt_lookup,
                ..Default::default()
            })
        } else {
            None
        };

        let loaded = match (&builder.model_path, model_type) {
            (Some(path), _) => super::LoadedWeights::of_path(path, wants_gguf, device),
            (None, Some(model_type)) => super::LoadedWeights::of_registry(
                model_type,
                &model_type.cache_dir(&cache_dir),
                load_config.build,
                device,
            ),
            (None, None) => super::LoadedWeights::of_path(std::path::Path::new(""), false, device),
        };
        let mut loaded = loaded;
        loaded.fallback = fit.and_then(|plan| plan.reason);
        let weights = loaded.bytes;
        let speed_key = crate::context::prompt_speed_key(&model_name, device, weights);
        let facts = crate::context::ContextFacts {
            model_limit: model.context_size(),
            device,
            weight_bytes: weights,
            kv_bytes_per_token: model.kv_bytes_per_token(),
            free_memory: free_before.map(|free| {
                free.saturating_sub(match device {
                    Device::Wgpu => crate::context::gpu_weights_footprint(weights),
                    _ => weights,
                })
            }),
            prompt_speed: crate::context::measured_prompt_speed(&cache_dir, &speed_key),
        };
        let context_size = crate::context::choose_context(&facts, builder.context_tokens);

        // Capacity caps the prefix that can be reused, and the KV cache behind it
        // is allocated eagerly, so this is a memory decision the caller makes
        // rather than the model's full context window.
        let prefix_tokens = if builder.prefix_cache_context {
            let reply = builder
                .generation_overrides
                .max_new_tokens
                .or(model.get_default_generation_config().max_new_tokens)
                .unwrap_or(1024);
            Some(context_size.tokens + reply)
        } else {
            builder.prefix_cache_tokens
        };
        if let Some(tokens) = prefix_tokens {
            decoder_inner
                .enable_prefix_cache(tokens)
                .map_err(|e| GeneratorError::LoadFailed {
                    model: model_name.clone(),
                    source: e,
                })?;
        }

        // The first long prompt this model processes is kept as the machine's
        // prompt speed, for the default context from then on.
        let measured = std::sync::atomic::AtomicBool::new(false);
        let speed_dir = cache_dir.clone();
        decoder_inner.observe_prefill(Arc::new(move |timing| {
            if timing.tokens < crate::context::MIN_MEASURED_PROMPT
                || timing.seconds <= 0.0
                || measured.swap(true, std::sync::atomic::Ordering::Relaxed)
            {
                return;
            }
            let speed = timing.tokens as f64 / timing.seconds;
            if let Err(e) = crate::context::record_prompt_speed(&speed_dir, &speed_key, speed) {
                log::warn!("could not keep the prompt speed: {e}");
            }
        }));
        let decoder = Arc::new(decoder_inner);

        let model_defaults = model.get_default_generation_config();
        let mut generation_config = resolve_generation_config(
            model_defaults,
            &builder.generation_overrides,
            &GenerationOverrides::default(),
        );
        generation_config.inner.speculation = speculation;

        Ok(Self {
            decoder,
            model_type,
            model_name,
            generation_config,
            user_overrides: builder.generation_overrides,
            device,
            context,
            context_size,
            weights: loaded,
        })
    }

    async fn load_model(
        model_type: ModelType,
        cache_dir: &std::path::Path,
        device: Device,
        context: Option<Arc<WgpuContext>>,
        load_config: ModelLoadConfig,
    ) -> anyhow::Result<Arc<dyn DecoderLanguageModel + Send + Sync>> {
        let info = model_type.info();

        match info.architecture {
            ModelArchitecture::Llama => {
                use kjarni_models::models::llama::LlamaModel;
                let model = LlamaModel::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }

            ModelArchitecture::Qwen2 => {
                use kjarni_models::models::qwen::QwenModel;
                let model = QwenModel::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }

            ModelArchitecture::Qwen3_5 => {
                use kjarni_models::models::qwen3_5::Qwen3_5Model;
                let model = Qwen3_5Model::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }

            ModelArchitecture::Mistral => {
                use kjarni_models::models::mistral::MistralModel;
                let model = MistralModel::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }

            ModelArchitecture::GPT => {
                use kjarni_models::models::gpt2::Gpt2Model;
                let model = Gpt2Model::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }
            ModelArchitecture::Phi3 => {
                use kjarni_models::models::phi::PhiModel;
                let model = PhiModel::from_registry(
                    model_type,
                    Some(cache_dir.to_path_buf()),
                    device,
                    context,
                    Some(load_config),
                )
                .await?;
                Ok(Arc::new(model) as Arc<dyn DecoderLanguageModel + Send + Sync>)
            }
            _ => Err(anyhow!(
                "architecture {:?} is not supported for text generation",
                info.architecture
            )),
        }
    }

    /// Generates text from a prompt.
    pub async fn generate(&self, prompt: &str) -> GeneratorResult<String> {
        self.generate_with_config(prompt, &GenerationOverrides::default())
            .await
    }

    /// Generates with custom overrides for this call only.
    pub async fn generate_with_config(
        &self,
        prompt: &str,
        runtime_overrides: &GenerationOverrides,
    ) -> GeneratorResult<String> {
        let config = resolve_generation_config(
            self.generation_config.inner.clone(),
            &self.user_overrides,
            runtime_overrides,
        );

        let stream = self
            .decoder
            .generate_stream(prompt, config.as_ref(), None)
            .await
            .map_err(generation_error)?;

        pin_mut!(stream);

        let mut output = String::new();
        while let Some(token_result) = stream.next().await {
            let token = token_result?;

            if token.token_type == TokenType::Prompt {
                continue;
            }

            output.push_str(&token.text);
        }

        Ok(output)
    }

    /// Streams generated tokens.
    pub async fn stream(
        &self,
        prompt: &str,
    ) -> GeneratorResult<
        std::pin::Pin<Box<dyn Stream<Item = GeneratorResult<GeneratedToken>> + Send>>,
    > {
        self.stream_with_config(prompt, GenerationOverrides::default())
            .await
    }

    /// Streams with custom overrides.
    pub async fn stream_with_config(
        &self,
        prompt: &str,
        runtime_overrides: GenerationOverrides,
    ) -> GeneratorResult<
        std::pin::Pin<Box<dyn Stream<Item = GeneratorResult<GeneratedToken>> + Send>>,
    > {
        let config = resolve_generation_config(
            self.generation_config.inner.clone(),
            &self.user_overrides,
            &runtime_overrides,
        );

        let decoder = self.decoder.clone();
        let config = config.into_inner();
        let prompt = prompt.to_string();

        let (tx, rx) = mpsc::channel::<GeneratorResult<GeneratedToken>>(32);

        tokio::spawn(async move {
            let stream = match decoder.generate_stream(&prompt, &config, None).await {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(Err(generation_error(e))).await;
                    return;
                }
            };

            pin_mut!(stream);

            while let Some(result) = stream.next().await {
                let msg = match result {
                    Ok(token) => {
                        if token.token_type == TokenType::Prompt {
                            continue;
                        }

                        Ok(GeneratedToken {
                            text: token.text,
                            id: token.id,
                            is_special: token.token_type == TokenType::Special,
                        })
                    }
                    Err(e) => Err(GeneratorError::GenerationFailed(e)),
                };

                if tx.send(msg).await.is_err() {
                    break;
                }
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream))
    }

    /// Streams as simple strings.
    pub async fn stream_text(
        &self,
        prompt: &str,
    ) -> GeneratorResult<std::pin::Pin<Box<dyn Stream<Item = GeneratorResult<String>> + Send>>>
    {
        let inner_stream = self.stream(prompt).await?;
        let mapped = inner_stream.map(|result| result.map(|token| token.text));
        Ok(Box::pin(mapped))
    }

    /// Whether a BOS token is put before prompts that do not start with one.
    pub(crate) fn set_add_bos_token(&mut self, add: bool) {
        self.generation_config.inner.add_bos_token = add;
    }

    /// The registry model, or `None` for one loaded from a folder.
    pub fn model_type(&self) -> Option<ModelType> {
        self.model_type
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// The weights this generator was loaded from: which build, at what
    /// precision, from where, and on which device.
    pub fn weights(&self) -> &super::LoadedWeights {
        &self.weights
    }

    pub fn context_size(&self) -> usize {
        self.decoder.model.context_size()
    }

    /// The context this generator works within: the size asked for with
    /// [`GeneratorBuilder::context_tokens`], or one chosen from the model, the
    /// device and its memory, and what decided it. See [`crate::context`].
    pub fn context(&self) -> crate::context::ContextSize {
        self.context_size
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.model.vocab_size()
    }

    /// Checks that a reply can be constrained to `constraint`, without
    /// generating anything: [`GeneratorError::InvalidConfig`] with the reason
    /// when its JSON schema or grammar is invalid.
    pub fn check_constraint(&self, constraint: &OutputConstraint) -> GeneratorResult<()> {
        self.decoder
            .check_constraint(constraint)
            .map_err(generation_error)
    }

    /// What replies are constrained to when a call does not say.
    pub(crate) fn default_constraint(&self) -> Option<&OutputConstraint> {
        self.user_overrides.constraint.as_ref()
    }

    /// How many tokens `text` is as a prompt to this model, counted the way
    /// generation counts it, beginning-of-sequence token included.
    pub fn count_tokens(&self, text: &str) -> GeneratorResult<usize> {
        let config = self.resolved_config(&GenerationOverrides::default());
        Ok(self.decoder.encode(text, config.as_ref())?.len())
    }

    /// The most tokens a reply can have with these overrides, or `None` when
    /// only the context size limits it.
    pub fn max_new_tokens(&self, overrides: &GenerationOverrides) -> Option<usize> {
        self.resolved_config(overrides).as_ref().max_new_tokens
    }

    fn resolved_config(&self, overrides: &GenerationOverrides) -> ResolvedGenerationConfig {
        resolve_generation_config(
            self.generation_config.inner.clone(),
            &self.user_overrides,
            overrides,
        )
    }

    pub fn generation_config(&self) -> &ResolvedGenerationConfig {
        &self.generation_config
    }

    /// Returns a reference to the underlying decoder generator.
    pub fn decoder(&self) -> &DecoderGenerator {
        &self.decoder
    }

    pub fn gpu_context(&self) -> Option<&Arc<WgpuContext>> {
        self.context.as_ref()
    }
}

/// A failed generation as an error: a constraint the grammar engine does not
/// take is the caller's, and anything else is generation's.
fn generation_error(e: anyhow::Error) -> GeneratorError {
    match e.downcast::<InvalidConstraint>() {
        Ok(invalid) => GeneratorError::InvalidConfig(invalid.to_string()),
        Err(e) => GeneratorError::GenerationFailed(e),
    }
}

#[allow(
    dead_code,
    reason = "not referenced yet; kept until the path that needs it lands"
)]
/// Generates text with default settings.
pub async fn generate(model: &str, prompt: &str) -> GeneratorResult<String> {
    Generator::new(model).await?.generate(prompt).await
}

#[expect(
    dead_code,
    reason = "not referenced yet; kept until the path that needs it lands"
)]
/// Generates text with custom configuration.
pub async fn generate_with_config(
    model: &str,
    prompt: &str,
    config: GenerationOverrides,
) -> GeneratorResult<String> {
    Generator::builder(model)
        .generation_config(config)
        .build()
        .await?
        .generate(prompt)
        .await
}

/// Where registry model `name` runs when it may fall back to fit in free
/// VRAM, or `None` when that cannot be told: not a registry model, or free
/// VRAM unknown.
fn fit_registry_model(
    name: &str,
    cache_dir: &std::path::Path,
    load_config: ModelLoadConfig,
    free_memory: Option<u64>,
) -> Option<crate::context::FitPlan> {
    let (model, named) = ModelType::parse_name(name)?;
    let mut config = load_config;
    if named != WeightsBuild::Auto {
        config.build = named;
    }
    let dir = model.cache_dir(cache_dir);
    let build = model.resolve_build(&dir, load_build(&config));
    let free = free_memory.or_else(crate::context::free_vram_bytes)?;
    let bytes = |b: WeightsBuild| {
        if model.has_build(&dir, b) {
            crate::context::weight_bytes(&dir, b == WeightsBuild::Gguf)
        } else {
            model.build_download_bytes(b)
        }
    };
    Some(crate::context::fit_to_memory(
        model,
        build,
        named != WeightsBuild::Auto,
        free,
        bytes,
    ))
}

/// Load the decoder in a model folder, its architecture read from its
/// `config.json`: Llama, Qwen2, Qwen 3.5, Mistral, Phi-3 or GPT-2. A folder that is not
/// a registry model uses its own Jinja chat template.
pub async fn load_decoder(
    path: &std::path::Path,
    device: Device,
    load_config: Option<ModelLoadConfig>,
) -> GeneratorResult<Arc<dyn DecoderLanguageModel + Send + Sync>> {
    let name = folder_name(path);
    if !path.exists() {
        return Err(GeneratorError::InvalidConfig(format!(
            "model path not found: {}",
            path.display()
        )));
    }
    let family = DecoderFamily::of_folder(path)
        .map_err(|reason| GeneratorError::InvalidModel(name.clone(), reason))?;
    let context = if device == Device::Wgpu {
        Some(
            WgpuContext::new()
                .await
                .map_err(|_| GeneratorError::GpuUnavailable)?,
        )
    } else {
        None
    };
    family
        .load(path, device, context, load_config.unwrap_or_default())
        .map_err(|e| GeneratorError::LoadFailed {
            model: name,
            source: e,
        })
}

/// Whether a folder holds a decoder Kjarni loads, by its `config.json`: the
/// check a Hub download makes before fetching the weights.
pub fn decoder_folder_check(dir: &std::path::Path) -> Result<(), String> {
    DecoderFamily::of_folder(dir).map(|_| ())
}

/// The decoder architectures a model folder can hold, by its `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecoderFamily {
    Llama,
    Qwen2,
    Qwen3_5,
    Mistral,
    Phi3,
    Gpt2,
}

impl DecoderFamily {
    /// The family named by `config.json`: its `architectures`, or failing
    /// that its `model_type`. A file path, such as a `.gguf`, is read next
    /// to the `config.json` in its folder.
    pub(crate) fn of_folder(path: &std::path::Path) -> Result<Self, String> {
        let dir = if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let file = dir.join("config.json");
        let text = std::fs::read_to_string(&file)
            .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
        let config: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("cannot parse {}: {e}", file.display()))?;
        let architecture = config["architectures"]
            .get(0)
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let model_type = config["model_type"].as_str().unwrap_or("");
        match (architecture, model_type) {
            ("LlamaForCausalLM", _) | ("", "llama") => Ok(Self::Llama),
            ("Qwen2ForCausalLM", _) | ("", "qwen2") => Ok(Self::Qwen2),
            (
                "Qwen3_5ForConditionalGeneration"
                | "Qwen3_5ForCausalLM"
                | "Qwen3_5MoeForConditionalGeneration"
                | "Qwen3_5MoeForCausalLM",
                _,
            )
            | ("", "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text") => {
                Ok(Self::Qwen3_5)
            }
            ("MistralForCausalLM", _) | ("", "mistral") => Ok(Self::Mistral),
            ("Phi3ForCausalLM", _) | ("", "phi3") => Ok(Self::Phi3),
            ("GPT2LMHeadModel", _) | ("", "gpt2") => Ok(Self::Gpt2),
            _ => Err(format!(
                "it is a {} model; text generation supports LlamaForCausalLM, \
                 Qwen2ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM, \
                 Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeForCausalLM, \
                 MistralForCausalLM, Phi3ForCausalLM and GPT2LMHeadModel",
                if architecture.is_empty() {
                    model_type
                } else {
                    architecture
                }
            )),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Llama => "Llama",
            Self::Qwen2 => "Qwen2",
            Self::Qwen3_5 => "Qwen 3.5",
            Self::Mistral => "Mistral",
            Self::Phi3 => "Phi-3",
            Self::Gpt2 => "GPT-2",
        }
    }

    pub(crate) fn load(
        self,
        path: &std::path::Path,
        device: Device,
        context: Option<Arc<WgpuContext>>,
        load_config: ModelLoadConfig,
    ) -> anyhow::Result<Arc<dyn DecoderLanguageModel + Send + Sync>> {
        use kjarni_models::models::{
            gpt2::Gpt2Model, llama::LlamaModel, mistral::MistralModel, phi::PhiModel,
            qwen::QwenModel, qwen3_5::Qwen3_5Model,
        };
        let cfg = Some(load_config);
        Ok(match self {
            Self::Llama => Arc::new(LlamaModel::from_pretrained(
                path, device, context, cfg, None,
            )?),
            Self::Qwen2 => Arc::new(QwenModel::from_pretrained(
                path, device, context, cfg, None,
            )?),
            Self::Qwen3_5 => Arc::new(Qwen3_5Model::from_pretrained(
                path, device, context, cfg, None,
            )?),
            Self::Mistral => Arc::new(MistralModel::from_pretrained(
                path, device, context, cfg, None,
            )?),
            Self::Phi3 => Arc::new(PhiModel::from_pretrained(path, device, context, cfg, None)?),
            Self::Gpt2 => Arc::new(Gpt2Model::from_pretrained(
                path,
                ModelType::Gpt2,
                device,
                context,
                cfg,
            )?),
        })
    }
}

pub(crate) use crate::common::folder_name;

#[cfg(test)]
mod family_tests {
    use super::*;

    fn folder(config: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        dir
    }

    #[test]
    fn the_architecture_names_the_family() {
        for (arch, family) in [
            ("LlamaForCausalLM", DecoderFamily::Llama),
            ("Qwen2ForCausalLM", DecoderFamily::Qwen2),
            ("Qwen3_5ForConditionalGeneration", DecoderFamily::Qwen3_5),
            ("Qwen3_5ForCausalLM", DecoderFamily::Qwen3_5),
            ("Qwen3_5MoeForConditionalGeneration", DecoderFamily::Qwen3_5),
            ("Qwen3_5MoeForCausalLM", DecoderFamily::Qwen3_5),
            ("MistralForCausalLM", DecoderFamily::Mistral),
            ("Phi3ForCausalLM", DecoderFamily::Phi3),
            ("GPT2LMHeadModel", DecoderFamily::Gpt2),
        ] {
            // The architecture wins over a model_type that says otherwise.
            let dir = folder(&format!(
                r#"{{"architectures": ["{arch}"], "model_type": "bert"}}"#
            ));
            assert_eq!(DecoderFamily::of_folder(dir.path()), Ok(family), "{arch}");
        }
    }

    #[test]
    fn without_architectures_the_model_type_names_the_family() {
        for (mt, family) in [
            ("llama", DecoderFamily::Llama),
            ("qwen2", DecoderFamily::Qwen2),
            ("qwen3_5", DecoderFamily::Qwen3_5),
            ("qwen3_5_text", DecoderFamily::Qwen3_5),
            ("qwen3_5_moe", DecoderFamily::Qwen3_5),
            ("qwen3_5_moe_text", DecoderFamily::Qwen3_5),
            ("mistral", DecoderFamily::Mistral),
            ("phi3", DecoderFamily::Phi3),
            ("gpt2", DecoderFamily::Gpt2),
        ] {
            let dir = folder(&format!(r#"{{"model_type": "{mt}"}}"#));
            assert_eq!(DecoderFamily::of_folder(dir.path()), Ok(family), "{mt}");
        }
    }

    #[test]
    fn a_file_in_the_folder_is_read_by_its_folder() {
        let dir = folder(r#"{"architectures": ["Qwen2ForCausalLM"]}"#);
        let gguf = dir.path().join("model.gguf");
        std::fs::write(&gguf, b"").unwrap();
        assert_eq!(DecoderFamily::of_folder(&gguf), Ok(DecoderFamily::Qwen2));
    }

    #[test]
    fn other_models_are_named_in_the_error() {
        let dir = folder(r#"{"architectures": ["XLMRobertaForTokenClassification"]}"#);
        let err = DecoderFamily::of_folder(dir.path()).unwrap_err();
        assert!(
            err.starts_with("it is a XLMRobertaForTokenClassification model;"),
            "{err}"
        );

        let dir = folder(r#"{"model_type": "t5"}"#);
        let err = DecoderFamily::of_folder(dir.path()).unwrap_err();
        assert!(err.starts_with("it is a t5 model;"), "{err}");
    }

    #[test]
    fn a_missing_or_broken_config_is_an_error() {
        let empty = tempfile::tempdir().unwrap();
        let err = DecoderFamily::of_folder(empty.path()).unwrap_err();
        assert!(
            err.starts_with("cannot read") && err.contains("config.json"),
            "{err}"
        );

        let dir = folder("{not json");
        let err = DecoderFamily::of_folder(dir.path()).unwrap_err();
        assert!(err.starts_with("cannot parse"), "{err}");
    }

    #[test]
    fn a_folder_model_is_called_by_its_folder_name() {
        assert_eq!(
            folder_name(std::path::Path::new("/models/my-finetune")),
            "my-finetune"
        );
        assert_eq!(
            folder_name(std::path::Path::new("/models/my-finetune/")),
            "my-finetune"
        );
    }
}
