//! Chat FFI bindings for decoder model inference.

use crate::callback::{KjarniCancelToken, is_cancelled};
use crate::error::set_last_error;
use crate::{KjarniDevice, KjarniErrorCode, get_runtime};
use futures::StreamExt;
use kjarni::chat::Chat;
use kjarni::chat::types::{ChatError, ChatMode};
use kjarni::generation::{GenerationOverrides, OutputConstraint};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

/// Configuration for creating a Chat instance.
#[repr(C)]
pub struct KjarniChatConfig {
    /// Device to use (0 = CPU, 1 = GPU)
    pub device: KjarniDevice,
    /// Cache directory (NULL = default)
    pub cache_dir: *const c_char,
    /// Model name (required) - e.g. "llama3.2-1b-instruct"
    pub model_name: *const c_char,
    /// A folder with a Hugging Face decoder model (config.json, safetensors
    /// weights, tokenizer files and a chat template). When set, model_name may
    /// be NULL and the model's own chat template formats the conversation.
    pub model_path: *const c_char,
    /// System prompt (NULL = use model default)
    pub system_prompt: *const c_char,
    /// Chat mode: 0 = default, 1 = creative, 2 = reasoning
    pub mode: i32,
    /// Suppress output
    pub quiet: i32,
    /// Non-zero loads the model's 4-bit GGUF weights (Q4_K_M) where the
    /// registry has them, instead of the full-precision ones: a fraction of the
    /// memory, and several times faster to generate on a CPU, since decoding
    /// reads every weight once per token.
    pub quantized: i32,
    /// With the GPU, non-zero keeps a mixture of experts' routed experts in
    /// RAM and runs them on the CPU, with everything else on the GPU. The
    /// experts are most of such a model, so it fits a far smaller card.
    pub cpu_moe: i32,
    /// With the GPU, keeps the routed experts of the first N layers in RAM and
    /// the rest on the GPU, for a mixture of experts that almost fits.
    /// 0 = none. Ignored when cpu_moe is set.
    pub n_cpu_moe: i32,
    /// With the GPU, non-zero keeps the token embedding table in RAM and looks
    /// each token up on the CPU. Qwen 3.5 models for now.
    pub cpu_embeddings: i32,
}

/// Generation parameters. Use -1 sentinel values to keep model defaults.
#[repr(C)]
pub struct KjarniGenerationConfig {
    /// Sampling temperature. -1.0 = use default.
    pub temperature: f32,
    /// Top-k sampling. -1 = use default.
    pub top_k: i32,
    /// Top-p (nucleus) sampling. -1.0 = use default.
    pub top_p: f32,
    /// Min-p sampling threshold. -1.0 = use default.
    pub min_p: f32,
    /// Repetition penalty. -1.0 = use default.
    pub repetition_penalty: f32,
    /// Max new tokens to generate. -1 = use default.
    pub max_new_tokens: i32,
    /// Sampling mode. -1 = default, 0 = greedy, 1 = sample.
    pub do_sample: i32,
    /// Seeds the sampler, so the same seed, prompt, model and device give the
    /// same tokens. -1 (any negative value) = a fresh seed each generation.
    pub seed: i64,
    /// What the reply is held to: 0 = nothing, 1 = any JSON object, 2 = JSON
    /// valid under the JSON Schema in output_spec, 3 = the grammar in
    /// output_spec, in llguidance's Lark dialect. Tokens that cannot continue
    /// it are never chosen. A model that reasons in a `<think>` block first
    /// does so freely, and the reply is held from where the block closes; a
    /// grammar applies from the start and says itself what may come first.
    /// The reply can still end early at max_new_tokens.
    pub output_format: i32,
    /// The JSON Schema or the grammar for output_format 2 and 3, as UTF-8. Read
    /// during the call only. An invalid one gives KJARNI_ERROR_CODE_INVALID_CONFIG
    /// with the reason in kjarni_last_error_message, before anything is
    /// generated.
    pub output_spec: *const c_char,
}

/// Token callback for streaming. Return false to stop generation.
pub type KjarniStreamCallbackFn =
    Option<extern "C" fn(text: *const c_char, user_data: *mut c_void) -> bool>;

/// Get default chat configuration.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_chat_config_default() -> KjarniChatConfig {
    KjarniChatConfig {
        device: KjarniDevice::Cpu,
        cache_dir: ptr::null(),
        model_name: ptr::null(),
        model_path: ptr::null(),
        system_prompt: ptr::null(),
        mode: 0,
        quiet: 0,
        quantized: 0,
        cpu_moe: 0,
        n_cpu_moe: 0,
        cpu_embeddings: 0,
    }
}

/// The load settings `config` asks for: the GGUF weights, and which parts
/// stay on the CPU when the rest is on the GPU. `None` when it asks for none.
fn load_settings(config: &KjarniChatConfig) -> Option<kjarni::common::LoadConfigBuilder> {
    let n_cpu_moe = usize::try_from(config.n_cpu_moe).unwrap_or(0);
    let any = config.quantized != 0
        || config.cpu_moe != 0
        || n_cpu_moe != 0
        || config.cpu_embeddings != 0;
    any.then(|| {
        kjarni::common::LoadConfigBuilder::new()
            .prefer_gguf(config.quantized != 0)
            .cpu_moe(config.cpu_moe != 0)
            .n_cpu_moe(if config.cpu_moe != 0 { 0 } else { n_cpu_moe })
            .offload_embeddings(config.cpu_embeddings != 0)
    })
}

/// Get default generation configuration (all sentinels = use model defaults).
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_generation_config_default() -> KjarniGenerationConfig {
    KjarniGenerationConfig {
        temperature: -1.0,
        top_k: -1,
        top_p: -1.0,
        min_p: -1.0,
        repetition_penalty: -1.0,
        max_new_tokens: -1,
        do_sample: -1,
        seed: -1,
        output_format: 0,
        output_spec: ptr::null(),
    }
}

/// The output constraint `config` asks for.
///
/// # Safety
/// `config.output_spec` must be null or a valid NUL-terminated string.
unsafe fn output_constraint(
    config: &KjarniGenerationConfig,
) -> Result<Option<OutputConstraint>, KjarniErrorCode> {
    let invalid = |reason: String| {
        set_last_error(reason);
        KjarniErrorCode::InvalidConfig
    };
    let spec = || {
        if config.output_spec.is_null() {
            return Err(invalid(format!(
                "output_format {} needs output_spec",
                config.output_format
            )));
        }
        unsafe { CStr::from_ptr(config.output_spec) }
            .to_str()
            .map_err(|_| KjarniErrorCode::InvalidUtf8)
    };
    match config.output_format {
        0 => Ok(None),
        1 => Ok(Some(OutputConstraint::JsonObject)),
        2 => {
            let schema: serde_json::Value = serde_json::from_str(spec()?)
                .map_err(|e| invalid(format!("output_spec is not JSON: {e}")))?;
            Ok(Some(OutputConstraint::JsonSchema(schema)))
        }
        3 => Ok(Some(OutputConstraint::Lark(spec()?.to_string()))),
        other => Err(invalid(format!(
            "output_format must be 0 to 3, not {other}"
        ))),
    }
}

/// Convert FFI generation config to Rust GenerationOverrides.
///
/// # Safety
/// `config.output_spec` must be null or a valid NUL-terminated string.
unsafe fn to_overrides(
    config: &KjarniGenerationConfig,
) -> Result<GenerationOverrides, KjarniErrorCode> {
    Ok(GenerationOverrides {
        temperature: if config.temperature >= 0.0 {
            Some(config.temperature)
        } else {
            None
        },
        top_k: if config.top_k >= 0 {
            Some(config.top_k as usize)
        } else {
            None
        },
        top_p: if config.top_p >= 0.0 {
            Some(config.top_p)
        } else {
            None
        },
        min_p: if config.min_p >= 0.0 {
            Some(config.min_p)
        } else {
            None
        },
        repetition_penalty: if config.repetition_penalty >= 0.0 {
            Some(config.repetition_penalty)
        } else {
            None
        },
        max_new_tokens: if config.max_new_tokens >= 0 {
            Some(config.max_new_tokens as usize)
        } else {
            None
        },
        do_sample: match config.do_sample {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
        seed: u64::try_from(config.seed).ok(),
        constraint: unsafe { output_constraint(config)? },
        ..Default::default()
    })
}

/// The overrides `gen_config` asks for, none when it is null. Its output
/// constraint is checked here, so an invalid one is refused before a
/// conversation's history changes.
///
/// # Safety
/// `gen_config` must be null or valid, with `output_spec` null or a valid
/// NUL-terminated string.
unsafe fn read_overrides(
    chat: &Chat,
    gen_config: *const KjarniGenerationConfig,
) -> Result<GenerationOverrides, KjarniErrorCode> {
    if gen_config.is_null() {
        return Ok(GenerationOverrides::default());
    }
    let overrides = unsafe { to_overrides(&*gen_config)? };
    if let Some(constraint) = &overrides.constraint {
        chat.check_constraint(constraint).map_err(|e| {
            set_last_error(e.to_string());
            chat_error_to_code(&e)
        })?;
    }
    Ok(overrides)
}

/// Convert FFI mode int to ChatMode.
fn to_chat_mode(mode: i32) -> ChatMode {
    match mode {
        1 => ChatMode::Creative,
        2 => ChatMode::Reasoning,
        _ => ChatMode::Default,
    }
}

/// Map ChatError to KjarniErrorCode.
fn chat_error_to_code(e: &ChatError) -> KjarniErrorCode {
    match e {
        ChatError::UnknownModel(_) => KjarniErrorCode::ModelNotFound,
        ChatError::ModelNotDownloaded(_) => KjarniErrorCode::ModelNotFound,
        ChatError::GpuUnavailable => KjarniErrorCode::GpuUnavailable,
        ChatError::InvalidConfig(_) => KjarniErrorCode::InvalidConfig,
        ChatError::NoChatTemplate(_) => KjarniErrorCode::InvalidConfig,
        ChatError::IncompatibleModel { .. } => KjarniErrorCode::InvalidConfig,
        ChatError::InvalidModel(_, _) => KjarniErrorCode::InvalidConfig,
        ChatError::DownloadFailed { .. } => KjarniErrorCode::LoadFailed,
        ChatError::LoadFailed { .. } => KjarniErrorCode::LoadFailed,
        ChatError::GenerationFailed(_) => KjarniErrorCode::InferenceFailed,
    }
}

// ---------------------------------------------------------------------------
// Opaque handles
// ---------------------------------------------------------------------------

/// Opaque handle to a Chat instance.
pub struct KjarniChat {
    inner: Chat,
}

/// Opaque handle to a stateful ChatConversation.
///
/// Owns the history and holds a raw pointer back to the parent Chat.
/// The parent Chat must outlive this handle.
pub struct KjarniChatConversation {
    chat: *const KjarniChat,
    history: kjarni::chat::types::History,
}

// ---------------------------------------------------------------------------
// Chat lifecycle
// ---------------------------------------------------------------------------

/// Create a new Chat instance.
///
/// # Safety
/// - `config` must be valid or NULL (uses defaults)
/// - `out` must be a valid pointer
/// - The returned handle must be freed with `kjarni_chat_free`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_new(
    config: *const KjarniChatConfig,
    out: *mut *mut KjarniChat,
) -> KjarniErrorCode {
    unsafe { kjarni_chat_new_with_draft(config, std::ptr::null(), 0, out) }
}

/// Creates a chat handle with speculative decoding enabled.
///
/// A draft model proposes `draft_tokens` tokens per round and this model verifies
/// them in a single pass. Decode is bandwidth bound, so reading the target's
/// weights once for several tokens rather than once per token is the whole
/// saving: measured on Qwen2.5, 0.5B drafting for 1.5B runs 3.5x faster at eight
/// proposed tokens. The draft must share the target's vocabulary, which in
/// practice means a smaller model of the same family.
///
/// A separate entry point rather than two more fields on `KjarniChatConfig`:
/// that struct is returned by value from `kjarni_chat_config_default` and passed
/// back by pointer, so growing it would make every already-compiled caller hand
/// over a shorter allocation than this library reads. Adding a function cannot
/// break a binary that never calls it.
///
/// Pass NULL for `draft_model_name` to get exactly `kjarni_chat_new`.
///
/// # Safety
/// `config` must be null or a valid `KjarniChatConfig`. `draft_model_name` must
/// be null or a valid NUL-terminated string. `out` must be a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_new_with_draft(
    config: *const KjarniChatConfig,
    draft_model_name: *const c_char,
    draft_tokens: usize,
    out: *mut *mut KjarniChat,
) -> KjarniErrorCode {
    unsafe { new_chat(config, draft_model_name, draft_tokens, None, out) }
}

/// `kjarni_chat_new`, allowed to fall back when the model would not fit on
/// the GPU: its GGUF on the GPU, and if that would not fit either, the CPU.
/// Decided before loading, from `free_memory` bytes of free VRAM, or with 0
/// from what `nvidia-smi` reports; when neither is known the model loads as
/// asked. A build named in the model name (`-full`, `-gguf`) is kept and only
/// the device changes. `kjarni_chat_weights_name`, `kjarni_chat_on_gpu` and
/// `kjarni_chat_fallback_reason` say what was chosen and why.
///
/// # Safety
/// As `kjarni_chat_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_new_fitted(
    config: *const KjarniChatConfig,
    free_memory: u64,
    out: *mut *mut KjarniChat,
) -> KjarniErrorCode {
    unsafe { new_chat(config, std::ptr::null(), 0, Some(free_memory), out) }
}

/// Why the chat runs other weights or another device than asked for, when it
/// was made with `kjarni_chat_new_fitted` and fell back; empty otherwise.
/// Sized and copied as `kjarni_chat_model_name`.
///
/// # Safety
/// `chat` must be null or a valid handle; `buf` null or `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_fallback_reason(
    chat: *const KjarniChat,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::panic::guard("kjarni_chat_fallback_reason", 0, || unsafe {
        match chat.as_ref() {
            Some(chat) => copy_text(
                chat.inner.weights().fallback.as_deref().unwrap_or(""),
                buf,
                buf_len,
            ),
            None => 0,
        }
    })
}

/// Makes a chat; `fit` is `Some(free VRAM, 0 to measure)` to allow falling back.
unsafe fn new_chat(
    config: *const KjarniChatConfig,
    draft_model_name: *const c_char,
    draft_tokens: usize,
    fit: Option<u64>,
    out: *mut *mut KjarniChat,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_new_with_draft",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let default_config = kjarni_chat_config_default();
                let config = if config.is_null() {
                    &default_config
                } else {
                    &*config
                };

                let model_path = if config.model_path.is_null() {
                    None
                } else {
                    match CStr::from_ptr(config.model_path).to_str() {
                        Ok(s) => Some(s),
                        Err(_) => return KjarniErrorCode::InvalidUtf8,
                    }
                };

                // A model name is required unless a folder is given.
                let model_name = if config.model_name.is_null() {
                    if model_path.is_none() {
                        set_last_error("model_name or model_path is required".to_string());
                        return KjarniErrorCode::InvalidConfig;
                    }
                    "custom"
                } else {
                    match CStr::from_ptr(config.model_name).to_str() {
                        Ok(s) => s,
                        Err(_) => return KjarniErrorCode::InvalidUtf8,
                    }
                };

                let draft_name = if draft_model_name.is_null() {
                    None
                } else {
                    match CStr::from_ptr(draft_model_name).to_str() {
                        Ok(s) => Some(s),
                        Err(_) => return KjarniErrorCode::InvalidUtf8,
                    }
                };

                let result = get_runtime().block_on(async {
                    let mut builder = Chat::builder(model_name);
                    if let Some(path) = model_path {
                        builder = builder.model_path(path);
                    }

                    if let Some(d) = draft_name {
                        builder =
                            builder.draft(d, if draft_tokens == 0 { 4 } else { draft_tokens });
                    }

                    // Device
                    match config.device {
                        KjarniDevice::Gpu => builder = builder.gpu(),
                        KjarniDevice::Cpu => builder = builder.cpu(),
                    }

                    // Cache dir
                    if !config.cache_dir.is_null() {
                        match CStr::from_ptr(config.cache_dir).to_str() {
                            Ok(s) => builder = builder.cache_dir(s),
                            Err(_) => return Err(KjarniErrorCode::InvalidUtf8),
                        }
                    }

                    // System prompt
                    if !config.system_prompt.is_null() {
                        match CStr::from_ptr(config.system_prompt).to_str() {
                            Ok(s) => builder = builder.system(s),
                            Err(_) => return Err(KjarniErrorCode::InvalidUtf8),
                        }
                    }

                    // Mode
                    builder = builder.mode(to_chat_mode(config.mode));

                    // Quiet
                    if config.quiet != 0 {
                        builder = builder.quiet();
                    }

                    if let Some(settings) = load_settings(config) {
                        builder = builder.with_load_config(|_| settings);
                    }

                    if let Some(free) = fit {
                        builder = builder.fallback(true);
                        if free > 0 {
                            builder = builder.free_memory(free);
                        }
                    }

                    builder.build().await.map_err(|e| {
                        set_last_error(e.to_string());
                        chat_error_to_code(&e)
                    })
                });

                match result {
                    Ok(chat) => {
                        let handle = Box::new(KjarniChat { inner: chat });
                        *out = Box::into_raw(handle);
                        KjarniErrorCode::Ok
                    }
                    Err(e) => e,
                }
            }
        },
    )
}

/// Free a Chat instance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_free(chat: *mut KjarniChat) {
    crate::panic::guard("kjarni_chat_free", (), || unsafe {
        if !chat.is_null() {
            let _ = Box::from_raw(chat);
        }
    })
}

// ---------------------------------------------------------------------------
// Chat: send (blocking)
// ---------------------------------------------------------------------------

/// Send a message and get the full response.
///
/// # Safety
/// - `chat` must be a valid handle from `kjarni_chat_new`
/// - `message` must be a valid UTF-8 C string
/// - `gen_config` may be NULL (uses defaults)
/// - `out` must be a valid pointer; caller must free result with `kjarni_string_free`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_send(
    chat: *mut KjarniChat,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_send",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || message.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let chat_ref = &(*chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                let result = get_runtime()
                    .block_on(async { chat_ref.send_with_config(message, &overrides).await });

                match result {
                    Ok(response) => match CString::new(response) {
                        Ok(cstr) => {
                            *out = cstr.into_raw();
                            KjarniErrorCode::Ok
                        }
                        Err(_) => {
                            set_last_error("Response contained null byte".to_string());
                            KjarniErrorCode::InferenceFailed
                        }
                    },
                    Err(e) => {
                        set_last_error(e.to_string());
                        *out = ptr::null_mut();
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Chat: stream (callback per token)
// ---------------------------------------------------------------------------

/// Stream a response token by token via callback.
///
/// The callback receives each token's text as a C string. Return `false`
/// from the callback to stop generation early.
///
/// # Safety
/// - `chat` must be a valid handle
/// - `message` must be valid UTF-8
/// - `callback` must be a valid function pointer
/// - `cancel_token` may be NULL
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_stream(
    chat: *mut KjarniChat,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    callback: KjarniStreamCallbackFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_stream",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || message.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let cb = match callback {
                    Some(cb) => cb,
                    None => return KjarniErrorCode::NullPointer,
                };

                let chat_ref = &(*chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                let result = get_runtime().block_on(async {
                    let mut stream = chat_ref.stream_with_config(message, overrides).await?;

                    while let Some(token_result) = stream.next().await {
                        // Check cancellation
                        if is_cancelled(cancel_token) {
                            break;
                        }

                        match token_result {
                            Ok(text) => {
                                if let Ok(cstr) = CString::new(text) {
                                    let should_continue = cb(cstr.as_ptr(), user_data);
                                    if !should_continue {
                                        break;
                                    }
                                }
                                // Skip tokens with null bytes (shouldn't happen, but be safe)
                            }
                            Err(e) => {
                                return Err(e);
                            }
                        }
                    }

                    Ok(())
                });

                match result {
                    Ok(()) => KjarniErrorCode::Ok,
                    Err(e) => {
                        set_last_error(e.to_string());
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}
/// Send a message with explicit history. Does not modify the history
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_send_with_history(
    chat: *mut KjarniChat,
    roles: *const i32,
    contents: *const *const c_char,
    history_len: usize,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_send_with_history",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || message.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                if history_len > 0 && (roles.is_null() || contents.is_null()) {
                    return KjarniErrorCode::NullPointer;
                }

                let chat_ref = &(*chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                // Build History from arrays
                let mut history = kjarni::chat::types::History::new();
                for i in 0..history_len {
                    let role = *roles.add(i);
                    let content_ptr = *contents.add(i);
                    if content_ptr.is_null() {
                        return KjarniErrorCode::NullPointer;
                    }
                    let content = match CStr::from_ptr(content_ptr).to_str() {
                        Ok(s) => s,
                        Err(_) => return KjarniErrorCode::InvalidUtf8,
                    };

                    match role {
                        0 => {
                            // System - rebuild history with system prompt
                            history = kjarni::chat::types::History::with_system(content);
                        }
                        1 => history.push_user(content),
                        2 => history.push_assistant(content),
                        _ => {
                            set_last_error(format!("Invalid role: {}", role));
                            return KjarniErrorCode::InvalidConfig;
                        }
                    }
                }

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                let result = get_runtime().block_on(async {
                    if gen_config.is_null() {
                        chat_ref.send_with_history(&history, message).await
                    } else {
                        let mut conversation = chat_ref.history_to_conversation(&history);
                        conversation.push_user(message);
                        let prompt = chat_ref.format_prompt(&conversation);
                        chat_ref.generate(&prompt, &overrides).await
                    }
                });

                match result {
                    Ok(response) => match CString::new(response) {
                        Ok(cstr) => {
                            *out = cstr.into_raw();
                            KjarniErrorCode::Ok
                        }
                        Err(_) => {
                            set_last_error("Response contained null byte".to_string());
                            KjarniErrorCode::InferenceFailed
                        }
                    },
                    Err(e) => {
                        set_last_error(e.to_string());
                        *out = ptr::null_mut();
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

/// Stream a response with explicit history. Does not modify the history.
///
/// The counterpart to `kjarni_chat_send_with_history`. `IChatClient` and other
/// stateless APIs hand back the whole transcript on every call, so streaming has
/// to accept a history the same way sending does; without this, a streaming
/// caller could only ever produce single-turn replies.
///
/// Roles follow the same encoding as `kjarni_chat_send_with_history`:
/// 0 = system, 1 = user, 2 = assistant.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_stream_with_history(
    chat: *mut KjarniChat,
    roles: *const i32,
    contents: *const *const c_char,
    history_len: usize,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    callback: KjarniStreamCallbackFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_stream_with_history",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || message.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                if history_len > 0 && (roles.is_null() || contents.is_null()) {
                    return KjarniErrorCode::NullPointer;
                }

                let cb = match callback {
                    Some(cb) => cb,
                    None => return KjarniErrorCode::NullPointer,
                };

                let chat_ref = &(*chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                let mut history = kjarni::chat::types::History::new();
                for i in 0..history_len {
                    let role = *roles.add(i);
                    let content_ptr = *contents.add(i);
                    if content_ptr.is_null() {
                        return KjarniErrorCode::NullPointer;
                    }
                    let content = match CStr::from_ptr(content_ptr).to_str() {
                        Ok(s) => s,
                        Err(_) => return KjarniErrorCode::InvalidUtf8,
                    };

                    match role {
                        0 => {
                            // System - rebuild history with system prompt
                            history = kjarni::chat::types::History::with_system(content);
                        }
                        1 => history.push_user(content),
                        2 => history.push_assistant(content),
                        _ => {
                            set_last_error(format!("Invalid role: {}", role));
                            return KjarniErrorCode::InvalidConfig;
                        }
                    }
                }

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                let result = get_runtime().block_on(async {
                    let stream_result = if gen_config.is_null() {
                        chat_ref.stream_with_history(&history, message).await
                    } else {
                        let mut conversation = chat_ref.history_to_conversation(&history);
                        conversation.push_user(message);
                        let prompt = chat_ref.format_prompt(&conversation);
                        chat_ref.generate_stream(prompt, overrides).await
                    };

                    let mut stream = stream_result?;

                    while let Some(token_result) = stream.next().await {
                        if is_cancelled(cancel_token) {
                            break;
                        }

                        match token_result {
                            Ok(text) => {
                                if let Ok(cstr) = CString::new(text) {
                                    let should_continue = cb(cstr.as_ptr(), user_data);
                                    if !should_continue {
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                return Err(e);
                            }
                        }
                    }

                    Ok(())
                });

                match result {
                    Ok(()) => KjarniErrorCode::Ok,
                    Err(e) => {
                        set_last_error(e.to_string());
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

/// Create a new stateful conversation from a Chat instance
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_new(
    chat: *mut KjarniChat,
    out: *mut *mut KjarniChatConversation,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_conversation_new",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let chat_ref = &(*chat).inner;

                let history = if let Some(system) = chat_ref.system_prompt() {
                    kjarni::chat::types::History::with_system(system)
                } else {
                    kjarni::chat::types::History::new()
                };

                let handle = Box::new(KjarniChatConversation {
                    chat: chat as *const KjarniChat,
                    history,
                });

                *out = Box::into_raw(handle);
                KjarniErrorCode::Ok
            }
        },
    )
}

/// Free a ChatConversation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_free(convo: *mut KjarniChatConversation) {
    crate::panic::guard("kjarni_chat_conversation_free", (), || unsafe {
        if !convo.is_null() {
            let _ = Box::from_raw(convo);
        }
    })
}
/// Send a message in a conversation and get the response
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_send(
    convo: *mut KjarniChatConversation,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    out: *mut *mut c_char,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_conversation_send",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if convo.is_null() || message.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let convo_ref = &mut *convo;

                // Get parent Chat reference
                if convo_ref.chat.is_null() {
                    set_last_error("Parent chat has been freed".to_string());
                    return KjarniErrorCode::NullPointer;
                }
                let chat_ref = &(*convo_ref.chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                // Add user message to history
                convo_ref.history.push_user(message);

                // Build prompt from full history
                let conversation = chat_ref.history_to_conversation(&convo_ref.history);
                let prompt = chat_ref.format_prompt(&conversation);

                let result =
                    get_runtime().block_on(async { chat_ref.generate(&prompt, &overrides).await });

                match result {
                    Ok(response) => {
                        // Add assistant response to history
                        convo_ref.history.push_assistant(&response);

                        match CString::new(response) {
                            Ok(cstr) => {
                                *out = cstr.into_raw();
                                KjarniErrorCode::Ok
                            }
                            Err(_) => {
                                set_last_error("Response contained null byte".to_string());
                                KjarniErrorCode::InferenceFailed
                            }
                        }
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        *out = ptr::null_mut();
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

// ---------------------------------------------------------------------------
// ChatConversation: stream (callback per token)
// ---------------------------------------------------------------------------

/// Stream a response in a conversation.
///
/// The user message is added to history before streaming.
/// After streaming completes, the full response is added to history.
///
/// # Safety
/// - Same requirements as `kjarni_chat_stream`
/// - Parent Chat must still be alive
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_stream(
    convo: *mut KjarniChatConversation,
    message: *const c_char,
    gen_config: *const KjarniGenerationConfig,
    callback: KjarniStreamCallbackFn,
    user_data: *mut c_void,
    cancel_token: *const KjarniCancelToken,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_conversation_stream",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if convo.is_null() || message.is_null() {
                    return KjarniErrorCode::NullPointer;
                }

                let cb = match callback {
                    Some(cb) => cb,
                    None => return KjarniErrorCode::NullPointer,
                };

                let convo_ref = &mut *convo;

                if convo_ref.chat.is_null() {
                    set_last_error("Parent chat has been freed".to_string());
                    return KjarniErrorCode::NullPointer;
                }
                let chat_ref = &(*convo_ref.chat).inner;

                let message = match CStr::from_ptr(message).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };

                let overrides = match read_overrides(chat_ref, gen_config) {
                    Ok(overrides) => overrides,
                    Err(code) => return code,
                };

                // Add user message
                convo_ref.history.push_user(message);

                // Build prompt
                let conversation = chat_ref.history_to_conversation(&convo_ref.history);
                let prompt = chat_ref.format_prompt(&conversation);

                let result = get_runtime().block_on(async {
                    let mut stream = chat_ref.generate_stream(prompt, overrides).await?;

                    let mut full_response = String::new();

                    while let Some(token_result) = stream.next().await {
                        if is_cancelled(cancel_token) {
                            break;
                        }

                        match token_result {
                            Ok(text) => {
                                full_response.push_str(&text);
                                if let Ok(cstr) = CString::new(text) {
                                    let should_continue = cb(cstr.as_ptr(), user_data);
                                    if !should_continue {
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                // Still save partial response to history
                                if !full_response.is_empty() {
                                    convo_ref.history.push_assistant(&full_response);
                                }
                                return Err(e);
                            }
                        }
                    }

                    Ok(full_response)
                });

                match result {
                    Ok(response) => {
                        // Add full response to history
                        if !response.is_empty() {
                            convo_ref.history.push_assistant(&response);
                        }
                        KjarniErrorCode::Ok
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

// ---------------------------------------------------------------------------
// ChatConversation: history management
// ---------------------------------------------------------------------------

/// Get the number of messages in the conversation history.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_len(
    convo: *const KjarniChatConversation,
) -> usize {
    crate::panic::guard("kjarni_chat_conversation_len", 0, || -> usize {
        unsafe {
            if convo.is_null() {
                return 0;
            }
            (*convo).history.len()
        }
    })
}

/// Clear the conversation history.
///
/// If `keep_system` is non-zero, the system prompt is preserved.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_conversation_clear(
    convo: *mut KjarniChatConversation,
    keep_system: i32,
) {
    crate::panic::guard("kjarni_chat_conversation_clear", (), || unsafe {
        if !convo.is_null() {
            (*convo).history.clear(keep_system != 0);
        }
    })
}

// ---------------------------------------------------------------------------
// Chat: info
// ---------------------------------------------------------------------------

/// Get the model name. Returns number of bytes written (excluding null).
///
/// If `buf` is NULL or `buf_len` is 0, returns the required buffer size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_model_name(
    chat: *const KjarniChat,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::panic::guard("kjarni_chat_model_name", 0, || -> usize {
        unsafe {
            if chat.is_null() {
                return 0;
            }

            let name = (*chat).inner.model_name();
            let name_bytes = name.as_bytes();

            if buf.is_null() || buf_len == 0 {
                return name_bytes.len();
            }

            let copy_len = std::cmp::min(name_bytes.len(), buf_len.saturating_sub(1));
            std::ptr::copy_nonoverlapping(name_bytes.as_ptr(), buf as *mut u8, copy_len);
            *buf.add(copy_len) = 0; // null terminate

            copy_len
        }
    })
}

/// Copies `text` into `buf` as `kjarni_chat_model_name` does: the length it
/// needs when `buf` is null or `buf_len` 0, else the bytes written, cut to fit.
unsafe fn copy_text(text: &str, buf: *mut c_char, buf_len: usize) -> usize {
    let bytes = text.as_bytes();
    if buf.is_null() || buf_len == 0 {
        return bytes.len();
    }
    let len = bytes.len().min(buf_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, len);
        *buf.add(len) = 0;
    }
    len
}

/// The name that loads exactly the weights this chat runs, such as
/// `qwen3.5-4b-gguf` or `qwen3.5-4b-full`, or the folder or file name of a
/// model loaded by path. Sized and copied as `kjarni_chat_model_name`.
///
/// # Safety
/// `chat` must be null or a valid handle; `buf` null or `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_weights_name(
    chat: *const KjarniChat,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::panic::guard("kjarni_chat_weights_name", 0, || unsafe {
        match chat.as_ref() {
            Some(chat) => copy_text(&chat.inner.weights().name, buf, buf_len),
            None => 0,
        }
    })
}

/// The precision of the weights this chat runs, on disk: a GGUF's
/// quantisation, such as `Q4_K_M`, or the original weights' type, such as
/// `BF16`; empty when unknown. Sized and copied as `kjarni_chat_model_name`.
///
/// # Safety
/// `chat` must be null or a valid handle; `buf` null or `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_weights_precision(
    chat: *const KjarniChat,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::panic::guard("kjarni_chat_weights_precision", 0, || unsafe {
        match chat.as_ref() {
            Some(chat) => copy_text(&chat.inner.weights().precision, buf, buf_len),
            None => 0,
        }
    })
}

/// 1 when this chat runs a GGUF, 0 when it runs the original weights or
/// `chat` is null.
///
/// # Safety
/// `chat` must be null or a valid handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_weights_is_gguf(chat: *const KjarniChat) -> i32 {
    crate::panic::guard("kjarni_chat_weights_is_gguf", 0, || unsafe {
        chat.as_ref().map_or(0, |c| c.inner.weights().gguf as i32)
    })
}

/// 1 when this chat runs on the GPU, 0 on the CPU or when `chat` is null.
///
/// # Safety
/// `chat` must be null or a valid handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_on_gpu(chat: *const KjarniChat) -> i32 {
    crate::panic::guard("kjarni_chat_on_gpu", 0, || unsafe {
        chat.as_ref()
            .map_or(0, |c| c.inner.device().is_gpu() as i32)
    })
}

/// Get the context window size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_context_size(chat: *const KjarniChat) -> usize {
    crate::panic::guard("kjarni_chat_context_size", 0, || -> usize {
        unsafe {
            if chat.is_null() {
                return 0;
            }
            (*chat).inner.context_size()
        }
    })
}

/// How many tokens `text` takes for this model, as a prompt is encoded for
/// generation (with the model's start token, where it has one): for fitting
/// text into [`kjarni_chat_context_size`], such as a long transcript cut into
/// parts that fit.
///
/// # Safety
/// - `chat` must be a valid handle from `kjarni_chat_new`
/// - `text` must be a valid UTF-8 C string
/// - `out` must be a valid pointer
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_chat_count_tokens(
    chat: *const KjarniChat,
    text: *const c_char,
    out: *mut usize,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_chat_count_tokens",
        KjarniErrorCode::Panic,
        || -> KjarniErrorCode {
            unsafe {
                if chat.is_null() || text.is_null() || out.is_null() {
                    return KjarniErrorCode::NullPointer;
                }
                let text = match CStr::from_ptr(text).to_str() {
                    Ok(s) => s,
                    Err(_) => return KjarniErrorCode::InvalidUtf8,
                };
                match (*chat).inner.count_tokens(text) {
                    Ok(n) => {
                        *out = n;
                        KjarniErrorCode::Ok
                    }
                    Err(e) => {
                        set_last_error(e.to_string());
                        chat_error_to_code(&e)
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod quantized_tests {
    use super::*;
    use std::ffi::CString;

    fn last_error() -> String {
        unsafe {
            let p = crate::error::kjarni_last_error_message();
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn text(
        read: unsafe extern "C" fn(*const KjarniChat, *mut c_char, usize) -> usize,
        chat: *const KjarniChat,
    ) -> String {
        unsafe {
            let n = read(chat, ptr::null_mut(), 0);
            let mut buf = vec![0u8; n + 1];
            read(chat, buf.as_mut_ptr() as *mut c_char, buf.len());
            String::from_utf8_lossy(&buf[..n]).into_owned()
        }
    }

    /// A chat says which weights it runs and where; one allowed to fall back
    /// that is told the GPU has one byte free runs on the CPU and says why,
    /// without touching the GPU.
    #[test]
    #[ignore = "downloads qwen2.5-0.5b-instruct's GGUF"]
    fn a_chat_says_what_it_runs_and_falls_back_to_the_cpu() {
        let mut config = kjarni_chat_config_default();
        let name = CString::new("qwen2.5-0.5b-instruct-gguf").unwrap();
        config.model_name = name.as_ptr();
        config.quiet = 1;
        config.device = KjarniDevice::Gpu;
        let mut chat = ptr::null_mut();
        let code = unsafe { kjarni_chat_new_fitted(&config, 1, &mut chat) };
        assert_eq!(code, KjarniErrorCode::Ok, "{}", last_error());

        assert_eq!(
            text(kjarni_chat_weights_name, chat),
            "qwen2.5-0.5b-instruct-gguf"
        );
        assert_eq!(text(kjarni_chat_weights_precision, chat), "Q4_K_M");
        assert_eq!(unsafe { kjarni_chat_weights_is_gguf(chat) }, 1);
        assert_eq!(unsafe { kjarni_chat_on_gpu(chat) }, 0);
        let reason = text(kjarni_chat_fallback_reason, chat);
        assert!(
            reason.starts_with("qwen2.5-0.5b-instruct-gguf needs about")
                && reason.ends_with("running on the CPU, which is slower"),
            "{reason}"
        );
        unsafe { kjarni_chat_free(chat) };

        // Made the ordinary way, on the CPU: nothing to explain.
        config.device = KjarniDevice::Cpu;
        let mut chat = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_chat_new(&config, &mut chat) },
            KjarniErrorCode::Ok
        );
        assert_eq!(text(kjarni_chat_fallback_reason, chat), "");
        assert_eq!(unsafe { kjarni_chat_on_gpu(chat) }, 0);
        assert_eq!(
            text(kjarni_chat_weights_name, chat),
            "qwen2.5-0.5b-instruct-gguf"
        );
        unsafe { kjarni_chat_free(chat) };

        // `-full` loads the original weights, whatever else is on disk.
        let name = CString::new("qwen2.5-0.5b-instruct-full").unwrap();
        config.model_name = name.as_ptr();
        let mut chat = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_chat_new(&config, &mut chat) },
            KjarniErrorCode::Ok
        );
        assert_eq!(
            text(kjarni_chat_weights_name, chat),
            "qwen2.5-0.5b-instruct-full"
        );
        assert_eq!(text(kjarni_chat_weights_precision, chat), "BF16");
        assert_eq!(unsafe { kjarni_chat_weights_is_gguf(chat) }, 0);
        unsafe { kjarni_chat_free(chat) };
    }

    #[test]
    fn a_missing_model_folder_is_an_invalid_config() {
        let mut config = kjarni_chat_config_default();
        let path = CString::new("/no/such/model/folder").unwrap();
        config.model_path = path.as_ptr();
        config.quiet = 1;
        let mut out = ptr::null_mut();
        let code = unsafe { kjarni_chat_new(&config, &mut out) };
        assert_eq!(code, KjarniErrorCode::InvalidConfig);
        assert!(out.is_null());
        assert!(
            last_error().contains("/no/such/model/folder"),
            "{}",
            last_error()
        );
    }

    #[test]
    fn neither_name_nor_path_is_an_invalid_config() {
        let config = kjarni_chat_config_default();
        let mut out = ptr::null_mut();
        let code = unsafe { kjarni_chat_new(&config, &mut out) };
        assert_eq!(code, KjarniErrorCode::InvalidConfig);
        assert!(out.is_null());
        assert_eq!(last_error(), "model_name or model_path is required");
    }

    /// Real model: Qwen2.5-0.5B-Instruct from its folder, without a model name,
    /// chats with the folder's own chat template.
    #[test]
    fn chat_from_a_model_folder_generates() {
        let dir = kjarni::common::default_cache_dir().join("Qwen_Qwen2.5-0.5B-Instruct");
        if !dir.join("config.json").exists() {
            eprintln!("skipping: run `kjarni model download qwen2.5-0.5b-instruct`");
            return;
        }
        let mut config = kjarni_chat_config_default();
        let path = CString::new(dir.to_str().unwrap()).unwrap();
        config.model_path = path.as_ptr();
        config.quiet = 1;
        let mut chat = ptr::null_mut();
        let code = unsafe { kjarni_chat_new(&config, &mut chat) };
        assert_eq!(code, KjarniErrorCode::Ok, "{}", last_error());
        let mut gen_config = kjarni_generation_config_default();
        gen_config.temperature = 0.0;
        gen_config.do_sample = 0;
        gen_config.max_new_tokens = 16;
        let msg = CString::new("What is the capital of Iceland?").unwrap();
        let mut reply = ptr::null_mut();
        unsafe {
            assert_eq!(
                kjarni_chat_send(chat, msg.as_ptr(), &gen_config, &mut reply),
                KjarniErrorCode::Ok,
                "{}",
                last_error()
            );
            let text = CStr::from_ptr(reply).to_string_lossy().into_owned();
            assert!(text.contains("Reykjav"), "got {text:?}");
            crate::kjarni_string_free(reply);
            kjarni_chat_free(chat);
        }
    }

    /// Real model: the count is the number of token ids transformers' tokenizer
    /// gives, for a plain text and for a prompt in the chat template's format,
    /// from `crates/kjarni/tests/parity/decoder-qwen2.5-0.5b-instruct.json`.
    #[test]
    fn tokens_are_counted_as_transformers_counts_them() {
        let dir = kjarni::common::default_cache_dir().join("Qwen_Qwen2.5-0.5B-Instruct");
        if !dir.join("config.json").exists() {
            eprintln!("skipping: run `kjarni model download qwen2.5-0.5b-instruct`");
            return;
        }
        let reference: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../kjarni/tests/parity/decoder-qwen2.5-0.5b-instruct.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let mut config = kjarni_chat_config_default();
        let path = CString::new(dir.to_str().unwrap()).unwrap();
        config.model_path = path.as_ptr();
        config.quiet = 1;
        let mut chat = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_chat_new(&config, &mut chat) },
            KjarniErrorCode::Ok,
            "{}",
            last_error()
        );
        for prompt in reference["prompts"].as_array().unwrap() {
            let text = CString::new(prompt["text"].as_str().unwrap()).unwrap();
            let mut n = 0usize;
            unsafe {
                assert_eq!(
                    kjarni_chat_count_tokens(chat, text.as_ptr(), &mut n),
                    KjarniErrorCode::Ok,
                    "{}",
                    last_error()
                );
            }
            assert_eq!(n, prompt["ids"].as_array().unwrap().len(), "{text:?}");
        }
        let mut n = 0usize;
        assert_eq!(
            unsafe { kjarni_chat_count_tokens(chat, ptr::null(), &mut n) },
            KjarniErrorCode::NullPointer
        );
        unsafe { kjarni_chat_free(chat) };
    }

    #[test]
    fn the_placement_options_reach_the_load_config() {
        let mut config = kjarni_chat_config_default();
        assert!(load_settings(&config).is_none());

        config.cpu_moe = 1;
        let c = load_settings(&config).unwrap().build().into_inner();
        assert!(c.cpu_moe && c.n_cpu_moe == 0 && !c.offload_embeddings && !c.use_gguf);

        config.cpu_moe = 0;
        config.n_cpu_moe = 12;
        let c = load_settings(&config).unwrap().build().into_inner();
        assert!(!c.cpu_moe && c.n_cpu_moe == 12);

        config.n_cpu_moe = -3;
        assert!(load_settings(&config).is_none());

        config.cpu_embeddings = 1;
        config.quantized = 1;
        let c = load_settings(&config).unwrap().build().into_inner();
        assert!(c.offload_embeddings && c.use_gguf && !c.cpu_moe && c.n_cpu_moe == 0);
    }

    /// cpu_moe covers every layer, so a layer count beside it changes nothing.
    #[test]
    fn cpu_moe_wins_over_a_layer_count() {
        let mut config = kjarni_chat_config_default();
        config.cpu_moe = 1;
        config.n_cpu_moe = 5;
        let c = load_settings(&config).unwrap().build().into_inner();
        assert!(c.cpu_moe && c.n_cpu_moe == 0);
    }

    #[test]
    fn the_output_format_reaches_the_overrides() {
        let constraint = |format: i32, spec: Option<&str>| {
            let spec = spec.map(|s| CString::new(s).unwrap());
            let mut config = kjarni_generation_config_default();
            config.output_format = format;
            config.output_spec = spec.as_ref().map_or(ptr::null(), |s| s.as_ptr());
            unsafe { to_overrides(&config) }.map(|o| o.constraint)
        };
        assert_eq!(constraint(0, None).unwrap(), None);
        assert_eq!(constraint(0, Some("ignored")).unwrap(), None);
        assert_eq!(
            constraint(1, None).unwrap(),
            Some(OutputConstraint::JsonObject)
        );
        assert_eq!(
            constraint(2, Some(r#"{"type": "array"}"#)).unwrap(),
            Some(OutputConstraint::JsonSchema(
                serde_json::json!({"type": "array"})
            ))
        );
        assert_eq!(
            constraint(3, Some("start: \"yes\"")).unwrap(),
            Some(OutputConstraint::Lark("start: \"yes\"".into()))
        );
        for (format, spec, reason) in [
            (2, None, "output_format 2 needs output_spec"),
            (3, None, "output_format 3 needs output_spec"),
            (2, Some("{oops"), "output_spec is not JSON"),
            (4, None, "output_format must be 0 to 3, not 4"),
            (-1, None, "output_format must be 0 to 3, not -1"),
        ] {
            assert_eq!(
                constraint(format, spec),
                Err(KjarniErrorCode::InvalidConfig),
                "{format} {spec:?}"
            );
            assert!(last_error().contains(reason), "{}", last_error());
        }
    }

    /// Real model: the reply is JSON valid under the schema from every call
    /// that generates, and an invalid schema is refused with a conversation's
    /// history as it was.
    #[test]
    fn replies_are_held_to_a_schema() {
        let dir = kjarni::common::default_cache_dir().join("Qwen_Qwen2.5-0.5B-Instruct");
        if !dir.join("config.json").exists() {
            eprintln!("skipping: run `kjarni model download qwen2.5-0.5b-instruct`");
            return;
        }
        extern "C" fn collect(text: *const c_char, out: *mut c_void) -> bool {
            let (text, out) = unsafe { (CStr::from_ptr(text), &mut *out.cast::<String>()) };
            out.push_str(text.to_str().unwrap());
            true
        }
        let mut config = kjarni_chat_config_default();
        let path = CString::new(dir.to_str().unwrap()).unwrap();
        config.model_path = path.as_ptr();
        config.quiet = 1;
        let mut chat = ptr::null_mut();
        let mut convo = ptr::null_mut();
        let schema = CString::new(
            r#"{"type": "object", "properties": {"city": {"type": "string", "maxLength": 20}, "country": {"enum": ["France", "Spain"]}}, "required": ["city", "country"], "additionalProperties": false}"#,
        )
        .unwrap();
        let invalid = CString::new(r#"{"type": "nonsense"}"#).unwrap();
        let mut constrained = kjarni_generation_config_default();
        constrained.do_sample = 0;
        constrained.max_new_tokens = 60;
        constrained.output_format = 2;
        constrained.output_spec = schema.as_ptr();
        let msg = CString::new("Tell me about the capital of France in a sentence.").unwrap();
        let check = |text: &str| {
            let value: serde_json::Value =
                serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
            assert_eq!(value["country"], "France", "{text}");
            assert_eq!(value.as_object().unwrap().len(), 2, "{text}");
        };
        let take = |reply: *mut c_char| unsafe {
            let text = CStr::from_ptr(reply).to_str().unwrap().to_string();
            crate::kjarni_string_free(reply);
            text
        };
        unsafe {
            assert_eq!(
                kjarni_chat_new(&config, &mut chat),
                KjarniErrorCode::Ok,
                "{}",
                last_error()
            );
            let mut reply = ptr::null_mut();
            let m = msg.as_ptr();
            let ok = |code| assert_eq!(code, KjarniErrorCode::Ok, "{}", last_error());
            ok(kjarni_chat_send(chat, m, &constrained, &mut reply));
            let sent = take(reply);
            check(&sent);
            ok(kjarni_chat_send_with_history(
                chat,
                ptr::null(),
                ptr::null(),
                0,
                m,
                &constrained,
                &mut reply,
            ));
            check(&take(reply));
            let mut streamed = String::new();
            let out = (&raw mut streamed).cast::<c_void>();
            ok(kjarni_chat_stream(
                chat,
                m,
                &constrained,
                Some(collect),
                out,
                ptr::null(),
            ));
            assert_eq!(std::mem::take(&mut streamed), sent);
            ok(kjarni_chat_stream_with_history(
                chat,
                ptr::null(),
                ptr::null(),
                0,
                m,
                &constrained,
                Some(collect),
                out,
                ptr::null(),
            ));
            check(&std::mem::take(&mut streamed));

            ok(kjarni_chat_conversation_new(chat, &mut convo));
            ok(kjarni_chat_conversation_send(
                convo,
                m,
                &constrained,
                &mut reply,
            ));
            check(&take(reply));
            ok(kjarni_chat_conversation_stream(
                convo,
                m,
                &constrained,
                Some(collect),
                out,
                ptr::null(),
            ));
            check(&std::mem::take(&mut streamed));

            let before = kjarni_chat_conversation_len(convo);
            constrained.output_spec = invalid.as_ptr();
            for code in [
                kjarni_chat_send(chat, m, &constrained, &mut reply),
                kjarni_chat_stream(chat, m, &constrained, Some(collect), out, ptr::null()),
                kjarni_chat_conversation_send(convo, m, &constrained, &mut reply),
                kjarni_chat_conversation_stream(
                    convo,
                    m,
                    &constrained,
                    Some(collect),
                    out,
                    ptr::null(),
                ),
            ] {
                assert_eq!(code, KjarniErrorCode::InvalidConfig);
                assert!(last_error().contains("nonsense"), "{}", last_error());
            }
            assert_eq!(kjarni_chat_conversation_len(convo), before);
            assert!(streamed.is_empty());
            kjarni_chat_conversation_free(convo);
            kjarni_chat_free(chat);
        }
    }

    #[test]
    fn the_seed_reaches_the_overrides_and_negative_means_none() {
        let mut config = kjarni_generation_config_default();
        assert_eq!(config.seed, -1);
        assert_eq!(unsafe { to_overrides(&config) }.unwrap().seed, None);
        config.seed = 0;
        assert_eq!(unsafe { to_overrides(&config) }.unwrap().seed, Some(0));
        config.seed = i64::MAX;
        assert_eq!(
            unsafe { to_overrides(&config) }.unwrap().seed,
            Some(i64::MAX as u64)
        );
        config.seed = -5;
        assert_eq!(unsafe { to_overrides(&config) }.unwrap().seed, None);
    }

    #[test]
    fn default_config_is_not_quantized() {
        assert_eq!(kjarni_chat_config_default().quantized, 0);
    }

    /// Real model: the GGUF weights load and generate.
    #[test]
    fn quantized_chat_generates() {
        let mut config = kjarni_chat_config_default();
        let name = CString::new("qwen2.5-0.5b-instruct").unwrap();
        config.model_name = name.as_ptr();
        config.quantized = 1;
        config.quiet = 1;
        // Skip only when the file is absent. Skipping on any load error hid
        // that these GGUFs could not be loaded at all (their Q5_0 tensors).
        let cached = kjarni::common::default_cache_dir().join("qwen_qwen2.5-0.5b-instruct-gguf");
        if !cached.exists() {
            eprintln!("skipping: run `kjarni model download qwen2.5-0.5b-instruct --gguf`");
            return;
        }
        let mut chat = ptr::null_mut();
        let code = unsafe { kjarni_chat_new(&config, &mut chat) };
        let msg = unsafe {
            let p = crate::error::kjarni_last_error_message();
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        assert_eq!(code, KjarniErrorCode::Ok, "{msg}");
        let mut gen_config = kjarni_generation_config_default();
        gen_config.temperature = 0.0;
        gen_config.do_sample = 0;
        gen_config.max_new_tokens = 16;
        let msg = CString::new("What is the capital of France? Answer in one word.").unwrap();
        let mut reply = ptr::null_mut();
        unsafe {
            assert_eq!(
                kjarni_chat_send(chat, msg.as_ptr(), &gen_config, &mut reply),
                KjarniErrorCode::Ok
            );
            let text = CStr::from_ptr(reply).to_string_lossy().to_lowercase();
            assert!(text.contains("paris"), "got {text:?}");
            crate::kjarni_string_free(reply);
            kjarni_chat_free(chat);
        }
    }
}
