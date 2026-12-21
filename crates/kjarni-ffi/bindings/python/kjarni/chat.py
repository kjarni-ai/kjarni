"""High-level Chat API."""

import json
import os
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple, Union
from ctypes import (
    c_void_p, c_char_p, c_int, c_int32, c_int64, c_uint64, c_float, c_size_t, c_bool, byref, POINTER, Structure,
    CFUNCTYPE, create_string_buffer,
)

from ._ffi import _lib, check_error, take_string, encode_or_none, KjarniDevice


class KjarniChatConfig(Structure):
    _fields_ = [
        ("device", c_int),
        ("cache_dir", c_char_p),
        ("model_name", c_char_p),
        ("model_path", c_char_p),
        ("system_prompt", c_char_p),
        ("mode", c_int32),
        ("quiet", c_int32),
        ("quantized", c_int32),
        ("cpu_moe", c_int32),
        ("n_cpu_moe", c_int32),
        ("cpu_embeddings", c_int32),
    ]


class KjarniGenerationConfig(Structure):
    _fields_ = [
        ("temperature", c_float),
        ("top_k", c_int32),
        ("top_p", c_float),
        ("min_p", c_float),
        ("repetition_penalty", c_float),
        ("max_new_tokens", c_int32),
        ("do_sample", c_int32),
        ("seed", c_int64),
        ("output_format", c_int32),
        ("output_spec", c_char_p),
    ]


# bool callback(const char* text, void* user_data); returning false stops generation.
STREAM_CALLBACK_TYPE = CFUNCTYPE(c_bool, c_char_p, c_void_p)

_lib.kjarni_chat_config_default.restype = KjarniChatConfig
_lib.kjarni_chat_config_default.argtypes = []
_lib.kjarni_generation_config_default.restype = KjarniGenerationConfig
_lib.kjarni_generation_config_default.argtypes = []
_lib.kjarni_chat_new.restype = c_int
_lib.kjarni_chat_new.argtypes = [POINTER(KjarniChatConfig), POINTER(c_void_p)]
_lib.kjarni_chat_new_fitted.restype = c_int
_lib.kjarni_chat_new_fitted.argtypes = [POINTER(KjarniChatConfig), c_uint64, POINTER(c_void_p)]
_lib.kjarni_chat_fallback_reason.restype = c_size_t
_lib.kjarni_chat_fallback_reason.argtypes = [c_void_p, c_char_p, c_size_t]
_lib.kjarni_chat_free.restype = None
_lib.kjarni_chat_free.argtypes = [c_void_p]
_lib.kjarni_chat_send.restype = c_int
_lib.kjarni_chat_send.argtypes = [c_void_p, c_char_p, POINTER(KjarniGenerationConfig), POINTER(c_void_p)]
_lib.kjarni_chat_stream.restype = c_int
_lib.kjarni_chat_stream.argtypes = [
    c_void_p, c_char_p, POINTER(KjarniGenerationConfig), STREAM_CALLBACK_TYPE, c_void_p, c_void_p
]
_lib.kjarni_chat_send_with_history.restype = c_int
_lib.kjarni_chat_send_with_history.argtypes = [
    c_void_p, POINTER(c_int32), POINTER(c_char_p), c_size_t, c_char_p,
    POINTER(KjarniGenerationConfig), POINTER(c_void_p),
]
_lib.kjarni_chat_stream_with_history.restype = c_int
_lib.kjarni_chat_stream_with_history.argtypes = [
    c_void_p, POINTER(c_int32), POINTER(c_char_p), c_size_t, c_char_p,
    POINTER(KjarniGenerationConfig), STREAM_CALLBACK_TYPE, c_void_p, c_void_p,
]
_lib.kjarni_chat_conversation_new.restype = c_int
_lib.kjarni_chat_conversation_new.argtypes = [c_void_p, POINTER(c_void_p)]
_lib.kjarni_chat_conversation_free.restype = None
_lib.kjarni_chat_conversation_free.argtypes = [c_void_p]
_lib.kjarni_chat_conversation_send.restype = c_int
_lib.kjarni_chat_conversation_send.argtypes = [
    c_void_p, c_char_p, POINTER(KjarniGenerationConfig), POINTER(c_void_p)
]
_lib.kjarni_chat_conversation_stream.restype = c_int
_lib.kjarni_chat_conversation_stream.argtypes = [
    c_void_p, c_char_p, POINTER(KjarniGenerationConfig), STREAM_CALLBACK_TYPE, c_void_p, c_void_p
]
_lib.kjarni_chat_conversation_len.restype = c_size_t
_lib.kjarni_chat_conversation_len.argtypes = [c_void_p]
_lib.kjarni_chat_conversation_clear.restype = None
_lib.kjarni_chat_conversation_clear.argtypes = [c_void_p, c_int32]
_lib.kjarni_chat_model_name.restype = c_size_t
_lib.kjarni_chat_model_name.argtypes = [c_void_p, c_char_p, c_size_t]
_lib.kjarni_chat_context_size.restype = c_size_t
_lib.kjarni_chat_context_size.argtypes = [c_void_p]
_lib.kjarni_chat_weights_name.restype = c_size_t
_lib.kjarni_chat_weights_name.argtypes = [c_void_p, c_char_p, c_size_t]
_lib.kjarni_chat_weights_precision.restype = c_size_t
_lib.kjarni_chat_weights_precision.argtypes = [c_void_p, c_char_p, c_size_t]
_lib.kjarni_chat_weights_is_gguf.restype = c_int32
_lib.kjarni_chat_weights_is_gguf.argtypes = [c_void_p]
_lib.kjarni_chat_on_gpu.restype = c_int32
_lib.kjarni_chat_on_gpu.argtypes = [c_void_p]
_lib.kjarni_chat_count_tokens.restype = c_int
_lib.kjarni_chat_count_tokens.argtypes = [c_void_p, c_char_p, POINTER(c_size_t)]


_MODES = {"default": 0, "creative": 1, "reasoning": 2}
_ROLES = {"system": 0, "user": 1, "assistant": 2}


class Turn(NamedTuple):
    """One message of a transcript: role is "system", "user" or "assistant"."""
    role: str
    content: str


class Grammar(NamedTuple):
    """A grammar for `output_format`, in llguidance's Lark dialect.

    Example:
        >>> chat.send("Is the sky blue?", output_format=Grammar('start: "yes" | "no"'))
    """
    lark: str


#: What a reply is held to: "json" for any JSON object, a JSON Schema as a dict,
#: or a `Grammar`.
OutputFormat = Union[str, Dict[str, Any], Grammar]


def _output_format(output_format: OutputFormat) -> Tuple[int, Optional[bytes]]:
    """The C config's output_format and output_spec."""
    if isinstance(output_format, Grammar):
        return 3, output_format.lark.encode("utf-8")
    if isinstance(output_format, dict):
        return 2, json.dumps(output_format).encode("utf-8")
    if output_format == "json":
        return 1, None
    raise ValueError(
        f'unknown output_format {output_format!r}; expected "json", a JSON Schema as a dict or a Grammar')


def _generation_config(
    temperature: Optional[float],
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float],
    repetition_penalty: Optional[float],
    max_new_tokens: Optional[int],
    do_sample: Optional[bool],
    seed: Optional[int] = None,
    output_format: Optional[OutputFormat] = None,
):
    """A config pointer for the given overrides, or None when there are none."""
    overrides = (temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                 output_format)
    if all(v is None for v in overrides):
        return None
    cfg = _lib.kjarni_generation_config_default()
    if temperature is not None:
        cfg.temperature = temperature
    if top_k is not None:
        cfg.top_k = top_k
    if top_p is not None:
        cfg.top_p = top_p
    if min_p is not None:
        cfg.min_p = min_p
    if repetition_penalty is not None:
        cfg.repetition_penalty = repetition_penalty
    if max_new_tokens is not None:
        cfg.max_new_tokens = max_new_tokens
    if do_sample is not None:
        cfg.do_sample = 1 if do_sample else 0
    if seed is not None:
        if not 0 <= seed < 2**63:
            raise ValueError("seed must be between 0 and 2**63 - 1")
        cfg.seed = seed
    if output_format is not None:
        cfg.output_format, cfg.output_spec = _output_format(output_format)
    return byref(cfg)


class _Stream:
    """Adapts a Python callable to the native token callback.

    Keeps the CFUNCTYPE object alive for the whole call, collects the text, and
    carries an exception raised by `on_token` back across the native frames, which
    ctypes would otherwise print and swallow.
    """

    def __init__(self, on_token: Optional[Callable[[str], Optional[bool]]]):
        self.parts: List[str] = []
        self.error: Optional[BaseException] = None
        self._on_token = on_token
        self.callback = STREAM_CALLBACK_TYPE(self._call)

    def _call(self, text, _user_data):
        token = text.decode("utf-8", errors="replace") if text else ""
        self.parts.append(token)
        if self._on_token is None:
            return True
        try:
            return self._on_token(token) is not False
        except BaseException as e:  # noqa: BLE001 - re-raised after the native call
            self.error = e
            return False

    def finish(self, err: int) -> str:
        if self.error is not None:
            raise self.error
        check_error(err)
        return "".join(self.parts)


class _History:
    """Native arrays for a transcript, kept alive for the duration of a call."""

    def __init__(self, history: Iterable[Tuple[str, str]]):
        turns = list(history)
        self.len = len(turns)
        self.roles = (c_int32 * max(self.len, 1))()
        self.contents = (c_char_p * max(self.len, 1))()
        for i, (role, content) in enumerate(turns):
            if role not in _ROLES:
                raise ValueError(f"unknown role {role!r}; expected system, user or assistant")
            self.roles[i] = _ROLES[role]
            self.contents[i] = content.encode("utf-8")


class Chat:
    """Chat with a local language model.

    Example:
        >>> chat = Chat("qwen2.5-0.5b-instruct")
        >>> print(chat.send("What is the capital of France?"))
        >>> chat.stream("Tell me a story", on_token=lambda t: print(t, end="", flush=True))
    """

    def __init__(
        self,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        mode: str = "default",
        device: str = "cpu",
        cache_dir: Optional[str] = None,
        quiet: bool = False,
        quantized: bool = False,
        model_path: Optional[str] = None,
        cpu_moe: bool = False,
        n_cpu_moe: int = 0,
        cpu_embeddings: bool = False,
        fallback: bool = False,
        free_memory: int = 0,
    ):
        """Load a chat model, downloading it on first use.

        Args:
            model: e.g. "qwen2.5-0.5b-instruct" or "llama3.2-1b-instruct"
            system_prompt: Instructions for the assistant
            mode: "default", "creative" or "reasoning"
            device: "cpu" or "gpu"
            cache_dir: Directory to cache models
            quiet: Suppress progress output
            quantized: Load the 4-bit GGUF weights instead of full precision: a
                fraction of the memory and several times faster to generate on a CPU
            model_path: A local model folder, such as one downloaded from the
                Hugging Face Hub, used instead of ``model``. The conversation is
                formatted with the chat template in the folder's tokenizer files.
            cpu_moe: With the GPU, keep a mixture of experts' routed experts in
                RAM and run them on the CPU, with everything else on the GPU
            n_cpu_moe: With the GPU, keep the routed experts of the first N
                layers in RAM and the rest on the GPU; ``cpu_moe`` takes precedence
            cpu_embeddings: With the GPU, keep the token embedding table in RAM
                and look tokens up on the CPU (Qwen 3.5 models for now)
            fallback: With the GPU, when the model would not fit in free VRAM,
                load its GGUF on the GPU instead, and if that would not fit
                either, run on the CPU. A build named in the model name
                (`-full`, `-gguf`) is kept and only the device changes.
                `weights_name`, `on_gpu` and `fallback_reason` say what was chosen.
            free_memory: Free VRAM in bytes for `fallback` to decide by; 0 asks
                nvidia-smi. When neither is known the model loads as asked.
        """
        if model is None and model_path is None:
            raise ValueError("Chat needs a model name or a model_path")
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode!r}; expected default, creative or reasoning")
        config = _lib.kjarni_chat_config_default()
        config.device = KjarniDevice.GPU if device == "gpu" else KjarniDevice.CPU
        if model:
            config.model_name = model.encode("utf-8")
        if model_path:
            config.model_path = os.fspath(model_path).encode("utf-8")
        config.system_prompt = encode_or_none(system_prompt)
        config.cache_dir = encode_or_none(cache_dir)
        config.mode = _MODES[mode]
        config.quiet = 1 if quiet else 0
        config.quantized = 1 if quantized else 0
        config.cpu_moe = 1 if cpu_moe else 0
        config.n_cpu_moe = n_cpu_moe
        config.cpu_embeddings = 1 if cpu_embeddings else 0

        self._handle = c_void_p()
        if fallback:
            check_error(_lib.kjarni_chat_new_fitted(byref(config), max(0, free_memory), byref(self._handle)))
        else:
            check_error(_lib.kjarni_chat_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_chat_free(self._handle)
            self._handle = None

    @property
    def model_name(self) -> str:
        size = _lib.kjarni_chat_model_name(self._handle, None, 0)
        buf = create_string_buffer(size + 1)
        _lib.kjarni_chat_model_name(self._handle, buf, size + 1)
        return buf.value.decode("utf-8")

    def _text(self, read) -> str:
        size = read(self._handle, None, 0)
        buf = create_string_buffer(size + 1)
        read(self._handle, buf, size + 1)
        return buf.value.decode("utf-8")

    @property
    def weights_name(self) -> str:
        """The name that loads exactly the weights this chat runs, such as
        `qwen3.5-4b-gguf` or `qwen3.5-4b-full`; for a model loaded by path,
        its folder or file name."""
        return self._text(_lib.kjarni_chat_weights_name)

    @property
    def weights_precision(self) -> str:
        """The precision of the weights on disk: a GGUF's quantisation, such
        as `Q4_K_M`, or the original weights' type, such as `BF16`; empty when
        unknown."""
        return self._text(_lib.kjarni_chat_weights_precision)

    @property
    def is_gguf(self) -> bool:
        """Whether this chat runs a GGUF rather than the original weights."""
        return _lib.kjarni_chat_weights_is_gguf(self._handle) != 0

    @property
    def fallback_reason(self) -> str:
        """Why this chat runs other weights or another device than asked
        for, when it was made with `fallback` and fell back; empty otherwise."""
        return self._text(_lib.kjarni_chat_fallback_reason)

    @property
    def on_gpu(self) -> bool:
        """Whether this chat runs on the GPU."""
        return _lib.kjarni_chat_on_gpu(self._handle) != 0

    @property
    def context_size(self) -> int:
        return _lib.kjarni_chat_context_size(self._handle)

    def count_tokens(self, text: str) -> int:
        """How many tokens `text` takes for this model, as a prompt is encoded
        for generation: for fitting text into `context_size`, such as a long
        transcript cut into parts that fit."""
        count = c_size_t()
        check_error(_lib.kjarni_chat_count_tokens(self._handle, text.encode("utf-8"), byref(count)))
        return count.value

    def send(self, message: str, *, temperature: Optional[float] = None, top_k: Optional[int] = None,
             top_p: Optional[float] = None, min_p: Optional[float] = None,
             repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
             do_sample: Optional[bool] = None, seed: Optional[int] = None,
             output_format: Optional[OutputFormat] = None) -> str:
        """Send one message and return the whole reply. Keeps no history.

        `output_format` holds the reply to a format: "json" for any JSON object, a
        JSON Schema as a dict, or a `Grammar`. Every method that replies takes it.
        A model that reasons in a `<think>` block first does so freely, and the
        reply is held from where the block closes. It can still be cut short by
        `max_new_tokens`. An invalid schema raises `KjarniException`.

        Example:
            >>> schema = {"type": "object", "properties": {"city": {"type": "string"}},
            ...           "required": ["city"], "additionalProperties": False}
            >>> json.loads(chat.send("What is the capital of France?", output_format=schema))
            {'city': 'Paris'}
        """
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        out = c_void_p()
        check_error(_lib.kjarni_chat_send(self._handle, message.encode("utf-8"), gen, byref(out)))
        return take_string(out)

    def stream(self, message: str, on_token: Optional[Callable[[str], Optional[bool]]] = None, *,
               temperature: Optional[float] = None, top_k: Optional[int] = None,
               top_p: Optional[float] = None, min_p: Optional[float] = None,
               repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
               do_sample: Optional[bool] = None, seed: Optional[int] = None,
               output_format: Optional[OutputFormat] = None) -> str:
        """Stream a reply, calling `on_token` with each piece; return False from it to stop.

        Returns the text generated, including the piece that stopped it.
        """
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        s = _Stream(on_token)
        err = _lib.kjarni_chat_stream(self._handle, message.encode("utf-8"), gen, s.callback, None, None)
        return s.finish(err)

    def send_with_history(self, history: Iterable[Tuple[str, str]], message: str, *,
                          temperature: Optional[float] = None, top_k: Optional[int] = None,
                          top_p: Optional[float] = None, min_p: Optional[float] = None,
                          repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
                          do_sample: Optional[bool] = None, seed: Optional[int] = None,
                          output_format: Optional[OutputFormat] = None) -> str:
        """Reply to `message` given prior `(role, content)` turns, oldest first.

        For callers that own the transcript and replay it every turn. A system turn
        replaces the system prompt given at construction.
        """
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        h = _History(history)
        out = c_void_p()
        check_error(_lib.kjarni_chat_send_with_history(
            self._handle, h.roles, h.contents, h.len, message.encode("utf-8"), gen, byref(out)))
        return take_string(out)

    def stream_with_history(self, history: Iterable[Tuple[str, str]], message: str,
                            on_token: Optional[Callable[[str], Optional[bool]]] = None, *,
                            temperature: Optional[float] = None, top_k: Optional[int] = None,
                            top_p: Optional[float] = None, min_p: Optional[float] = None,
                            repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
                            do_sample: Optional[bool] = None, seed: Optional[int] = None,
                            output_format: Optional[OutputFormat] = None) -> str:
        """`send_with_history`, streamed through `on_token`."""
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        h = _History(history)
        s = _Stream(on_token)
        err = _lib.kjarni_chat_stream_with_history(
            self._handle, h.roles, h.contents, h.len, message.encode("utf-8"), gen, s.callback, None, None)
        return s.finish(err)

    def conversation(self) -> "Conversation":
        """Start a conversation that keeps its own history."""
        return Conversation(self)


class Conversation:
    """A conversation whose history is kept by the engine between messages."""

    def __init__(self, chat: Chat):
        self._chat = chat  # the conversation borrows the model, so keep it alive
        self._handle = c_void_p()
        check_error(_lib.kjarni_chat_conversation_new(chat._handle, byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_chat_conversation_free(self._handle)
            self._handle = None

    def __len__(self) -> int:
        """Messages in the history, including the system prompt."""
        return _lib.kjarni_chat_conversation_len(self._handle)

    def send(self, message: str, *, temperature: Optional[float] = None, top_k: Optional[int] = None,
             top_p: Optional[float] = None, min_p: Optional[float] = None,
             repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
             do_sample: Optional[bool] = None, seed: Optional[int] = None,
             output_format: Optional[OutputFormat] = None) -> str:
        """Send a message and return the whole reply. Both are added to the history."""
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        out = c_void_p()
        check_error(_lib.kjarni_chat_conversation_send(self._handle, message.encode("utf-8"), gen, byref(out)))
        return take_string(out)

    def stream(self, message: str, on_token: Optional[Callable[[str], Optional[bool]]] = None, *,
               temperature: Optional[float] = None, top_k: Optional[int] = None,
               top_p: Optional[float] = None, min_p: Optional[float] = None,
               repetition_penalty: Optional[float] = None, max_new_tokens: Optional[int] = None,
               do_sample: Optional[bool] = None, seed: Optional[int] = None,
               output_format: Optional[OutputFormat] = None) -> str:
        """Stream a reply through `on_token`, as `Chat.stream` does, and add both to the history."""
        gen = _generation_config(temperature, top_k, top_p, min_p, repetition_penalty, max_new_tokens, do_sample, seed,
                                 output_format)
        s = _Stream(on_token)
        err = _lib.kjarni_chat_conversation_stream(self._handle, message.encode("utf-8"), gen, s.callback, None, None)
        return s.finish(err)

    def clear(self, keep_system: bool = True) -> None:
        """Forget the history, keeping the system prompt unless told otherwise."""
        _lib.kjarni_chat_conversation_clear(self._handle, 1 if keep_system else 0)
