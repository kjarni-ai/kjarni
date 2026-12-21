"""High-level Pronouncer API."""

import os
from typing import List, Optional, Union
from ctypes import c_void_p, c_char_p, c_int, c_int32, c_size_t, byref, POINTER, Structure

from ._ffi import _lib, check_error, take_string, encode_or_none, KjarniDevice


class KjarniPronouncerConfig(Structure):
    _fields_ = [
        ("device", c_int),
        ("cache_dir", c_char_p),
        ("model_name", c_char_p),
        ("model_path", c_char_p),
        ("quiet", c_int32),
    ]


class KjarniStringArray(Structure):
    _fields_ = [
        ("strings", POINTER(c_char_p)),
        ("len", c_size_t),
    ]


_lib.kjarni_pronouncer_config_default.restype = KjarniPronouncerConfig
_lib.kjarni_pronouncer_config_default.argtypes = []
_lib.kjarni_pronouncer_new.restype = c_int
_lib.kjarni_pronouncer_new.argtypes = [POINTER(KjarniPronouncerConfig), POINTER(c_void_p)]
_lib.kjarni_pronouncer_free.restype = None
_lib.kjarni_pronouncer_free.argtypes = [c_void_p]
_lib.kjarni_pronouncer_pronounce.restype = c_int
_lib.kjarni_pronouncer_pronounce.argtypes = [c_void_p, c_char_p, c_char_p, POINTER(c_void_p)]
_lib.kjarni_pronouncer_pronounce_batch.restype = c_int
_lib.kjarni_pronouncer_pronounce_batch.argtypes = [
    c_void_p, POINTER(c_char_p), c_size_t, c_char_p, POINTER(KjarniStringArray)]
_lib.kjarni_string_array_free.restype = None
_lib.kjarni_string_array_free.argtypes = [KjarniStringArray]


class Pronouncer:
    """Turns words into their pronunciation in IPA.

    Example:
        >>> pronouncer = Pronouncer()
        >>> pronouncer.pronounce("barbecued", "eng-us")
        'ˈbɑɹbɪkˌjud'
    """

    def __init__(
        self,
        model: Optional[str] = None,
        device: str = "cpu",
        cache_dir: Optional[str] = None,
        quiet: bool = False,
        model_path: Optional[Union[str, os.PathLike]] = None,
    ):
        """Load a grapheme-to-phoneme model, downloading it on first use.

        Args:
            model: "byt5-g2p" (the default), CharsiuG2P's multilingual model
            device: "cpu" or "gpu"
            cache_dir: Directory to cache models
            quiet: Suppress progress output
            model_path: A local folder holding a ByT5 grapheme-to-phoneme model in the
                Hugging Face layout, used instead of `model`
        """
        config = _lib.kjarni_pronouncer_config_default()
        config.device = KjarniDevice.GPU if device == "gpu" else KjarniDevice.CPU
        config.quiet = 1 if quiet else 0
        if model:
            config.model_name = model.encode("utf-8")
        config.cache_dir = encode_or_none(cache_dir)
        if model_path:
            config.model_path = os.fspath(model_path).encode("utf-8")

        self._handle = c_void_p()
        check_error(_lib.kjarni_pronouncer_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_pronouncer_free(self._handle)
            self._handle = None

    def pronounce(self, word: str, language: str) -> str:
        """The pronunciation of `word` in IPA.

        `language` is a CharsiuG2P language code such as "eng-us", "eng-uk", "ice" or
        "ger", with or without angle brackets. An empty word or language raises
        KjarniException with code INVALID_CONFIG.
        """
        out = c_void_p()
        check_error(_lib.kjarni_pronouncer_pronounce(
            self._handle, word.encode("utf-8"), language.encode("utf-8"), byref(out)))
        return take_string(out)

    def pronounce_batch(self, words: List[str], language: str) -> List[str]:
        """The pronunciation of each word, in order, all in `language`."""
        if not words:
            return []
        c_words = (c_char_p * len(words))(*[w.encode("utf-8") for w in words])
        arr = KjarniStringArray()
        check_error(_lib.kjarni_pronouncer_pronounce_batch(
            self._handle, c_words, len(words), language.encode("utf-8"), byref(arr)))
        try:
            return [arr.strings[i].decode("utf-8") for i in range(arr.len)]
        finally:
            _lib.kjarni_string_array_free(arr)
