"""High-level StemSeparator API: a song split into vocals, drums, bass and other."""

import os
from typing import Callable, List, NamedTuple, Optional, Sequence, Union
from ctypes import (CFUNCTYPE, POINTER, Structure, byref, c_bool, c_char_p, c_float, c_int,
                    c_int32, c_size_t, c_uint32, c_void_p)

from ._ffi import _lib, check_error
from .transcriber import _float_buffer

_QUALITIES = {None: 0, "medium": 1, "high": 2, "highest": 3}


class KjarniStemsConfig(Structure):
    _fields_ = [
        ("quality", c_int32),
        ("quiet", c_int32),
    ]


class KjarniStem(Structure):
    _fields_ = [
        ("name", c_char_p),
        ("left", POINTER(c_float)),
        ("right", POINTER(c_float)),
        ("len", c_size_t),
    ]


class KjarniStems(Structure):
    _fields_ = [
        ("stems", POINTER(KjarniStem)),
        ("count", c_size_t),
        ("sample_rate", c_uint32),
    ]


_PROGRESS = CFUNCTYPE(c_bool, c_size_t, c_size_t, c_void_p)

_lib.kjarni_stems_config_default.restype = KjarniStemsConfig
_lib.kjarni_stems_config_default.argtypes = []
_lib.kjarni_stems_new.restype = c_int
_lib.kjarni_stems_new.argtypes = [POINTER(KjarniStemsConfig), POINTER(c_void_p)]
_lib.kjarni_stems_free.restype = None
_lib.kjarni_stems_free.argtypes = [c_void_p]
_lib.kjarni_stems_separate_file.restype = c_int
_lib.kjarni_stems_separate_file.argtypes = [
    c_void_p, c_char_p, _PROGRESS, c_void_p, POINTER(KjarniStems)]
_lib.kjarni_stems_separate_audio.restype = c_int
_lib.kjarni_stems_separate_audio.argtypes = [
    c_void_p, POINTER(c_float), POINTER(c_float), c_size_t, c_uint32, _PROGRESS, c_void_p,
    POINTER(KjarniStems)]
_lib.kjarni_stems_write_wavs.restype = c_int
_lib.kjarni_stems_write_wavs.argtypes = [POINTER(KjarniStems), c_char_p]
_lib.kjarni_stems_result_free.restype = None
_lib.kjarni_stems_result_free.argtypes = [KjarniStems]


class Stem(NamedTuple):
    """One stem of a song: its name and its two channels."""

    name: str
    """"vocals", "drums", "bass" or "other"."""
    left: List[float]
    right: List[float]


class Stems(NamedTuple):
    """The stems of a song, each stereo and as long as the song."""

    stems: List[Stem]
    """vocals, drums, bass and other, in that order."""
    sample_rate: int
    """The song's sample rate, which the stems keep."""

    def __getitem__(self, key):
        if isinstance(key, str):
            for s in self.stems:
                if s.name == key:
                    return s
            raise KeyError(key)
        return tuple.__getitem__(self, key)

    @property
    def duration(self) -> float:
        """The song's length in seconds."""
        return len(self.stems[0].left) / self.sample_rate if self.stems else 0.0

    def write_wavs(self, directory: Union[str, os.PathLike]) -> List[str]:
        """Write each stem to ``<directory>/<name>.wav``, 32-bit float stereo; returns the paths."""
        keep = []
        arr = (KjarniStem * len(self.stems))()
        for i, s in enumerate(self.stems):
            left = _float_buffer(s.left)
            right = _float_buffer(s.right)
            keep += [left, right]
            arr[i] = KjarniStem(s.name.encode("utf-8"), left, right, len(left))
        raw = KjarniStems(arr, len(self.stems), self.sample_rate)
        directory = os.fspath(directory)
        check_error(_lib.kjarni_stems_write_wavs(byref(raw), directory.encode("utf-8")))
        return [os.path.join(directory, f"{s.name}.wav") for s in self.stems]


def _take(out: KjarniStems) -> Stems:
    try:
        stems = []
        for i in range(out.count):
            s = out.stems[i]
            n = s.len
            stems.append(Stem(s.name.decode("utf-8"), s.left[:n] if n else [], s.right[:n] if n else []))
        return Stems(stems, out.sample_rate)
    finally:
        _lib.kjarni_stems_result_free(out)


def _callback(progress: Optional[Callable[[int, int], Optional[bool]]]):
    if progress is None:
        return _PROGRESS()
    return _PROGRESS(lambda done, total, _: progress(done, total) is not False)


class StemSeparator:
    """Splits songs into vocals, drums, bass and other, with Meta's Stem Fission.

    Example:
        >>> separator = StemSeparator()
        >>> song = separator.separate("song.mp3")
        >>> song.write_wavs("stems")  # vocals.wav, drums.wav, bass.wav, other.wav
    """

    def __init__(self, quality: Optional[str] = None, quiet: bool = False):
        """Load the model, downloading it (1.8 GB) on first use.

        Args:
            quality: "medium" (the default), "high" or "highest": highest
                covers each sample with twice the chunks, in twice the time
            quiet: Suppress download progress
        """
        if quality not in _QUALITIES:
            raise ValueError(f"quality must be medium, high or highest, not {quality!r}")
        config = _lib.kjarni_stems_config_default()
        config.quality = _QUALITIES[quality]
        config.quiet = 1 if quiet else 0
        self._handle = c_void_p()
        check_error(_lib.kjarni_stems_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_stems_free(self._handle)
            self._handle = None

    def separate(self, path: Union[str, os.PathLike],
                 progress: Optional[Callable[[int, int], Optional[bool]]] = None) -> Stems:
        """The stems of an audio file (WAV, MP3, FLAC, OGG and others).

        ``progress(done, total)`` is called after each chunk; returning False cancels.
        """
        out = KjarniStems()
        callback = _callback(progress)
        code = _lib.kjarni_stems_separate_file(
            self._handle, os.fspath(path).encode("utf-8"), callback, None, byref(out))
        result = _take(out)
        check_error(code)
        return result

    def separate_audio(self, left: Sequence[float], sample_rate: int,
                       right: Optional[Sequence[float]] = None,
                       progress: Optional[Callable[[int, int], Optional[bool]]] = None) -> Stems:
        """The stems of samples in -1..1 at any sample rate: mono, or stereo with ``right``."""
        lbuf = _float_buffer(left)
        rbuf = None
        if right is not None:
            if len(right) != len(left):
                raise ValueError("left and right differ in length")
            rbuf = _float_buffer(right)
        out = KjarniStems()
        callback = _callback(progress)
        code = _lib.kjarni_stems_separate_audio(
            self._handle, lbuf, rbuf, len(lbuf), sample_rate, callback, None, byref(out))
        result = _take(out)
        check_error(code)
        return result
