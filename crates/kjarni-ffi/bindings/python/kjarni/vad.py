"""High-level VoiceDetector API: when anyone is speaking."""

import os
from typing import List, NamedTuple, Optional, Sequence, Union
from ctypes import c_void_p, c_char_p, c_int, c_int32, c_float, c_size_t, c_uint32, byref, POINTER, Structure

from ._ffi import _lib, check_error, KjarniFloatArray
from .transcriber import _float_buffer


class KjarniVadConfig(Structure):
    _fields_ = [
        ("threshold", c_float),
        ("min_speech_ms", c_uint32),
        ("min_silence_ms", c_uint32),
        ("speech_pad_ms", c_uint32),
        ("max_speech_secs", c_float),
        ("quiet", c_int32),
    ]


class KjarniSpeechSegment(Structure):
    _fields_ = [
        ("start", c_float),
        ("end", c_float),
    ]


class KjarniSpeechDetection(Structure):
    _fields_ = [
        ("segments", POINTER(KjarniSpeechSegment)),
        ("len", c_size_t),
        ("duration_secs", c_float),
    ]


_lib.kjarni_vad_config_default.restype = KjarniVadConfig
_lib.kjarni_vad_config_default.argtypes = []
_lib.kjarni_vad_new.restype = c_int
_lib.kjarni_vad_new.argtypes = [POINTER(KjarniVadConfig), POINTER(c_void_p)]
_lib.kjarni_vad_free.restype = None
_lib.kjarni_vad_free.argtypes = [c_void_p]
_lib.kjarni_vad_detect_file.restype = c_int
_lib.kjarni_vad_detect_file.argtypes = [c_void_p, c_char_p, POINTER(KjarniSpeechDetection)]
_lib.kjarni_vad_detect_audio.restype = c_int
_lib.kjarni_vad_detect_audio.argtypes = [
    c_void_p, POINTER(c_float), c_size_t, c_uint32, POINTER(KjarniSpeechDetection)]
_lib.kjarni_speech_detection_free.restype = None
_lib.kjarni_speech_detection_free.argtypes = [KjarniSpeechDetection]
_lib.kjarni_vad_stream_new.restype = c_int
_lib.kjarni_vad_stream_new.argtypes = [c_void_p, c_uint32, POINTER(c_void_p)]
_lib.kjarni_vad_stream_push.restype = c_int
_lib.kjarni_vad_stream_push.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(KjarniFloatArray)]
_lib.kjarni_vad_stream_finish.restype = c_int
_lib.kjarni_vad_stream_finish.argtypes = [c_void_p, POINTER(KjarniFloatArray)]
_lib.kjarni_vad_stream_free.restype = None
_lib.kjarni_vad_stream_free.argtypes = [c_void_p]


class SpeechSegment(NamedTuple):
    """One stretch of speech, in seconds from the start of the recording."""

    start: float
    end: float


class SpeechDetection(NamedTuple):
    """When anyone speaks in a recording."""

    segments: List[SpeechSegment]
    """In order, not overlapping."""
    duration: float
    """The recording's length in seconds."""

    @property
    def speech_secs(self) -> float:
        """Seconds of speech in all."""
        return sum(s.end - s.start for s in self.segments)


def _take(d: KjarniSpeechDetection) -> SpeechDetection:
    try:
        segments = [SpeechSegment(d.segments[i].start, d.segments[i].end) for i in range(d.len)]
        return SpeechDetection(segments, d.duration_secs)
    finally:
        _lib.kjarni_speech_detection_free(d)


def _take_floats(arr: KjarniFloatArray) -> List[float]:
    try:
        return arr.to_list()
    finally:
        arr.free()


class VoiceStream:
    """Voice detection over a stream: push samples as they arrive, in any
    amounts, and get a probability of speech for every 32 ms."""

    def __init__(self, handle: c_void_p, threshold: float):
        self._handle = handle
        self._threshold = threshold

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_vad_stream_free(self._handle)
            self._handle = None

    def push(self, samples: Sequence[float]) -> List[float]:
        """The probabilities of the 32 ms frames these samples complete, often none."""
        buf = _float_buffer(samples)
        out = KjarniFloatArray()
        code = _lib.kjarni_vad_stream_push(self._handle, buf, len(buf), byref(out))
        probs = _take_floats(out)
        check_error(code)
        return probs

    def finish(self) -> List[float]:
        """The last frames' probabilities, the final one padded with silence."""
        out = KjarniFloatArray()
        code = _lib.kjarni_vad_stream_finish(self._handle, byref(out))
        probs = _take_floats(out)
        check_error(code)
        return probs

    def is_speech(self, probability: float) -> bool:
        """Whether a probability counts as speech, by the detector's threshold."""
        return probability >= self._threshold


class VoiceDetector:
    """When anyone speaks in a recording, with Silero VAD (1.2 MB, one CPU thread).

    Example:
        >>> vad = VoiceDetector()
        >>> for s in vad.detect("meeting.wav").segments:
        ...     print(f"{s.start:.2f} - {s.end:.2f}")
    """

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 250,
                 min_silence_ms: int = 100, speech_pad_ms: int = 30,
                 max_speech_secs: Optional[float] = None, quiet: bool = False):
        """Load the model, downloading it (1.2 MB) on first use.

        Args:
            threshold: Speech starts where the probability reaches this, from 0 to 1;
                higher takes less noise for speech and misses more quiet speech
            min_speech_ms: Speech shorter than this is dropped
            min_silence_ms: Speech ends only after this much silence
            speech_pad_ms: Added before and after each segment, without overlapping the next
            max_speech_secs: Longer speech is split, at its longest pause when it has one
            quiet: Suppress download progress
        """
        if max_speech_secs is not None and max_speech_secs <= 0:
            raise ValueError("max_speech_secs must be above 0")
        config = _lib.kjarni_vad_config_default()
        config.threshold = threshold
        config.min_speech_ms = min_speech_ms
        config.min_silence_ms = min_silence_ms
        config.speech_pad_ms = speech_pad_ms
        config.max_speech_secs = max_speech_secs or 0.0
        config.quiet = 1 if quiet else 0
        self._threshold = threshold
        self._handle = c_void_p()
        check_error(_lib.kjarni_vad_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_vad_free(self._handle)
            self._handle = None

    def detect(self, path: Union[str, os.PathLike]) -> SpeechDetection:
        """When anyone speaks in an audio file (WAV, MP3, FLAC, OGG and others)."""
        out = KjarniSpeechDetection()
        code = _lib.kjarni_vad_detect_file(self._handle, os.fspath(path).encode("utf-8"), byref(out))
        result = _take(out)
        check_error(code)
        return result

    def detect_audio(self, samples: Sequence[float], sample_rate: int) -> SpeechDetection:
        """When anyone speaks in mono samples in -1..1 at any sample rate."""
        buf = _float_buffer(samples)
        out = KjarniSpeechDetection()
        code = _lib.kjarni_vad_detect_audio(self._handle, buf, len(buf), sample_rate, byref(out))
        result = _take(out)
        check_error(code)
        return result

    def stream(self, sample_rate: int = 16000) -> VoiceStream:
        """A stream of mono audio at `sample_rate`. It outlives the detector."""
        handle = c_void_p()
        check_error(_lib.kjarni_vad_stream_new(self._handle, sample_rate, byref(handle)))
        return VoiceStream(handle, self._threshold)
