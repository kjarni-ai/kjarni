"""High-level BeatTracker API: where the beats and bar starts are in music."""

import os
from typing import List, NamedTuple, Optional, Sequence, Union
from ctypes import c_void_p, c_char_p, c_int, c_int32, c_double, c_float, c_size_t, c_uint32, byref, POINTER, Structure

from ._ffi import _lib, check_error
from .transcriber import _float_buffer


class KjarniBeatsConfig(Structure):
    _fields_ = [
        ("small", c_int32),
        ("quiet", c_int32),
    ]


class KjarniBeatTrack(Structure):
    _fields_ = [
        ("beats", POINTER(c_double)),
        ("beats_len", c_size_t),
        ("downbeats", POINTER(c_double)),
        ("downbeats_len", c_size_t),
        ("duration_secs", c_double),
    ]


class KjarniBeatFrames(Structure):
    _fields_ = [
        ("beat", POINTER(c_float)),
        ("downbeat", POINTER(c_float)),
        ("len", c_size_t),
    ]


_lib.kjarni_beats_config_default.restype = KjarniBeatsConfig
_lib.kjarni_beats_config_default.argtypes = []
_lib.kjarni_beats_new.restype = c_int
_lib.kjarni_beats_new.argtypes = [POINTER(KjarniBeatsConfig), POINTER(c_void_p)]
_lib.kjarni_beats_free.restype = None
_lib.kjarni_beats_free.argtypes = [c_void_p]
_lib.kjarni_beats_track_file.restype = c_int
_lib.kjarni_beats_track_file.argtypes = [c_void_p, c_char_p, POINTER(KjarniBeatTrack)]
_lib.kjarni_beats_track_audio.restype = c_int
_lib.kjarni_beats_track_audio.argtypes = [
    c_void_p, POINTER(c_float), c_size_t, c_uint32, POINTER(KjarniBeatTrack)]
_lib.kjarni_beat_track_free.restype = None
_lib.kjarni_beat_track_free.argtypes = [KjarniBeatTrack]
_lib.kjarni_beats_frames_audio.restype = c_int
_lib.kjarni_beats_frames_audio.argtypes = [
    c_void_p, POINTER(c_float), c_size_t, c_uint32, POINTER(KjarniBeatFrames)]
_lib.kjarni_beat_frames_free.restype = None
_lib.kjarni_beat_frames_free.argtypes = [KjarniBeatFrames]


class BeatTrack(NamedTuple):
    """The beats and bar starts of a recording."""

    beats: List[float]
    """Beat times in seconds, in order."""
    downbeats: List[float]
    """The first beat of each bar, in seconds; each is also a beat."""
    duration: float
    """The recording's length in seconds."""

    @property
    def tempo_bpm(self) -> Optional[float]:
        """Beats a minute, from the median gap between beats; None with fewer than two."""
        gaps = sorted(b - a for a, b in zip(self.beats, self.beats[1:]))
        if not gaps:
            return None
        mid = len(gaps) // 2
        median = (gaps[mid - 1] + gaps[mid]) / 2 if len(gaps) % 2 == 0 else gaps[mid]
        return 60.0 / median


class BeatFrames(NamedTuple):
    """A beat and a downbeat logit for every 20 ms frame: above 0 is likelier than not."""

    beat: List[float]
    downbeat: List[float]


def _take(t: KjarniBeatTrack) -> BeatTrack:
    try:
        beats = t.beats[:t.beats_len] if t.beats_len else []
        downbeats = t.downbeats[:t.downbeats_len] if t.downbeats_len else []
        return BeatTrack(beats, downbeats, t.duration_secs)
    finally:
        _lib.kjarni_beat_track_free(t)


class BeatTracker:
    """Where the beats and bar starts are in a recording of music, with Beat This!.

    Example:
        >>> tracker = BeatTracker()
        >>> song = tracker.track("song.mp3")
        >>> print(f"{song.tempo_bpm:.0f} bpm, bars at {song.downbeats[:4]}")
    """

    def __init__(self, small: bool = False, quiet: bool = False):
        """Load the model, downloading it on first use.

        Args:
            small: The small model (8 MB) instead of the full one (78 MB):
                faster, a little less accurate
            quiet: Suppress download progress
        """
        config = _lib.kjarni_beats_config_default()
        config.small = 1 if small else 0
        config.quiet = 1 if quiet else 0
        self._handle = c_void_p()
        check_error(_lib.kjarni_beats_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_beats_free(self._handle)
            self._handle = None

    def track(self, path: Union[str, os.PathLike]) -> BeatTrack:
        """The beats of an audio file (WAV, MP3, FLAC, OGG and others)."""
        out = KjarniBeatTrack()
        code = _lib.kjarni_beats_track_file(self._handle, os.fspath(path).encode("utf-8"), byref(out))
        result = _take(out)
        check_error(code)
        return result

    def track_audio(self, samples: Sequence[float], sample_rate: int) -> BeatTrack:
        """The beats of mono samples in -1..1 at any sample rate."""
        buf = _float_buffer(samples)
        out = KjarniBeatTrack()
        code = _lib.kjarni_beats_track_audio(self._handle, buf, len(buf), sample_rate, byref(out))
        result = _take(out)
        check_error(code)
        return result

    def frames_audio(self, samples: Sequence[float], sample_rate: int) -> BeatFrames:
        """The beat and downbeat logits of mono samples at any sample rate."""
        buf = _float_buffer(samples)
        out = KjarniBeatFrames()
        code = _lib.kjarni_beats_frames_audio(self._handle, buf, len(buf), sample_rate, byref(out))
        try:
            frames = BeatFrames(out.beat[:out.len] if out.len else [],
                                out.downbeat[:out.len] if out.len else [])
        finally:
            _lib.kjarni_beat_frames_free(out)
        check_error(code)
        return frames
