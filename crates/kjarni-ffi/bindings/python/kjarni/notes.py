"""High-level NoteTranscriber API: which notes are played in a recording."""

import os
from typing import List, NamedTuple, Optional, Sequence, Union
from ctypes import c_void_p, c_char_p, c_int, c_int32, c_double, c_float, c_size_t, c_uint32, byref, POINTER, Structure

from ._ffi import _lib, check_error
from .transcriber import _float_buffer

_KEYS = 88
_CONTOUR_BINS = 264
_LOWEST_PITCH = 21


class KjarniNotesConfig(Structure):
    _fields_ = [
        ("onset_threshold", c_float),
        ("frame_threshold", c_float),
        ("min_note_ms", c_float),
        ("min_frequency", c_float),
        ("max_frequency", c_float),
        ("melodia", c_int32),
        ("quiet", c_int32),
    ]


class KjarniNote(Structure):
    _fields_ = [
        ("start", c_double),
        ("end", c_double),
        ("pitch", c_uint32),
        ("amplitude", c_float),
        ("bends", POINTER(c_int32)),
        ("bends_len", c_size_t),
    ]


class KjarniNoteTranscription(Structure):
    _fields_ = [
        ("notes", POINTER(KjarniNote)),
        ("len", c_size_t),
        ("duration_secs", c_double),
    ]


class KjarniNoteFrames(Structure):
    _fields_ = [
        ("note", POINTER(c_float)),
        ("onset", POINTER(c_float)),
        ("contour", POINTER(c_float)),
        ("frames", c_size_t),
        ("first_frame", c_size_t),
    ]


_lib.kjarni_notes_config_default.restype = KjarniNotesConfig
_lib.kjarni_notes_config_default.argtypes = []
_lib.kjarni_notes_new.restype = c_int
_lib.kjarni_notes_new.argtypes = [POINTER(KjarniNotesConfig), POINTER(c_void_p)]
_lib.kjarni_notes_free.restype = None
_lib.kjarni_notes_free.argtypes = [c_void_p]
_lib.kjarni_notes_transcribe_file.restype = c_int
_lib.kjarni_notes_transcribe_file.argtypes = [c_void_p, c_char_p, POINTER(KjarniNoteTranscription)]
_lib.kjarni_notes_transcribe_audio.restype = c_int
_lib.kjarni_notes_transcribe_audio.argtypes = [
    c_void_p, POINTER(c_float), c_size_t, c_uint32, POINTER(KjarniNoteTranscription)]
_lib.kjarni_note_transcription_free.restype = None
_lib.kjarni_note_transcription_free.argtypes = [KjarniNoteTranscription]
_lib.kjarni_note_transcription_write_midi.restype = c_int
_lib.kjarni_note_transcription_write_midi.argtypes = [POINTER(KjarniNoteTranscription), c_char_p]
_lib.kjarni_notes_frames_file.restype = c_int
_lib.kjarni_notes_frames_file.argtypes = [c_void_p, c_char_p, POINTER(KjarniNoteFrames)]
_lib.kjarni_notes_frames_audio.restype = c_int
_lib.kjarni_notes_frames_audio.argtypes = [
    c_void_p, POINTER(c_float), c_size_t, c_uint32, POINTER(KjarniNoteFrames)]
_lib.kjarni_note_frames_free.restype = None
_lib.kjarni_note_frames_free.argtypes = [KjarniNoteFrames]
_lib.kjarni_notes_stream_new.restype = c_int
_lib.kjarni_notes_stream_new.argtypes = [c_void_p, c_uint32, POINTER(c_void_p)]
_lib.kjarni_notes_stream_push.restype = c_int
_lib.kjarni_notes_stream_push.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(KjarniNoteFrames)]
_lib.kjarni_notes_stream_free.restype = None
_lib.kjarni_notes_stream_free.argtypes = [c_void_p]

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class Note(NamedTuple):
    """One note."""

    start: float
    """Seconds from the start of the recording."""
    end: float
    pitch: int
    """MIDI note number, 21 (A0) to 108 (C8)."""
    amplitude: float
    """0 to 1; as a MIDI velocity, round(127 * amplitude)."""
    bends: List[int]
    """One per frame of the note, in thirds of a semitone from `pitch`."""

    @property
    def name(self) -> str:
        """The note's name, such as "C4" for MIDI 60."""
        return f"{_NAMES[self.pitch % 12]}{self.pitch // 12 - 1}"


class NoteTranscription(NamedTuple):
    """The notes in a recording."""

    notes: List[Note]
    """By start time, then pitch."""
    duration: float
    """The recording's length in seconds."""

    def write_midi(self, path: Union[str, os.PathLike]) -> None:
        """Write the notes as a standard MIDI file, as basic-pitch writes one:
        120 bpm, Electric Piano 1, pitch bends on notes that overlap no other."""
        raw = (KjarniNote * max(len(self.notes), 1))()
        keep = []
        for i, n in enumerate(self.notes):
            bends = (c_int32 * max(len(n.bends), 1))(*n.bends)
            keep.append(bends)
            raw[i] = KjarniNote(n.start, n.end, n.pitch, n.amplitude,
                                bends if n.bends else None, len(n.bends))
        t = KjarniNoteTranscription(raw if self.notes else None, len(self.notes), self.duration)
        check_error(_lib.kjarni_note_transcription_write_midi(byref(t), os.fspath(path).encode("utf-8")))


class NoteFrames(NamedTuple):
    """Frames of note activity, onsets and pitch contour: one every 256 samples
    at 22,050 Hz (about 11.6 ms)."""

    note: List[List[float]]
    """A row of 88 per frame: the probability each key, from MIDI 21, is sounding."""
    onset: List[List[float]]
    """A row of 88 per frame: the probability each key starts sounding."""
    contour: List[List[float]]
    """A row of 264 per frame: pitch salience, three bins a semitone from MIDI 21."""
    first_frame: int
    """The index of the first frame from the start of the stream (0 for a recording)."""

    def sounding(self, frame: int, pitch: int) -> float:
        """The probability that MIDI note `pitch` is sounding in `frame`."""
        return self.note[frame][pitch - _LOWEST_PITCH]


def _rows(p, frames: int, width: int) -> List[List[float]]:
    if frames == 0:
        return []
    flat = p[:frames * width]
    return [flat[i * width:(i + 1) * width] for i in range(frames)]


def _take(t: KjarniNoteTranscription) -> NoteTranscription:
    try:
        notes = []
        for i in range(t.len):
            n = t.notes[i]
            bends = n.bends[:n.bends_len] if n.bends_len else []
            notes.append(Note(n.start, n.end, n.pitch, n.amplitude, bends))
        return NoteTranscription(notes, t.duration_secs)
    finally:
        _lib.kjarni_note_transcription_free(t)


def _take_frames(f: KjarniNoteFrames) -> NoteFrames:
    try:
        return NoteFrames(_rows(f.note, f.frames, _KEYS), _rows(f.onset, f.frames, _KEYS),
                          _rows(f.contour, f.frames, _CONTOUR_BINS), f.first_frame)
    finally:
        _lib.kjarni_note_frames_free(f)


class NoteStream:
    """Note frames over a live stream: push samples as they arrive, in any
    amounts. Each frame comes about 116 ms after its audio."""

    def __init__(self, handle: c_void_p):
        self._handle = handle

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_notes_stream_free(self._handle)
            self._handle = None

    def push(self, samples: Sequence[float]) -> NoteFrames:
        """The frames these samples make ready, often none."""
        buf = _float_buffer(samples)
        out = KjarniNoteFrames()
        code = _lib.kjarni_notes_stream_push(self._handle, buf, len(buf), byref(out))
        frames = _take_frames(out)
        check_error(code)
        return frames


class NoteTranscriber:
    """Which notes are played in a recording (piano, guitar, voice...), with
    Basic Pitch (155 KB, CPU), as Spotify's basic-pitch finds them.

    Example:
        >>> notes = NoteTranscriber()
        >>> song = notes.transcribe("piano.wav")
        >>> for n in song.notes:
        ...     print(f"{n.start:.2f} {n.name}")
        >>> song.write_midi("piano.mid")
    """

    def __init__(self, onset_threshold: float = 0.5, frame_threshold: float = 0.3,
                 min_note_ms: float = 127.7, min_frequency: Optional[float] = None,
                 max_frequency: Optional[float] = None, melodia: bool = True,
                 quiet: bool = False):
        """Load the model, downloading it (155 KB) on first use.

        Args:
            onset_threshold: A note starts where an onset peak reaches this, from 0 to 1;
                lower finds more notes, and more that are not there
            frame_threshold: A note lasts while its activity stays at or above this
            min_note_ms: Notes shorter than this are dropped
            min_frequency: Notes below this frequency in Hz are ignored
            max_frequency: Notes at or above this frequency in Hz are ignored
            melodia: Also find notes in the activity left after the onsets
            quiet: Suppress download progress
        """
        for name, hz in (("min_frequency", min_frequency), ("max_frequency", max_frequency)):
            if hz is not None and hz <= 0:
                raise ValueError(f"{name} must be above 0")
        config = _lib.kjarni_notes_config_default()
        config.onset_threshold = onset_threshold
        config.frame_threshold = frame_threshold
        config.min_note_ms = min_note_ms
        config.min_frequency = min_frequency or 0.0
        config.max_frequency = max_frequency or 0.0
        config.melodia = 1 if melodia else 0
        config.quiet = 1 if quiet else 0
        self._handle = c_void_p()
        check_error(_lib.kjarni_notes_new(byref(config), byref(self._handle)))

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.kjarni_notes_free(self._handle)
            self._handle = None

    def transcribe(self, path: Union[str, os.PathLike]) -> NoteTranscription:
        """The notes in an audio file (WAV, MP3, FLAC, OGG and others)."""
        out = KjarniNoteTranscription()
        code = _lib.kjarni_notes_transcribe_file(self._handle, os.fspath(path).encode("utf-8"), byref(out))
        result = _take(out)
        check_error(code)
        return result

    def transcribe_audio(self, samples: Sequence[float], sample_rate: int) -> NoteTranscription:
        """The notes in mono samples in -1..1 at any sample rate."""
        buf = _float_buffer(samples)
        out = KjarniNoteTranscription()
        code = _lib.kjarni_notes_transcribe_audio(self._handle, buf, len(buf), sample_rate, byref(out))
        result = _take(out)
        check_error(code)
        return result

    def frames(self, path: Union[str, os.PathLike]) -> NoteFrames:
        """The raw frames of an audio file."""
        out = KjarniNoteFrames()
        code = _lib.kjarni_notes_frames_file(self._handle, os.fspath(path).encode("utf-8"), byref(out))
        result = _take_frames(out)
        check_error(code)
        return result

    def frames_audio(self, samples: Sequence[float], sample_rate: int) -> NoteFrames:
        """The raw frames of mono samples at any sample rate."""
        buf = _float_buffer(samples)
        out = KjarniNoteFrames()
        code = _lib.kjarni_notes_frames_audio(self._handle, buf, len(buf), sample_rate, byref(out))
        result = _take_frames(out)
        check_error(code)
        return result

    def stream(self, sample_rate: int = 22050) -> NoteStream:
        """A live stream of mono audio at `sample_rate`. It outlives the transcriber."""
        handle = c_void_p()
        check_error(_lib.kjarni_notes_stream_new(self._handle, sample_rate, byref(handle)))
        return NoteStream(handle)
