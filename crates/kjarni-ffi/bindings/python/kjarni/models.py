"""The model cache: what is downloaded, and downloads with progress."""

from ctypes import CFUNCTYPE, POINTER, byref, c_char_p, c_int, c_int32, c_uint64, c_void_p
from typing import Callable, NamedTuple, Optional

from ._ffi import _lib, check_error
from .indexer import CancelToken

#: The model ``speakers=True`` loads to tell speakers apart.
SPEAKER_MODEL = "nemotron-diarization"

_PROGRESS_FN = CFUNCTYPE(None, c_char_p, c_uint64, c_uint64, c_uint64, c_void_p)
_lib.kjarni_model_is_downloaded.restype = c_int
_lib.kjarni_model_is_downloaded.argtypes = [c_char_p, POINTER(c_int32)]
_lib.kjarni_model_download_bytes.restype = c_int
_lib.kjarni_model_download_bytes.argtypes = [c_char_p, POINTER(c_uint64)]
_lib.kjarni_model_download.restype = c_int
_lib.kjarni_model_download.argtypes = [c_char_p, _PROGRESS_FN, c_void_p, c_void_p]


class DownloadProgress(NamedTuple):
    """How far a model download has got."""
    #: The file arriving.
    file: str
    #: Its bytes on disk, including any from an earlier, interrupted download.
    file_done: int
    #: Its size; 0 when the server does not say.
    file_total: int
    #: Bytes this download has fetched so far, across all its files.
    done: int


def is_downloaded(name: str) -> bool:
    """Whether the model ``name``, such as "whisper-small", is in the model cache."""
    out = c_int32(0)
    check_error(_lib.kjarni_model_is_downloaded(name.encode("utf-8"), byref(out)))
    return out.value != 0


def download_bytes(name: str) -> int:
    """About how many bytes downloading ``name`` fetches."""
    out = c_uint64(0)
    check_error(_lib.kjarni_model_download_bytes(name.encode("utf-8"), byref(out)))
    return out.value


def download(
    name: str,
    *,
    on_progress: Optional[Callable[[DownloadProgress], None]] = None,
    cancel: Optional[CancelToken] = None,
) -> None:
    """Download ``name`` into the model cache unless it is there, resuming an
    interrupted or cancelled download.

    ``on_progress`` is told about every megabyte. Cancelling ``cancel`` stops
    the download with a ``KjarniException`` and keeps what arrived. An
    exception from ``on_progress`` stops it, through ``cancel`` when given, and
    is raised.
    """
    errors = []
    token = cancel or (CancelToken() if on_progress is not None else None)

    def report(file, file_done, file_total, done, _user_data):
        if errors:
            return
        try:
            on_progress(DownloadProgress(file.decode("utf-8"), file_done, file_total, done))
        except BaseException as e:  # noqa: BLE001, raised after the call
            errors.append(e)
            token.cancel()

    callback = _PROGRESS_FN(report) if on_progress is not None else _PROGRESS_FN()
    code = _lib.kjarni_model_download(
        name.encode("utf-8"), callback, None, token._handle if token is not None else None)
    if errors:
        raise errors[0]
    check_error(code)
