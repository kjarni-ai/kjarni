"""The model cache: what is downloaded, and downloads with progress."""

from ctypes import CFUNCTYPE, POINTER, byref, c_char_p, c_int, c_int32, c_uint64, c_void_p
from typing import Callable, NamedTuple, Optional

from ._ffi import _lib, check_error, take_string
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
_lib.kjarni_models_cache_dir.restype = c_int
_lib.kjarni_models_cache_dir.argtypes = [POINTER(c_void_p)]
_lib.kjarni_models_set_cache_dir.restype = c_int
_lib.kjarni_models_set_cache_dir.argtypes = [c_char_p]
_lib.kjarni_models_set_auto_download.restype = None
_lib.kjarni_models_set_auto_download.argtypes = [c_int32]
_lib.kjarni_models_auto_download.restype = c_int32
_lib.kjarni_models_auto_download.argtypes = []
_lib.kjarni_model_folder.restype = c_int
_lib.kjarni_model_folder.argtypes = [c_char_p, POINTER(c_void_p)]
_lib.kjarni_model_bytes_on_disk.restype = c_int
_lib.kjarni_model_bytes_on_disk.argtypes = [c_char_p, POINTER(c_uint64)]
_lib.kjarni_model_is_partial.restype = c_int
_lib.kjarni_model_is_partial.argtypes = [c_char_p, POINTER(c_int32)]
_lib.kjarni_model_delete.restype = c_int
_lib.kjarni_model_delete.argtypes = [c_char_p, POINTER(c_int32)]
_lib.kjarni_model_import.restype = c_int
_lib.kjarni_model_import.argtypes = [c_char_p, c_char_p]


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


def cache_dir() -> str:
    """The model cache folder in use: the one :func:`set_cache_dir` set, else
    ``KJARNI_CACHE_DIR``, else the platform's cache folder."""
    out = c_void_p()
    check_error(_lib.kjarni_models_cache_dir(byref(out)))
    return take_string(out)


def set_cache_dir(path: Optional[str]) -> None:
    """Make ``path`` the model cache for this process, for models created
    afterwards; ``None`` goes back to ``KJARNI_CACHE_DIR`` and the default."""
    check_error(_lib.kjarni_models_set_cache_dir(None if path is None else path.encode("utf-8")))


def auto_download() -> bool:
    """Whether creating a model downloads it when it is missing (the default)."""
    return _lib.kjarni_models_auto_download() != 0


def set_auto_download(on: bool) -> None:
    """With ``False``, creating a model that is not downloaded raises a
    ``KjarniException`` with code ``KjarniError.MODEL_NOT_DOWNLOADED`` at once,
    rather than fetching it: download first with :func:`download`."""
    _lib.kjarni_models_set_auto_download(1 if on else 0)


def folder(name: str) -> str:
    """The model's folder in the cache, whether or not it is there."""
    out = c_void_p()
    check_error(_lib.kjarni_model_folder(name.encode("utf-8"), byref(out)))
    return take_string(out)


def bytes_on_disk(name: str) -> int:
    """The bytes in the model's folder, a partial download included."""
    out = c_uint64(0)
    check_error(_lib.kjarni_model_bytes_on_disk(name.encode("utf-8"), byref(out)))
    return out.value


def is_partial(name: str) -> bool:
    """Whether the model's folder holds an interrupted download, which the next
    :func:`download` resumes."""
    out = c_int32(0)
    check_error(_lib.kjarni_model_is_partial(name.encode("utf-8"), byref(out)))
    return out.value != 0


def delete(name: str) -> bool:
    """Delete the model from the cache, a partial download included, and return
    whether there was anything to delete. Raises with
    ``KjarniError.MODEL_IN_USE`` while it is loaded in this process."""
    out = c_int32(0)
    check_error(_lib.kjarni_model_delete(name.encode("utf-8"), byref(out)))
    return out.value != 0


def import_folder(name: str, path: str) -> None:
    """Copy a model into the cache from ``path``, for a machine with no
    connection. ``path`` holds what a download leaves: config.json, the
    tokenizer, and model.safetensors or a sharded index with every shard.
    Raises with ``KjarniError.INVALID_CONFIG`` when files are missing, and
    ``KjarniError.MODEL_IN_USE`` while the model is loaded."""
    check_error(_lib.kjarni_model_import(name.encode("utf-8"), path.encode("utf-8")))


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
