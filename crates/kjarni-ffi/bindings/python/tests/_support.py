"""Shared fixtures for the binding tests.

Tests that need a model of several hundred megabytes are marked ``@heavy``.
They skip on CI (GitHub Actions sets ``CI``), so CI runs the rest without
downloading gigabytes on every job; the nightly ``test-everything.sh`` runs them.
"""

import os
import shutil
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPEECH_WAV = ROOT / "crates" / "kjarni" / "tests" / "fixtures" / "speech.wav"
#: Kennedy, a LibriVox reader, then Kennedy again; 35 seconds.
TWO_SPEAKERS = ROOT / "crates" / "kjarni" / "tests" / "fixtures" / "two_speakers.flac"
GETTYSBURG = ROOT / "crates" / "kjarni" / "tests" / "fixtures" / "gettysburg_40s.mp3"
PIANO_WAV = ROOT / "crates" / "kjarni" / "tests" / "fixtures" / "piano_synth.wav"
DRUMS_WAV = ROOT / "crates" / "kjarni" / "tests" / "fixtures" / "drums_120bpm.wav"
PHOTOS = ROOT / "tests" / "fixtures" / "clip" / "photos"

heavy = unittest.skipIf(os.environ.get("CI"), "heavy test, skipped on CI")

_TEST_MODELS = Path.home() / ".cache" / "kjarni-test-models"


def hf_folder(repo: str, revision: str, files: list) -> Path:
    """Files of a Hugging Face repo at one commit, in a folder of their own.

    Downloaded once, into the same cache the Rust tests use
    (``tests/support/golden.rs``). A failed download raises.
    """
    folder = _TEST_MODELS / "py-folders" / f"{repo.replace('/', '--')}-{revision}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        dest = _TEST_MODELS / repo.replace("/", "--") / revision / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with urllib.request.urlopen(url) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out)
            part.rename(dest)
        link = folder / name
        if not link.exists():
            shutil.copyfile(dest, link) if os.name == "nt" else link.symlink_to(dest)
    return folder


class TempDir:
    """A scratch directory removed on exit."""

    def __enter__(self) -> Path:
        self.path = Path(tempfile.mkdtemp(prefix="kjarni_py_"))
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
