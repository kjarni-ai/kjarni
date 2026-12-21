"""Shared helpers for the golden-value scripts.

Model files come from the Hugging Face Hub at a commit, and every golden file
names that commit and the exact files each folder holds, so the tests rebuild
the same folder (`tests/support/golden.rs`) without Python. Local paths never
reach a golden file: `write` replaces them, and refuses one it can't.
"""
import fnmatch
import json
import os
import shutil

from huggingface_hub import HfApi, snapshot_download

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GOLDEN = os.path.join(ROOT, "tests", "golden")

WEIGHTS = (".safetensors", ".bin")

# Real path of an assembled folder -> its sources, a list of
# {repo, revision, files}; real path of a snapshot folder -> (repo, revision).
_FOLDERS = {}
_SNAPSHOTS = {}


class Snapshot(str):
    """A snapshot folder's path, carrying the repo, the commit and the files
    asked for: the folder itself may hold more, from other downloads."""

    def sources(self):
        return [{"repo": self.repo, "revision": self.revision, "files": self.files}]


def snapshot(repo, patterns):
    """The repo's snapshot folder at its current commit. Only the top-level
    files matching `patterns` count as its contents."""
    path = snapshot_download(repo, allow_patterns=patterns)
    revision = os.path.basename(path)
    listed = HfApi().list_repo_files(repo, revision=revision)
    snap = Snapshot(path)
    snap.repo, snap.revision = repo, revision
    snap.files = sorted(f for f in listed
                        if "/" not in f and any(fnmatch.fnmatch(f, p) for p in patterns))
    _SNAPSHOTS[os.path.realpath(path)] = (repo, revision)
    return snap


def assemble(dst, sources, skip=("tokenizer.json",)):
    """A folder of the files of `sources` (snapshot folders), the first source
    holding a name winning, without the names in `skip` or GGUF files.
    Weights are linked, everything else copied."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    manifest = []
    for src in sources:
        taken = []
        for name in src.files:
            target = os.path.join(dst, name)
            if name in skip or name.endswith(".gguf") or os.path.exists(target):
                continue
            path = os.path.realpath(os.path.join(src, name))
            if name.endswith(WEIGHTS):
                os.symlink(path, target)
            else:
                shutil.copy(path, target)
            taken.append(name)
        if taken:
            manifest.append({"repo": src.repo, "revision": src.revision, "files": taken})
    _FOLDERS[os.path.realpath(dst)] = manifest
    return dst


def portable(value):
    """`value` with every local path replaced by how to get it again: a folder
    by its sources, a file in a snapshot by repo, commit and name, a file in
    this repository by its path from the root."""
    if isinstance(value, Snapshot):
        return {"folder": value.sources()}
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, str) and os.path.isabs(value) and os.path.exists(value):
        real = os.path.realpath(value)
        if real in _FOLDERS:
            return {"folder": _FOLDERS[real]}
        parent = os.path.realpath(os.path.dirname(os.path.abspath(value)))
        if parent in _SNAPSHOTS:
            repo, revision = _SNAPSHOTS[parent]
            return {"file": {"repo": repo, "revision": revision,
                             "path": os.path.basename(value)}}
        if os.path.abspath(value).startswith(ROOT + os.sep):
            return {"repo_path": os.path.relpath(os.path.abspath(value), ROOT)}
        raise ValueError(f"local path in a golden file: {value}")
    return value


def write(name, value):
    """Writes `tests/golden/<name>.json`."""
    os.makedirs(GOLDEN, exist_ok=True)
    path = os.path.join(GOLDEN, name + ".json")
    with open(path, "w") as f:
        json.dump(portable(value), f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    return path
