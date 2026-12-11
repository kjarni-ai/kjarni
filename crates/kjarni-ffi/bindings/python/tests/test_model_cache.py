"""Managing the model cache, against a temporary one: folder, bytes on disk,
a partial download, delete, import, and creating a model without downloading
it. Needs no network.

Runs in a fresh interpreter, since it points the process at another cache.
"""
import os
import subprocess
import sys
import textwrap
import unittest

SCRIPT = textwrap.dedent('''
    import os, struct, sys, tempfile
    from kjarni import Embedder, KjarniException, models
    from kjarni._ffi import KjarniError

    NAME = "minilm-l6-v2"

    def write_model(d):
        os.makedirs(d, exist_ok=True)
        header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))
        for n in ("config.json", "tokenizer.json"):
            with open(os.path.join(d, n), "w") as f:
                f.write("{}")

    with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as source:
        models.set_cache_dir(cache)
        assert models.cache_dir() == cache, models.cache_dir()
        folder = models.folder(NAME)
        assert folder.startswith(cache), folder
        assert models.bytes_on_disk(NAME) == 0
        assert not models.delete(NAME)

        os.makedirs(folder)
        with open(os.path.join(folder, "model.safetensors.part"), "wb") as f:
            f.write(b"\\0" * 10)
        assert models.is_partial(NAME)
        assert models.bytes_on_disk(NAME) == 10
        assert models.delete(NAME)
        assert not os.path.exists(folder)

        assert models.auto_download()
        models.set_auto_download(False)
        try:
            Embedder(model=NAME, quiet=True)
            raise AssertionError("created a model that is not downloaded")
        except KjarniException as e:
            assert e.code == KjarniError.MODEL_NOT_DOWNLOADED, (e.code, str(e))
            assert "not downloaded" in str(e), str(e)
        models.set_auto_download(True)

        with open(os.path.join(source, "config.json"), "w") as f:
            f.write("{}")
        try:
            models.import_folder(NAME, source)
            raise AssertionError("imported a folder without weights")
        except KjarniException as e:
            assert e.code == KjarniError.INVALID_CONFIG, e.code
        write_model(source)
        models.import_folder(NAME, source)
        assert models.is_downloaded(NAME)
        assert not models.is_partial(NAME)
        assert models.bytes_on_disk(NAME) > 0
        assert models.delete(NAME)
        models.set_cache_dir(None)
        assert models.cache_dir() != cache
    print("ok")
''')


class ModelCacheTest(unittest.TestCase):
    def test_the_cache_can_be_listed_imported_deleted_and_kept_offline(self):
        here = os.path.dirname(os.path.abspath(__file__))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [os.path.dirname(here), here, os.environ.get("PYTHONPATH", "")]))
        run = subprocess.run([sys.executable, "-c", SCRIPT], env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("ok", run.stdout)


if __name__ == "__main__":
    unittest.main()
