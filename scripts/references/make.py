"""Regenerates the golden files in tests/golden/ from PyTorch.

    python scripts/references/make.py            # every script
    python scripts/references/make.py ner.py     # one

Run it by hand when a script changes or when moving to a new pinned
transformers version, then commit tests/golden/. The tests never run it.

Needs torch and transformers 4.57 (the pinned version). Model files go to the
Hugging Face cache; assembled folders go to a temporary work folder that is
deleted afterwards. Each golden file records the commit of every model it read,
and the tests download exactly those files.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import transformers

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "..", "..", "tests", "golden")
PINNED = "4.57."

# script -> the golden file it writes
SCRIPTS = {
    "pytorch.py": "pytorch.json",
    "marian.py": "marian.json",
    "bpe_wordpiece.py": "tokenizers.json",
    "spm.py": "spm.json",
    "templates.py": "templates.json",
    "ner.py": "ner.json",
    "whisper.py": "whisper.json",
    "seq2seq.py": "seq2seq.json",
    "chat.py": "chat.json",
    "cluster.py": "cluster.json",
}


def main(names):
    if not transformers.__version__.startswith(PINNED):
        sys.exit(f"golden files are pinned to transformers {PINNED}x; this is {transformers.__version__}")
    unknown = [n for n in names if n not in SCRIPTS]
    if unknown:
        sys.exit(f"unknown script(s): {', '.join(unknown)}; known: {', '.join(SCRIPTS)}")
    work = tempfile.mkdtemp(prefix="kjarni-golden-")
    # Golden values come from the CPU: transformers' pipeline picks a GPU when it sees one.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    failed = []
    try:
        for script in names or SCRIPTS:
            golden = os.path.join(GOLDEN, SCRIPTS[script])
            before = os.path.getmtime(golden) if os.path.exists(golden) else 0
            start = time.time()
            status = subprocess.run([sys.executable, os.path.join(HERE, script), work], env=env).returncode
            written = os.path.exists(golden) and os.path.getmtime(golden) > before
            if status != 0 or not written:
                failed.append(script)
                print(f"FAIL {script} (exit {status}{'' if written else ', no golden file written'})")
            else:
                print(f"ok   {script} -> tests/golden/{SCRIPTS[script]} {time.time() - start:.0f}s")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if failed:
        sys.exit(f"{len(failed)} script(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main(sys.argv[1:])
