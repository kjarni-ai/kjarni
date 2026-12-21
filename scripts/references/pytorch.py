"""Reference for crates/kjarni-transformers/tests/pytorch_weights.rs: every
tensor of real pytorch_model.bin checkpoints as torch.load reads them (shape,
sum, sum of absolute values, first elements).

usage: python pytorch.py WORK_DIR   (writes tests/golden/pytorch.json)
"""
import os
import sys

import torch

from _common import snapshot, write

# Checkpoints written by different torch versions and model families: Marian,
# BART, Whisper and DistilBERT.
REPOS = ["Helsinki-NLP/opus-mt-en-de", "sshleifer/distilbart-cnn-12-6", "openai/whisper-tiny",
         "distilbert/distilbert-base-uncased-finetuned-sst-2-english"]


def main(out):
    result = {"torch": torch.__version__, "checkpoints": []}
    for repo in REPOS:
        path = os.path.join(snapshot(repo, ["pytorch_model.bin"]), "pytorch_model.bin")
        sd = torch.load(path, map_location="cpu", weights_only=True)
        tensors = {}
        for name, t in sd.items():
            if not t.is_floating_point():
                tensors[name] = None
                continue
            f = t.detach().double()
            tensors[name] = {"shape": list(t.shape), "sum": f.sum().item(), "abs_sum": f.abs().sum().item(),
                             "first": t.detach().float().flatten()[:3].tolist()}
        result["checkpoints"].append({"file": path, "tensors": tensors})
        print(repo, len(tensors), file=sys.stderr)
    write("pytorch", result)


if __name__ == "__main__":
    main(sys.argv[1])
