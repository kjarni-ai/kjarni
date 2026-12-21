"""Writes Kokoro-82M in the layout the registry downloads: hexgrad's
checkpoint as model.safetensors, under the names `torch.load` gives it (each
part's weights below `<part>.module.`, weight norm still split into
`weight_g` and `weight_v`); every voice in voices.safetensors, one tensor
each, as hexgrad shapes it; misaki's four English dictionaries, American
and British, gold and silver, in lexicon_en.json; and hexgrad's config.json
with `voices_name` and `lexicon_name` naming those files, which the
download reads to fetch them.

    python scripts/kokoro_safetensors.py OUT_DIR   # torch, safetensors, huggingface_hub, misaki 0.9.4
"""
import json
import os
import sys

import importlib.resources

import misaki.data
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

REPO = "hexgrad/Kokoro-82M"


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    path = snapshot_download(REPO, allow_patterns=["config.json", "kokoro-v1_0.pth", "voices/*.pt"])

    checkpoint = torch.load(os.path.join(path, "kokoro-v1_0.pth"), map_location="cpu",
                            weights_only=True)
    weights = {f"{part}.{name}": t.contiguous()
               for part, state in checkpoint.items() for name, t in state.items()}
    save_file(weights, os.path.join(out, "model.safetensors"))

    voices = {}
    for file in sorted(os.listdir(os.path.join(path, "voices"))):
        if file.endswith(".pt"):
            voices[file[:-3]] = torch.load(os.path.join(path, "voices", file),
                                           weights_only=True).contiguous()
    save_file(voices, os.path.join(out, "voices.safetensors"))

    lexicon = {}
    for name in ("us_gold", "us_silver", "gb_gold", "gb_silver"):
        with importlib.resources.open_text(misaki.data, f"{name}.json") as f:
            lexicon[name] = json.load(f)
    with open(os.path.join(out, "lexicon_en.json"), "w") as f:
        json.dump(lexicon, f, ensure_ascii=False, separators=(",", ":"))

    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    config["voices_name"] = "voices.safetensors"
    config["lexicon_name"] = "lexicon_en.json"
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"{len(weights)} tensors, {len(voices)} voices in {out}")


if __name__ == "__main__":
    main()
