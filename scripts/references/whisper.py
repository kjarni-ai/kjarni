"""Reference for crates/kjarni/tests/transcribe_from_folder.rs: Whisper's
generate(do_sample=False) ids and text, plain and with return_timestamps, in
float32 on the CPU.

usage: python whisper.py WORK_DIR   (writes tests/golden/whisper.json)
"""
import json
import os
import sys
import warnings
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from _common import snapshot, write

warnings.filterwarnings("ignore")

AUDIO = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "kjarni", "tests", "fixtures", "speech.wav")
REPOS = ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-tiny.en",
         "openai/whisper-base.en", "openai/whisper-small"]
FILES = ["*.json", "model.safetensors", "*.txt"]


def main(out):
    wav = os.path.abspath(AUDIO)
    w = wave.open(wav)
    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    result = {"transformers": transformers.__version__, "audio": wav, "models": {}}
    for repo in REPOS:
        snap = snapshot(repo, FILES)
        proc = WhisperProcessor.from_pretrained(snap)
        model = WhisperForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.float32).eval()
        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        cases = {}
        with torch.no_grad():
            for name, kw in {"auto": {}, "timestamps": {"return_timestamps": True}}.items():
                ids = model.generate(feats, do_sample=False, num_beams=1, max_new_tokens=200, **kw)[0].tolist()
                cases[name] = {"ids": ids, "text": proc.decode(ids, skip_special_tokens=True),
                               "with_specials": proc.decode(ids, skip_special_tokens=False)}
        result["models"][repo] = {"dir": snap, "multilingual": model.generation_config.is_multilingual,
                                  "cases": cases}
        print(repo, json.dumps(cases["auto"]["text"]), file=sys.stderr)
    write("whisper", result)


if __name__ == "__main__":
    main(sys.argv[1])
