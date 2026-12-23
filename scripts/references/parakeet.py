"""Reference for crates/kjarni-models/tests/parakeet.rs: NVIDIA's Parakeet TDT
0.6B v3 in transformers, float32 on the CPU, on the lossless fixtures.

For each recording: the normalized log-mel features (shape and some entries),
the encoder output after its projection to the decoder's width (shape, every
frame's norm and some entries), and greedy TDT decoding as `generate` does it:
each step's token and duration, the frame each token is emitted at, and the
text.

Needs transformers 5.6 or later, which has ParakeetForTDT; make.py pins 4.57,
so this one runs on its own:

    pip install torch soundfile "transformers>=5.6"
    python parakeet.py WORK_DIR   (writes tests/golden/parakeet.json)
"""
import os
import sys
import warnings

import numpy as np
import soundfile
import torch
import transformers
from transformers import AutoProcessor, ParakeetForTDT

from _common import snapshot, write

warnings.filterwarnings("ignore")

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "kjarni", "tests", "fixtures")
REPO = "nvidia/parakeet-tdt-0.6b-v3"
FILES = ["config.json", "generation_config.json", "processor_config.json",
         "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
CLIPS = ["speech.wav", "two_speakers.flac"]
# Feature and encoder frames whose entries are pinned, counted from the start
# and the end.
ROWS = [0, 1, 7, -2, -1]
COLS = 8


def rows(m):
    return {str(r): [float(x) for x in m[r, :COLS]] for r in ROWS}


def main(out):
    snap = snapshot(REPO, FILES)
    proc = AutoProcessor.from_pretrained(snap)
    model = ParakeetForTDT.from_pretrained(snap, dtype=torch.float32).eval()
    vocab = model.config.vocab_size
    result = {"transformers": transformers.__version__, "torch": torch.__version__,
              "dir": snap, "clips": {}}
    for name in CLIPS:
        path = os.path.abspath(os.path.join(FIXTURES, name))
        audio, rate = soundfile.read(path, dtype="float32")
        assert rate == 16000 and audio.ndim == 1, (name, rate, audio.shape)
        inputs = proc(audio, sampling_rate=16000, return_tensors="pt")
        valid = int(inputs.attention_mask.sum())
        feats = inputs.input_features[0, :valid].numpy()
        with torch.no_grad():
            enc = model.get_audio_features(input_features=inputs.input_features,
                                           attention_mask=inputs.attention_mask)
            frames = int(enc.attention_mask.sum())
            projected = enc.pooler_output[0, :frames].numpy()
            gen = model.generate(**inputs)
        ids = gen.sequences[0].tolist()
        durations = gen.durations[0].tolist()
        # sequences starts with the decoder start token; each later step is
        # one token and how many frames it moved on.
        steps, frame, emitted = [], 0, []
        for token, duration in zip(ids[1:], durations[1:]):
            steps.append([token, duration])
            if token != model.config.blank_token_id:
                emitted.append([token, frame])
            frame += duration
        text = proc.decode([t for t, _ in emitted], skip_special_tokens=True)
        result["clips"][name] = {
            "audio": path,
            "samples": len(audio),
            "features": {"shape": list(feats.shape), "rows": rows(feats),
                         "sum": float(feats.sum(dtype=np.float64))},
            "encoder": {"shape": list(projected.shape), "rows": rows(projected),
                        "norms": [float(n) for n in np.linalg.norm(projected, axis=1)]},
            "steps": steps,
            "tokens": emitted,
            "text": text,
            "vocab_size": vocab,
        }
        print(name, frames, "frames,", len(emitted), "tokens:", text, file=sys.stderr)
    write("parakeet", result)


if __name__ == "__main__":
    main(sys.argv[1])
