"""Reference values for the Beat This! tests, from beat_this 1.1.0 (CPJKU).

usage: beat_this_reference.py FINAL0_CKPT SMALL0_CKPT OUT_JSON

Reads crates/kjarni/tests/fixtures/drums_120bpm.wav (made by
beat_this_fixture.py), once and three times over (36 s, so two chunks), and
writes the log-mel spectrogram (every 50th row), each model's beat and
downbeat logits for every frame, and the beat and downbeat times.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from beat_this.inference import Audio2Frames
from beat_this.model.postprocessor import Postprocessor
from beat_this.preprocessing import load_audio

final0, small0, out = sys.argv[1:4]
wav = Path(__file__).resolve().parents[2] / "kjarni" / "tests" / "fixtures" / "drums_120bpm.wav"
signal, sr = load_audio(wav)
assert sr == 22050
post = Postprocessor(type="minimal")


def r(x, d=5):
    return [round(float(v), d) for v in x]


result = {}
for name, audio in [("once", signal), ("thrice", np.concatenate([signal] * 3))]:
    entry = {"samples": len(audio)}
    for model, ckpt in [("final0", final0), ("small0", small0)]:
        a2f = Audio2Frames(checkpoint_path=ckpt)
        spect = a2f.signal2spect(audio, sr)
        if model == "final0":
            entry["frames"] = spect.shape[0]
            entry["spect_rows"] = list(range(0, spect.shape[0], 50))
            entry["spect"] = [r(spect[i]) for i in entry["spect_rows"]]
        beat, downbeat = a2f.spect2frames(spect)
        beats, downbeats = post(beat, downbeat)
        entry[model] = {"beat": r(beat, 4), "downbeat": r(downbeat, 4),
                        "beats": [float(b) for b in beats], "downbeats": [float(d) for d in downbeats]}
    result[name] = entry
json.dump(result, open(out, "w"))
print({k: (v["frames"], len(v["final0"]["beats"]), len(v["final0"]["downbeats"])) for k, v in result.items()})
