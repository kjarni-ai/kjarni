"""Reference values for the Stem Fission tests, from facebookresearch/stem-fission 1.0.0.

usage: stem_fission_reference.py WEIGHTS_DIR OUT_JSON

Separates the first 6 s of crates/kjarni/tests/fixtures/drums_120bpm.wav
(22,050 Hz mono, so the song is resampled both ways) with v1-Small on the
CPU in float32, in two chunks: 6 s, padded by reflection, and the last 2 s,
padded with zeros. Writes slices of the first chunk's encoder features and
separator masks, and of the stems: each channel's RMS over every 100 ms and
runs of its samples.
"""
import json, sys
from pathlib import Path

import torch
from stem_fission import StemSeparator, load_audio

weights, out = sys.argv[1:3]
wav = Path(__file__).resolve().parents[2] / "kjarni" / "tests" / "fixtures" / "drums_120bpm.wav"
audio, sr = load_audio(wav)
assert sr == 22050
audio = audio[:, : 6 * sr]
separator = StemSeparator.from_pretrained("v1-Small", device="cpu", dtype=torch.float32, weights_dir=weights)
(names, net), = separator.separators.items()

first = {}
encode = separator.encoder.forward
def keep_features(chunk):
    features = encode(chunk)
    first.setdefault("features", features[0])
    return features
separator.encoder.forward = keep_features
transform = net._transform
def keep_masks(spectrum, residuals, embedding):
    masks = transform(spectrum, residuals, embedding)
    first.setdefault("masks", masks[0])
    return masks
net._transform = keep_masks

stems = separator.separate(audio, sr)


def r(x, d=7):
    return [round(float(v), d) for v in x]


FEATURE_FRAMES, FEATURE_LAYERS = [0, 150, 300, 599], [0, 12, 24]
MASK_FRAMES, MASK_BINS = [0, 200, 400, 600, 800], [0, 5, 50, 300, 1024]
WINDOW = 128
OFFSETS = [0, 30000, 66150 - WINDOW // 2, 100000, audio.shape[1] - WINDOW]
BLOCK = sr // 10

features = first["features"]
masks = first["masks"]
result = {
    "samples": audio.shape[1],
    "sample_rate": sr,
    "features": {
        "shape": list(features.shape),
        "frames": FEATURE_FRAMES,
        "layers": FEATURE_LAYERS,
        "values": [[r(features[f, l, :32], 5) for l in FEATURE_LAYERS] for f in FEATURE_FRAMES],
    },
    "masks": {
        "shape": list(masks.shape),
        "frames": MASK_FRAMES,
        "bins": MASK_BINS,
        "values": [[r(masks[:, t, f], 6) for f in MASK_BINS] for t in MASK_FRAMES],
    },
    "stems": {},
    "window": WINDOW,
    "offsets": OFFSETS,
    "block": BLOCK,
}
for name, stem in stems.items():
    result["stems"][name] = [
        {
            "rms": r(stem[c, : stem.shape[1] // BLOCK * BLOCK].view(-1, BLOCK).square().mean(1).sqrt(), 8),
            "samples": [r(stem[c, o : o + WINDOW], 8) for o in OFFSETS],
        }
        for c in range(2)
    ]
json.dump(result, open(out, "w"))
print({name: float(s.square().mean().sqrt()) for name, s in stems.items()}, features.shape, masks.shape)
