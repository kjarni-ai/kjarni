"""Reference values for tests/ecapa.rs.

SpeechBrain's own ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, through
EncoderClassifier.encode_batch, one CPU thread) on the fixtures, and a check
that kjarni-ai/ecapa-voxceleb's model.safetensors holds the checkpoint's
weights.

    pip install speechbrain==1.0.3 torch torchaudio soundfile huggingface_hub safetensors
    python ecapa_reference.py
"""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

# speechbrain 1.0.3 asks torchaudio for its backends, which torchaudio 2.9
# no longer lists; audio is read with soundfile here.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from speechbrain.inference.speaker import EncoderClassifier

torch.set_num_threads(1)
source = snapshot_download("speechbrain/spkrec-ecapa-voxceleb")
model = EncoderClassifier.from_hparams(source=source, savedir=source, run_opts={"device": "cpu"})

ckpt = torch.load(f"{source}/embedding_model.ckpt", map_location="cpu")
ours = load_file(hf_hub_download("kjarni-ai/ecapa-voxceleb", "model.safetensors"))
floats = {k: v for k, v in ckpt.items() if v.is_floating_point()}
assert set(floats) == set(ours) and all(torch.equal(floats[k], ours[k]) for k in floats)
print("model.safetensors holds the checkpoint's weights")

fixtures = Path(__file__).resolve().parents[2] / "kjarni/tests/fixtures"
speech, sr = sf.read(fixtures / "speech.wav", dtype="float32")
assert sr == 16000
two, sr = sf.read(fixtures / "two_speakers.flac", dtype="float32")
assert sr == 16000

clips = {
    "speech": speech,
    "two_0_4": two[0:4 * 16000],
    "two_20_24": two[20 * 16000:24 * 16000],
    "min": speech[16000:16800],
}
embeddings = {}
for name, clip in clips.items():
    e = model.encode_batch(torch.from_numpy(np.ascontiguousarray(clip))[None]).squeeze().double().numpy()
    embeddings[name] = e
    print(f"{name}: samples {len(clip)}, norm {np.linalg.norm(e):.4f}, first {[round(float(v), 4) for v in e[:4]]}, "
          f"[100] {e[100]:.4f}, [191] {e[191]:.4f}")
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
names = list(embeddings)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        print(f"cosine {a} {b}: {cos(embeddings[a], embeddings[b]):.4f}")
