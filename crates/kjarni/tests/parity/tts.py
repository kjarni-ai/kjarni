"""Writes what Kokoro's PyTorch code says for Kokoro-82M, from hexgrad's own
repository; read by crates/kjarni-models/tests/kokoro.rs.

    python tts.py   # torch, transformers, kokoro 0.9.4, misaki[en] 0.9.4, spacy en_core_web_sm

Five sentences, each in an American voice with misaki's American phonemes and
in a British voice with its British ones, at speed 1, in float32 on the CPU.
For each: the token ids, every duration, F0 and energy, and every 193rd
sample of the audio.

The vocoder's harmonic source adds Gaussian noise. It is passed in, drawn by
`gaussian` below, which Kjarni's `gaussian_noise` draws the same way; the
random initial phase SineGen also draws never reaches the output. The first
frame of the source's STFT is symmetric, so its spectrum is real, but the FFT
leaves rounding noise in its imaginary part, and where the real part is
negative that noise alone decides whether the phase is π or -π. It is set to
zero here, as Kjarni has it. The file records the repository's commit, the
weights' SHA-256 and the library versions.

The same code on one thread rather than all of them rounds differently, and
that difference grows through the LSTMs into F0 and, through the phase of the
harmonic source, into the audio. Each case records how far PyTorch on one
thread is from its own reference, the spread any other implementation can be
held to.
"""
import hashlib
import json
import math
import os
import re
from importlib.metadata import version
from unittest import mock

import numpy as np
import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from kokoro import KModel
from kokoro.istftnet import TorchSTFT
from misaki import en, espeak

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "hexgrad/Kokoro-82M"
CHECKPOINT = "kokoro-v1_0.pth"
# voice: misaki's British English or not
VOICES = {"af_heart": False, "bm_george": True}
SENTENCES = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog.",
    "Kjarni runs transformer models locally, with no Python and no network after the first download.",
    "On the third of March, the temperature fell to minus twelve degrees; nobody seemed surprised!",
    "Text to speech turns written words into sound. A small model like this one can read a "
    "document aloud, voice the subtitles of a film, or describe a picture for someone who "
    "cannot see it, all on an ordinary laptop.",
]
AUDIO_STRIDE = 193
MASK = (1 << 64) - 1


def gaussian(seed, n):
    """SplitMix64 and the Box-Muller transform, as Kjarni's gaussian_noise."""
    state = seed & MASK
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, 2):
        u = []
        for _ in range(2):
            state = (state + 0x9E3779B97F4A7C15) & MASK
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
            z ^= z >> 31
            u.append((z >> 11) * (1.0 / (1 << 53)))
        r = math.sqrt(-2.0 * math.log(1.0 - u[0]))
        a = 2.0 * math.pi * u[1]
        out[i] = r * math.cos(a)
        if i + 1 < n:
            out[i + 1] = r * math.sin(a)
    return out


def transform(self, x):
    spec = torch.stft(x, self.filter_length, self.hop_length, self.win_length,
                      window=self.window.to(x.device), return_complex=True)
    first = spec[..., 0].real
    spec[..., 0] = torch.complex(first, torch.zeros_like(first))
    return torch.abs(spec), torch.angle(spec)


def floats(values):
    """float32 values, each written with the fewest digits that read back
    as itself."""
    return [float(str(v)) for v in np.asarray(values, dtype=np.float32).reshape(-1)]


def synthesize(model, phonemes, pack, seed):
    prosody = {}

    def randn_like(t, *args, **kwargs):
        # The harmonics' noise; the other draw, `noise_source`, is unused.
        if t.shape[-1] == 1:
            return torch.zeros_like(t)
        return torch.from_numpy(gaussian(seed, t.numel())).reshape(t.shape)

    original = model.predictor.F0Ntrain

    def f0ntrain(x, s):
        prosody["f0"], prosody["energy"] = original(x, s)
        return prosody["f0"], prosody["energy"]

    with torch.no_grad(), mock.patch("torch.randn_like", randn_like), \
            mock.patch.object(TorchSTFT, "transform", transform), \
            mock.patch.object(model.predictor, "F0Ntrain", f0ntrain):
        out = model(phonemes, pack[len(phonemes) - 1], speed=1, return_output=True)
    return out, prosody


def snr_db(got, want):
    error = np.sum((got.astype(np.float64) - want) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(np.sum(want.astype(np.float64) ** 2) / error))


def main():
    torch.set_grad_enabled(False)
    path = snapshot_download(REPO, allow_patterns=["config.json", CHECKPOINT]
                             + [f"voices/{v}.pt" for v in VOICES])
    with open(os.path.join(path, CHECKPOINT), "rb") as f:
        weights = hashlib.sha256(f.read()).hexdigest()
    model = KModel(repo_id=REPO, config=os.path.join(path, "config.json"),
                   model=os.path.join(path, CHECKPOINT)).eval()

    cases = []
    for voice, british in VOICES.items():
        g2p = en.G2P(trf=False, british=british,
                     fallback=espeak.EspeakFallback(british=british), unk="")
        pack = torch.load(os.path.join(path, "voices", f"{voice}.pt"), weights_only=True)
        for text in SENTENCES:
            seed = len(cases)
            phonemes = g2p(text)[0]
            out, prosody = synthesize(model, phonemes, pack, seed)
            ids = [i for i in map(model.vocab.get, phonemes) if i is not None]
            audio = out.audio.numpy()
            cases.append({
                "voice": voice,
                "text": text,
                "phonemes": phonemes,
                "seed": seed,
                "ids": [0, *ids, 0],
                "durations": out.pred_dur.tolist(),
                "f0": floats(prosody["f0"]),
                "energy": floats(prosody["energy"]),
                "samples": len(audio),
                "audio": floats(audio[::AUDIO_STRIDE]),
            })
            print(voice, len(phonemes), "phonemes,", len(audio), "samples:", phonemes)
            cases[-1]["pack"] = pack

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for case in cases:
        out, prosody = synthesize(model, case["phonemes"], case.pop("pack"), case["seed"])
        f0 = np.abs(prosody["f0"].numpy().reshape(-1) - np.array(case["f0"], dtype=np.float32))
        audio = out.audio.numpy()[::AUDIO_STRIDE]
        case["one_thread"] = {
            "durations_equal": out.pred_dur.tolist() == case["durations"],
            "f0_max_difference": float(f0.max()),
            "audio_max_difference": float(np.abs(audio - case["audio"]).max()),
            "audio_snr_db": round(snr_db(audio, np.array(case["audio"], dtype=np.float32)), 1),
        }
        print(case["voice"], case["seed"], "on one thread:", case["one_thread"])
    torch.set_num_threads(threads)

    doc = {
        "model": "kokoro-82m",
        "source": {"repo": REPO, "commit": HfApi().model_info(REPO).sha,
                   "checkpoint": CHECKPOINT, "weights_sha256": weights},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "kokoro": version("kokoro"), "misaki": version("misaki")},
        "threads": threads,
        "speed": 1,
        "audio_stride": AUDIO_STRIDE,
        "cases": cases,
    }
    text = json.dumps(doc, indent=1, ensure_ascii=False)
    # Lists of numbers on one line each.
    text = re.sub(r"\[\s*\n\s*([-0-9.e+,\s]+?)\s*\]",
                  lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", text)
    with open(os.path.join(HERE, "kokoro-82m.json"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
