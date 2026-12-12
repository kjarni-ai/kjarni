"""Writes a tiny random Kokoro and what Kokoro's PyTorch code makes of two
phoneme strings with it, for tests.rs: the token ids, durations, F0, energy
and every sample of the audio.

    python make.py   # in this folder, with torch, transformers and kokoro 0.9.4

Kokoro's decoder fixes some widths (1024 and 64 channels, and text features
as wide as the style); `TinyDecoder` is the same decoder with them narrower.
Everything else is Kokoro's code as it ships, built from the config below.
Noise and the first STFT frame are as tts.py in crates/kjarni/tests/parity
has them. The weights are saved without hexgrad's `module.` prefixes, and
without the instance norms' affine weights, which hexgrad's checkpoint
lacks too.
"""
import json
import math
import os
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from torch.nn.utils import weight_norm

import kokoro.model
from kokoro.istftnet import AdainResBlk1d, Decoder, Generator, TorchSTFT

torch.manual_seed(0)
MASK = (1 << 64) - 1
STYLE = 128  # KModel splits the voice's style vector at 128

with open(hf_hub_download("hexgrad/Kokoro-82M", "config.json")) as f:
    vocab = json.load(f)["vocab"]
config = {
    "vocab": vocab,
    "n_token": 178,
    "hidden_dim": 16,
    "style_dim": STYLE,
    "n_layer": 2,
    "max_dur": 6,
    "dropout": 0.2,
    "n_mels": 80,
    "text_encoder_kernel_size": 3,
    "plbert": {"hidden_size": 16, "num_attention_heads": 2, "intermediate_size": 32,
               "max_position_embeddings": 64, "num_hidden_layers": 2, "embedding_size": 8},
    "istftnet": {"upsample_rates": [2, 3], "upsample_kernel_sizes": [4, 7],
                 "upsample_initial_channel": 8, "resblock_kernel_sizes": [3, 5],
                 "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
                 "gen_istft_n_fft": 8, "gen_istft_hop_size": 2},
}


class TinyDecoder(Decoder):
    def __init__(self, dim_in, style_dim, dim_out, resblock_kernel_sizes, upsample_rates,
                 upsample_initial_channel, resblock_dilation_sizes, upsample_kernel_sizes,
                 gen_istft_n_fft, gen_istft_hop_size, disable_complex=False):
        nn.Module.__init__(self)
        wide, res = 24, 8
        self.encode = AdainResBlk1d(dim_in + 2, wide, style_dim)
        self.decode = nn.ModuleList(
            [AdainResBlk1d(wide + 2 + res, wide, style_dim) for _ in range(3)]
            + [AdainResBlk1d(wide + 2 + res, upsample_initial_channel, style_dim, upsample=True)])
        self.F0_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1))
        self.N_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1))
        self.asr_res = nn.Sequential(weight_norm(nn.Conv1d(dim_in, res, kernel_size=1)))
        self.generator = Generator(style_dim, resblock_kernel_sizes, upsample_rates,
                                   upsample_initial_channel, resblock_dilation_sizes,
                                   upsample_kernel_sizes, gen_istft_n_fft, gen_istft_hop_size,
                                   disable_complex=disable_complex)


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


with mock.patch.object(kokoro.model, "Decoder", TinyDecoder), \
        mock.patch.object(kokoro.model.torch, "load", lambda *a, **k: {}):
    model = kokoro.model.KModel(repo_id="hexgrad/Kokoro-82M", config=config, model="none").eval()

parts = ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]
weights = {}
with torch.no_grad():
    for part in parts:
        for name, p in getattr(model, part).named_parameters():
            if ".norm.weight" in name or ".norm.bias" in name:
                continue  # AdaIN1d's instance norm: one and zero, and not saved
            if "alpha" in name or name.endswith(("gamma", "LayerNorm.weight", "layer_norm.weight")):
                p.uniform_(0.5, 1.5)
            elif "lstm" in name or "shared" in name:
                p.normal_(0.0, 0.15)
            else:
                p.normal_(0.0, 0.3)
            weights[f"{part}.{name}"] = p
    # Durations from one frame to six, and F0 around 150 Hz, voiced, so the
    # harmonics are heard.
    model.predictor.duration_proj.linear_layer.weight.mul_(25.0)
    model.predictor.F0_proj.weight.mul_(30.0)
    model.predictor.F0_proj.bias.fill_(150.0)
    # Audio below one, as Kokoro's is, rather than several times over.
    model.decoder.generator.conv_post.weight_g.mul_(0.3)
    model.decoder.generator.conv_post.bias.sub_(1.5)
save_file({k: v.detach().contiguous() for k, v in weights.items()}, "model.safetensors")
with open("config.json", "w") as f:
    json.dump(config, f, ensure_ascii=False, indent=1)

# One voice as safetensors, the other as hexgrad ships them, `torch.save`d.
voices = {"tiny_a": torch.randn(32, 1, 2 * STYLE) * 0.5, "tiny_b": torch.randn(32, 1, 2 * STYLE) * 0.5}
save_file({"tiny_a": voices["tiny_a"].contiguous()}, "voices.safetensors")
os.makedirs("voices", exist_ok=True)
torch.save(voices["tiny_b"], "voices/tiny_b.pt")


def synthesize(phonemes, voice, speed, seed):
    prosody = {}
    original = model.predictor.F0Ntrain

    def f0ntrain(x, s):
        prosody["f0"], prosody["energy"] = original(x, s)
        return prosody["f0"], prosody["energy"]

    def randn_like(t, *args, **kwargs):
        if t.shape[-1] == 1:
            return torch.zeros_like(t)
        return torch.from_numpy(gaussian(seed, t.numel())).reshape(t.shape)

    with torch.no_grad(), mock.patch("torch.randn_like", randn_like), \
            mock.patch.object(TorchSTFT, "transform", transform), \
            mock.patch.object(model.predictor, "F0Ntrain", f0ntrain):
        out = model(phonemes, voices[voice][len(phonemes) - 1], speed=speed, return_output=True)
    ids = [i for i in map(model.vocab.get, phonemes) if i is not None]
    return {
        "phonemes": phonemes, "voice": voice, "speed": speed, "seed": seed,
        "ids": [0, *ids, 0],
        "durations": out.pred_dur.tolist(),
        "f0": prosody["f0"].reshape(-1).tolist(),
        "energy": prosody["energy"].reshape(-1).tolist(),
        "audio": out.audio.tolist(),
    }


cases = [
    synthesize("həlˈO wˈɜɹld.", "tiny_a", 1.0, 0),
    synthesize("ðə kwˈɪk bɹˈWn fˈɑks!", "tiny_b", 1.25, 1),
]
with open("expected.json", "w") as f:
    json.dump({"cases": cases}, f, ensure_ascii=False)
for c in cases:
    print(c["phonemes"], c["durations"], len(c["audio"]), "samples, F0", min(c["f0"]), max(c["f0"]))
