"""Reference values for tests/silero_vad.rs, from the official Silero VAD.

    python -m venv venv && venv/bin/pip install --index-url \
        https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
    venv/bin/pip install silero-vad==6.3 soundfile==0.13.1 safetensors numpy
    venv/bin/python crates/kjarni-models/tests/silero_vad_reference.py

The official model is TorchScript (`silero_vad.jit`); torch 2.8 still loads it.
The script first checks that `silero_vad_16k.safetensors`, which Kjarni loads,
holds the same weights, and that the plain network below gives the same
probabilities, then prints the values the Rust tests pin.
"""

import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import silero_vad
from silero_vad import get_speech_timestamps

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "../../kjarni/tests/fixtures")
WEIGHTS = os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad_16k.safetensors")


def fixture(name):
    samples, rate = sf.read(os.path.join(FIXTURES, name), dtype="float32")
    assert rate == 16000 and samples.ndim == 1
    return torch.from_numpy(samples)


def with_silence(samples):
    """One second of silence, the speech, then two seconds of silence."""
    return torch.cat([torch.zeros(16000), samples, torch.zeros(32000)])


def plain_probabilities(w, samples):
    """The network written out: 512 samples a step, with the 64 before them."""
    pad = (-len(samples)) % 512
    x = F.pad(samples, (64, pad))
    h = torch.zeros(1, 128)
    c = torch.zeros(1, 128)
    out = []
    for i in range(64, len(x), 512):
        chunk = x[i - 64 : i + 512].unsqueeze(0)
        y = F.pad(chunk.unsqueeze(1), (0, 64), mode="reflect")
        y = F.conv1d(y, w["stft_conv.weight"], stride=128)
        y = (y[:, :129] ** 2 + y[:, 129:] ** 2).sqrt()
        y = F.relu(F.conv1d(y, w["conv1.weight"], w["conv1.bias"], padding=1))
        y = F.relu(F.conv1d(y, w["conv2.weight"], w["conv2.bias"], stride=2, padding=1))
        y = F.relu(F.conv1d(y, w["conv3.weight"], w["conv3.bias"], stride=2, padding=1))
        y = F.relu(F.conv1d(y, w["conv4.weight"], w["conv4.bias"], padding=1)).squeeze(-1)
        gates = y @ w["lstm_cell.weight_ih"].T + w["lstm_cell.bias_ih"] + h @ w["lstm_cell.weight_hh"].T + w["lstm_cell.bias_hh"]
        i_, f_, g_, o_ = gates.chunk(4, dim=1)
        c = torch.sigmoid(f_) * c + torch.sigmoid(i_) * torch.tanh(g_)
        h = torch.sigmoid(o_) * torch.tanh(c)
        p = torch.sigmoid(F.conv1d(F.relu(h).unsqueeze(-1), w["final_conv.weight"], w["final_conv.bias"]))
        out.append(p.mean().item())
    return np.array(out)


def official_probabilities(model, samples):
    model.reset_states()
    pad = (-len(samples)) % 512
    x = F.pad(samples, (0, pad))
    return np.array([model(x[i : i + 512], 16000).item() for i in range(0, len(x), 512)])


def main():
    model = silero_vad.load_silero_vad()
    jit = {k: v for k, v in model.state_dict().items() if k.startswith("_model.")}
    w = load_file(WEIGHTS)
    pairs = {
        "stft_conv.weight": "_model.stft.forward_basis_buffer",
        "conv1.weight": "_model.encoder.0.reparam_conv.weight",
        "conv1.bias": "_model.encoder.0.reparam_conv.bias",
        "conv2.weight": "_model.encoder.1.reparam_conv.weight",
        "conv2.bias": "_model.encoder.1.reparam_conv.bias",
        "conv3.weight": "_model.encoder.2.reparam_conv.weight",
        "conv3.bias": "_model.encoder.2.reparam_conv.bias",
        "conv4.weight": "_model.encoder.3.reparam_conv.weight",
        "conv4.bias": "_model.encoder.3.reparam_conv.bias",
        "lstm_cell.weight_ih": "_model.decoder.rnn.weight_ih",
        "lstm_cell.weight_hh": "_model.decoder.rnn.weight_hh",
        "lstm_cell.bias_ih": "_model.decoder.rnn.bias_ih",
        "lstm_cell.bias_hh": "_model.decoder.rnn.bias_hh",
        "final_conv.weight": "_model.decoder.decoder.2.weight",
        "final_conv.bias": "_model.decoder.decoder.2.bias",
    }
    for ours, theirs in pairs.items():
        assert torch.equal(w[ours], jit[theirs].reshape(w[ours].shape)), ours
    print("safetensors == official weights")

    for name in ["speech.wav", "two_speakers.flac"]:
        samples = fixture(name)
        if name == "speech.wav":
            samples = with_silence(samples)
        official = official_probabilities(model, samples)
        plain = plain_probabilities(w, samples)
        print(f"\n{name}: {len(official)} frames, plain vs official max diff {np.abs(official - plain).max():.2e}")
        picks = np.linspace(0, len(official) - 1, 12).astype(int)
        print("frames:", [(int(i), round(float(official[i]), 5)) for i in picks])
        print("mean:", round(float(official.mean()), 6))
        for label, options in [
            ("defaults", {}),
            ("max 3 s", {"max_speech_duration_s": 3.0}),
            ("max 3 s, no longest-silence split", {"max_speech_duration_s": 3.0, "use_max_poss_sil_at_max_speech": False}),
            ("threshold 0.7, 500 ms silence, 100 ms pad", {"threshold": 0.7, "min_silence_duration_ms": 500, "speech_pad_ms": 100}),
        ]:
            model.reset_states()
            segments = get_speech_timestamps(samples, model, sampling_rate=16000, **options)
            print(f"segments, {label}:", [(s["start"], s["end"]) for s in segments])


if __name__ == "__main__":
    main()
