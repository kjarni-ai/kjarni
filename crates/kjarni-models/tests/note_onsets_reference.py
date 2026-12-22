"""Writes tests/tiny/note-onsets: a tiny onset network with random weights, and
what PyTorch gives for it, for tests/note_onsets.rs.

The network is the onset half of Kong et al. (2020), with the original code's
tensor names, written out here from torch.nn layers.

    pip install torch safetensors numpy
    python note_onsets_reference.py
"""
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

HOP, N_FFT, MELS, KEYS = 160, 512, 34, 6
CHANNELS, WIDTH, HIDDEN = (3, 4, 4, 5), 8, 4
STEP, AHEAD = 4, 3
LONG = 5  # times the audio is played over for the long recording
# The original code gives BatchNorm2d its momentum where PyTorch takes eps.
EPS = 0.01
OUT = Path(__file__).parent / "tiny" / "note-onsets"


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(o, o, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(o, EPS), nn.BatchNorm2d(o, EPS)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        return nn.functional.avg_pool2d(x, (1, 2))


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        for n, (i, o) in enumerate(zip((1, *CHANNELS), CHANNELS), 1):
            setattr(self, f"conv_block{n}", Block(i, o))
        self.fc5 = nn.Linear(CHANNELS[-1] * (MELS >> 4), WIDTH, bias=False)
        self.bn5 = nn.BatchNorm1d(WIDTH)
        self.gru = nn.GRU(WIDTH, HIDDEN, 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * HIDDEN, KEYS)

    def features(self, x):
        for n in range(1, 5):
            x = getattr(self, f"conv_block{n}")(x)
        x = self.fc5(x.transpose(1, 2).flatten(2))
        return torch.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(MELS, EPS)
        self.reg_onset_model, self.velocity_model = Tower(), Tower()
        self.reg_onset_gru = nn.GRU(2 * KEYS, HIDDEN, 1, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(2 * HIDDEN, KEYS)
        self.logmel_extractor = nn.Module()
        # Overlapping triangles, evenly spaced: any weights will do.
        bins = torch.arange(N_FFT // 2 + 1)[:, None]
        centre = torch.linspace(4, N_FFT // 2 - 8, MELS)[None]
        self.logmel_extractor.melW = nn.Parameter((1 - (bins - centre).abs() / 9).clamp(min=0) / 9)

    def features(self, padded):
        """Both towers' features, for audio already padded at its ends."""
        z = torch.stft(padded, N_FFT, HOP, window=torch.hann_window(N_FFT), center=False, return_complex=True)
        mel = (z.abs() ** 2).T @ self.logmel_extractor.melW
        x = 10 * torch.log10(mel.clamp(min=1e-10))[None, None]
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        return self.reg_onset_model.features(x), self.velocity_model.features(x)

    def join(self, a, v):
        return torch.cat((a, a**0.5 * v), 2)

    def whole(self, audio):
        half = N_FFT // 2
        fa, fv = self.features(nn.functional.pad(audio[None], (half, half), mode="reflect")[0])
        a, v = (torch.sigmoid(m.fc(m.gru(f)[0])) for m, f in ((self.reg_onset_model, fa), (self.velocity_model, fv)))
        return torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(self.join(a, v))[0]))[0]

    def live(self, audio):
        """Steps of STEP frames: forward memory carried on, backward memory
        from AHEAD frames past the step."""
        padded = nn.functional.pad(audio, (N_FFT // 2, 0))
        # The last 8 frames still wait for what follows them.
        fa, fv = (f[:, :-8] for f in self.features(padded))
        state, out = {}, []
        for s in range(0, fa.shape[1] - STEP - AHEAD + 1, STEP):
            a, v = (torch.sigmoid(m.fc(step(m.gru, f[:, s:s + STEP + AHEAD], state, m)))
                    for m, f in ((self.reg_onset_model, fa), (self.velocity_model, fv)))
            z = step(self.reg_onset_gru, self.join(a, v), state, "last")
            out.append(torch.sigmoid(self.reg_onset_fc(z))[0, :STEP])
        return torch.cat(out)

    def finished(self, audio):
        """Live, then silence: every frame of the whole recording, the last
        steps hearing what is left of the recording instead of AHEAD frames."""
        half = N_FFT // 2
        fa, fv = self.features(nn.functional.pad(audio, (half, half)))
        frames, state, out = fa.shape[1], {}, []
        for s in range(0, frames, STEP):
            end = min(s + STEP + AHEAD, frames)
            a, v = (torch.sigmoid(m.fc(step(m.gru, f[:, s:end], state, m)))
                    for m, f in ((self.reg_onset_model, fa), (self.velocity_model, fv)))
            z = step(self.reg_onset_gru, self.join(a, v), state, "last")
            out.append(torch.sigmoid(self.reg_onset_fc(z))[0, :STEP])
        return torch.cat(out)


def step(gru, x, state, key):
    for layer in range(gru.num_layers):
        both = []
        for suffix in ("", "_reverse"):
            one = nn.GRU(x.shape[2], HIDDEN, batch_first=True)
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                getattr(one, f"{name}_l0").data = getattr(gru, f"{name}_l{layer}{suffix}").data
            if suffix:
                both.append(one(x.flip(1))[0].flip(1))
            else:
                y = one(x, state.get((key, layer)))[0]
                state[key, layer] = y[:, STEP - 1:STEP].transpose(0, 1).contiguous()
                both.append(y)
        x = torch.cat(both, 2)
    return x


@torch.no_grad()
def main():
    torch.manual_seed(7)
    net = Net().eval()
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.weight.uniform_(0.7, 1.5), m.bias.uniform_(-0.2, 0.5)
            m.running_mean.uniform_(-0.2, 0.2), m.running_var.uniform_(0.02, 0.2)
        elif isinstance(m, nn.GRU):
            for p in m.parameters():
                p.uniform_(-1.2, 1.2)
        elif isinstance(m, nn.Linear):
            m.weight.uniform_(-1.5, 1.5)
    net.bn0.running_mean.uniform_(-35, -25), net.bn0.running_var.uniform_(200, 400)

    # Decaying notes over a little noise, 1.1 s.
    t = torch.arange(17_600) / 16_000
    audio = 0.002 * torch.randn(len(t))
    for i, f in enumerate((220.0, 277.2, 329.6, 440.0, 587.3)):
        since = t - 0.05 - 0.2 * i
        audio += 0.2 * torch.sin(2 * math.pi * f * since) * torch.exp(-6 * since.clamp(min=0)) * (since > 0)

    OUT.mkdir(parents=True, exist_ok=True)
    keep = {k: v.contiguous() for k, v in net.state_dict().items() if "num_batches" not in k}
    save_file(keep, OUT / "model.safetensors")
    whole, live, long = net.whole(audio), net.live(audio), net.whole(audio.repeat(LONG))
    finished = net.finished(audio)
    expected = {"audio": audio, "whole": whole, "live": live, "long": long, "finished": finished}
    save_file({k: v.contiguous() for k, v in expected.items()}, OUT / "expected.safetensors")
    print(whole.shape, live.shape, "values", float(whole.min()), "to", float(whole.max()),
          "spread over time", whole.std(0).tolist())


if __name__ == "__main__":
    main()
