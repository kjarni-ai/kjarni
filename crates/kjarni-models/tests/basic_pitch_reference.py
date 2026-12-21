"""Reference values for tests/basic_pitch.rs.

Basic Pitch's original ONNX model (kjarni-ai/basic-pitch, nmp.onnx, copied
unchanged from spotify/basic-pitch) run with onnxruntime on the fixture, and
the same network written out in numpy for windows the ONNX file does not take
(it is fixed at 43,844 samples). The numpy version matches onnxruntime to
about 2e-5 on the full window, which this script also checks. It also checks
that model.safetensors holds the ONNX weights.

    pip install onnx onnxruntime safetensors numpy huggingface_hub
    python basic_pitch_reference.py
"""
import wave
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnx import numpy_helper
from safetensors.numpy import load_file

onnx_path = hf_hub_download("kjarni-ai/basic-pitch", "nmp.onnx")
st = load_file(hf_hub_download("kjarni-ai/basic-pitch", "model.safetensors"))
model = onnx.load(onnx_path)
g = model.graph
init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
# Scalars are stored with shape [1]; the values and types are the same.
assert set(init) == set(st) and all(
    init[k].dtype == st[k].dtype and np.array_equal(init[k].reshape(-1), st[k].reshape(-1)) for k in init)
print("model.safetensors holds the ONNX weights")

convs = [n for n in g.node if n.op_type == "Conv"]
def w(n, i): return init[n.input[i]] if len(n.input) > i and n.input[i] in init else None
roles = {"cqt_imag": convs[0], "cqt_real": convs[1], "lowpass": convs[2],
         "onset_in": convs[-6], "contour_1": convs[-5], "contour_2": convs[-4],
         "note_1": convs[-3], "note_2": convs[-2], "onset_out": convs[-1]}
P = {k: (w(n, 1), w(n, 2)) for k, n in roles.items()}
scale = [init[n.input[1]] for n in g.node if n.op_type == "Mul" and n.input[1] in init
         and init[n.input[1]].shape == (309, 1, 1)][0].reshape(309)

def conv1d(x, k, stride):  # x [L], k [K] -> valid, stride
    K = len(k); n = (len(x) - K) // stride + 1
    idx = np.arange(K)[None, :] + stride * np.arange(n)[:, None]
    return x[idx] @ k
def cqt(x):
    imag_w, imag_b = P["cqt_imag"]; real_w, real_b = P["cqt_real"]; lp, _ = P["lowpass"]
    sig = x.astype(np.float64); octs = []
    for o in range(9):
        stride = 256 >> o
        p = np.pad(sig, 128, mode="reflect")
        K = 256; n = (len(p) - K) // stride + 1
        idx = np.arange(K)[None, :] + stride * np.arange(n)[:, None]
        fr = p[idx]                                       # [frames, 256]
        im = -(fr @ imag_w.reshape(36, 256).T + imag_b)  # [172, 36]
        re = fr @ real_w.reshape(36, 256).T + real_b
        octs.append((re, im))
        sig = conv1d(np.pad(sig, 127), lp.reshape(256), 2)
    re = np.concatenate([o[0] for o in reversed(octs)], 1)[:, -309:]
    im = np.concatenate([o[1] for o in reversed(octs)], 1)[:, -309:]
    return np.sqrt((re * scale) ** 2 + (im * scale) ** 2)  # [172, 309]
def conv2d(x, wt, b, stride, pads):  # x [C,T,F], wt [O,C,kt,kf], pads (t0,f0,t1,f1)
    t0, f0, t1, f1 = pads
    x = np.pad(x, ((0, 0), (t0, t1), (f0, f1)))
    O, C, kt, kf = wt.shape; st, sf = stride
    T = (x.shape[1] - kt) // st + 1; F = (x.shape[2] - kf) // sf + 1
    out = np.zeros((O, T, F))
    for a in range(kt):
        for c in range(kf):
            patch = x[:, a:a + st * T:st, c:c + sf * F:sf]   # [C,T,F]
            out += np.einsum("oc,ctf->otf", wt[:, :, a, c], patch)
    return out + (0 if b is None else b.reshape(-1, 1, 1))
sig = lambda v: 1 / (1 + np.exp(-v)); relu = lambda v: np.maximum(v, 0)
def forward(x):
    x = np.asarray(x, np.float64)
    mag = cqt(x)
    db = 10 * np.log10(mag ** 2 + 1e-10)
    db = db - db.min(); m = db.max(); db = db / m if m != 0 else db * 0
    h = db * 2.480741024017334 - 0.8769183158874512           # [172, 309]
    stack = []
    for s in [-36, 0, 36, 57, 72, 84, 93, 101]:
        z = np.zeros_like(h)
        if s < 0: z[:, -s:] = h[:, :s]
        else: z[:, :h.shape[1] - s] = h[:, s:]
        stack.append(z[:, :264])
    hs = np.stack(stack)                                       # [8, 172, 264]
    c = relu(conv2d(hs, *P["contour_1"], (1, 1), (1, 19, 1, 19)))
    contour = sig(conv2d(c, *P["contour_2"], (1, 1), (2, 2, 2, 2)))
    n = relu(conv2d(contour, *P["note_1"], (1, 3), (3, 2, 3, 2)))
    note = sig(conv2d(n, *P["note_2"], (1, 1), (3, 1, 3, 1)))
    o = relu(conv2d(hs, *P["onset_in"], (1, 3), (2, 1, 2, 1)))
    onset = sig(conv2d(np.concatenate([note, o]), *P["onset_out"], (1, 1), (1, 1, 1, 1)))
    return contour[0], note[0], onset[0]


fixture = Path(__file__).resolve().parents[2] / "kjarni/tests/fixtures/piano_synth.wav"
with wave.open(str(fixture)) as f:
    assert f.getframerate() == 22050 and f.getnchannels() == 1
    audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768

def report(label, outs):
    for name, a in zip(["contour", "note", "onset"], outs):
        a = np.asarray(a, np.float64)
        picks = [(int(t), int(k), float(a[t, k])) for t, k in
                 [np.unravel_index(a.argmax(), a.shape), (a.shape[0] // 2, a.shape[1] // 3), (5, 40)]]
        print(f"{label} {name} {a.shape} mean {a.mean():.7f} picks {[(t, k, round(v, 6)) for t, k, v in picks]}")

N = 43844
s = ort.InferenceSession(onnx_path)
want = s.run([f"StatefulPartitionedCall:{i}" for i in range(3)], {s.get_inputs()[0].name: audio[:N].reshape(1, N, 1)})
want = [a[0] for a in want]
mine = forward(audio[:N])
for a, b in zip(want, mine):
    print("numpy against onnxruntime, max difference", float(np.abs(a - b).max()))
    assert np.abs(a - b).max() < 1e-3
report("full", want)
report("short", forward(audio[11025:11025 + 129 * 256]))
note = want[1]
print("keys held at frame 40 (> 0.5):", [int(k) + 21 for k in np.where(note[40] > 0.5)[0]])
print("keys held at frame 150 (> 0.5):", [int(k) + 21 for k in np.where(note[150] > 0.5)[0]])
