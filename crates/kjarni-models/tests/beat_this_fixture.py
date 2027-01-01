"""A 12 s drum-and-chords loop at 120 bpm, 4/4, first beat at 0.25 s: 22,050 Hz, 16-bit mono."""
import sys, wave
import numpy as np

SR = 22050
N = 12 * SR
t = np.arange(N) / SR
y = np.zeros(N)
rng = np.random.default_rng(7)

def add(at, sig):
    i = int(round(at * SR))
    n = min(len(sig), N - i)
    if n > 0:
        y[i:i + n] += sig[:n]

def kick():
    tt = np.arange(int(0.25 * SR)) / SR
    f = 110 * np.exp(-tt * 18) + 45
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9) * 0.9

def snare():
    tt = np.arange(int(0.18 * SR)) / SR
    return (rng.standard_normal(len(tt)) * 0.5 + np.sin(2 * np.pi * 190 * tt) * 0.4) * np.exp(-tt * 22) * 0.6

def hat():
    tt = np.arange(int(0.05 * SR)) / SR
    noise = rng.standard_normal(len(tt))
    return np.diff(noise, prepend=0) * np.exp(-tt * 80) * 0.15

chords = [[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50]]
def chord(notes, dur):
    tt = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * 440 * 2 ** ((m + 12 - 69) / 12) * tt) for m in notes)
    bass = np.sin(2 * np.pi * 440 * 2 ** ((notes[0] - 12 - 69) / 12) * tt)
    env = np.minimum(1, tt * 40) * np.exp(-tt * 1.2)
    return (s * 0.07 + bass * 0.2) * env

first = 0.25
beat = 0.5
for b in range(int((12 - first) / beat)):
    at = first + b * beat
    pos = b % 4
    if pos == 0:
        add(at, kick() * 1.2)
        add(at, chord(chords[(b // 4) % 4], 2.0))
    elif pos == 2:
        add(at, kick())
    else:
        add(at, snare())
    add(at, hat() * (1.5 if pos == 0 else 1))
    add(at + beat / 2, hat() * 0.7)

y = y / np.max(np.abs(y)) * 0.8
pcm = np.round(y * 32767).astype("<i2")
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
