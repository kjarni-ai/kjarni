"""Reference notes for `basic_pitch_notes.rs`, from Spotify's basic-pitch 0.4.0.

    python -m venv venv && venv/bin/pip install --no-deps basic-pitch==0.4.0
    venv/bin/pip install numpy scipy librosa pretty_midi onnxruntime mir_eval resampy scikit-learn
    venv/bin/python crates/kjarni-models/tests/basic_pitch_notes_reference.py

Writes `fixtures/basic_pitch_notes.json`:

- `made_up`: notes from frames built from a formula whose values are exact in
  float32, so Rust can build the same frames and must find the same notes.
- `piano` and `piano_twice`: `basic_pitch.inference.predict` with its defaults
  (ONNX model) on `piano_synth.wav`, and on it played twice in a row, which
  takes four windows. Every 48th frame of the model's stitched output, and the
  notes with their pitch bends.
"""

import json
import pathlib
import sys
import tempfile

import numpy as np
import soundfile as sf

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch import note_creation as nc
from basic_pitch.inference import Model, predict

here = pathlib.Path(__file__).parent
wav = here / "../../kjarni/tests/fixtures/piano_synth.wav"


def made_up_frames():
    """The formula `made_up_frames` in basic_pitch_notes.rs builds."""
    t, keys, bins = 240, 88, 264
    note = np.zeros((t, keys), np.float32)
    onset = np.zeros((t, keys), np.float32)
    contour = np.zeros((t, bins), np.float32)
    # (start, end, key, level in 16ths): overlaps, neighbours, a note with no
    # onset (the melodia pass finds it), a short one, one touching the end.
    notes = [(10, 60, 39, 12), (30, 90, 43, 10), (35, 80, 44, 6), (100, 104, 50, 14),
             (120, 200, 27, 9), (150, 239, 60, 11), (205, 230, 39, 13)]
    with_onset = [True, True, True, True, False, True, True]
    for (s, e, k, lvl), has_onset in zip(notes, with_onset):
        for i in range(s, e):
            # a slow dip in the middle, to below the frame threshold for 3 frames
            dip = 1 if (e - s) > 40 and (s + e) // 2 <= i < (s + e) // 2 + 3 else 0
            note[i, k] = 0.0625 if dip else lvl / 16
            c = 3 * k + ((i - s) // 8) % 3 - 1  # the contour wanders a bin either way
            contour[i, c] = lvl / 16
        if has_onset:
            onset[s, k] = 0.875
            onset[s + 1, k] = 0.5
            if s > 0:
                onset[s - 1, k] = 0.25
    return note, onset, contour


def events(ev):
    return [[float(s), float(e), int(p), float(a), [int(b) for b in bends] if bends else None]
            for s, e, p, a, bends in ev]


def made_up():
    note, onset, contour = made_up_frames()
    raw = nc.output_to_notes_polyphonic(note.copy(), onset.copy(), onset_thresh=0.5, frame_thresh=0.3,
                                        min_note_len=11, infer_onsets=True, max_freq=None, min_freq=None,
                                        melodia_trick=True)
    bent = nc.get_pitch_bends(contour, raw)
    _, ev = nc.model_output_to_notes({"note": note, "onset": onset, "contour": contour},
                                     onset_thresh=0.5, frame_thresh=0.3)
    return {
        "frames": [[int(s), int(e), int(p), float(a)] for s, e, p, a in raw],
        "bends": [[int(x) for x in b] for *_, b in bent],
        "events": events(ev),
    }


def song(audio, name):
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / f"{name}.wav"
        sf.write(path, audio, 22050, subtype="FLOAT")
        out, _, ev = predict(path, Model(ICASSP_2022_MODEL_PATH))
    rows = list(range(0, out["note"].shape[0], 48))
    return {
        "frames": int(out["note"].shape[0]),
        "rows": rows,
        "note": out["note"][rows].round(4).tolist(),
        "onset": out["onset"][rows].round(4).tolist(),
        "contour": out["contour"][rows].round(4).tolist(),
        "events": events(sorted(ev)),
    }


def main():
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == 22050, sr
    doc = {"made_up": made_up(), "piano": song(audio, "piano"),
           "piano_twice": song(np.concatenate([audio, audio]), "twice")}
    out = here / "fixtures/basic_pitch_notes.json"
    out.write_text(json.dumps(doc) + "\n")
    print(out, {k: len(v["events"]) for k, v in doc.items()})


if __name__ == "__main__":
    sys.exit(main())
