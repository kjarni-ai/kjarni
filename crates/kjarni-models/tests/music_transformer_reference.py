"""Reference values for tests/music_transformer.rs.

Runs the Anticipatory Music Transformer (stanford-crfm/music-small-800k)
through the original code at github.com/jthickstun/anticipation and prints,
as JSON, what the Rust tests compare against:

* the tokens the reference builds for each case before sampling (the
  `z` flag, the prompt interleaved with anticipated notes, and the notes
  still waiting to be anticipated),
* the logits at the end of that sequence, at a spread of ids,
* every note greedy sampling writes, rests included, up to the one past the
  end that stops it (top_p close to zero keeps only the most
  likely token, which makes the reference sampler deterministic).

The model runs with transformers' eager attention: the default SDPA attention
leaves out `scale_attn_by_inverse_layer_idx`, which this model's config sets.
The anticipation repository pins transformers 4.29, which has only eager
attention.

Usage, from a clone of the anticipation repository with its requirements
installed and the model downloaded to MODEL_DIR:

    PYTHONPATH=/path/to/anticipation python music_transformer_reference.py MODEL_DIR
"""

import json
import sys

import torch
from transformers import GPT2LMHeadModel

from anticipation import ops
from anticipation.config import DELTA, TIME_RESOLUTION
from anticipation.convert import compound_to_events
from anticipation import sample
from anticipation.vocab import ANTICIPATE, AUTOREGRESS, CONTROL_OFFSET

# Notes as (start s, duration s, pitch, program); program 128 is drums.
# Eight bars of C major at 120 bpm: a piano melody, piano chords on each bar
# and a drum beat.
MELODY = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 67, 64, 60, 55]
CHORDS = [(48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)] * 2


def song():
    notes = []
    for i, p in enumerate(MELODY):
        notes.append((i * 1.0, 0.9, p, 0))
    for bar, chord in enumerate(CHORDS):
        for p in chord:
            notes.append((bar * 2.0, 1.9, p, 0))
    for beat in range(16):
        notes.append((beat * 0.5 * 2, 0.1, 36, 128))
        notes.append((beat * 0.5 * 2 + 0.5, 0.1, 42, 128))
    return notes


def events(notes):
    compound = []
    for start, dur, pitch, program in sorted(notes, key=lambda n: n[0]):
        compound += [round(TIME_RESOLUTION * start), round(TIME_RESOLUTION * dur), pitch, program, 90]
    return compound_to_events(compound)


def note_list(tokens):
    out = []
    for t, d, n in zip(tokens[0::3], tokens[1::3], tokens[2::3]):
        out.append([t, d - 10000, n - 11000])
    return out


def setup(inputs, controls, start_time, end_time):
    """The sequence generate() builds before its first sampled token."""
    start = int(TIME_RESOLUTION * start_time)
    prompt = ops.pad(ops.clip(inputs, 0, start, clip_duration=False, seconds=False), start)
    future = ops.clip(inputs, start + 1, ops.max_time(inputs, seconds=False),
                      clip_duration=False, seconds=False)
    controls = ops.clip(controls, DELTA, ops.max_time(controls, seconds=False),
                        clip_duration=False, seconds=False)
    z = ANTICIPATE if controls or future else AUTOREGRESS
    tokens, controls = ops.anticipate(prompt, ops.sort(controls + [CONTROL_OFFSET + t for t in future]))
    current = ops.max_time(prompt, seconds=False)
    # generate() then moves anticipated notes due within DELTA of `current`.
    while controls and current >= controls[0] - (CONTROL_OFFSET) - DELTA * TIME_RESOLUTION:
        tokens += controls[:3]
        controls = controls[3:]
    return z, tokens, controls


def model_input(z, tokens):
    history = tokens[max(len(tokens) - 1017, 0):]
    offset = ops.min_time(history, seconds=False)
    history = list(history)
    history[::3] = [t - offset for t in history[::3]]
    return [z] + history


IDS = list(range(0, 55028, 997)) + [10000, 10050, 11060, 11000 + 128 * 32 + 40, 27513, 55025]


def main():
    model = GPT2LMHeadModel.from_pretrained(sys.argv[1], attn_implementation="eager").eval()
    notes = song()
    inputs = events(notes)
    long_song = events([(t + 16.0 * k, d, p, i) for k in range(5) for (t, d, p, i) in notes])
    cases = {
        # Notes before 4 s only: plain continuation.
        "continue": (ops.clip(inputs, 0, 400, clip_duration=False, seconds=False), [], 4.0, 6.0),
        # The whole song, filling 4 s to 6 s: later notes are anticipated.
        "infill": (inputs, [], 4.0, 6.0),
        # A fill that starts at 0 with the whole song ahead of it.
        "from_zero": (inputs, [], 0.0, 1.5),
        # Eighty seconds before the fill: more than the model reads at once,
        # so the window moves on with every note.
        "long": (long_song, [], 80.0, 81.0),
        # A new part for the whole song, as the README's accompaniment: no
        # notes of it yet, every other note a control.
        "accompany": ([], [CONTROL_OFFSET + t for t in inputs], 2.0, 6.0),
    }
    out = {"notes": [list(n) for n in notes], "cases": {}}
    for name, (given, given_controls, start, end) in cases.items():
        z, tokens, controls = setup(list(given), list(given_controls), start, end)
        seq = model_input(z, tokens)
        with torch.no_grad():
            every = model(torch.tensor([seq])).logits[0]
        logits = every[-1]
        # Teacher-forced: the logits at every 64th position for the token that
        # follows there and for the likeliest one.
        positions = []
        for p in range(0, len(seq) - 1, 64):
            top = int(torch.argmax(every[p]))
            positions.append([p, top, [[i, float(every[p, i])] for i in (seq[p + 1], top)]])
        seen = []
        forward = model.forward

        def record(input_ids=None, **kw):
            seen.append(input_ids[0].tolist())
            return forward(input_ids=input_ids, **kw)

        sampled = []
        add_token = sample.add_token

        def keep(*args, **kw):
            token = add_token(*args, **kw)
            sampled.append(list(token))
            return token

        model.forward = record
        sample.add_token = keep
        torch.manual_seed(0)
        sample.generate(model, start, end, inputs=list(given), controls=list(given_controls) or None,
                        top_p=1e-9)
        model.forward = forward
        sample.add_token = add_token
        assert seen[0] == seq, f"{name}: the first model input differs from setup()"
        # The last one starts past the end and is not kept.
        written = [t for tok in sampled[:-1] for t in tok]
        out["cases"][name] = {
            "given": note_list(given),
            "given_controls": note_list([t - CONTROL_OFFSET for t in given_controls]),
            "start": start,
            "end": end,
            "z": z,
            "tokens": tokens,
            "controls": controls,
            "model_input": seq,
            "logits": [[i, float(logits[i])] for i in IDS],
            "argmax": int(torch.argmax(logits)),
            "positions": positions,
            "written": written,
        }
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
