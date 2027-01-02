"""Reference note counts for `takes_have_notes_and_no_runaway` in
music_transformer.rs.

Runs `generate` from github.com/jthickstun/anticipation with
stanford-crfm/music-small-800k on the two requests of #568, once per seed,
and prints as JSON how many notes each take writes:

* "bass": a 16-note melody given as controls, a new part written from 0 s to
  8 s (the reference has no way to ask for an instrument, so the part is
  whatever the model writes),
* "gap": the same melody without 4 s to 8 s given as the part itself, the
  gap written.

top_p is 0.95, as in Kjarni's default.

Usage, as for music_transformer_reference.py:

    PYTHONPATH=/path/to/anticipation python music_transformer_rates.py MODEL_DIR
"""

import json
import sys

import torch
from transformers import GPT2LMHeadModel

from anticipation import ops, sample
from anticipation.config import TIME_RESOLUTION
from anticipation.vocab import CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST, TIME_OFFSET

MELODY = [(0.0, .5, 64), (.5, .5, 64), (1.0, .5, 65), (1.5, .5, 67), (2.0, .5, 67),
          (2.5, .5, 65), (3.0, .5, 64), (3.5, .5, 62), (4.0, .5, 60), (4.5, .5, 60),
          (5.0, .5, 62), (5.5, .5, 64), (6.0, .5, 64), (6.5, .5, 62), (7.0, 1.0, 62),
          (8.0, .5, 64)]
SEEDS = {"bass": range(1, 65), "gap": range(1, 17)}


def tokens(notes):
    out = []
    for start, dur, pitch in sorted(notes):
        out += [TIME_OFFSET + round(TIME_RESOLUTION * start),
                DUR_OFFSET + round(TIME_RESOLUTION * dur), NOTE_OFFSET + pitch]
    return out


def main():
    model = GPT2LMHeadModel.from_pretrained(sys.argv[1], attn_implementation="eager").eval()
    out = {}
    for case, seeds in SEEDS.items():
        if case == "bass":
            inputs, controls = [], [t + CONTROL_OFFSET for t in tokens(MELODY)]
            start, end = 0.0, 8.0
        else:
            inputs, controls = tokens([n for n in MELODY if not 4.0 <= n[0] < 8.0]), []
            start, end = 4.0, 8.0
        given = set(zip(inputs[0::3], inputs[2::3]))
        counts = []
        for seed in seeds:
            torch.manual_seed(seed)
            events, _ = ops.split(sample.generate(model, start, end, inputs=inputs,
                                                  controls=controls, top_p=0.95))
            counts.append(sum(
                1 for t, n in zip(events[0::3], events[2::3])
                if start * TIME_RESOLUTION <= t - TIME_OFFSET < end * TIME_RESOLUTION
                and n != REST and (t, n) not in given))
        out[case] = counts
    print(json.dumps(out))


if __name__ == "__main__":
    main()
