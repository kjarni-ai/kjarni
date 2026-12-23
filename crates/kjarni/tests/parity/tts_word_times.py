"""Writes when Kokoro's pipeline says each word of the parity sentences is
spoken; read by crates/kjarni-models/tests/kokoro.rs.

    python tts_word_times.py   # misaki[en] 0.9.4 and spacy's en_core_web_sm; no torch

`kokoro-82m.json` beside this file holds, for ten sentences, the phonemes and
every token's duration in frames that Kokoro's PyTorch code gave (tts.py), and
Kjarni's durations equal them. Kokoro's pipeline turns those durations into
word times with misaki's tokens: `KPipeline.join_timestamps` in kokoro 0.9.4
(kokoro/pipeline.py, Apache-2.0), copied below as `join_timestamps`, since
importing kokoro needs torch and the durations are already known. Each
sentence's tokens come from misaki's G2P as tts.py made its phonemes, and are
checked to give exactly those phonemes.
"""
import json
import os
from importlib.metadata import version

from misaki import en, espeak

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "kokoro-82m.json")
OUT = os.path.join(HERE, "kokoro-82m-word-times.json")
BRITISH = {"af_heart": False, "bm_george": True}


def join_timestamps(tokens, pred_dur):
    """kokoro 0.9.4's KPipeline.join_timestamps, on a list of ints: each
    token's start and end in seconds, counted in half-frames."""
    MAGIC_DIVISOR = 80
    times = [None] * len(tokens)
    if not tokens or len(pred_dur) < 3:
        return times
    left = right = 2 * max(0, pred_dur[0] - 3)
    i = 1
    for n, t in enumerate(tokens):
        if i >= len(pred_dur) - 1:
            break
        if not t.phonemes:
            if t.whitespace:
                i += 1
                left = right + pred_dur[i]
                right = left + pred_dur[i]
                i += 1
            continue
        j = i + len(t.phonemes)
        if j >= len(pred_dur):
            break
        start = left / MAGIC_DIVISOR
        token_dur = sum(pred_dur[i:j])
        space_dur = pred_dur[j] if t.whitespace else 0
        left = right + (2 * token_dur) + space_dur
        times[n] = (start, left / MAGIC_DIVISOR)
        right = left + space_dur
        i = j + (1 if t.whitespace else 0)
    return times


def main():
    with open(SOURCE) as f:
        source = json.load(f)
    g2ps = {
        british: en.G2P(trf=False, british=british,
                        fallback=espeak.EspeakFallback(british=british), unk="")
        for british in (False, True)
    }
    cases = []
    for case in source["cases"]:
        phonemes, tokens = g2ps[BRITISH[case["voice"]]](case["text"])
        assert phonemes == case["phonemes"], (phonemes, case["phonemes"])
        for t in tokens:
            t.phonemes = t.phonemes or ""
        joined = "".join(t.phonemes + (" " if t.whitespace else "") for t in tokens).strip()
        assert joined == phonemes, (joined, phonemes)
        # Every phoneme is in Kokoro's vocabulary, so a token's phonemes are as
        # many ids as characters, as join_timestamps counts them.
        assert len(case["ids"]) == len(phonemes) + 2, case["text"]
        times = join_timestamps(tokens, case["durations"])
        cases.append({
            "voice": case["voice"],
            "text": case["text"],
            # Every token, with the space after it; a token with no phonemes
            # has no times.
            "tokens": [
                {"text": t.text, "phonemes": t.phonemes, "whitespace": t.whitespace,
                 "start": ts[0] if ts else None, "end": ts[1] if ts else None}
                for t, ts in zip(tokens, times)
            ],
        })
    out = {
        "source": "kokoro-82m.json",
        "versions": {"misaki": version("misaki"), "kokoro_join_timestamps": "0.9.4"},
        "cases": cases,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for c in cases:
        print(c["voice"], len(c["tokens"]), "tokens:", c["text"][:50])


if __name__ == "__main__":
    main()
