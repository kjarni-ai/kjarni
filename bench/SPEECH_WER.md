# Speech accuracy per language

Word error rate (WER, %) on the [FLEURS](https://huggingface.co/datasets/google/fleurs) test split,
character error rate for Chinese and Japanese. Lower is better. Every model is given the
language, and the reference and transcript are normalised the same way for every model, as
Whisper's evaluation does. A blank cell is a language the model does not take.

Reproduce with `bench/speech_wer.py`. Numbers on a small set are rough: a few points either way
is within noise, and models with published FLEURS results were measured on the whole set with
their own normalisation, so they need not match these.

| Language | Clips | `parakeet-tdt-0.6b-v3` | `qwen3-asr-0.6b` | `whisper-large-v3-turbo` | `whisper-small` |
|---|---|---|---|---|---|
| English | 200 | 6.4 | 5.8 | 6.3 | 9.9 |
| French | 200 | 6.9 | 9.7 | 7.2 | 15.8 |
| German | 200 | 7.6 | 9.0 | 6.9 | 13.1 |
| Spanish | 200 | 5.2 | 6.4 | 4.7 | 7.4 |
| Danish | 200 | 20.1 | 39.3 | 15.1 | 38.7 |
| Swedish | 200 | 17.7 | 36.7 | 11.0 | 25.5 |
| Norwegian | 200 |  |  | 10.6 | 26.9 |
| Finnish | 200 | 15.5 | 50.7 | 10.8 | 29.8 |
| Icelandic | 45 |  |  | 23.0 | 79.3 |
| Czech | 200 | 14.5 | 47.3 | 14.5 | 44.2 |

| Model | Kjarni | Device | Date | Audio | Time |
|---|---|---|---|---|---|
| `parakeet-tdt-0.6b-v3` | 0.9.4 | CPU | 2026-12-22 | 320 min | 12.6 min (25x real time) |
| `qwen3-asr-0.6b` | 0.9.4 | GPU | 2026-12-22 | 320 min | 27.2 min (12x real time) |
| `whisper-large-v3-turbo` | 0.9.4 | GPU | 2026-12-22 | 373 min | 69.8 min (5x real time) |
| `whisper-small` | 0.9.4 | GPU | 2026-12-22 | 373 min | 32.1 min (12x real time) |
