# Test fixtures

## gettysburg_40s.mp3

The first 40 seconds of a LibriVox reading of the Gettysburg Address: the
LibriVox notice, the title and date, then "Four score and seven years ago our
fathers brought forth on this continent a new nation…". Mono, 16 kHz, 32 kb/s
MP3.

whisper-small ends the first 30-second window after the notice, five seconds
before the window's audio does, so it checks that speech after an early end is
still transcribed.

**Provenance:** `gettysburg_address_64kb.mp3` from
[archive.org/details/gettysburg_johng_librivox](https://archive.org/details/gettysburg_johng_librivox).
LibriVox recordings are in the public domain, as is Lincoln's text.

## speech.wav

A ~11 second excerpt of John F. Kennedy's 1961 inaugural address:

> And so my fellow Americans, ask not what your country can do for you,
> ask what you can do for your country.

16-bit PCM, mono, 16 kHz — the format Whisper expects, so no resampling
happens before the model sees it.

**Provenance:** taken from [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
(`samples/jfk.wav`), where it serves the same purpose. The recording is a work
of the United States federal government and is in the public domain, which is
why it is safe to redistribute inside this repository.

Used by the `#[ignore]`d integration tests in
`crates/kjarni/src/transcriber/tests.rs`, which assert that the transcription
contains a known phrase. Content assertions are deliberate: a decode that
produces fluent nonsense still passes an "is not empty" check.

Run them with:

```bash
cargo test -p kjarni transcriber -- --ignored
```

They need the `whisper-small` weights, which download on first use.

## two_speakers.flac

35 seconds with two speakers, for speaker diarization: `speech.wav` (Kennedy,
0–11 s), half a second of silence, 19.5–37 s of `gettysburg_40s.mp3` (the
LibriVox reader, "Four score and seven years ago…"), half a second of
silence, then the first 5.5 s of `speech.wav` again, so the first speaker
returns after the second. 16-bit FLAC, mono, 16 kHz.

**Provenance:** made from the two files above, both in the public domain.

Used by `crates/kjarni-models/tests/nemotron_diarization.rs`.

## korean_fleurs.flac

16 seconds of Korean read aloud, with Latin names, numbers and brackets in
the text: "108 접시의 Chhappan Bhog(힌두교에서는 신에게 바치는 단것, 과일, 견과류, 요리 등
56가지 다른 먹을거리들)가 Baba Shyam에게 차려졌습니다." 16-bit FLAC, mono, 16 kHz.

**Provenance:** `12210668677626112210.wav` from the `ko_kr` dev split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022),
converted to 16-bit FLAC. FLEURS is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Used by `crates/kjarni-models/tests/qwen3_forced_aligner.rs` and the
Qwen3-ASR Korean word-time test in `crates/kjarni/src/transcriber/tests.rs`.

## japanese_fleurs.flac

12 seconds of Japanese read aloud, with a number written with a comma:
"日本には約7,000の島々があり、その最大は本州列島で、世界で7番目に大きい島とされています。"
24-bit FLAC, mono, 16 kHz.

**Provenance:** `10411584430488337925.wav` from the `ja_jp` dev split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022),
converted from 32-bit float to 24-bit FLAC; transformers' aligner gives the
same word times on either. FLEURS is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Used by `crates/kjarni-models/tests/qwen3_forced_aligner.rs`.
