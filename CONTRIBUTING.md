# Contributing to Kjarni

Thanks for helping. The easiest places to start are the issues labelled
[`good first issue`](https://github.com/kjarni-ai/kjarni/labels/good%20first%20issue),
and adding a model: [#140](https://github.com/kjarni-ai/kjarni/issues/140)
walks through it.

## Before you start

Comment on the issue you want to work on, so two people don't do the same work.
For anything larger than a fix (a new architecture, a kernel, a change to an API),
open an issue first and say how you plan to do it.

## Building

```bash
cargo build --release
```

The workspace builds on Linux, macOS and Windows with Rust 1.90 or newer (the
workspace's `rust-version`). The GPU backend uses WebGPU (Vulkan, Metal or DirectX 12),
so no CUDA toolkit is needed.

The crates:

```
crates/
├── kjarni/               # The task API: Embedder, Classifier, Transcriber, Speaker…
├── kjarni-transformers/  # The engine: kernels, attention, GPU shaders, tokenizers
├── kjarni-models/        # Each architecture: BERT, T5, BART, Llama, Qwen, Whisper, Kokoro…
├── kjarni-search/        # BM25, vector and hybrid search
├── kjarni-rag/           # Index writing and reading, chunking, document loading
├── kjarni-ffi/           # The C ABI, and the C#, Go, Python and C++ bindings
├── kjarni-cli/           # The kjarni command
├── kjarni-wasm/          # The WebAssembly build and the kjarni-wasm npm package
└── kjarni-examples/      # Examples
```

The Go module, the NuGet and PyPI packages and the npm package are published from this
repository by CI on release.

## Tests

Many tests load real models: they download weights on first run, take a lot of
memory, and must not run in parallel with each other.

```bash
./test-everything.sh                 # every test there is, one at a time
./test-everything.sh --coverage      # the same, measuring line coverage
./test-everything.sh test-release    # one stage (--list shows them)
cargo test -p kjarni-rag             # one crate
cargo test -- --test-threads=1       # anything that loads a model
```

`./test-everything.sh` runs every test in the repository: the workspace tests
in debug and release with every `#[ignore]`d model and GPU test, the parity
checks against committed PyTorch and llama.cpp values, the C#, C++, Python and
Go binding suites, the CLI smoke test, the NEON kernels under QEMU and the WASM
bundles in a browser. Tests download the models they need themselves, at pinned
revisions; nothing runs PyTorch and no environment variable is needed. It needs
a GPU, Go, .NET 8, CMake, Node, wasm-pack, `qemu-aarch64` and `cargo-zigbuild`.
A full run takes several hours and ends with `.test-logs/report.md`: every
model on CPU and GPU, what this machine cannot run, and the failures.

**[TESTING.md](TESTING.md) explains how the tests are organised and how to add
one**, including where golden values come from and how to regenerate them.

**Tiny models.** Most architectures also have a tiny random checkpoint (two
layers, about 1 MB) with the script that wrote it and transformers' outputs in
`expected.json`: decoders in `crates/kjarni-models/src/models/<arch>/testdata/`,
encoders (`make.py`) and BART, Marian and T5 (`seq2seq.py`) in
`crates/kjarni-models/tests/tiny/`; #333 lists those still missing. They need no downloads, so they
run in every `cargo test`. To add one, build the model from a config with
seeded random weights, record greedy tokens as the argmax of a full forward
pass (not `generate()`), check it on the CPU in a normal test and on the GPU in
one marked `#[ignore = "GPU required"]` with `tiny` in its name. CI runs those
on lavapipe, Mesa's Vulkan driver on the CPU, and fails if fewer run than
before; raise the count in `ci.yml` when you add one. To run them that way:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
    cargo test -p kjarni-models -- --ignored tiny
```

**Registry models.** Every encoder and seq2seq model in the registry has a
PyTorch reference in `crates/kjarni/tests/parity/`, written by `make.py` there,
and `registry_parity.rs` checks it on the CPU and the GPU (run by
`./test-everything.sh`). Adding such a model to the registry means adding it
to `MODELS` in `make.py` and running it; a test that runs in CI fails until
then. Speech models are the same with `speech.py` and
`registry_speech_parity.rs`.

**Tolerances.** Float weights match the reference within 1e-4 on tiny models; a
real model's test states its tolerance next to the assertion. Greedy tokens
match exactly, except at a near-tie, where a test states the margin it allows
and checks the reference's own margin was under it.

**Tests that cannot run** here, for want of a checkpoint or a GPU, print a line
starting `skipping:` and pass. `./test-everything.sh` lists every skip, from any
test runner, and a skip fails the run: `--allow-skips` lists them without
failing.
Tests assert on what is computed, never on how long it took.

## What a pull request needs

- **The tests you run yourself:** `cargo test --workspace`, which is what CI
  runs and downloads only a few small models, plus the `#[ignore]`d tests for
  the part you changed, which download only their own model:
  `cargo test --release -p <crate> --test <file> -- --include-ignored`. You
  don't need every model; the nightly run on a machine with a GPU runs all of
  them (see [TESTING.md](TESTING.md)).
- **A test for every fix**, one that fails without the fix. For model output, the
  reference comes from PyTorch / `transformers`, checked in rather than computed
  in the test.
- **Outputs keep matching PyTorch.** Full-precision weights must give the same
  results as `transformers`, on CPU and GPU. Quantised weights may differ on the
  GPU, but `KJARNI_GPU_EXACT=1` must still match the CPU.
- **No speed regressions.** For a change to a kernel or a hot path, compare against
  `main` on the README models (alternate the two builds on an idle machine) and
  put the numbers in the PR.
- **The checks CI runs:** `cargo fmt --all`, `cargo clippy --workspace`, and both
  WASM builds (CPU-only and WebGPU).
- **Comments say what the code does,** not its history; history goes in the commit
  message.
- **A line in `CHANGELOG.md`** for anything a user would notice.
- **No breaking changes to the C API, the Go binding or the .NET packages.** Programs built against
  the last release must keep working: add functions, enum values and struct
  fields at the end rather than changing what is there.
  `python3 scripts/check_api_compat.py` compares with the latest release, and CI
  runs it. A deliberate break needs the `breaking` label on the PR and an entry
  starting with `**Breaking` under Unreleased in the changelog.

## Benchmarks

Numbers in the README and `bench/BENCHMARKS.md` come from `bench/compare/`. When you
quote a comparison, both engines run the same weights at their best settings, and
the machine is named. Results from other hardware are welcome:
[#153](https://github.com/kjarni-ai/kjarni/issues/153).

## License

Kjarni is dual-licensed under MIT and Apache-2.0. Contributions are accepted under
the same terms.
