# Testing Kjarni

There are two ways the tests run, and one rule.

| | What runs | Where | Time |
|---|---|---|---|
| **CI** | every test not marked `#[ignore]`, the binding suites without their heavy tests, the tiny models on a software GPU | GitHub Actions, every pull request | 1–2 h |
| **Nightly** | everything: every `#[ignore]`d model, GPU and parity test, every binding test, ARM under QEMU, the WASM bundles in a browser | `./test-everything.sh` on a machine with a GPU | several hours |

**The rule: a test passes, fails, or says plainly why it did not run.** A
missing golden file, model or GPU is a failure, never a quiet return. The only
tests allowed not to run are those that need hardware the machine lacks (AVX2,
a GPU large enough for a model); they print why, and the nightly report lists
them under "Not run on this machine". On a machine that has the hardware they
run, with no change.

Nothing needs to be set up: no environment variables, no PyTorch, no model
folders. Tests download the models they need, at pinned revisions, and compare
against golden values committed in this repository.

## Which tests to run

| Who | Runs | Downloads |
|---|---|---|
| Anyone, before a pull request | `cargo test --workspace` (what CI runs) | a few small models (MiniLM, the published `.kjq` files) |
| Someone changing one model or kernel | that area's ignored tests: `cargo test --release -p <crate> --test <file> -- --include-ignored` | only that model |
| The nightly run | `./test-everything.sh` | every model in the registry, well over 100 GB |

A test that needs a large model is `#[ignore = "downloads <model>"]`, so CI and
a plain `cargo test` leave it out. When it does run it downloads what it needs,
and a download that fails fails the test. It never skips.

## Running tests

```bash
cargo test -p kjarni-models                  # one crate, what CI runs
cargo test -p kjarni --test seq2seq_from_folder --release -- --include-ignored --nocapture
./test-everything.sh                         # everything (the nightly run)
./test-everything.sh test-release go         # some stages; --list shows them
./test-everything.sh --coverage              # everything, measuring coverage (weekly)
```

Run tests that load models one at a time (`--test-threads=1`, which
`test-everything.sh` does): each one wants the whole machine.

`test-everything.sh` ends with `.test-logs/report.md` (written by
`scripts/test_report.py`):

- every stage and its time;
- **the model table**: each chat and generation model in the registry, on CPU
  and GPU, in float32 against transformers and as GGUF against llama.cpp, with
  the greedy tokens matched and the largest difference, or the reason it was
  not tested (for example "needs about 108 GB of memory, this machine has 64 GB");
- what did not run on this machine, and why;
- failed tests, and tests that skipped for any other reason, which fail the run.

With `--coverage` it also writes `.test-logs/coverage/`: `summary.txt`,
`lcov.info`, an HTML report, and `gaps.md`, the functions no test runs, grouped
by area (CPU kernels, quantised formats, GPU, each model family, ...).

## The nightly run and its results

`scripts/nightly/nightly.sh` tests `origin/main` in its own checkout
(`~/.cache/kjarni-nightly`) with `./test-everything.sh --publish`, which pushes
the report to the **`test-results`** branch: `README.md` (the latest report,
rendered by GitHub) and `history/<date>.json`. On Sundays it adds `--coverage`
and also pushes the coverage gaps to the **`coverage`** branch the same way.
Local paths are removed before anything is pushed; the HTML coverage report
stays on the machine.

To run it every night at 01:00 with systemd (edit the path in the `.service`
file to your clone first):

```bash
mkdir -p ~/.config/systemd/user
cp scripts/nightly/kjarni-nightly.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kjarni-nightly.timer
loginctl enable-linger "$USER"     # so it runs when you are not logged in
journalctl --user -u kjarni-nightly  # its output
```

Or with cron: `0 1 * * * /path/to/kjarni/scripts/nightly/nightly.sh`.

## Where each kind of test goes

| Test | Lives in | Runs in |
|---|---|---|
| Kernel and helper unit tests | `#[cfg(test)]` next to the code | CI |
| Tiny random models (2 layers, ~1 MB, transformers' outputs committed) | `crates/kjarni-models/src/models/<arch>/testdata/`, `crates/kjarni-models/tests/tiny/` | CI (CPU), CI on lavapipe (GPU, names containing `tiny`) |
| Small real models (MiniLM, the published `.kjq` encoders) | integration tests | CI |
| Real models against PyTorch golden values | integration tests with `#[ignore = "downloads <model>"]` | nightly |
| GPU tests | `#[ignore = "GPU required"]` | nightly |
| Every registry decoder against transformers and llama.cpp | `crates/kjarni/tests/registry_decoder_parity.rs` | nightly |
| Bindings (C#, C++, Python, Go) | `crates/kjarni-ffi/bindings/*`, `crates/kjarni-ffi/tests/cpp` | CI without heavy tests, nightly with |
| WASM in a browser | `crates/kjarni-wasm/tests/browser` | CI (CPU), nightly (GPU) |

`#[ignore]` means "not on CI", never "optional": the nightly runs every one
with `--include-ignored`. Always give the reason as `#[ignore = "..."]`.

In the binding suites a heavy test skips only when the `CI` environment
variable is set (GitHub Actions sets it): `heavy` in Python (`tests/_support.py`),
`Heavy.SkipIfSet` in C#, `skipHeavy(t)` in Go, a check of `CI` in C++.

## Golden values

Golden values are what PyTorch (transformers 4.57) or llama.cpp produce for the
same input. They are computed once by a Python script, committed as JSON, and
read by the Rust test. Each golden file names the Hugging Face repo, commit and
files every value came from, so the test runs on exactly those files.

| Golden files | Written by | Read by |
|---|---|---|
| `tests/golden/{pytorch,marian,tokenizers,spm,templates,ner,whisper,seq2seq,chat}.json` | `python scripts/references/make.py` (one script per file in `scripts/references/`) | tests via `tests/support/golden.rs` |
| `tests/golden/parakeet.json` | `python scripts/references/parakeet.py`, on its own: Parakeet needs transformers 5.6 or later | `crates/kjarni-models/tests/parakeet.rs`, `crates/kjarni/tests/parakeet_transcriber.rs` |
| `tests/golden/kjq.json` | by hand: the published `.kjq` files, pinned by commit | `.kjq` tests, the browser tests (`tests/browser/models.mjs`) |
| `crates/kjarni/tests/parity/decoder-*.json`, `gguf-*.json`, the encoder and seq2seq files | `crates/kjarni/tests/parity/make.py`, `decoders.py`, `llamacpp.py`, `speech.py` | `registry_decoder_parity.rs` and the other `crates/kjarni/tests/*parity*.rs` |
| `bench/*.json` | `bench/qwen_logits.py`, `bench/qwen_f32_parity.py`, `bench/encoder_parity.py`, `bench/head_parity.py` | the Qwen and encoder parity tests in `kjarni-models` |
| `tests/fixtures/clip/` | `python bench/clip_reference.py tests/fixtures/clip` | the CLIP tests |
| `crates/kjarni-models/**/testdata/`, `tests/tiny/` | the `make.py` / `seq2seq.py` beside them | the tiny model tests |

Regenerate a golden file only when its script changes, when the pinned
transformers version moves, or when a reference is wrong; commit the JSON with
the script change. The tests never run Python.

## Adding a test

### A unit test (a kernel, a helper)

Put it in a `#[cfg(test)] mod tests` next to the code, with the expected values
written in the test. For numeric kernels, compare against a scalar
implementation or values computed with numpy and pasted in, and say in a
comment where they came from. It runs everywhere; nothing else to do.

### A test against a real model and PyTorch

Worked example: checking a new summarization model, `org/new-summarizer`.

1. **Write the reference.** Add the case to the script in
   `scripts/references/` that covers the area (here `seq2seq.py`), or add a new
   script and list it in `SCRIPTS` in `make.py`. Use `snapshot(repo, files)` to
   get the files at the repo's current commit, run transformers in float32 on
   the CPU, and `write("<name>", out)`. `snapshot` records repo, commit and
   files, so the golden file says what to download.

2. **Generate and commit it.**
   ```bash
   pip install torch "transformers==4.57.*"
   python scripts/references/make.py seq2seq.py
   git add tests/golden/seq2seq.json scripts/references/seq2seq.py
   ```

3. **Write the Rust test.** In an integration test (`crates/<crate>/tests/`):
   ```rust
   #[path = "../../../tests/support/golden.rs"]
   mod golden;

   #[tokio::test]
   #[ignore = "downloads new-summarizer"]
   async fn new_summarizer_matches_transformers() {
       let reference = golden::load("seq2seq");          // tests/golden/seq2seq.json
       let model = &reference["models"]["new-summarizer"];
       let folder = golden::path(&model["dir"]);         // downloads the pinned files
       // load from `folder`, run each case, assert against the reference
   }
   ```
   In a crate's own unit tests (`src/`), the same modules are reachable
   through that crate's `src/test_models.rs`.

   For a model in Kjarni's registry, use `tests/support/registry.rs` instead:
   `registry::ensure(ModelType::X)` returns its folder (safetensors) and
   `registry::ensure_gguf(ModelType::X)` its GGUF, downloading them if needed.
   For a single pinned file, `golden::file(repo, revision, name)`; for a
   folder of files from a repo, `golden::model(repo, revision, &files)`.

4. **Assert, don't skip.** Compare with a tolerance stated as a constant with a
   comment on how it was chosen (the measured difference, and what a wrong
   kernel gives). Print the measured difference with `eprintln!` so the logs
   show it. Never `return` early because something is missing.

5. **Run it**, then let the nightly pick it up (it runs every `#[ignore]`d test):
   ```bash
   cargo test --release -p kjarni --test <file> -- --include-ignored --nocapture
   ```

### A new model in the registry

`every_registry_decoder_has_a_reference` fails until it has golden values, so
adding a chat or generation model means running
`crates/kjarni/tests/parity/decoders.py <name>` (transformers, float32) and, if
the registry has a GGUF for it, `llamacpp.py <name>`, and committing the two
JSON files. The nightly table then has a row for it. A model too large for
float32 on the machine that writes references goes in `GGUF_ONLY`, and the
table says so.

### A GPU test

Mark it `#[ignore = "GPU required"]` and get the adapter with
`WgpuContext::new().await.expect("a GPU adapter")`. Put `tiny` in the name of a
GPU test on a tiny model and CI runs it on lavapipe; raise the count in
`ci.yml` when you add one.

### A test that needs particular hardware

If a test cannot run without a CPU feature or more GPU memory, print one line
saying so, with the reason, and return: for example
`eprintln!("skipping: no AVX2 on this CPU")`. `scripts/test_report.py` lists
these as "not run on this machine" when the reason matches its `MACHINE`
pattern (AVX2, FMA, too large for this GPU, needs about N GB, ...). A skip with
any other reason fails the nightly. Add a pattern there only for a real
hardware limit.

## Environment variables that remain

None is needed to run the tests. These change behaviour on purpose:

| Variable | What it does |
|---|---|
| `KJARNI_CACHE_DIR` | where registry models are downloaded (default `~/.cache/kjarni`) |
| `KJARNI_PARITY_MODELS=gpt2,qwen3.5-0.8b` | limits `registry_decoder_parity` to those models, for a quick check |
| `KJARNI_GPU_EXACT=1` | runs quantised models on the GPU at full precision (a runtime option; the tests do not need it) |
| `KJARNI_LIBRARY` | the native library the Python binding loads |
| `CI` | set by GitHub Actions; the binding suites leave out heavy tests |
| `KJARNI_BENCH_*`, `KJARNI_KJQ_DIR`, `PROFILE_MODEL` | benchmark and profiling tools (`bench.mjs`, `chatbench.mjs`, `profile.mjs`, the Qwen profile), not tests |
