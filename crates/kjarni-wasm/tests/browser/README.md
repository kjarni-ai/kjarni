# Browser tests

Loads the built WASM bundle in a real Chromium and checks it works.

```bash
node run.mjs
```

## Why this exists

The other twenty tests for `kjarni-wasm` run the Rust natively. That covers the
engine and misses the artifact: a broken import, a bundle compiled from stale
sources, a binding that only fails through wasm-bindgen's glue. None of those show
up in a native test run.

That is not hypothetical. The live demo served a bundle with no `WasmClassifier`
and no `WasmChat` in it for days while every test was green, because nothing
anywhere loaded the thing people actually download.

Pointed at that stale bundle, this fails the way you would want:

```
FAIL  harness threw: page.evaluate: TypeError: window.__run is not a function
      page errors: The requested module '/pkg/kjarni_wasm.js' does not
                   provide an export named 'WasmChat'
```

## What it checks

- The module graph loads with no page errors
- Every class the bundle is supposed to export is a function, which is the check
  that catches a stale build
- MiniLM returns 384 dimensions
- `doctor` and `physician` score above 0.7, `doctor` and `banana` below 0.4, and
  the first is well clear of the second

The semantic assertions matter more than they look. Dimensions alone would pass on
a bundle returning zeros.

## The TypeScript wrapper

`wrapper.mjs` loads `Kjarni` from `ts/dist`, the class the npm README tells people
to import, and checks `Kjarni.load` and `similarity` twice: served from the page's
own origin, as a bundler does, and from a second origin with CORS headers, as
jsDelivr does. Build the wrapper first (`npm run build` in `ts/`), then:

```bash
node wrapper.mjs
```

Before the wrapper handled the second case, it failed like this:

```
FAIL  Kjarni.load and similarity, from another origin, as a CDN serves it
      (page.evaluate: SecurityError: Failed to construct 'Worker': Script at
       'http://127.0.0.1:43443/dist/worker.js' cannot be accessed from origin
       'http://127.0.0.1:34793'.)
```

## Setup

Needs `crates/kjarni-wasm/pkg` (from `wasm-pack build --target web`), and for
`run-gpu.mjs` `crates/kjarni-wasm/pkg-gpu` (the same with
`-- --no-default-features --features wasm-gpu`):

```bash
npm install && npx playwright install chromium
```

The `.kjq` models are the published ones pinned in `tests/golden/kjq.json`.
`models.mjs` downloads each once into `~/.cache/kjarni-test-models`, the cache the
Rust tests use, and a failed download fails the run.

`run-gpu.mjs` runs on SwiftShader by default, which refuses most of Kjarni's
shaders for their workgroup size and so mostly checks that the refusal is
clean. `KJARNI_WEBGPU=native` runs it on the machine's own GPU instead; that
is the run that checks the shaders, Kokoro's decoder among them:

```bash
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build --release --target web \
    --out-dir pkg-gpu -- --no-default-features --features wasm-gpu
KJARNI_WEBGPU=native node run-gpu.mjs
```

The cross-encoder it needs, `ms-marco-MiniLM-L-6-v2-q8.kjq`, is pinned with the others.

## No test framework

Same reasoning as the C++ tests. This is a hundred lines of driver against a
dependency people have to install anyway; a framework on top would be more to
install and no clearer to read.
