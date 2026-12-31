# Kjarni in the browser

`index.html` covers every capability the WASM bindings expose, in the same order as
the [C++](../../kjarni-ffi/examples/cpp) and C# examples: embeddings, reranking,
classification, search and chat. Speech to text has a page of its own,
`transcribe.html`.

## Running it

Build the bundle, then serve the crate directory — ES modules and WASM will not load
over `file://`:

```bash
cd crates/kjarni-wasm
RUSTFLAGS='-C target-feature=+simd128' \
  wasm-pack build --release --target web -- --no-default-features

python3 -m http.server 8000
# open http://localhost:8000/examples/
```

The page expects `../pkg/kjarni_wasm.js` from that build, and reads `.kjq` models from
the sibling website checkout. Point `MODELS` at wherever yours live.

## Models

| Capability | Model | Size |
| ---------- | ----- | ---- |
| Embeddings, search | all-MiniLM-L6-v2 | 23 MB |
| Reranking | ms-marco-MiniLM-L-6-v2 | 24 MB |
| Classification | distilbert-sentiment | 68 MB |
| Chat | qwen2.5-0.5b-instruct | 501 MB |

Each loads on demand rather than up front, so opening the page costs nothing until
you click. See [`../scripts/README.md`](../scripts/README.md) for creating `.kjq`
files of your own.

## The one thing to get right

**Inference blocks the thread it runs on.** Encoding a handful of sentences takes
milliseconds and is fine on the main thread. Chat takes seconds and is not — the tab
freezes for the whole generation.

This example calls everything directly so the code stays readable, with a
`yieldToPaint()` before each call so the pending state renders first. That is a
mitigation, not a fix. **A real application runs the model in a Web Worker**, posts
prompts to it, and receives tokens back as messages. Nothing in the bindings prevents
this; they are ordinary synchronous calls that work the same inside a worker.

## API

```js
import init, { WasmModel, WasmReranker, WasmClassifier, WasmChat,
                WasmIndexBuilder, WasmSearch, cluster } from "../pkg/kjarni_wasm.js";
await init();

const model = WasmModel.from_quantized(bytes);
const flat  = model.encode(["first", "second"], true);   // one flat Float32Array

const reranker = WasmReranker.load(bytes);
reranker.rerank(query, documents, limit);                // [{ index, score, text }]
reranker.score(query, document);                         // a raw logit

const classifier = WasmClassifier.load(bytes);
classifier.classify(text);                               // [{ label, score, index }]
classifier.labels();

// Zero-shot: labels you choose, with an NLI model such as nli-MiniLM2-L6-H768.
const nli = WasmClassifier.load(nliBytes);
nli.zero_shot(text, ["sizing", "shipping", "price"]);    // [{ label, score, index }]
nli.zero_shot(text, labels, "This review is about {}.", true);  // template, multi-label

const chat = WasmChat.load(bytes, "qwen2.5-0.5b-instruct");
chat.generate(prompt, maxNewTokens, temperature);        // blocks until complete
chat.context_size();
```

`encode` returns every vector concatenated into one array; slice by dimension:

```js
const dim = flat.length / texts.length;
const vec = (i) => flat.subarray(i * dim, (i + 1) * dim);
```

`cluster` groups vectors into themes, no model of its own, largest first:

```js
const flat = model.encode(reviews, true);
cluster(flat, flat.length / reviews.length, 0.6, 0);  // [{ members, representative }]
cluster(flat, dim, 0, 5);                              // stop at 5 clusters instead
```

Search builds an index in the page, then queries it three ways:

```js
const builder = WasmIndexBuilder.new(modelBytes);
docs.forEach((text, i) => builder.add_chunk(text, Array.from(vec(i)), "source", i));

const searcher = WasmSearch.load(modelBytes, builder.finish());
searcher.search_keywords(query, 5);   // BM25
searcher.search_semantic(query, 5);   // embeddings
searcher.search(query, 5);            // hybrid, the default
```

## Translation

`WasmTranslator` runs a Marian (Opus-MT) or T5 model from its files. Text is split
into sentences and each is translated on its own, as the native translator does:

```js
const translator = WasmTranslator.load(configJson, generationConfigJson, safetensors, tokenizerJson);
translator.translate("Where is the train station?", "", false);    // "Wo ist der Bahnhof?"
translator.translate(text, ">>fr<< ", false);  // Opus-MT with several targets
translator.translate(text, "translate English to German: ", true);  // T5, greedy
```

The second argument goes before each sentence. The third picks greedy decoding
over the model's own search (four beams for Opus-MT). `kjarni-ai/opus-mt-en-de` and
the other `kjarni-ai/opus-mt-*` repos have `model.safetensors` and `tokenizer.json`.
A Helsinki-NLP repo has neither. Its `pytorch_model.bin` needs converting, and
`marian_tokenizer_json(sourceSpm, vocabJson)` makes the tokenizer. In a `wasm-gpu`
build, `await WasmGpuTranslator.load(...)` takes the same files and its `translate`
returns a promise.

## Photos and descriptions

`WasmClip` puts images and text in one space, for searching photos by what is
in them. Both vectors come L2-normalized, so their dot product is the cosine:

```js
const clip = WasmClip.load(configJson, preprocessorConfigJson, safetensors, tokenizerJson);
const ctx = canvas.getContext("2d");
const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
const image = clip.embedImage(data, canvas.width, canvas.height); // RGBA or RGB
const query = clip.embedText("a red car");
const score = image.reduce((s, x, i) => s + x * query[i], 0);
```

`kjarni-ai/CLIP-ViT-B-32-laion2B-s34B-b79K` has the four files (605 MB). Alpha is
dropped, as PIL's `convert("RGB")` drops it. In a `wasm-gpu` build,
`await WasmGpuClip.load(...)` runs the image tower on WebGPU, and its
`embedImage` returns a promise. Descriptions are short and stay on the CPU.

## Speech to text

`transcribe.html` transcribes a dropped audio file with Whisper, in a Web Worker
(`transcribe-worker.js`) so the page stays responsive. Serve the crate as above and
open `http://localhost:8000/examples/transcribe.html`, then drop a Whisper `.kjq` and
an audio file. WAV, MP3, FLAC, Ogg (Vorbis or Opus), M4A, WebM and Matroska are
decoded in Rust, as the native library decodes them; anything else the browser can
play is decoded by the browser and resampled to 16 kHz.

Make the model from a Hugging Face checkpoint with the packing script:

```bash
pip install -r scripts/requirements.txt huggingface_hub
hf download openai/whisper-tiny config.json tokenizer.json model.safetensors \
  --local-dir whisper-tiny
python scripts/quantize_model.py --model-dir whisper-tiny --format f32 \
  --output whisper-tiny-f32.kjq
```

`--format f32` keeps the weights as trained, and the transcript is the one the
native library writes, word for word. `--format kjq8` makes the file a quarter of the
size; whisper-small needs it (254 MB instead of 967 MB) to fit in a browser's
memory, and on the clip below differed from full precision by one comma.

| Model | File | Speed, 40 s of English |
| ----- | ---- | ---------------------- |
| whisper-tiny, `f32` | 146 MB | 4.2x real time |
| whisper-base, `f32` | 279 MB | 2.1x real time |
| whisper-small, `kjq8` | 254 MB | 0.5x real time |

Measured in headless Chromium on an Intel Core i7-13700, one thread, on the CPU.

### On the GPU

A `wasm-gpu` build (`--out-dir pkg-gpu`, see above) also has `WasmGpuTranscriber`,
which runs Whisper on the browser's WebGPU adapter and gives `WasmTranscriber`'s
transcript for the same `.kjq`. Tick "On the GPU" in `transcribe.html` to use it;
without WebGPU in workers, or without `pkg-gpu`, the page says so and loads the
model on the CPU.

| Model | File | WebGPU | CPU | Memory, WebGPU |
| ----- | ---- | ------ | --- | -------------- |
| whisper-tiny, `kjq8` | 44 MB | 24x real time | | 0.2 GB page, 0.5 GB GPU |
| whisper-small, `kjq8` | 266 MB | 3.3x real time | 0.3x to 0.5x | 1.0 GB page, 1.8 GB GPU |
| whisper-large-v3-turbo, `kjq8` | 880 MB | 3.0x real time | did not load | 2.9 GB page, 3.3 GB GPU |

40 s of English in headless Chromium on an NVIDIA RTX A2000 12GB and the same
Intel Core i7-13700. "Page" is the WebAssembly heap at its largest; on the CPU,
whisper-small's is 1.5 GB. Turbo's page is close to the 4 GB a WebAssembly page
can have, and on the CPU it did not finish loading in 15 minutes.

```js
import init, { WasmGpuTranscriber, decode_audio_file } from "../pkg-gpu/kjarni_wasm.js";
await init();

// Rejects without a WebGPU adapter that can run Kjarni's shaders: fall back to
// WasmTranscriber then.
const whisper = await WasmGpuTranscriber.fromQuantized(kjqBytes);
const result = await whisper.transcribe(samples, "en", false, true);
```

```js
import init, { WasmTranscriber, decode_audio_file } from "../pkg/kjarni_wasm.js";
await init();

const whisper = WasmTranscriber.load(kjqBytes);
const samples = decode_audio_file(mp3Bytes, "mp3");   // 16 kHz mono Float32Array
const result = whisper.transcribe(samples, undefined, false, true);
// { text, language, segments: [{ start, end, text }] }
// arguments: samples, language ("en"; undefined detects it), translate, timestamps
whisper.transcribe_with_progress(samples, "en", false, false,
  (stage, done, total) => console.log(stage, done, total));
```

## Who speaks when

`WasmDiarizer` runs Nemotron 3 Diarization (kjarni-ai/Nemotron-3-Diarization,
397 MB) in the page: up to eight speakers, numbered in the order they first speak,
with the turns transformers gives for the same audio. In a `wasm-gpu` build,
`WasmGpuDiarizer` runs its transformer on WebGPU, with the CPU's probabilities to
within 2e-3. `label_speakers` gives each segment of a transcript the speaker whose
turns overlap it the longest.

```js
import init, { WasmDiarizer, WasmGpuDiarizer, label_speakers } from "../pkg-gpu/kjarni_wasm.js";
await init();

const config = await (await fetch("config.json")).text();
const weights = new Uint8Array(await (await fetch("model.safetensors")).arrayBuffer());

// Rejects without a WebGPU adapter that can run Kjarni's shaders.
const diarizer = await WasmGpuDiarizer.fromSafetensors(config, weights)
  .catch(() => WasmDiarizer.load(config, weights));
const turns = await diarizer.diarize(samples);        // [{ start, end, speaker }]
const speakers = label_speakers(transcript.segments, turns);   // a speaker or null each
```

35 seconds of two speakers took 5.8 s on the CPU and 0.8 s on WebGPU, in headless
Chromium on an Intel Core i7-13700 and an NVIDIA RTX A2000 12GB.

## Tests

The bindings are covered by `cargo test -p kjarni-wasm`, which runs natively rather
than in a browser — the crate builds for the host precisely so its behaviour can be
asserted without a headless browser in the loop.
