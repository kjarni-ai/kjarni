// Runs the wasm-gpu bundle against a real WebGPU adapter.
//
// Separate from run.mjs because it needs a different bundle (built with
// --features wasm-gpu) and because it must be allowed to skip: CI runners have no
// GPU, and failing there would only teach people to ignore this stage. The
// compile checks in test-everything.sh cover the code on every run; this covers
// the thing only a browser can answer, which is whether the shaders agree with
// the CPU.
//
//   node run-gpu.mjs                        # SwiftShader, Vulkan on the CPU
//   KJARNI_WEBGPU=native node run-gpu.mjs   # on the machine's GPU
//
// Needs `crates/kjarni-wasm/pkg-gpu` (wasm-pack build with --features wasm-gpu).
// The .kjq models are the pinned ones in tests/golden/kjq.json.

import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join, extname, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { kjqPath, f32Kjq, hfFiles } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const pkgDir = process.env.KJARNI_PKG_DIR ?? join(here, "../../pkg-gpu");
const kokoroDir = join(here, "../../../kjarni-models/src/models/kokoro/testdata");
const audioDir = join(here, "../../../kjarni/tests/fixtures");

// whisper-tiny at the revision the Rust bindings test pins, built once per run.
let whisperTiny;
const whisperTinyKjq = () =>
  (whisperTiny ??= f32Kjq("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"));
const DIARIZER = ["kjarni-ai/Nemotron-3-Diarization", "909e3bf5e30bdad58344bfc9e3cfec37ee3cb392"];
const diarizerFiles = await hfFiles(...DIARIZER, ["config.json", "model.safetensors"]);
const TRANSLATOR = ["kjarni-ai/opus-mt-en-de", "aac4d03a6cccbf649576bcdab2fefe11e74e1760"];
const T5 = ["google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"];
const SEQ2SEQ_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"];
const translatorFiles = await hfFiles(...TRANSLATOR, SEQ2SEQ_FILES);
const t5Files = await hfFiles(...T5, SEQ2SEQ_FILES);
const seq2seq = JSON.parse(readFileSync(join(here, "../../../../tests/golden/seq2seq.json"), "utf8"));
const clipFixtures = join(here, "../../../../tests/fixtures/clip");
const CLIP = ["kjarni-ai/CLIP-ViT-B-32-laion2B-s34B-b79K", "62a0d1dc58d80853cc6d589bde7b5cdd5962ea26"];
const CLIP_FILES = ["config.json", "preprocessor_config.json", "model.safetensors", "tokenizer.json"];
const clipFiles = await hfFiles(...CLIP, CLIP_FILES);

// The NLI model the `kjarni` zero-shot tests use, built once per run.
let nli;
const nliKjq = () =>
  (nli ??= f32Kjq("kjarni-ai/nli-MiniLM2-L6-H768", "ed76960dbcaf7a44627c23df32511b745d37ed60"));

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".kjq": "application/octet-stream",
  ".json": "application/json",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".flac": "audio/flac",
  ".safetensors": "application/octet-stream",
  ".rgb8": "application/octet-stream",
  ".f32": "application/octet-stream",
  ".png": "image/png",
};

const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  let file;
  if (url.pathname.startsWith("/pkg/")) file = join(pkgDir, basename(url.pathname));
  else if (url.pathname.startsWith("/models/")) {
    try {
      file = await kjqPath(basename(url.pathname));
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
      return;
    }
  }
  else if (url.pathname.startsWith("/kokoro/")) file = join(kokoroDir, basename(url.pathname));
  else if (url.pathname.startsWith("/audio/")) file = join(audioDir, basename(url.pathname));
  else if (url.pathname === "/whisper/whisper-tiny-f32.kjq") {
    try {
      const body = await whisperTinyKjq();
      res.writeHead(200, { "content-type": MIME[".kjq"] }).end(body);
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
    }
    return;
  }
  else if (url.pathname === "/zero-shot/nli-f32.kjq") {
    try {
      res.writeHead(200, { "content-type": MIME[".kjq"] }).end(await nliKjq());
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
    }
    return;
  }
  else if (url.pathname.startsWith("/diarizer/")) {
    file = diarizerFiles[basename(url.pathname)];
    if (!file) {
      res.writeHead(404).end();
      return;
    }
  }
  else if (url.pathname.startsWith("/translator/") || url.pathname.startsWith("/t5/")) {
    file = (url.pathname.startsWith("/t5/") ? t5Files : translatorFiles)[basename(url.pathname)];
    if (!file) {
      res.writeHead(404).end();
      return;
    }
  }
  else if (url.pathname.startsWith("/clip-fixtures/photos/")) file = join(clipFixtures, "photos", basename(url.pathname));
  else if (url.pathname.startsWith("/clip-fixtures/")) file = join(clipFixtures, basename(url.pathname));
  else if (url.pathname.startsWith("/clip/")) {
    file = clipFiles[basename(url.pathname)];
    if (!file) {
      res.writeHead(404).end();
      return;
    }
  }
  else file = join(here, "harness-gpu.html");

  try {
    const body = await readFile(file);
    res.writeHead(200, { "content-type": MIME[extname(file)] ?? "application/octet-stream" });
    res.end(body);
  } catch (e) {
    res.writeHead(404).end(String(e));
  }
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

let failures = 0;
const check = (ok, what, detail = "") => {
  if (ok) console.log(`  ok    ${what}`);
  else {
    failures++;
    console.log(`  FAIL  ${what}${detail ? `  (${detail})` : ""}`);
  }
};

// Headless Chromium keeps WebGPU behind flags, and by default runs it on
// SwiftShader, Vulkan on the CPU, which refuses Kjarni's shaders for their
// workgroup size. KJARNI_WEBGPU=native uses the machine's own GPU instead.
const native = process.env.KJARNI_WEBGPU === "native";
const browser = await chromium.launch({
  args: [
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan",
    "--use-angle=vulkan",
    native ? "--use-vulkan=native" : "--use-vulkan=swiftshader",
    ...(native ? ["--ignore-gpu-blocklist"] : []),
  ],
});
const page = await browser.newPage();

const pageErrors = [];
page.on("pageerror", (e) => pageErrors.push(e.message));
page.on("console", (m) => m.type() === "error" && pageErrors.push(m.text()));

let skipped = null;
try {
  await page.goto(`http://127.0.0.1:${port}/harness-gpu.html`);
  const r = await page.evaluate(() => window.__run());

  check(pageErrors.length === 0, "page loads without errors", pageErrors.join("; "));
  check(r.missing.length === 0, "every GPU class is exported", `missing: ${r.missing}`);

  if (r.kokoro?.onGpu) {
    check(r.kokoro.cases.length > 0, "the tiny Kokoro has a case to decode");
    for (const k of r.kokoro.cases) {
      // The bounds the native GPU test uses.
      check(k.offCpu < 1e-5, `tiny Kokoro decodes "${k.phonemes}" on WebGPU as on the CPU`,
        `off by ${k.offCpu}`);
      check(k.off < 1e-4 * k.peak, `tiny Kokoro decodes "${k.phonemes}" on WebGPU as PyTorch does`,
        `off by ${k.off}, peak ${k.peak}`);
    }
  } else if (r.kokoro) {
    console.log("  skip  Kokoro: useGpu found no adapter it can run on");
  }

  if (r.whisper?.loadError) {
    check(/invocations per workgroup|no usable WebGPU adapter/.test(r.whisper.loadError),
      "Whisper refuses an adapter it cannot run on", r.whisper.loadError);
  } else if (r.whisper) {
    for (const w of r.whisper.cases) {
      check(w.gpu.text === w.cpu.text, `whisper-tiny on WebGPU writes the CPU's transcript of ${w.audio}`,
        `GPU "${w.gpu.text}" vs CPU "${w.cpu.text}"`);
      check(w.gpu.language === w.cpu.language, `whisper-tiny on WebGPU hears ${w.cpu.language} in ${w.audio}`,
        `GPU ${w.gpu.language}`);
      // Segment times are timestamp tokens, 20 ms apart: the same tokens give
      // the same times, up to float rounding.
      const same = w.gpu.segments.length === w.cpu.segments.length &&
        w.gpu.segments.every((s, i) =>
          Math.abs(s.start - w.cpu.segments[i].start) < 0.005 &&
          Math.abs(s.end - w.cpu.segments[i].end) < 0.005 &&
          s.text === w.cpu.segments[i].text);
      check(same, `whisper-tiny on WebGPU times the segments of ${w.audio} as the CPU does`,
        `GPU ${JSON.stringify(w.gpu.segments)} vs CPU ${JSON.stringify(w.cpu.segments)}`);
      console.log(`  info  ${w.audio}: ${w.seconds.toFixed(1)} s of audio, CPU ${w.cpuMs.toFixed(0)} ms, ` +
        `WebGPU ${w.gpuMs.toFixed(0)} ms`);
    }
    check(r.whisper.progress.length > 0 && r.whisper.progress[0][0] === "encoding",
      "Whisper on WebGPU reports progress", JSON.stringify(r.whisper.progress));
  }
  if (r.diarizer) {
    const d = r.diarizer;
    // `processor.extract_speaker_dict` in transformers, as the native test holds.
    const want = [
      [0, 0.32, 2.35], [0, 3.28, 4.77], [0, 5.36, 10.64], [1, 11.75, 13.4],
      [1, 15.34, 29.0], [0, 29.81, 31.84], [0, 32.79, 34.16], [0, 34.88, 35.0],
    ];
    const matches = (turns) => turns.length === want.length && turns
      .slice().sort((a, b) => a.start - b.start)
      .every((t, i) => t.speaker === want[i][0] &&
        Math.abs(t.start - want[i][1]) < 0.015 && Math.abs(t.end - want[i][2]) < 0.015);
    check(d.frames === 3500 && d.speakers === 8, "the diarizer gives 3500 frames of 8 speakers",
      `${d.frames} x ${d.speakers}`);
    check(matches(d.cpu.turns), "the diarizer on the CPU gives transformers' turns",
      JSON.stringify(d.cpu.turns));
    check(d.labels.join() === "0,1,", "label_speakers gives each segment the speaker it overlaps",
      JSON.stringify(d.labels));
    if (d.gpu.loadError) {
      check(/invocations per workgroup|no usable WebGPU adapter/.test(d.gpu.loadError),
        "the diarizer refuses an adapter it cannot run on", d.gpu.loadError);
    } else {
      check(matches(d.gpu.turns), "the diarizer on WebGPU gives transformers' turns",
        JSON.stringify(d.gpu.turns));
      check(d.gpu.offCpu < 2e-3, "the diarizer's probabilities on WebGPU are the CPU's",
        `off by ${d.gpu.offCpu}`);
      check(d.gpu.progress.join() === "0,2,1,2", "the diarizer on WebGPU reports progress",
        JSON.stringify(d.gpu.progress));
      console.log(`  info  diarizing 35 s: CPU ${d.cpu.ms.toFixed(0)} ms, WebGPU ${d.gpu.ms.toFixed(0)} ms`);
    }
  }
  // transformers' translations under each model's generation config and
  // greedy, as the native tests hold.
  const goldenCases = (repo) => seq2seq.models.find((m) => m.repo === repo && m.kind === "translate").cases;
  if (r.t5) {
    const cases = goldenCases("google/flan-t5-base");
    const wrong = (got) => cases.flatMap((c, i) => [
      ...(got[i].default.trim() === c.default.trim() ? [] : [`default ${JSON.stringify(got[i].default)}`]),
      ...(got[i].greedy.trim() === c.greedy.trim() ? [] : [`greedy ${JSON.stringify(got[i].greedy)}`]),
    ]);
    check(wrong(r.t5.cpu.out).length === 0, "flan-t5-base on the CPU translates as transformers does", wrong(r.t5.cpu.out).join("; "));
    if (!r.t5.gpu.loadError) {
      check(wrong(r.t5.gpu.out).length === 0, "flan-t5-base on WebGPU translates as transformers does", wrong(r.t5.gpu.out).join("; "));
      console.log(`  info  flan-t5-base, ${cases.length} sentences twice: CPU ${r.t5.cpu.ms.toFixed(0)} ms, WebGPU ${r.t5.gpu.ms.toFixed(0)} ms`);
    }
  }
  if (r.translator) {
    const cases = goldenCases("Helsinki-NLP/opus-mt-en-de");
    const wrong = (got) => cases.flatMap((c, i) => [
      ...(got[i].default.trim() === c.default.trim() ? [] : [`default ${JSON.stringify(got[i].default)}`]),
      ...(got[i].greedy.trim() === c.greedy.trim() ? [] : [`greedy ${JSON.stringify(got[i].greedy)}`]),
    ]);
    const t = r.translator;
    check(wrong(t.cpu.out).length === 0, "Opus-MT on the CPU translates as transformers does", wrong(t.cpu.out).join("; "));
    if (t.gpu.loadError) {
      check(/invocations per workgroup|no usable WebGPU adapter/.test(t.gpu.loadError),
        "Opus-MT refuses an adapter it cannot run on", t.gpu.loadError);
    } else {
      check(wrong(t.gpu.out).length === 0, "Opus-MT on WebGPU translates as transformers does", wrong(t.gpu.out).join("; "));
      console.log(`  info  translating ${cases.length} sentences twice: CPU ${t.cpu.ms.toFixed(0)} ms, WebGPU ${t.gpu.ms.toFixed(0)} ms`);
    }
  }
  if (r.zeroShot) {
    // transformers' `pipeline("zero-shot-classification")`, as the `kjarni`
    // classifier's zero-shot tests hold to.
    const want = [
      [["shipping", 0.496644], ["price", 0.215547], ["quality", 0.178925], ["sizing", 0.108884]],
      [["customer service", 0.844133], ["quality", 0.693499], ["price", 0.257746],
        ["sizing", 0.158574], ["shipping", 0.146039]],
      [["customer service", 0.870215], ["price", 0.171758], ["quality", 0.112427],
        ["sizing", 0.028049], ["shipping", 0.01264]],
    ];
    const close = (got, tol) => got.length === want.length && got.every((ranked, i) =>
      ranked.length === want[i].length && ranked.every((r, j) =>
        r.label === want[i][j][0] && Math.abs(r.score - want[i][j][1]) < tol));
    check(close(r.zeroShot.cpu, 1e-4), "zero-shot on the CPU gives transformers' scores",
      JSON.stringify(r.zeroShot.cpu));
    if (r.zeroShot.gpuLoadError) {
      check(/invocations per workgroup|no usable WebGPU adapter/.test(r.zeroShot.gpuLoadError),
        "zero-shot refuses an adapter it cannot run on", r.zeroShot.gpuLoadError);
    } else {
      check(close(r.zeroShot.gpu, 1e-3), "zero-shot on WebGPU gives transformers' scores",
        JSON.stringify(r.zeroShot.gpu));
    }
  }

  if (r.clip) {
    // Cosines to transformers' vectors in tests/fixtures/clip, the bounds the
    // native CLIP tests hold: from raw pixels 0.9995, from a caption 0.9999.
    const c = r.clip;
    check(c.dim === 512, "CLIP gives 512 dimensions", String(c.dim));
    check(c.cpu.image > 0.9995, "CLIP on the CPU embeds the image as transformers does", `cosine ${c.cpu.image}`);
    check(c.cpu.rgbaSame, "CLIP reads RGBA pixels as their RGB");
    check(c.cpu.png > 0.9995, "CLIP embeds a canvas's pixels of the PNG as transformers does", `cosine ${c.cpu.png}`);
    check(c.text.every((t) => t > 0.9999), "CLIP embeds each caption as transformers does", JSON.stringify(c.text));
    check(c.cpu.search.length === 0, "CLIP on the CPU finds each photo by its description", c.cpu.search.join("; "));
    if (c.gpu.loadError) {
      check(/invocations per workgroup|no usable WebGPU adapter/.test(c.gpu.loadError),
        "CLIP refuses an adapter it cannot run on", c.gpu.loadError);
    } else {
      check(c.gpu.image > 0.9995, "CLIP on WebGPU embeds the image as transformers does", `cosine ${c.gpu.image}`);
      check(c.gpu.offCpu > 0.99999, "CLIP's image vector on WebGPU is the CPU's", `cosine ${c.gpu.offCpu}`);
      check(c.gpu.search.length === 0, "CLIP on WebGPU finds each photo by its description", c.gpu.search.join("; "));
      console.log(`  info  CLIP, one image: CPU ${c.cpu.ms.toFixed(0)} ms, WebGPU ${c.gpu.ms.toFixed(0)} ms`);
    }
  }

  if (r.skipped) {
    skipped = r.skipped;
  } else if (r.gpuLoadError) {
    // Refusing an adapter that cannot run the shaders is correct behaviour, not a
    // failure: five of them declare more than the 256 invocations per workgroup
    // WebGPU guarantees, and running anyway yields NaN. SwiftShader lands here.
    const need = /invocations per workgroup/.test(r.gpuLoadError);
    check(need, "underpowered adapter is refused, not silently wrong", r.gpuLoadError);
    if (need) skipped = `adapter below required limits (${JSON.stringify(r.limits)})`;
  } else {
    console.log(`  info  adapter limits: ${JSON.stringify(r.limits)}`);
    check(r.dim === 384, "MiniLM reports 384 dimensions", `got ${r.dim}`);
    check(
      r.parity > 0.9999,
      "CPU and GPU embeddings agree",
      `cosine ${r.parity.toFixed(8)}`,
    );
    check(
      r.batchLen === 3 && r.batchParity > 0.9999,
      "batched encode matches the single-text path",
      `len ${r.batchLen}, cosine ${r.batchParity.toFixed(8)}`,
    );
    check(r.topIndex === 1, "reranker puts Reykjavik first", `index ${r.topIndex}`);
    check(r.ordered, "reranker returns descending scores");
  }
} catch (e) {
  failures++;
  console.log(`  FAIL  harness threw: ${e.message}`);
  if (pageErrors.length) console.log(`        page errors: ${pageErrors.join("; ")}`);
} finally {
  await browser.close();
  server.close();
}

if (skipped) {
  console.log(`\nskipped: no WebGPU adapter (${skipped})`);
  process.exit(0);
}
console.log(`\n${failures === 0 ? "all checks passed" : `${failures} failed`}`);
process.exit(failures === 0 ? 0 : 1);
