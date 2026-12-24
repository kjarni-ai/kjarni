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
import { kjqPath, hfFile } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const pkgDir = process.env.KJARNI_PKG_DIR ?? join(here, "../../pkg-gpu");
const kokoroDir = join(here, "../../../kjarni-models/src/models/kokoro/testdata");
const TRANSLATOR = ["kjarni-ai/opus-mt-en-de", "aac4d03a6cccbf649576bcdab2fefe11e74e1760"];
const T5 = ["google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"];
const SEQ2SEQ_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"];
const seq2seq = JSON.parse(readFileSync(join(here, "../../../../tests/golden/seq2seq.json"), "utf8"));

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".kjq": "application/octet-stream",
  ".json": "application/json",
  ".safetensors": "application/octet-stream",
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
  else if (url.pathname.startsWith("/translator/") || url.pathname.startsWith("/t5/")) {
    try {
      const repo = url.pathname.startsWith("/t5/") ? T5 : TRANSLATOR;
      file = await hfFile(...repo, SEQ2SEQ_FILES, basename(url.pathname));
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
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
