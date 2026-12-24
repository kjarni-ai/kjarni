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
import { readFile } from "node:fs/promises";
import { join, extname, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { kjqPath, hfFile } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const pkgDir = process.env.KJARNI_PKG_DIR ?? join(here, "../../pkg-gpu");
const kokoroDir = join(here, "../../../kjarni-models/src/models/kokoro/testdata");
const clipFixtures = join(here, "../../../../tests/fixtures/clip");
const CLIP = ["kjarni-ai/CLIP-ViT-B-32-laion2B-s34B-b79K", "62a0d1dc58d80853cc6d589bde7b5cdd5962ea26"];
const CLIP_FILES = ["config.json", "preprocessor_config.json", "model.safetensors", "tokenizer.json"];

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".kjq": "application/octet-stream",
  ".json": "application/json",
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
  else if (url.pathname.startsWith("/clip-fixtures/photos/")) file = join(clipFixtures, "photos", basename(url.pathname));
  else if (url.pathname.startsWith("/clip-fixtures/")) file = join(clipFixtures, basename(url.pathname));
  else if (url.pathname.startsWith("/clip/")) {
    try {
      file = await hfFile(...CLIP, CLIP_FILES, basename(url.pathname));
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
