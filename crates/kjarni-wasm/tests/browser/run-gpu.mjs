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
import { kjqPath, f32Kjq } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const pkgDir = process.env.KJARNI_PKG_DIR ?? join(here, "../../pkg-gpu");
const kokoroDir = join(here, "../../../kjarni-models/src/models/kokoro/testdata");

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
  else if (url.pathname === "/zero-shot/nli-f32.kjq") {
    try {
      res.writeHead(200, { "content-type": MIME[".kjq"] }).end(await nliKjq());
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
    }
    return;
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
