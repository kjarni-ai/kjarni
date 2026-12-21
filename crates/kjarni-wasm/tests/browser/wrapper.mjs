// Loads the TypeScript wrapper (`Kjarni` from kjarni-wasm/dist) in a real browser,
// once from the page's own origin, as a bundler serves it, and once from a second
// origin, as a CDN such as jsDelivr serves it.
//
// run.mjs covers the wasm-pack bundle. This covers the layer above it, the one the
// npm README tells people to import, including the Web Worker it starts: a worker
// script on another origin is refused unless the wrapper works around it.
//
//   node wrapper.mjs
//
// Needs `crates/kjarni-wasm/ts/dist` and `ts/pkg` (npm run build in ts/). The
// .kjq model is the pinned one in tests/golden/kjq.json, downloaded once.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { join, extname, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { kjqPath } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const tsDir = join(here, "../../ts");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".kjq": "application/octet-stream",
};

const page = (wrapperBase) => `<!doctype html><meta charset="utf-8"><script type="module">
window.__run = async () => {
  const { Kjarni } = await import("${wrapperBase}/dist/index.js");
  const kjarni = await Kjarni.load({ encoder: "/models/all-MiniLM-L6-v2-q8.kjq" });
  const related = await kjarni.similarity("doctor", "physician");
  const unrelated = await kjarni.similarity("doctor", "banana");
  await kjarni.close();
  return { related, unrelated };
};
</script>`;

// Serves the wrapper's dist/ and pkg/ and, for the page, a harness and the models.
// `cors` is what a CDN adds; cross-origin module scripts need it.
const serve = (handler) =>
  new Promise((resolve) => {
    const server = createServer(handler);
    server.listen(0, "127.0.0.1", () => resolve(server));
  });
const files = (cors) => async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  let file;
  if (url.pathname.startsWith("/dist/")) file = join(tsDir, "dist", basename(url.pathname));
  else if (url.pathname.startsWith("/pkg/")) file = join(tsDir, "pkg", basename(url.pathname));
  else if (url.pathname.startsWith("/models/")) {
    try {
      file = await kjqPath(basename(url.pathname));
    } catch (e) {
      console.error(String(e));
      res.writeHead(500).end(String(e));
      return;
    }
  }
  const headers = cors ? { "access-control-allow-origin": "*" } : {};
  if (!file) {
    res.writeHead(200, { ...headers, "content-type": MIME[".html"] });
    res.end(page(url.searchParams.get("wrapper") ?? ""));
    return;
  }
  try {
    const body = await readFile(file);
    res.writeHead(200, { ...headers, "content-type": MIME[extname(file)] ?? "application/octet-stream" });
    res.end(body);
  } catch (e) {
    res.writeHead(404, headers).end(String(e));
  }
};

const site = await serve(files(false));
const cdn = await serve(files(true));
const siteUrl = `http://127.0.0.1:${site.address().port}`;
const cdnUrl = `http://127.0.0.1:${cdn.address().port}`;

let failures = 0;
const check = (ok, what, detail = "") => {
  console.log(`  ${ok ? "ok  " : "FAIL"}  ${what}${!ok && detail ? `  (${detail})` : ""}`);
  if (!ok) failures++;
};

const browser = await chromium.launch();
for (const [what, base] of [
  ["same origin", ""],
  ["from another origin, as a CDN serves it", cdnUrl],
]) {
  const tab = await browser.newPage();
  const errors = [];
  tab.on("pageerror", (e) => errors.push(e.message));
  try {
    await tab.goto(`${siteUrl}/?wrapper=${encodeURIComponent(base)}`);
    const r = await tab.evaluate(() => window.__run());
    check(r.related > 0.7 && r.unrelated < 0.4, `Kjarni.load and similarity, ${what}`,
      `doctor~physician ${r.related.toFixed(4)}, doctor~banana ${r.unrelated.toFixed(4)}`);
  } catch (e) {
    check(false, `Kjarni.load and similarity, ${what}`, e.message.split("\n")[0]);
  }
  check(errors.length === 0, `no page errors, ${what}`, errors.join("; "));
  await tab.close();
}
await browser.close();
site.close();
cdn.close();

console.log(`\n${failures === 0 ? "all checks passed" : `${failures} failed`}`);
process.exit(failures === 0 ? 0 : 1);
