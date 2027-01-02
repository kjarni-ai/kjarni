// The published .kjq files the browser tests load, pinned in tests/golden/kjq.json
// and downloaded once into the cache the Rust tests use
// (~/.cache/kjarni-test-models/<repo>/<revision>/<file>). A failed download
// throws, so a test never runs without its model.

import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pins = JSON.parse(readFileSync(join(here, "../../../../tests/golden/kjq.json"), "utf8"));
const cache = join(homedir(), ".cache", "kjarni-test-models");

/** The local path of `file` (such as `all-MiniLM-L6-v2-q8.kjq`), downloaded if needed. */
export async function kjqPath(file) {
  const pin = pins[file.replace(/\.kjq$/, "")]?.file;
  if (!pin) throw new Error(`${file} is not pinned in tests/golden/kjq.json`);
  const dest = join(cache, pin.repo.replace("/", "--"), pin.revision, pin.path);
  if (!existsSync(dest)) {
    mkdirSync(dirname(dest), { recursive: true });
    const url = `https://huggingface.co/${pin.repo}/resolve/${pin.revision}/${pin.path}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`downloading ${url}: HTTP ${res.status}`);
    await pipeline(Readable.fromWeb(res.body), createWriteStream(`${dest}.part`));
    renameSync(`${dest}.part`, dest);
  }
  return dest;
}

/**
 * A Hugging Face checkpoint as an f32 `.kjq`, the model exactly as trained, in
 * the layout `quantize_model.py --format f32` writes: `KJQ1`, the config and
 * tokenizer as length-prefixed strings, then each tensor by name as its name,
 * shape, a zero "quantised" flag and its f32 values. Integer buffers such as
 * `position_ids` go in as f32, as the script writes them. The files are
 * downloaded once into the cache the Rust tests use.
 */
export async function f32Kjq(repo, revision) {
  const dir = join(cache, repo.replace("/", "--"), revision);
  const file = async (name) => {
    const dest = join(dir, name);
    if (!existsSync(dest)) {
      mkdirSync(dir, { recursive: true });
      const url = `https://huggingface.co/${repo}/resolve/${revision}/${name}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`downloading ${url}: HTTP ${res.status}`);
      await pipeline(Readable.fromWeb(res.body), createWriteStream(`${dest}.part`));
      renameSync(`${dest}.part`, dest);
    }
    return readFileSync(dest);
  };
  const config = await file("config.json");
  const tokenizer = await file("tokenizer.json");
  const weights = await file("model.safetensors");

  const headerLen = Number(weights.readBigUInt64LE(0));
  const header = JSON.parse(weights.subarray(8, 8 + headerLen).toString("utf8"));
  const data = 8 + headerLen;
  const names = Object.keys(header).filter((n) => n !== "__metadata__").sort();

  const parts = [];
  const u32 = (v) => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(v);
    parts.push(b);
  };
  const put = (bytes) => {
    u32(bytes.length);
    parts.push(bytes);
  };
  parts.push(Buffer.from("KJQ1"));
  put(config);
  put(tokenizer);
  u32(names.length);
  for (const name of names) {
    const t = header[name];
    let values = weights.subarray(data + t.data_offsets[0], data + t.data_offsets[1]);
    if (t.dtype === "I64") {
      const ints = new BigInt64Array(values.buffer.slice(values.byteOffset, values.byteOffset + values.length));
      values = Buffer.from(Float32Array.from(ints, Number).buffer);
    } else if (t.dtype !== "F32") {
      throw new Error(`${repo}: ${name} is ${t.dtype}`);
    }
    put(Buffer.from(name, "utf8"));
    u32(t.shape.length);
    for (const d of t.shape) u32(d);
    parts.push(Buffer.from([0]));
    parts.push(values);
  }
  return Buffer.concat(parts);
}

/**
 * `names` from `repo` at `revision`, downloaded once, as a map from each name
 * to its local path. The test server fetches before it starts and serves
 * only from the map, so no request reaches a URL.
 */
export async function hfFiles(repo, revision, names) {
  const paths = {};
  for (const name of names) {
    const dest = join(cache, repo.replace("/", "--"), revision, name);
    if (!existsSync(dest)) {
      mkdirSync(dirname(dest), { recursive: true });
      const url = `https://huggingface.co/${repo}/resolve/${revision}/${name}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`downloading ${url}: HTTP ${res.status}`);
      await pipeline(Readable.fromWeb(res.body), createWriteStream(`${dest}.part`));
      renameSync(`${dest}.part`, dest);
    }
    paths[name] = dest;
  }
  return paths;
}

/** Basic Pitch's weights, kjarni-ai/basic-pitch at a pinned revision, downloaded once. */
export async function basicPitchPath() {
  const revision = "5f4cba54b1d93695adf955e0a2c106f3fcfc731d";
  const dest = join(cache, "kjarni-ai--basic-pitch", revision, "model.safetensors");
  if (!existsSync(dest)) {
    mkdirSync(dirname(dest), { recursive: true });
    const url = `https://huggingface.co/kjarni-ai/basic-pitch/resolve/${revision}/model.safetensors`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`downloading ${url}: HTTP ${res.status}`);
    await pipeline(Readable.fromWeb(res.body), createWriteStream(`${dest}.part`));
    renameSync(`${dest}.part`, dest);
  }
  return dest;
}
