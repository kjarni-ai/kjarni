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
 * The local path of `requested` from `repo` at `revision`, downloaded once.
 * Only a name in `files` is fetched, so a request cannot choose the URL.
 */
export async function hfFile(repo, revision, files, requested) {
  const name = files.find((f) => f === requested);
  if (!name) throw new Error(`${requested} is not one of ${repo}'s test files`);
  const dest = join(cache, repo.replace("/", "--"), revision, name);
  if (!existsSync(dest)) {
    mkdirSync(dirname(dest), { recursive: true });
    const url = `https://huggingface.co/${repo}/resolve/${revision}/${name}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`downloading ${url}: HTTP ${res.status}`);
    await pipeline(Readable.fromWeb(res.body), createWriteStream(`${dest}.part`));
    renameSync(`${dest}.part`, dest);
  }
  return dest;
}
