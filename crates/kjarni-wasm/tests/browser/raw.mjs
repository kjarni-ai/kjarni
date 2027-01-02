// Imports `WasmPitchStream` from the packed npm package in Node, as an app that
// installed kjarni-wasm does, through the `kjarni-wasm/raw` export and the
// `kjarni-wasm/pkg/*` files, and runs Basic Pitch on two seconds of A4.
//
//   node raw.mjs
//
// Needs `crates/kjarni-wasm/ts/dist` and `ts/pkg` (npm run build in ts/). Basic
// Pitch's weights (kjarni-ai/basic-pitch, 155 KB) are downloaded once.

import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { basicPitchPath } from "./models.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const tsDir = join(here, "../../ts");

const app = await mkdtemp(join(tmpdir(), "kjarni-raw-"));
try {
  const packed = execFileSync("npm", ["pack", "--pack-destination", app, "--ignore-scripts"], {
    cwd: tsDir,
    encoding: "utf8",
  }).trim().split("\n").pop();
  await writeFile(join(app, "package.json"), JSON.stringify({ type: "module", private: true }));
  execFileSync("npm", ["install", "--no-audit", "--no-fund", join(app, packed)], { cwd: app });

  // Resolved as an installed package, so `exports` applies.
  const script = `
    import { readFile } from "node:fs/promises";
    import { fileURLToPath } from "node:url";
    import init, { WasmPitchStream } from "kjarni-wasm/raw";
    import * as byPath from "kjarni-wasm/pkg/kjarni_wasm.js";
    if (byPath.WasmPitchStream !== WasmPitchStream) throw new Error("two copies of the bindings");
    const wasm = fileURLToPath(import.meta.resolve("kjarni-wasm/pkg/kjarni_wasm_bg.wasm"));
    await init({ module_or_path: await readFile(wasm) });
    const stream = WasmPitchStream.load(await readFile(process.argv[2]), 4);
    const rate = 22050;
    const samples = new Float32Array(2 * rate);
    for (let i = 0; i < samples.length; i++) samples[i] = 0.5 * Math.sin(2 * Math.PI * 440 * i / rate);
    let frames = 0;
    const loudest = new Map();
    for (let at = 0; at < samples.length; at += 2048) {
      const n = stream.push(samples.subarray(at, at + 2048));
      const notes = stream.notes();
      for (let f = 0; f < n; f++) {
        const row = notes.subarray(f * 88, f * 88 + 88);
        const key = row.indexOf(Math.max(...row));
        loudest.set(key, (loudest.get(key) ?? 0) + 1);
      }
      frames += n;
    }
    stream.free();
    console.log(JSON.stringify({ frames, loudest: [...loudest] }));
  `;
  await writeFile(join(app, "run.mjs"), script);
  const out = JSON.parse(
    execFileSync("node", ["run.mjs", await basicPitchPath()], { cwd: app, encoding: "utf8" }),
  );
  // A4 is MIDI 69, key 48 from A0.
  const [top, count] = out.loudest.sort((a, b) => b[1] - a[1])[0];
  console.log(`raw import: ${out.frames} frames, loudest key ${top} in ${count} of them`);
  if (out.frames < 150) throw new Error(`only ${out.frames} frames from 2 s of audio`);
  if (top !== 48 || count < 0.8 * out.frames) {
    throw new Error(`A4 should be key 48 in most frames: ${JSON.stringify(out.loudest)}`);
  }
} finally {
  await rm(app, { recursive: true, force: true });
}
