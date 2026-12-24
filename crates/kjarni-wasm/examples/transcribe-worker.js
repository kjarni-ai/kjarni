// Runs Whisper off the main thread: a transcription blocks the thread it runs
// on for as long as it takes, which is seconds to minutes.
//
// On the GPU it needs the wasm-gpu build in ../pkg-gpu and a browser with
// WebGPU in workers (Chrome and Edge). Without either, it says so and loads the
// model on the CPU from ../pkg.

let wasm = null;
let transcriber = null;
let onGpu = false;

async function loadOnGpu(bytes) {
  if (!self.navigator?.gpu) throw new Error("this browser has no WebGPU in workers");
  const gpu = await import("../pkg-gpu/kjarni_wasm.js");
  await gpu.default();
  const model = await gpu.WasmGpuTranscriber.fromQuantized(bytes);
  wasm = gpu;
  return model;
}

async function loadOnCpu(bytes) {
  const cpu = await import("../pkg/kjarni_wasm.js");
  await cpu.default();
  wasm = cpu;
  return cpu.WasmTranscriber.load(bytes);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const t0 = performance.now();
      const bytes = new Uint8Array(data.bytes);
      transcriber?.free();
      transcriber = null;
      let fallback = null;
      onGpu = false;
      if (data.gpu) {
        try {
          transcriber = await loadOnGpu(bytes);
          onGpu = true;
        } catch (e) {
          fallback = String(e);
        }
      }
      transcriber ??= await loadOnCpu(bytes);
      self.postMessage({ type: "loaded", ms: performance.now() - t0, onGpu, fallback });
      return;
    }
    if (!transcriber) throw new Error("load a Whisper .kjq first");
    // WAV, MP3, FLAC and OGG Vorbis are decoded here, in Rust, exactly as
    // the native library decodes them. Anything else arrives as samples the
    // browser decoded.
    const samples = data.samples
      ? new Float32Array(data.samples)
      : wasm.decode_audio_file(new Uint8Array(data.bytes), data.format);
    const t0 = performance.now();
    // The GPU transcriber returns a promise; the CPU one returns the transcript.
    const result = await transcriber.transcribe_with_progress(
      samples,
      data.language || undefined,
      data.translate,
      data.timestamps,
      (stage, done, total) => self.postMessage({ type: "progress", stage, done, total }),
    );
    self.postMessage({
      type: "done",
      result,
      onGpu,
      seconds: samples.length / 16000,
      ms: performance.now() - t0,
    });
  } catch (e) {
    self.postMessage({ type: "error", message: String(e) });
  }
};
