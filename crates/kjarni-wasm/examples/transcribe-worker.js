// Runs Whisper off the main thread: a transcription blocks the thread it runs
// on for as long as it takes, which is seconds to minutes.
import init, { WasmTranscriber, decode_audio_file } from "../pkg/kjarni_wasm.js";

const ready = init();
let transcriber = null;

self.onmessage = async ({ data }) => {
  try {
    await ready;
    if (data.type === "load") {
      const t0 = performance.now();
      transcriber = WasmTranscriber.load(new Uint8Array(data.bytes));
      self.postMessage({ type: "loaded", ms: performance.now() - t0 });
      return;
    }
    if (!transcriber) throw new Error("load a Whisper .kjq first");
    // WAV, MP3, FLAC and OGG Vorbis are decoded here, in Rust, exactly as
    // the native library decodes them. Anything else arrives as samples the
    // browser decoded.
    const samples = data.samples
      ? new Float32Array(data.samples)
      : decode_audio_file(new Uint8Array(data.bytes), data.format);
    const t0 = performance.now();
    const result = transcriber.transcribe_with_progress(
      samples,
      data.language || undefined,
      data.translate,
      data.timestamps,
      (stage, done, total) => self.postMessage({ type: "progress", stage, done, total }),
    );
    self.postMessage({
      type: "done",
      result,
      seconds: samples.length / 16000,
      ms: performance.now() - t0,
    });
  } catch (e) {
    self.postMessage({ type: "error", message: String(e) });
  }
};
