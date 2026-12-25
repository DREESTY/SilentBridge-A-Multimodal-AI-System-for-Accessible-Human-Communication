// Serve MediaPipe from our own origin: copy its WASM runtime out of node_modules
// and download the landmark model once. If the download fails, the app falls back
// to Google's copy at runtime.
import { createHash } from "node:crypto";
import { cp, mkdir, readFile, stat, writeFile } from "node:fs/promises";

const MODEL =
  "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task";
const out = new URL("../public/mediapipe/", import.meta.url);
const target = new URL("holistic_landmarker.task", out);

await mkdir(out, { recursive: true });
await cp(new URL("../node_modules/@mediapipe/tasks-vision/wasm/", import.meta.url), new URL("wasm/", out), {
  recursive: true,
});

const present = await stat(target).then((s) => s.size > 1_000_000, () => false);
if (!present) {
  try {
    const response = await fetch(MODEL, { signal: AbortSignal.timeout(900_000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await writeFile(target, Buffer.from(await response.arrayBuffer()));
  } catch (error) {
    console.warn(`Landmark model not downloaded (${error.message}); the app will load it from Google.`);
    process.exit(0);
  }
}
const digest = createHash("sha256").update(await readFile(target)).digest("hex");
console.log(`MediaPipe assets ready (model ${digest.slice(0, 12)})`);
