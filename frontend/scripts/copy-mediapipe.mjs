// Serve MediaPipe from our own origin: copy its runtime out of node_modules and
// download the two landmark models once. If a download fails, the app falls back
// to Google's copy at runtime.
import { cp, mkdir, stat, writeFile } from "node:fs/promises";

const HOST = "https://storage.googleapis.com/mediapipe-models";
const MODELS = {
  "pose_landmarker_lite.task": `${HOST}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`,
  "hand_landmarker.task": `${HOST}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`,
};
const from = new URL("../node_modules/@mediapipe/tasks-vision/", import.meta.url);
const out = new URL("../public/mediapipe/", import.meta.url);

await mkdir(out, { recursive: true });
await cp(new URL("wasm/", from), new URL("wasm/", out), { recursive: true });
// Renamed so that servers send it as JavaScript.
await cp(new URL("vision_bundle.cjs", from), new URL("vision_bundle.js", out));

for (const [name, url] of Object.entries(MODELS)) {
  const target = new URL(name, out);
  if (await stat(target).then((s) => s.size > 1_000_000, () => false)) continue;
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(900_000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await writeFile(target, Buffer.from(await response.arrayBuffer()));
  } catch (error) {
    console.warn(`${name} not downloaded (${error.message}); the app will load it from Google.`);
  }
}
console.log("MediaPipe assets ready");
