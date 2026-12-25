// End-to-end accuracy check without a camera: real videos go through the app's own
// tracking worker and merging code in a browser, then to the streaming API with their
// true timestamps. Unlike the live page, no frame is skipped on a slow computer.
//
//   node scripts/check-live-signs.mjs <folder of JPEG frame folders> [frames per second ...]
//
// Each folder is named "<sign id>-<number>" and holds 25 fps frames as 0000.jpg, 0001.jpg...
// Needs the web app on :3000 (WEB) and the API on :8000 (API).
import { chromium } from "@playwright/test";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { toFrame } from "../lib/landmarks.ts";

const [root, ...rates] = process.argv.slice(2);
const web = process.env.WEB ?? "http://localhost:3000";
const api = process.env.API ?? "http://localhost:8000";
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM });
const page = await browser.newPage();
await page.goto(`${web}/about`);
await page.evaluate(async () => {
  const start = (kind, file) =>
    new Promise((resolve, reject) => {
      const worker = new Worker("/landmark-worker.js");
      worker.onmessage = ({ data }) => (data.ready ? resolve(worker) : reject(new Error(data.error)));
      worker.postMessage({ kind, model: `/mediapipe/${file}.task` });
    });
  const workers = await Promise.all([start("pose", "pose_landmarker_lite"), start("hand", "hand_landmarker")]);
  window.track = async (jpeg, time) => {
    const blob = await (await fetch(`data:image/jpeg;base64,${jpeg}`)).blob();
    return Promise.all(
      workers.map(async (worker) => {
        const image = await createImageBitmap(blob, { resizeWidth: 640, resizeHeight: 360 });
        return new Promise((resolve) => {
          worker.onmessage = ({ data }) => resolve(data.landmarks);
          worker.postMessage({ image, time }, [image]);
        });
      }),
    );
  };
});

let clock = 1000;
let right = 0;
let total = 0;
for (const folder of readdirSync(root).sort()) {
  const truth = folder.replace(/-\d+$/, "");
  const files = readdirSync(path.join(root, folder)).sort();
  for (const rate of rates.length ? rates.map(Number) : [25]) {
    const session = crypto.randomUUID();
    const seen = [];
    let last = null;
    for (let at = 0; at < files.length + 25; at += 25 / rate) {
      const index = Math.min(files.length - 1, Math.round(at));
      const jpeg = readFileSync(path.join(root, folder, files[index])).toString("base64");
      const [bodies, hands] = await page.evaluate(([j, t]) => window.track(j, t), [jpeg, (clock += 1000 / rate)]);
      const response = await fetch(`${api}/api/sign/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": session },
        body: JSON.stringify({ session_id: session, frames: [toFrame(bodies[0], hands, 16 / 9)], times: [clock / 1000], aspect_ratio: 16 / 9 }),
      });
      const update = await response.json();
      if (!response.ok) throw new Error(JSON.stringify(update));
      if (update.live?.length) last = update.live[0];
      if (update.committed) seen.push(`${update.committed.id} ${update.committed.confidence.toFixed(2)}`);
      else if (update.state === "uncertain") seen.push(`unsure (${update.live[0].id} ${update.live[0].confidence.toFixed(2)})`);
    }
    total++;
    right += Number(seen.some((s) => s.startsWith(`${truth} `)));
    console.log(`${truth.padEnd(14)} ${String(rate).padStart(4)} fps  ${seen.join(", ") || `nothing (${last?.id})`}`);
  }
}
console.log(`${right} of ${total} recognised`);
await browser.close();
