/* Runs one MediaPipe detector off the main thread, so the page stays responsive.
   A classic worker, because MediaPipe loads its WASM with importScripts. */
"use strict";
self.exports = {};
importScripts("/mediapipe/vision_bundle.js");

let detector = null;

self.onmessage = async ({ data }) => {
  if (data.kind) {
    try {
      const { FilesetResolver, PoseLandmarker, HandLandmarker } = self.exports;
      const files = await FilesetResolver.forVisionTasks("/mediapipe/wasm");
      // CPU on purpose: on some laptops the GPU path compiles for half a minute.
      const options = { baseOptions: { modelAssetPath: data.model, delegate: "CPU" }, runningMode: "VIDEO" };
      detector =
        data.kind === "pose"
          ? await PoseLandmarker.createFromOptions(files, options)
          : await HandLandmarker.createFromOptions(files, {
              ...options,
              numHands: 2,
              // Low, because hits that don't sit on a wrist are discarded later.
              minHandDetectionConfidence: 0.3,
              minHandPresenceConfidence: 0.3,
              minTrackingConfidence: 0.3,
            });
      self.postMessage({ ready: true });
    } catch (error) {
      self.postMessage({ error: String(error) });
    }
    return;
  }
  const { image, time } = data;
  try {
    const { landmarks } = detector.detectForVideo(image, time);
    self.postMessage({ time, landmarks: landmarks.map((points) => points.map(({ x, y }) => [x, y])) });
  } catch (error) {
    self.postMessage({ time, error: String(error) });
  } finally {
    image.close?.();
  }
};
