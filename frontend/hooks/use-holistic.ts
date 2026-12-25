"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { toFrame, type HolisticLike } from "@/lib/landmarks";

interface Tracker {
  detectForVideo(video: HTMLVideoElement, timestamp: number): HolisticLike;
  close(): void;
}

const LOCAL_MODEL = "/mediapipe/holistic_landmarker.task";
const REMOTE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task";

async function createTracker(): Promise<Tracker> {
  const { FilesetResolver, HolisticLandmarker } = await import("@mediapipe/tasks-vision");
  const files = await FilesetResolver.forVisionTasks("/mediapipe/wasm");
  const local = await fetch(LOCAL_MODEL, { method: "HEAD" }).then((r) => r.ok, () => false);
  const modelAssetPath = local ? LOCAL_MODEL : REMOTE_MODEL;
  const make = (delegate: "GPU" | "CPU") =>
    HolisticLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath, delegate },
      runningMode: "VIDEO",
    });
  try {
    return (await make("GPU")) as unknown as Tracker;
  } catch {
    return (await make("CPU")) as unknown as Tracker;
  }
}

export type TrackerState = "idle" | "loading" | "running" | "error";
export type OnFrame = (frame: number[], seconds: number, aspect: number) => void;

/**
 * Run MediaPipe Holistic on a playing video. Frames stay in the browser; only
 * the landmark numbers are handed to `onFrame`.
 */
export function useHolistic(videoRef: RefObject<HTMLVideoElement | null>, active: boolean, onFrame: OnFrame) {
  const [state, setState] = useState<TrackerState>("idle");
  const [fps, setFps] = useState(0);
  const [retries, setRetries] = useState(0);
  const callback = useRef(onFrame);
  useEffect(() => {
    callback.current = onFrame;
  });

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer = 0;
    let tracker: Tracker | null = null;
    let lastVideoTime = -1;
    let count = 0;
    let since = performance.now();

    const loop = () => {
      if (stopped) return;
      timer = requestAnimationFrame(loop);
      const video = videoRef.current;
      if (!tracker || !video || video.readyState < 2 || video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;
      const now = performance.now();
      try {
        const result = tracker.detectForVideo(video, now);
        callback.current(toFrame(result), now / 1000, video.videoWidth / video.videoHeight);
      } catch (error) {
        console.error("Landmark tracking failed", error);
        stopped = true;
        setState("error");
        return;
      }
      count++;
      if (now - since > 1000) {
        setFps(Math.round((count * 1000) / (now - since)));
        count = 0;
        since = now;
      }
    };

    // eslint-disable-next-line react-hooks/set-state-in-effect
    setState("loading");
    createTracker()
      .then((created) => {
        if (stopped) return created.close();
        tracker = created;
        setState("running");
        timer = requestAnimationFrame(loop);
      })
      .catch((error) => {
        console.error("Landmark model failed to load", error);
        if (!stopped) setState("error");
      });

    return () => {
      stopped = true;
      cancelAnimationFrame(timer);
      tracker?.close();
      setState("idle");
      setFps(0);
    };
  }, [active, videoRef, retries]);

  const retry = useCallback(() => setRetries((n) => n + 1), []);
  return { state, fps, retry };
}
