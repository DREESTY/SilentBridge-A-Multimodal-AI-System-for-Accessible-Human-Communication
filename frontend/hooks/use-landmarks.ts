"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { toFrame, type Point } from "@/lib/landmarks";

type Kind = "pose" | "hand";
interface Reply {
  ready?: boolean;
  error?: string;
  landmarks?: Point[][];
}

const FILES = { pose: "pose_landmarker_lite", hand: "hand_landmarker" };
const INPUT_WIDTH = 640;

/** One detector in its own worker. Calls must not overlap. */
class Detector {
  private constructor(private readonly worker: Worker) {}

  static async start(kind: Kind): Promise<Detector> {
    const file = `${FILES[kind]}.task`;
    const local = await fetch(`/mediapipe/${file}`, { method: "HEAD" }).then((r) => r.ok, () => false);
    const model = local
      ? `/mediapipe/${file}`
      : `https://storage.googleapis.com/mediapipe-models/${kind}_landmarker/${FILES[kind]}/float16/latest/${file}`;
    const detector = new Detector(new Worker("/landmark-worker.js"));
    try {
      await detector.ask({ kind, model });
    } catch (error) {
      detector.close();
      throw error;
    }
    return detector;
  }

  private ask(message: object, transfer: Transferable[] = []): Promise<Reply> {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = ({ data }: MessageEvent<Reply>) =>
        data.error ? reject(new Error(data.error)) : resolve(data);
      this.worker.onerror = (event) => reject(new Error(event.message || "The tracking worker failed."));
      this.worker.postMessage(message, transfer);
    });
  }

  async detect(video: HTMLVideoElement, time: number): Promise<Point[][]> {
    const width = Math.min(INPUT_WIDTH, video.videoWidth);
    const image = await createImageBitmap(video, {
      resizeWidth: width,
      resizeHeight: Math.round((width * video.videoHeight) / video.videoWidth),
    });
    return (await this.ask({ image, time }, [image])).landmarks ?? [];
  }

  close() {
    this.worker.terminate();
  }
}

export type TrackerState = "idle" | "loading" | "running" | "error";
export type OnFrame = (frame: number[], seconds: number, aspect: number) => void;

/**
 * Track body and hands in a playing video. Both detectors run in workers, side
 * by side, so the page stays responsive. Pictures never leave the browser; only
 * landmark numbers are handed to `onFrame`.
 */
export function useLandmarks(videoRef: RefObject<HTMLVideoElement | null>, active: boolean, onFrame: OnFrame) {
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
    let detectors: Detector[] = [];

    const run = async () => {
      const started = await Promise.allSettled([Detector.start("pose"), Detector.start("hand")]);
      detectors = started.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
      const failed = started.find((r) => r.status === "rejected");
      if (stopped || failed) {
        detectors.forEach((d) => d.close());
        if (failed) throw failed.reason;
        return;
      }
      setState("running");
      const [pose, hand] = detectors as [Detector, Detector];
      let lastVideoTime = -1;
      let count = 0;
      let since = performance.now();
      while (!stopped) {
        await new Promise(requestAnimationFrame);
        const video = videoRef.current;
        if (!video || video.readyState < 2 || video.currentTime === lastVideoTime) continue;
        lastVideoTime = video.currentTime;
        const now = performance.now();
        const [bodies, hands] = await Promise.all([pose.detect(video, now), hand.detect(video, now)]);
        if (stopped) return;
        const aspect = video.videoWidth / video.videoHeight;
        callback.current(toFrame(bodies[0], hands, aspect), now / 1000, aspect);
        count++;
        if (now - since > 1000) {
          setFps(Math.round((count * 1000) / (now - since)));
          count = 0;
          since = now;
        }
      }
    };

    // eslint-disable-next-line react-hooks/set-state-in-effect
    setState("loading");
    run().catch((error) => {
      if (stopped) return;
      console.error("Landmark tracking failed", error);
      stopped = true;
      detectors.forEach((d) => d.close());
      setState("error");
    });

    return () => {
      stopped = true;
      detectors.forEach((d) => d.close());
      setState("idle");
      setFps(0);
    };
  }, [active, videoRef, retries]);

  const retry = useCallback(() => setRetries((n) => n + 1), []);
  return { state, fps, retry };
}
