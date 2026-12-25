"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type CameraState = "idle" | "requesting" | "on" | "error";

export interface CameraProblem {
  title: string;
  help: string;
}

export function describeCameraError(error: unknown): CameraProblem {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError")
    return {
      title: "Camera access is blocked",
      help: "Allow the camera for this site from the icon beside the address bar, then try again.",
    };
  if (name === "NotFoundError" || name === "OverconstrainedError")
    return { title: "No camera found", help: "Connect a camera, then try again." };
  if (name === "NotReadableError" || name === "AbortError")
    return {
      title: "The camera is busy",
      help: "Another app may be using it. Close that app, then try again.",
    };
  return { title: "The camera didn't start", help: "Reload the page and try again." };
}

/** Webcam video only. The microphone is never requested here. */
export function useCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const attempt = useRef(0);
  const [state, setState] = useState<CameraState>("idle");
  const [problem, setProblem] = useState<CameraProblem | null>(null);

  const stop = useCallback(() => {
    attempt.current++;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setState("idle");
  }, []);

  const start = useCallback(async (): Promise<MediaStream | null> => {
    const mine = ++attempt.current;
    setProblem(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setState("error");
      setProblem({
        title: "The camera needs a secure page",
        help: "Open SilentBridge over HTTPS, or on localhost.",
      });
      return null;
    }
    setState("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 30 }, facingMode: "user" },
      });
      if (mine !== attempt.current) {
        // Stopped, or left the page, while the permission prompt was open.
        stream.getTracks().forEach((track) => track.stop());
        return null;
      }
      streamRef.current = stream;
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (streamRef.current !== stream) return;
        stop();
        setState("error");
        setProblem({ title: "The camera disconnected", help: "Reconnect it, then start again." });
      });
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play().catch(() => undefined);
      }
      setState("on");
      return stream;
    } catch (error) {
      if (mine !== attempt.current) return null;
      setState("error");
      setProblem(describeCameraError(error));
      return null;
    }
  }, [stop]);

  useEffect(
    () => () => {
      attempt.current++;
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  return { videoRef, streamRef, state, problem, start, stop };
}
