"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const VIDEO_TYPES = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
const AUDIO_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];

export const pickType = (kind: "video" | "audio") =>
  (kind === "video" ? VIDEO_TYPES : AUDIO_TYPES).find((t) => MediaRecorder.isTypeSupported(t)) ?? "";

/** Record a stream into one blob, stopping by itself at `limit` seconds. */
export function useRecorder(kind: "video" | "audio", limit: number, onDone: (blob: Blob) => void) {
  const recorder = useRef<MediaRecorder | null>(null);
  const discard = useRef(false);
  const done = useRef(onDone);
  const [elapsed, setElapsed] = useState(0);
  const [recording, setRecording] = useState(false);
  useEffect(() => {
    done.current = onDone;
  });

  const finish = useCallback(() => {
    if (recorder.current?.state === "recording") recorder.current.stop();
  }, []);

  const begin = useCallback(
    (stream: MediaStream) => {
      const chunks: Blob[] = [];
      // For lip reading, build a stream from the video track alone so that no
      // audio can end up in the file even if one were present.
      const source = kind === "video" ? new MediaStream(stream.getVideoTracks()) : stream;
      const type = pickType(kind);
      const instance = new MediaRecorder(source, {
        ...(type && { mimeType: type }),
        ...(kind === "video" && { videoBitsPerSecond: 4_000_000 }),
      });
      discard.current = false;
      instance.ondataavailable = (event) => event.data.size && chunks.push(event.data);
      instance.onstop = () => {
        setRecording(false);
        if (!discard.current) done.current(new Blob(chunks, { type: instance.mimeType.split(";")[0] }));
      };
      recorder.current = instance;
      instance.start();
      setElapsed(0);
      setRecording(true);
    },
    [kind],
  );

  useEffect(() => {
    if (!recording) return;
    const started = performance.now();
    const timer = setInterval(() => {
      const seconds = (performance.now() - started) / 1000;
      setElapsed(seconds);
      if (seconds >= limit) finish();
    }, 100);
    return () => clearInterval(timer);
  }, [recording, limit, finish]);

  useEffect(
    () => () => {
      discard.current = true;
      if (recorder.current?.state === "recording") recorder.current.stop();
    },
    [],
  );

  return { recording, elapsed, begin, finish };
}
