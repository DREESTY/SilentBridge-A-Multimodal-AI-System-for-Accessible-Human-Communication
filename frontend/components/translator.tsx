"use client";

import { Copy, Eraser, Loader2, Undo2, VideoOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { CameraStage } from "@/components/camera-stage";
import { HistoryPanel } from "@/components/history-panel";
import { LandmarkOverlay, type OverlayHandle } from "@/components/landmark-overlay";
import { ModelNotice } from "@/components/model-notice";
import { SpeakButton, VoiceSettings } from "@/components/speech-controls";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Meter, Notice } from "@/components/ui/feedback";
import { Switch } from "@/components/ui/switch";
import { useCamera } from "@/hooks/use-camera";
import { useLandmarks } from "@/hooks/use-landmarks";
import { useSpeech } from "@/hooks/use-speech";
import { remember } from "@/lib/history";
import { percent } from "@/lib/utils";
import { api, ApiError } from "@/services/api";
import type { StreamResponse } from "@/types/api";

const SEND_EVERY_MS = 200;
const MAX_WAITING = 60; // frames kept while a request is in flight

export function Translator() {
  const { videoRef, state, problem, start, stop } = useCamera();
  const overlay = useRef<OverlayHandle>(null);
  const speech = useSpeech();
  const [showPoints, setShowPoints] = useState(true);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [words, setWords] = useState("");
  const [reading, setReading] = useState<StreamResponse | null>(null);
  const [suggestions, setSuggestions] = useState<StreamResponse["live"]>([]);
  const [failure, setFailure] = useState<string | null>(null);

  const waiting = useRef<{ frame: number[]; time: number }[]>([]);
  const aspect = useRef(16 / 9);
  const session = useRef("");

  const camera = state === "on";
  const tracker = useLandmarks(videoRef, camera, (frame, time, ratio) => {
    aspect.current = ratio;
    waiting.current.push({ frame, time });
    if (waiting.current.length > MAX_WAITING) waiting.current.shift();
    if (showPoints) overlay.current?.draw(frame, ratio);
  });

  useEffect(() => {
    if (!showPoints || !camera) overlay.current?.clear();
  }, [showPoints, camera]);

  const speak = speech.speak;
  const add = useCallback(
    (sign: StreamResponse["live"][number], model: string) => {
      setSuggestions([]);
      setWords((text) => (text.trim() ? `${text.trimEnd()} ${sign.label.toLowerCase()}` : sign.label));
      void remember({ modality: "sign", text: sign.label, confidence: sign.confidence, model });
      if (autoSpeak) void speak(sign.label);
    },
    [autoSpeak, speak],
  );
  const accept = useCallback(
    (update: StreamResponse) => {
      setReading(update);
      if (update.committed) add(update.committed, update.model);
      // Kept until the next sign, so there is time to pick one.
      else if (update.state === "uncertain") setSuggestions(update.live);
    },
    [add],
  );

  useEffect(() => {
    if (!camera) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    session.current = crypto.randomUUID();
    waiting.current = [];

    const send = async () => {
      let delay = SEND_EVERY_MS;
      const batch = waiting.current.splice(0);
      if (batch.length > 0) {
        try {
          const update = await api.signStream({
            session_id: session.current,
            frames: batch.map((b) => b.frame),
            times: batch.map((b) => b.time),
            aspect_ratio: aspect.current,
          });
          if (stopped) return;
          setFailure(null);
          acceptRef.current(update);
        } catch (error) {
          if (stopped) return;
          setFailure(error instanceof ApiError ? error.message : "Recognition stopped unexpectedly.");
          delay = 3000;
        }
      }
      if (!stopped) timer = setTimeout(send, delay);
    };
    timer = setTimeout(send, SEND_EVERY_MS);
    return () => {
      stopped = true;
      clearTimeout(timer);
      setReading(null);
      setSuggestions([]);
      setFailure(null);
    };
  }, [camera]);

  // The loop above must not restart when options change, so it reads the latest handler.
  const acceptRef = useRef(accept);
  useEffect(() => {
    acceptRef.current = accept;
  }, [accept]);

  const status = failure
    ? "Recognition paused"
    : tracker.state === "loading"
      ? "Loading hand tracking. The first time takes a moment."
      : (reading?.message ?? "Looking for you...");

  return (
    <>
      <ModelNotice task="sign" />
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.7fr)_minmax(0,1fr)]">
        <div className="grid min-w-0 content-start gap-4">
          <CameraStage
            videoRef={videoRef}
            state={state}
            problem={problem}
            onStart={start}
            prompt="Sit so your head, shoulders and hands are in view."
            live={tracker.state === "running" ? `Live · ${tracker.fps} frames/s` : "Camera on"}
          >
            <LandmarkOverlay ref={overlay} />
            {camera && (
              <p
                role="status"
                className="absolute inset-x-3 bottom-3 flex items-center justify-center gap-2 rounded-xl bg-black/70 px-4 py-3 text-center text-lg font-semibold"
              >
                {tracker.state === "loading" && <Loader2 aria-hidden className="size-5 shrink-0 animate-spin" />}
                {status}
              </p>
            )}
          </CameraStage>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            {camera && (
              <Button variant="danger" onClick={stop}>
                <VideoOff aria-hidden /> Stop camera
              </Button>
            )}
            <Switch id="points" label="Show landmarks" checked={showPoints} onChange={setShowPoints} />
            <Switch id="auto-speak" label="Speak each sign" checked={autoSpeak} onChange={setAutoSpeak} />
          </div>
          {tracker.state === "error" && (
            <Notice
              tone="bad"
              title="Hand tracking couldn't start"
              action={<Button variant="outline" onClick={tracker.retry}>Try again</Button>}
            >
              Your browser may not support it. A recent version of Chrome, Edge or Firefox works best.
            </Notice>
          )}
          {failure && (
            <Notice tone="bad" title="Recognition paused">
              {failure} Retrying automatically.
            </Notice>
          )}
        </div>

        <div className="grid min-w-0 content-start gap-6">
          <Card>
            <CardTitle>Your message</CardTitle>
            <label htmlFor="message" className="sr-only">
              Recognised text, which you can edit
            </label>
            <textarea
              id="message"
              value={words}
              onChange={(event) => setWords(event.target.value)}
              rows={3}
              placeholder="Recognised signs appear here. You can edit them."
              className="w-full resize-y rounded-xl border border-line bg-bg p-3 text-2xl leading-snug font-semibold placeholder:text-base placeholder:font-normal placeholder:text-muted"
            />
            {suggestions.length > 0 && (
              <div role="group" aria-label="Suggestions" className="mt-3 flex flex-wrap items-center gap-2">
                <span className="font-semibold">Not sure. Was it one of these?</span>
                {suggestions.map((sign) => (
                  <Button key={sign.id} variant="outline" onClick={() => add(sign, reading?.model ?? "")}>
                    {sign.label}
                  </Button>
                ))}
                <Button variant="ghost" onClick={() => setSuggestions([])}>
                  None
                </Button>
              </div>
            )}
            <div className="mt-3 flex flex-wrap gap-2">
              <SpeakButton speech={speech} text={words} />
              <Button
                variant="outline"
                size="icon"
                aria-label="Copy message"
                disabled={!words.trim()}
                onClick={() =>
                  navigator.clipboard.writeText(words).then(
                    () => toast.success("Message copied"),
                    () => toast.error("Your browser blocked copying."),
                  )
                }
              >
                <Copy aria-hidden />
              </Button>
              <Button
                variant="outline"
                size="icon"
                aria-label="Remove last word"
                disabled={!words.trim()}
                onClick={() => setWords((text) => text.trim().split(/\s+/).slice(0, -1).join(" "))}
              >
                <Undo2 aria-hidden />
              </Button>
              <Button
                variant="outline"
                size="icon"
                aria-label="Clear message"
                disabled={!words}
                onClick={() => {
                  setWords("");
                  toast("Message cleared", { action: { label: "Undo", onClick: () => setWords(words) } });
                }}
              >
                <Eraser aria-hidden />
              </Button>
            </div>
            <details className="mt-4">
              <summary className="min-h-11 py-2 font-semibold">Voice settings</summary>
              <VoiceSettings speech={speech} />
            </details>
          </Card>

          <Card>
            <CardTitle>What it sees now</CardTitle>
            {reading && reading.live.length > 0 ? (
              <div className="grid gap-3">
                {reading.live.map((sign) => (
                  <Meter key={sign.id} label={sign.label} value={sign.confidence} color="var(--sign)" threshold={reading.threshold} />
                ))}
                <p className="text-sm text-muted">
                  A sign needs {percent(reading.threshold)} confidence, marked by the line, before it is added.
                </p>
              </div>
            ) : (
              <p className="text-muted">
                {camera ? "Raise your hands to begin a sign." : "Start the camera to see live guesses and their confidence."}
              </p>
            )}
          </Card>
        </div>
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <HistoryPanel modality="sign" title="Recent signs" />
        <Card>
          <CardTitle>For the best results</CardTitle>
          <ul className="grid list-disc gap-2 pl-5 text-muted marker:text-brand">
            <li>Face a light source and keep a plain background if you can.</li>
            <li>Rest your hands out of view between signs. That marks where one sign ends.</li>
            <li>This recognises single signs. It does not translate signed sentences or ISL grammar.</li>
            <li>ISL varies by region, so your sign may differ from the ones it learned.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}
