"use client";

import { ArrowLeft, Circle, Dices, Loader2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { CameraStage } from "@/components/camera-stage";
import { LandmarkOverlay, type OverlayHandle } from "@/components/landmark-overlay";
import { SignFigure } from "@/components/sign-figure";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Loading, LoadError, Meter, Notice } from "@/components/ui/feedback";
import { useCamera } from "@/hooks/use-camera";
import { useLandmarks } from "@/hooks/use-landmarks";
import { useResource } from "@/hooks/use-resource";
import { signedPart } from "@/lib/landmarks";
import { api } from "@/services/api";
import type { EvaluateResponse, VocabularyItem } from "@/types/api";

const SLOW = 8; // frames per second under which short signs are missed
const COUNTDOWN = 3;
const COMPONENTS = { position: "Hand position", handshape: "Handshape", orientation: "Orientation", movement: "Movement" };

type Phase = "ready" | "countdown" | "signing" | "scoring";

export function Practice({
  sign,
  best,
  onBack,
  onRandom,
  onScored,
}: {
  sign: VocabularyItem;
  best: number | null;
  onBack: () => void;
  onRandom: () => void;
  onScored: () => void;
}) {
  const load = useCallback(() => api.reference(sign.id), [sign.id]);
  const reference = useResource(load);
  const camera = useCamera();
  const overlay = useRef<OverlayHandle>(null);
  const [slow, setSlow] = useState(false);
  const [phase, setPhase] = useState<Phase>("ready");
  const [count, setCount] = useState(COUNTDOWN);
  const [result, setResult] = useState<EvaluateResponse | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const captured = useRef<{ frame: number[]; time: number }[]>([]);
  const capturing = useRef(false);
  const aspect = useRef(16 / 9);
  const seconds = Math.min(8, Math.max(3, sign.duration_seconds + 2));

  const on = camera.state === "on";
  const tracker = useLandmarks(camera.videoRef, on, (frame, time, ratio) => {
    aspect.current = ratio;
    overlay.current?.draw(frame, ratio);
    if (capturing.current) captured.current.push({ frame, time });
  });

  const score = useCallback(async () => {
    const clip = signedPart(captured.current);
    if (!clip) {
      setFailure(
        captured.current.length < seconds * SLOW
          ? "This device is tracking too slowly to follow the sign. Close other apps, then try again and sign slowly."
          : "Your hands weren't visible for long enough. Keep them in frame and try again.",
      );
      setPhase("ready");
      return;
    }
    try {
      setResult(
        await api.evaluate({
          sign_id: sign.id,
          ...clip,
          aspect_ratio: aspect.current,
        }),
      );
      onScored();
    } catch (error) {
      setFailure(error instanceof Error ? error.message : "The attempt couldn't be scored.");
    }
    setPhase("ready");
  }, [sign.id, onScored, seconds]);

  useEffect(() => {
    if (phase === "countdown") {
      const timer = setTimeout(() => {
        if (count > 1) return setCount(count - 1);
        captured.current = [];
        capturing.current = true;
        setPhase("signing");
      }, 1000);
      return () => clearTimeout(timer);
    }
    if (phase === "signing") {
      const timer = setTimeout(() => {
        capturing.current = false;
        setPhase("scoring");
        void score();
      }, seconds * 1000);
      return () => clearTimeout(timer);
    }
  }, [phase, count, seconds, score]);

  const begin = () => {
    setResult(null);
    setFailure(null);
    setCount(COUNTDOWN);
    setPhase("countdown");
  };

  return (
    <>
      <div className="mb-5 flex flex-wrap items-center gap-3">
        <Button variant="outline" onClick={onBack}><ArrowLeft aria-hidden /> All signs</Button>
        <Button variant="outline" onClick={onRandom}><Dices aria-hidden /> Random sign</Button>
      </div>
      <h2 className="text-4xl font-bold">{sign.label}</h2>
      <p className="mt-1 mb-5 text-lg text-muted">
        {sign.category} · {sign.hands === 2 ? "two hands" : "one hand"} · about {sign.duration_seconds.toFixed(1)} seconds
        {best != null && ` · your best ${Math.round(best)}`}
      </p>
      {!sign.evaluable && (
        <Notice tone="warn" className="mb-5" title="This sign can't be scored reliably">
          Even experienced signers score low on it here, so treat the result as a rough guide and follow the reference.
        </Notice>
      )}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="min-w-0">
          {reference.error ? (
            <LoadError error={reference.error} retry={reference.reload} />
          ) : !reference.data ? (
            <Loading label="Loading the reference sign" />
          ) : (
            <SignFigure
              frames={reference.data.frames}
              seconds={reference.data.sign.duration_seconds}
              speed={slow ? 0.4 : 1}
              label={sign.label}
              className="aspect-video max-sm:aspect-[4/5]"
            />
          )}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <p className="text-muted">Reference, facing you. Coral is the signer&apos;s left hand.</p>
            <Button variant="outline" aria-pressed={slow} onClick={() => setSlow((s) => !s)}>{slow ? "Normal speed" : "Slow motion"}</Button>
          </div>
        </div>
        <div className="min-w-0">
          <CameraStage
            videoRef={camera.videoRef}
            state={camera.state}
            problem={camera.problem}
            onStart={camera.start}
            prompt="Turn on your camera to practise. The video stays on this device."
            live={phase === "signing" ? "Sign now" : tracker.state === "loading" ? "Loading hand tracking" : "Camera on"}
          >
            <LandmarkOverlay ref={overlay} />
            {phase === "countdown" && (
              <p role="status" className="absolute inset-0 grid place-items-center bg-black/35 text-8xl font-bold">{count}</p>
            )}
          </CameraStage>
          <div className="mt-3">
            <Button disabled={!on || tracker.state !== "running" || phase !== "ready"} onClick={begin}>
              {phase === "scoring" ? <Loader2 aria-hidden className="animate-spin" /> : <Circle aria-hidden className="fill-current" />}
              {{ ready: result ? "Try again" : "Record my sign", countdown: "Get ready", signing: `Signing, ${seconds.toFixed(0)} s`, scoring: "Scoring" }[phase]}
            </Button>
          </div>
          {tracker.state === "error" && (
            <Notice tone="bad" className="mt-3" title="Hand tracking couldn't start" action={<Button variant="outline" onClick={tracker.retry}>Try again</Button>} />
          )}
        </div>
      </div>
      {failure && <Notice tone="bad" className="mt-6" title="That attempt couldn't be scored">{failure}</Notice>}
      {result && (
        <Card className="mt-6" aria-live="polite">
          <CardTitle>Your result</CardTitle>
          <div className="grid gap-8 md:grid-cols-[auto_minmax(0,1fr)_minmax(0,1.2fr)]">
            <p>
              <span className="text-6xl font-bold tabular-nums">{Math.round(result.score)}</span>
              <span className="text-xl text-muted"> / 100</span>
              <span className={`mt-1 block text-lg font-semibold ${result.passed ? "text-good" : "text-warn"}`}>
                {result.passed ? "Passed" : "Keep practising"}
              </span>
            </p>
            <div className="grid content-start gap-3">
              {(Object.keys(COMPONENTS) as (keyof typeof COMPONENTS)[]).map((key) => (
                <Meter key={key} label={COMPONENTS[key]} value={result.components[key] / 100} color="var(--sign)" />
              ))}
            </div>
            <div>
              <h3 className="font-semibold">What to adjust</h3>
              <ul className="mt-2 grid list-disc gap-1.5 pl-5">
                {result.feedback.map((note) => <li key={note}>{note}</li>)}
              </ul>
              {result.mirrored && <p className="mt-3 text-muted">You signed left-handed, so the reference was mirrored to compare.</p>}
              {result.model_opinion && (
                <p className="mt-3 text-muted">
                  The recogniser {result.model_opinion.confident ? "read" : "leaned towards"} “{result.model_opinion.top_label}”.
                </p>
              )}
            </div>
          </div>
          <p className="mt-6 border-t pt-4 text-muted">
            100 means as close to the reference as recorded signers are to each other. It measures similarity to one
            recording, not fluency.
          </p>
        </Card>
      )}
    </>
  );
}
