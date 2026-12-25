"use client";

import { Check, Circle, Loader2, Mic, Square, Trash2 } from "lucide-react";
import { useRef, useState } from "react";
import { toast } from "sonner";
import { CameraStage } from "@/components/camera-stage";
import { HistoryPanel } from "@/components/history-panel";
import { LandmarkOverlay, type OverlayHandle } from "@/components/landmark-overlay";
import { SpeakButton } from "@/components/speech-controls";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Badge, Meter, Notice } from "@/components/ui/feedback";
import { Switch } from "@/components/ui/switch";
import { useCamera } from "@/hooks/use-camera";
import { useLandmarks } from "@/hooks/use-landmarks";
import { useRecorder } from "@/hooks/use-recorder";
import { useSpeech } from "@/hooks/use-speech";
import { remember } from "@/lib/history";
import { hasHands, signedPart } from "@/lib/landmarks";
import { MODALITY } from "@/lib/site";
import { api, type LandmarkClip } from "@/services/api";
import type { ModalityReading, MultimodalResponse } from "@/types/api";

const SECONDS = 4;

const STATUS: Record<ModalityReading["status"], string> = {
  used: "Read",
  low_confidence: "Low confidence",
  not_provided: "Not used",
  unavailable: "Unavailable",
  failed: "Couldn't be read",
};

export function MultimodalStudio() {
  const camera = useCamera();
  const speech = useSpeech();
  const overlay = useRef<OverlayHandle>(null);
  const [use, setUse] = useState({ sign: true, lip: true });
  const [sign, setSign] = useState<LandmarkClip | null>(null);
  const [lip, setLip] = useState<Blob | null>(null);
  const [audio, setAudio] = useState<Blob | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [result, setResult] = useState<MultimodalResponse | null>(null);

  const captured = useRef<{ frame: number[]; time: number }[]>([]);
  const capturing = useRef(false);
  const aspect = useRef(16 / 9);

  const on = camera.state === "on";
  const tracker = useLandmarks(camera.videoRef, on, (frame, time, ratio) => {
    aspect.current = ratio;
    overlay.current?.draw(frame, ratio);
    if (capturing.current) captured.current.push({ frame, time });
  });

  const video = useRecorder("video", SECONDS, (blob) => {
    capturing.current = false;
    if (use.lip) setLip(blob);
    if (use.sign) {
      const clip = signedPart(captured.current);
      if (clip) setSign({ ...clip, aspect_ratio: aspect.current });
      else toast.warning("No hands were seen, so signing was left out. Record again to include it.");
    }
  });

  const voice = useRecorder("audio", 10, (blob) => setAudio(blob));
  const microphone = useRef<MediaStream | null>(null);
  const recordVoice = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      microphone.current = stream;
      voice.begin(stream);
    } catch {
      toast.error("The microphone isn't available. Allow it for this site, or continue without speech.");
    }
  };
  // Release the microphone as soon as a recording ends.
  const [wasRecording, setWasRecording] = useState(false);
  if (wasRecording !== voice.recording) {
    setWasRecording(voice.recording);
    if (!voice.recording) queueMicrotask(() => microphone.current?.getTracks().forEach((t) => t.stop()));
  }

  const record = () => {
    if (!camera.streamRef.current) return;
    setResult(null);
    setSign(null);
    setLip(null);
    captured.current = [];
    capturing.current = true;
    video.begin(camera.streamRef.current);
  };

  const combine = async () => {
    setBusy(true);
    setFailure(null);
    try {
      const response = await api.multimodal({ sign, lip, audio });
      setResult(response);
      if (response.text) await remember({ modality: "fusion", text: response.text, confidence: response.confidence, model: response.method });
    } catch (error) {
      setFailure(error instanceof Error ? error.message : "The inputs couldn't be combined.");
    } finally {
      setBusy(false);
    }
  };

  const inputs = [
    { key: "sign", ready: sign && `${sign.frames.filter(hasHands).length} frames with hands`, clear: () => setSign(null) },
    { key: "lip", ready: lip && `${(lip.size / 1e6).toFixed(1)} MB silent video`, clear: () => setLip(null) },
    { key: "speech", ready: audio && "Voice recorded", clear: () => setAudio(null) },
  ] as const;
  const count = inputs.filter((i) => i.ready).length;

  return (
    <>
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div className="grid min-w-0 content-start gap-4">
          <CameraStage
            videoRef={camera.videoRef}
            state={camera.state}
            problem={camera.problem}
            onStart={camera.start}
            prompt="Sign a word and mouth it at the same time. The camera records no sound."
            live={video.recording ? `Recording · ${Math.max(0, SECONDS - video.elapsed).toFixed(0)} s left` : tracker.state === "loading" ? "Loading hand tracking" : "Camera on, not recording"}
          >
            <LandmarkOverlay ref={overlay} />
          </CameraStage>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            {video.recording ? (
              <Button variant="danger" onClick={video.finish}><Square aria-hidden /> Finish</Button>
            ) : (
              <Button onClick={record} disabled={!on || tracker.state !== "running" || !(use.sign || use.lip)}>
                <Circle aria-hidden className="fill-current" /> Record a word
              </Button>
            )}
            <Switch id="use-sign" label="Signing" checked={use.sign} onChange={(v) => setUse((u) => ({ ...u, sign: v }))} />
            <Switch id="use-lip" label="Lips" checked={use.lip} onChange={(v) => setUse((u) => ({ ...u, lip: v }))} />
            {voice.recording ? (
              <Button variant="danger" onClick={voice.finish}><Square aria-hidden /> Stop voice ({voice.elapsed.toFixed(0)} s)</Button>
            ) : (
              <Button variant="outline" onClick={recordVoice}><Mic aria-hidden /> Add speech</Button>
            )}
          </div>
          {tracker.state === "error" && (
            <Notice tone="bad" title="Hand tracking couldn't start" action={<Button variant="outline" onClick={tracker.retry}>Try again</Button>} />
          )}
          <p className="text-muted">
            Red, green, blue and white are the words both the sign and lip models know. They are the best ones to try together.
          </p>
        </div>

        <div className="grid min-w-0 content-start gap-6">
          <Card>
            <CardTitle>Inputs</CardTitle>
            <ul className="divide-y border-y">
              {inputs.map(({ key, ready, clear }) => {
                const { icon: Icon, label, color } = MODALITY[key];
                return (
                  <li key={key} className="flex min-h-14 items-center gap-3">
                    <Icon aria-hidden className="size-5 shrink-0" style={{ color }} />
                    <span className="font-semibold">{label}</span>
                    <span className="ml-auto flex items-center gap-1.5 text-muted">
                      {ready ? <><Check aria-hidden className="size-4 text-good" /> {ready}</> : "Not added"}
                    </span>
                    {ready && (
                      <Button variant="ghost" size="icon" aria-label={`Remove ${label.toLowerCase()}`} onClick={clear}><Trash2 aria-hidden /></Button>
                    )}
                  </li>
                );
              })}
            </ul>
            <Button className="mt-4 w-full" disabled={count === 0 || busy || video.recording || voice.recording} onClick={combine}>
              {busy && <Loader2 aria-hidden className="animate-spin" />}
              {busy ? "Reading the inputs" : count > 1 ? `Combine ${count} inputs` : "Read this input"}
            </Button>
          </Card>
          {failure && <Notice tone="bad" title="The inputs couldn't be combined">{failure}</Notice>}
          {result && (
            <Card aria-live="polite">
              <CardTitle aside={result.conflict && <Badge className="text-warn">Inputs disagree</Badge>}>Combined result</CardTitle>
              <p className="text-4xl font-bold">{result.text ?? "Not sure"}</p>
              <p className="mt-2 mb-4 text-muted">{result.message}</p>
              {result.candidates.length > 0 && (
                <div className="mb-4 grid gap-3">
                  {result.candidates.slice(0, 3).map((c) => <Meter key={c.id} label={c.label} value={c.confidence} threshold={0.5} />)}
                </div>
              )}
              {result.text && <SpeakButton speech={speech} text={result.text} />}
            </Card>
          )}
        </div>
      </div>
      {result && (
        <Card className="mt-6">
          <CardTitle>What each input read</CardTitle>
          <div className="grid gap-6 md:grid-cols-3">
            {result.modalities.map((reading) => {
              const { icon: Icon, label, color } = MODALITY[reading.modality];
              return (
                <div key={reading.modality} className="grid min-w-0 content-start gap-3">
                  <p className="flex items-center gap-2 font-semibold">
                    <Icon aria-hidden className="size-5" style={{ color }} /> {label}
                    <span className="ml-auto font-normal text-muted">{STATUS[reading.status]}</span>
                  </p>
                  {reading.text && <p className="text-xl font-bold break-words">“{reading.text}”</p>}
                  {reading.confidence != null && <Meter label="Confidence" value={reading.confidence} color={color} />}
                  {reading.status !== "not_provided" && <Meter label="Share of the result" value={reading.contribution} color={color} />}
                  <p className="text-muted">{reading.detail}</p>
                </div>
              );
            })}
          </div>
          <p className="mt-5 border-t pt-4 text-muted">
            {result.method === "decision_pool"
              ? "Combined by confidence-weighted pooling, which works for any word."
              : `Combined by the ${result.method.replace(/_/g, " ")} method, selected on validation data for the four shared words.`}{" "}
            An input that is missing never counts as evidence. Took {(result.processing_ms / 1000).toFixed(1)} s.
          </p>
        </Card>
      )}
      <div className="mt-6"><HistoryPanel modality="fusion" title="Recent combined results" /></div>
    </>
  );
}
