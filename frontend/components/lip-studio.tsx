"use client";

import { Check, Circle, Copy, FileVideo, Loader2, RotateCcw, Save, Square, Upload, X } from "lucide-react";
import { useEffect, useRef, useState, type DragEvent } from "react";
import { toast } from "sonner";
import { CameraStage } from "@/components/camera-stage";
import { HistoryPanel } from "@/components/history-panel";
import { ModelNotice } from "@/components/model-notice";
import { SpeakButton } from "@/components/speech-controls";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Meter, Notice } from "@/components/ui/feedback";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useCamera } from "@/hooks/use-camera";
import { useRecorder } from "@/hooks/use-recorder";
import { useSpeech } from "@/hooks/use-speech";
import { remember } from "@/lib/history";
import { MAX_UPLOAD_MB, MAX_VIDEO_SECONDS, videoProblem } from "@/lib/validation";
import { cn, percent } from "@/lib/utils";
import { api } from "@/services/api";
import type { LipResponse } from "@/types/api";

const RECORD_SECONDS = 6;
const PROMPTS = ["place blue at F nine now", "set red with B two please", "bin green in K four again", "lay white by S seven soon"];

type Job = { state: "idle" } | { state: "working" } | { state: "done"; result: LipResponse } | { state: "failed"; message: string };

export function LipStudio() {
  const [clip, setClip] = useState<{ file: Blob; url: string; name: string } | null>(null);
  const [job, setJob] = useState<Job>({ state: "idle" });
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [prompt, setPrompt] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const controller = useRef<AbortController | null>(null);
  const camera = useCamera();
  const speech = useSpeech();

  const choose = (file: Blob, name: string) => {
    const issue = videoProblem({ name, size: file.size });
    setProblem(issue);
    if (issue) return;
    controller.current?.abort();
    setJob({ state: "idle" });
    setClip({ file, url: URL.createObjectURL(file), name });
  };
  useEffect(() => () => void (clip && URL.revokeObjectURL(clip.url)), [clip]);
  useEffect(() => () => controller.current?.abort(), []);

  const recorder = useRecorder("video", RECORD_SECONDS, (blob) => {
    camera.stop();
    choose(blob, blob.type.includes("mp4") ? "Recording.mp4" : "Recording.webm");
  });

  const process = async () => {
    if (!clip) return;
    const mine = new AbortController();
    controller.current = mine;
    setJob({ state: "working" });
    try {
      const result = await api.lipRead(clip.file, mine.signal);
      if (!mine.signal.aborted) setJob({ state: "done", result });
    } catch (error) {
      if (mine.signal.aborted) return;
      setJob({ state: "failed", message: error instanceof Error ? error.message : "The video couldn't be processed." });
    }
  };

  const drop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) choose(file, file.name);
  };

  return (
    <>
      <ModelNotice task="lip" />
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          {clip ? (
            <div className="grid gap-4">
              <video key={clip.url} src={clip.url} controls muted playsInline aria-label="Video preview" className="aspect-video w-full rounded-2xl bg-[#062a32]" />
              <div className="flex flex-wrap items-center gap-3">
                {job.state === "working" ? (
                  <Button variant="outline" onClick={() => { controller.current?.abort(); setJob({ state: "idle" }); }}>
                    <X aria-hidden /> Cancel
                  </Button>
                ) : (
                  <Button onClick={process}>{job.state === "idle" ? "Read lips" : "Read again"}</Button>
                )}
                <Button variant="outline" disabled={job.state === "working"} onClick={() => { setClip(null); setJob({ state: "idle" }); }}>
                  <RotateCcw aria-hidden /> Use another video
                </Button>
                <span className="min-w-0 truncate text-muted">{clip.name}</span>
              </div>
            </div>
          ) : (
            <Tabs defaultValue="upload" onValueChange={(tab) => { if (tab === "upload") camera.stop(); setProblem(null); }}>
              <TabsList aria-label="Video source" className="mb-4">
                <TabsTrigger value="upload"><Upload aria-hidden /> Upload</TabsTrigger>
                <TabsTrigger value="record"><Circle aria-hidden /> Record</TabsTrigger>
              </TabsList>
              <TabsContent value="upload">
                <div
                  onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={drop}
                  className={cn(
                    "grid min-h-72 place-items-center rounded-2xl border-2 border-dashed border-line p-6 text-center",
                    dragging && "border-brand bg-panel",
                  )}
                >
                  <div className="grid justify-items-center gap-3">
                    <FileVideo aria-hidden className="size-10 text-muted" />
                    <p className="text-lg font-semibold">Drop a video here</p>
                    <Button onClick={() => input.current?.click()}>Choose a video</Button>
                    <input
                      ref={input}
                      type="file"
                      accept="video/*,.mkv,.mpg"
                      aria-label="Choose a video"
                      className="sr-only"
                      tabIndex={-1}
                      onChange={(event) => {
                        const file = event.target.files?.[0];
                        if (file) choose(file, file.name);
                        event.target.value = "";
                      }}
                    />
                    <p className="text-muted">Up to {MAX_VIDEO_SECONDS} seconds and {MAX_UPLOAD_MB} MB, with one face in view.</p>
                  </div>
                </div>
              </TabsContent>
              <TabsContent value="record" className="grid gap-4">
                <CameraStage
                  videoRef={camera.videoRef}
                  state={camera.state}
                  problem={camera.problem}
                  onStart={camera.start}
                  prompt="Face the camera with your mouth clearly lit. The microphone stays off."
                  live={recorder.recording ? `Recording · ${Math.max(0, RECORD_SECONDS - recorder.elapsed).toFixed(0)} s left` : "Camera on, not recording"}
                />
                <div className="flex flex-wrap items-center gap-3">
                  {recorder.recording ? (
                    <Button variant="danger" onClick={recorder.finish}><Square aria-hidden /> Finish</Button>
                  ) : (
                    <Button disabled={camera.state !== "on"} onClick={() => camera.streamRef.current && recorder.begin(camera.streamRef.current)}>
                      <Circle aria-hidden className="fill-current" /> Record
                    </Button>
                  )}
                  <p className="min-w-0 flex-1 text-lg">
                    Mouth the words: <strong>“{PROMPTS[prompt]}”</strong>
                  </p>
                  <Button variant="ghost" onClick={() => setPrompt((p) => (p + 1) % PROMPTS.length)}>Another sentence</Button>
                </div>
              </TabsContent>
            </Tabs>
          )}
          {problem && <Notice tone="bad" className="mt-4" title="That video can't be used">{problem}</Notice>}
        </div>

        <div className="min-w-0">
          <Card aria-live="polite">
            <CardTitle>Transcription</CardTitle>
            {job.state === "idle" && (
              <p className="text-muted">{clip ? "Ready. Press “Read lips” to begin." : "Add a video to see what the lips say."}</p>
            )}
            {job.state === "working" && <Working />}
            {job.state === "failed" && <Notice tone="bad" title="The video couldn't be read">{job.message}</Notice>}
            {job.state === "done" && <Result key={job.result.processing_ms} result={job.result} speech={speech} />}
          </Card>
        </div>
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <HistoryPanel modality="lip" title="Saved transcriptions" />
        <Card>
          <CardTitle>What it can read</CardTitle>
          <p className="text-muted">
            It learned six-word English commands from the GRID corpus: a command, colour, preposition, letter, digit and
            ending, such as “place blue at F nine now”. Any other speech is forced into that small vocabulary, so the
            result will be wrong.
          </p>
          <p className="mt-3 text-muted">
            Many sounds look the same on the lips. “Pat”, “bat” and “mat” can&apos;t be told apart by sight, so no lip
            reader is ever certain.
          </p>
        </Card>
      </div>
    </>
  );
}

const STAGES = ["Uploading the video", "Finding the mouth in each frame", "Reading lip movement"];

/** The server reports no progress, so this shows elapsed time rather than a made-up percentage. */
function Working() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div role="status">
      <p className="flex items-center gap-3 text-lg font-semibold">
        <Loader2 aria-hidden className="size-6 animate-spin text-brand" /> Processing · {seconds} s
      </p>
      <ol className="mt-3 grid list-decimal gap-1 pl-5 text-muted">
        {STAGES.map((stage) => <li key={stage}>{stage}</li>)}
      </ol>
      <p className="mt-3 text-muted">A few seconds of video usually takes under half a minute.</p>
    </div>
  );
}

function Result({ result, speech }: { result: LipResponse; speech: ReturnType<typeof useSpeech> }) {
  const [saved, setSaved] = useState(false);
  const { quality } = result;
  return (
    <div className="grid gap-5">
      <p className="text-3xl leading-tight font-bold">{result.text || "No words found"}</p>
      <Notice tone={result.reliable ? "good" : "warn"}>{result.message}</Notice>
      <Meter label="Expected word accuracy" value={result.confidence} color="var(--lip)" />
      {result.text && (
        <div className="flex flex-wrap gap-2">
          <SpeakButton speech={speech} text={result.text} />
          <Button
            variant="outline"
            onClick={() => navigator.clipboard.writeText(result.text).then(() => toast.success("Transcription copied"), () => toast.error("Your browser blocked copying."))}
          >
            <Copy aria-hidden /> Copy
          </Button>
          <Button
            variant="outline"
            disabled={saved}
            onClick={async () => {
              await remember({ modality: "lip", text: result.text, confidence: result.confidence, model: result.model });
              setSaved(true);
            }}
          >
            {saved ? <Check aria-hidden /> : <Save aria-hidden />} {saved ? "Saved" : "Save"}
          </Button>
        </div>
      )}
      {quality.warnings.length > 0 && (
        <Notice tone="warn" title="The video could be clearer">
          <ul className="list-disc pl-5">{quality.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </Notice>
      )}
      <div>
        <h3 className="mb-2 font-semibold">What the model saw</h3>
        <div className="grid grid-cols-4 gap-1.5">
          {result.mouth_preview.map((source, i) => (
            // eslint-disable-next-line @next/next/no-img-element
            <img key={i} src={source} alt={`Mouth crop ${i + 1} of ${result.mouth_preview.length}`} className="w-full rounded-md" />
          ))}
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-muted">
        <dt>Length</dt><dd className="text-right tabular-nums">{quality.duration_seconds} s, {quality.frames} frames</dd>
        <dt>Face visible</dt><dd className="text-right tabular-nums">{percent(quality.face_visible)}</dd>
        <dt>Processing time</dt><dd className="text-right tabular-nums">{(result.processing_ms / 1000).toFixed(1)} s</dd>
        <dt>Model</dt><dd className="min-w-0 text-right break-words">{result.model}</dd>
      </dl>
    </div>
  );
}
