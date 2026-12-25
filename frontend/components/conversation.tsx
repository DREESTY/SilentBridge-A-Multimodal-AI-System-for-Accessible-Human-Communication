"use client";

import { Eraser, Mic, Send, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { toast } from "sonner";
import { HistoryPanel } from "@/components/history-panel";
import { ModelNotice } from "@/components/model-notice";
import { VoiceSettings } from "@/components/speech-controls";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Empty } from "@/components/ui/feedback";
import { pickType } from "@/hooks/use-recorder";
import { useSpeech } from "@/hooks/use-speech";
import { remember } from "@/lib/history";
import { cn } from "@/lib/utils";
import { api } from "@/services/api";

const CHUNK_MS = 5000;
const LANGUAGES = [["", "Detect language"], ["en", "English"], ["hi", "Hindi"], ["bn", "Bengali"], ["ta", "Tamil"], ["te", "Telugu"], ["mr", "Marathi"]] as const;

interface Turn {
  id: string;
  from: "speech" | "typed";
  text: string;
}

export function Conversation() {
  const speech = useSpeech();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [listening, setListening] = useState(false);
  const [pending, setPending] = useState(0);
  const [draft, setDraft] = useState("");
  const [language, setLanguage] = useState("");
  const live = useRef<{ stream: MediaStream; active: boolean; recorder?: MediaRecorder } | null>(null);
  const order = useRef<Promise<void>>(Promise.resolve());

  const add = (from: Turn["from"], text: string) => setTurns((all) => [...all, { id: crypto.randomUUID(), from, text }]);

  const stop = useCallback(() => {
    const current = live.current;
    live.current = null;
    if (current) {
      current.active = false;
      if (current.recorder?.state === "recording") current.recorder.stop();
      current.stream.getTracks().forEach((track) => track.stop());
    }
    setListening(false);
  }, []);
  useEffect(() => stop, [stop]);

  const start = async () => {
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { noiseSuppression: true, echoCancellation: true } });
    } catch {
      toast.error("The microphone isn't available. Allow it for this site, then try again.");
      return;
    }
    const session = { stream, active: true } as NonNullable<typeof live.current>;
    live.current = session;
    setListening(true);
    // Each chunk is its own recording, because later slices of one recording
    // have no file header and can't be decoded alone.
    const next = () => {
      if (!session.active) return;
      const type = pickType("audio");
      const recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      session.recorder = recorder;
      recorder.ondataavailable = ({ data }) => {
        if (data.size < 1500) return;
        setPending((n) => n + 1);
        const answer = api.transcribe(new Blob([data], { type: recorder.mimeType.split(";")[0] }), language || undefined);
        answer.catch(() => undefined);
        // Chunks can finish out of order; show them in the order they were said.
        order.current = order.current.then(async () => {
          try {
            const { text, confidence, model } = await answer;
            if (text) {
              add("speech", text);
              void remember({ modality: "speech", text, confidence, model });
            }
          } catch (error) {
            toast.error(error instanceof Error ? error.message : "Transcription failed.");
            stop();
          } finally {
            setPending((n) => n - 1);
          }
        });
      };
      recorder.onstop = next;
      recorder.start();
      setTimeout(() => recorder.state === "recording" && recorder.stop(), CHUNK_MS);
    };
    next();
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const text = draft.trim();
    if (!text) return;
    add("typed", text);
    void speech.speak(text);
    setDraft("");
  };

  return (
    <>
      <ModelNotice task="speech" />
      <Card className="p-0 sm:p-0">
        <div className="flex flex-wrap items-center gap-3 border-b p-4">
          {listening ? (
            <Button variant="danger" onClick={stop}><Square aria-hidden /> Stop listening</Button>
          ) : (
            <Button onClick={start}><Mic aria-hidden /> Listen</Button>
          )}
          <label className="flex items-center gap-2">
            <span className="sr-only">Spoken language</span>
            <select value={language} onChange={(e) => setLanguage(e.target.value)} disabled={listening} className="min-h-11 rounded-xl border border-line bg-bg px-3">
              {LANGUAGES.map(([code, name]) => <option key={code} value={code}>{name}</option>)}
            </select>
          </label>
          <p role="status" className="text-muted">
            {listening ? (pending ? "Listening and writing" : "Listening. Text appears every few seconds.") : pending ? "Finishing the last words" : ""}
          </p>
          <Button variant="ghost" size="icon" className="ml-auto" aria-label="Clear conversation" disabled={!turns.length} onClick={() => setTurns([])}>
            <Eraser aria-hidden />
          </Button>
        </div>
        <div role="log" aria-label="Conversation" className="flex min-h-72 flex-col gap-3 p-4 sm:p-6">
          {turns.length === 0 && (
            <div className="m-auto">
              <Empty icon={Mic} title="Start a conversation">Press Listen to write down speech, or type below to speak.</Empty>
            </div>
          )}
          {turns.map((turn) => (
            <p
              key={turn.id}
              className={cn(
                "max-w-[88%] rounded-2xl px-5 py-3 text-2xl leading-snug font-semibold break-words",
                turn.from === "speech" ? "self-start bg-panel" : "self-end bg-brand text-on-brand",
              )}
            >
              <span className="sr-only">{turn.from === "speech" ? "Heard: " : "Typed: "}</span>
              {turn.text}
            </p>
          ))}
        </div>
        <form onSubmit={submit} className="flex gap-2 border-t p-4">
          <label htmlFor="reply" className="sr-only">Type a message to speak</label>
          <input
            id="reply"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            maxLength={500}
            placeholder="Type a message to speak"
            autoComplete="off"
            className="min-h-11 min-w-0 flex-1 rounded-xl border border-line bg-bg px-4 text-lg placeholder:text-muted"
          />
          <Button type="submit" disabled={!draft.trim()}><Send aria-hidden /> Speak</Button>
        </form>
      </Card>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card>
          <CardTitle>Voice</CardTitle>
          <VoiceSettings speech={speech} />
        </Card>
        <HistoryPanel modality="speech" title="Recent speech" />
      </div>
    </>
  );
}
