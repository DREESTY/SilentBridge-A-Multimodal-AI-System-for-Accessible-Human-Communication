"use client";

import { Square, Volume2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { useSpeech } from "@/hooks/use-speech";

const field = "min-h-11 min-w-0 rounded-xl border border-line bg-bg px-3 text-base";

export function VoiceSettings({ speech }: { speech: ReturnType<typeof useSpeech> }) {
  const languages = [...new Set(speech.voices.map((v) => v.lang))].sort();
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <label className="grid min-w-0 gap-1.5">
        <span className="font-semibold">Voice</span>
        <select
          className={field}
          value={speech.voice ?? ""}
          onChange={(event) => speech.chooseVoice(event.target.value || null)}
          disabled={speech.voices.length === 0}
        >
          <option value="">{speech.voices.length ? "Browser default" : "Server voice"}</option>
          {languages.map((language) => (
            <optgroup key={language} label={language}>
              {speech.voices
                .filter((v) => v.lang === language)
                .map((v) => (
                  <option key={v.voiceURI} value={v.voiceURI}>
                    {v.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </label>
      <label className="grid gap-1.5">
        <span className="font-semibold">Speed: {speech.rate.toFixed(1)}×</span>
        <input
          type="range"
          min={0.5}
          max={2}
          step={0.1}
          value={speech.rate}
          onChange={(event) => speech.chooseRate(Number(event.target.value))}
          className="min-h-11 accent-brand"
        />
      </label>
    </div>
  );
}

export const SpeakButton = ({
  speech,
  text,
  label = "Speak",
}: {
  speech: ReturnType<typeof useSpeech>;
  text: string;
  label?: string;
}) =>
  speech.speaking ? (
    <Button onClick={speech.stop}>
      <Square aria-hidden /> Stop
    </Button>
  ) : (
    <Button onClick={() => speech.speak(text)} disabled={!text.trim()}>
      <Volume2 aria-hidden /> {label}
    </Button>
  );
