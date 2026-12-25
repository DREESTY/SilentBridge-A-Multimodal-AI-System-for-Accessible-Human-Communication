"use client";

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { toast } from "sonner";
import { readPreferences, writePreferences } from "@/lib/client";
import { api } from "@/services/api";

const NONE: SpeechSynthesisVoice[] = [];
let cached = NONE;

function subscribe(notify: () => void) {
  if (!("speechSynthesis" in window)) return () => undefined;
  const refresh = () => {
    cached = speechSynthesis.getVoices();
    notify();
  };
  refresh();
  speechSynthesis.addEventListener("voiceschanged", refresh);
  return () => speechSynthesis.removeEventListener("voiceschanged", refresh);
}

/** Browser voices first; the server's voice only when the browser has none. */
export function useSpeech() {
  const voices = useSyncExternalStore(subscribe, () => cached, () => NONE);
  const [speaking, setSpeaking] = useState(false);
  const [voice, setVoice] = useState<string | null>(null);
  const [rate, setRate] = useState(1);

  useEffect(() => {
    const saved = readPreferences();
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setVoice(saved.voice);
    setRate(saved.rate);
    return () => {
      if ("speechSynthesis" in window) speechSynthesis.cancel();
    };
  }, []);

  const stop = useCallback(() => {
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    setSpeaking(false);
  }, []);

  const speak = useCallback(
    async (text: string) => {
      const words = text.trim();
      if (!words) return;
      setSpeaking(true);
      if ("speechSynthesis" in window && speechSynthesis.getVoices().length > 0) {
        speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(words);
        const chosen = speechSynthesis.getVoices().find((v) => v.voiceURI === voice);
        if (chosen) {
          utterance.voice = chosen;
          utterance.lang = chosen.lang;
        } else utterance.lang = "en-IN";
        utterance.rate = rate;
        utterance.onend = () => setSpeaking(false);
        utterance.onerror = (event) => {
          setSpeaking(false);
          if (event.error !== "canceled" && event.error !== "interrupted") toast.error("Your browser couldn't speak that.");
        };
        speechSynthesis.speak(utterance);
        return;
      }
      try {
        const url = URL.createObjectURL(await api.synthesize(words, rate));
        const audio = new Audio(url);
        audio.onended = audio.onerror = () => {
          URL.revokeObjectURL(url);
          setSpeaking(false);
        };
        await audio.play();
      } catch (error) {
        setSpeaking(false);
        toast.error(error instanceof Error ? error.message : "Speech isn't available.");
      }
    },
    [voice, rate],
  );

  return {
    voices,
    voice,
    rate,
    speaking,
    speak,
    stop,
    chooseVoice: (uri: string | null) => {
      setVoice(uri);
      writePreferences({ voice: uri });
    },
    chooseRate: (value: number) => {
      setRate(value);
      writePreferences({ rate: value });
    },
  };
}
