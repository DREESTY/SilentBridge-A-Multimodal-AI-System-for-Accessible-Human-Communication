import { readPreferences } from "@/lib/client";
import { api } from "@/services/api";
import type { Modality } from "@/types/api";

export const HISTORY_EVENT = "silentbridge:history";

/** Save recognised text if the user allows it. Never blocks the interface. */
export async function remember(entry: {
  modality: Modality;
  text: string;
  confidence?: number | null;
  model?: string | null;
}): Promise<void> {
  if (!readPreferences().saveHistory || !entry.text.trim()) return;
  try {
    await api.saveHistory(entry);
    window.dispatchEvent(new Event(HISTORY_EVENT));
  } catch (error) {
    console.warn("History was not saved", error);
  }
}
