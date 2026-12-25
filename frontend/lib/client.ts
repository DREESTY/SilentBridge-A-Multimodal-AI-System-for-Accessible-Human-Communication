/** Anonymous browser identity and preferences, kept in localStorage only. */

const ID = "silentbridge.client";
const PREFS = "silentbridge.preferences";

export interface Preferences {
  saveHistory: boolean;
  voice: string | null;
  rate: number;
}

const DEFAULTS: Preferences = { saveHistory: true, voice: null, rate: 1 };

let memoryId: string | null = null;

export function clientId(): string {
  try {
    const existing = localStorage.getItem(ID);
    if (existing) return existing;
    const created = crypto.randomUUID();
    localStorage.setItem(ID, created);
    return created;
  } catch {
    // Storage can be blocked. The identity then lasts for this page only.
    return (memoryId ??= crypto.randomUUID());
  }
}

export function readPreferences(): Preferences {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(PREFS) ?? "{}") };
  } catch {
    return DEFAULTS;
  }
}

export function writePreferences(change: Partial<Preferences>): Preferences {
  const next = { ...readPreferences(), ...change };
  try {
    localStorage.setItem(PREFS, JSON.stringify(next));
  } catch {
    // Not fatal: the setting applies until reload.
  }
  return next;
}
