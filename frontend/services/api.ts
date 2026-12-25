import { clientId } from "@/lib/client";
import type * as T from "@/types/api";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<R>(path: string, init: RequestInit = {}, timeout = 30_000): Promise<R> {
  const signal = init.signal
    ? AbortSignal.any([init.signal, AbortSignal.timeout(timeout)])
    : AbortSignal.timeout(timeout);
  const headers = new Headers(init.headers);
  headers.set("X-Client-Id", clientId());
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api${path}`, { ...init, headers, signal });
  } catch (cause) {
    if (init.signal?.aborted) throw cause;
    const slow = cause instanceof DOMException && cause.name === "TimeoutError";
    throw new ApiError(
      slow
        ? "The server took too long to answer. Try a shorter clip."
        : "Can't reach the SilentBridge server. Check that it is running, then try again.",
      slow ? "timeout" : "offline",
      0,
    );
  }
  if (response.status === 204) return undefined as R;
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as T.ApiErrorBody | null;
    throw new ApiError(
      body?.error?.message ?? `The server answered with an error (${response.status}).`,
      body?.error?.code ?? "unknown",
      response.status,
    );
  }
  const type = response.headers.get("content-type") ?? "";
  return (type.includes("json") ? response.json() : response.blob()) as Promise<R>;
}

const post = <R>(path: string, body: unknown, init?: RequestInit) =>
  request<R>(path, { ...init, method: "POST", body: JSON.stringify(body) });

function upload<R>(path: string, parts: Record<string, Blob | string | null | undefined>, init?: RequestInit) {
  const form = new FormData();
  for (const [name, value] of Object.entries(parts)) {
    if (!value) continue;
    if (typeof value === "string") form.append(name, value);
    else form.append(name, value, value instanceof File ? value.name : `recording${extension(value.type)}`);
  }
  return request<R>(path, { ...init, method: "POST", body: form }, 180_000);
}

export function extension(mime: string): string {
  if (mime.includes("mp4")) return mime.startsWith("audio") ? ".m4a" : ".mp4";
  if (mime.includes("ogg")) return ".ogg";
  if (mime.includes("wav")) return ".wav";
  return ".webm";
}

export interface LandmarkClip {
  frames: number[][];
  duration_seconds?: number;
  aspect_ratio: number;
}

export const api = {
  health: () => request<T.Health>("/health", {}, 10_000),
  models: () => request<{ models: T.ModelStatus[] }>("/models/status").then((r) => r.models),
  signStream: (body: LandmarkClip & { session_id: string; times: number[]; reset?: boolean }) =>
    post<T.StreamResponse>("/sign/stream", body),
  lipRead: (file: Blob, signal?: AbortSignal) => upload<T.LipResponse>("/lipreading/predict", { file }, { signal }),
  multimodal: (parts: { sign?: LandmarkClip | null; lip?: Blob | null; audio?: Blob | null }) =>
    upload<T.MultimodalResponse>("/multimodal/predict", {
      sign_landmarks: parts.sign ? JSON.stringify(parts.sign) : null,
      lip_video: parts.lip,
      audio: parts.audio,
    }),
  transcribe: (file: Blob, language?: string) => upload<T.SpeechResponse>("/speech/transcribe", { file, language }),
  synthesize: (text: string, rate: number) => post<Blob>("/speech/synthesize", { text, rate }),
  vocabulary: () => request<T.VocabularyResponse>("/learning/vocabulary"),
  reference: (id: string) => request<T.ReferenceSign>(`/learning/vocabulary/${encodeURIComponent(id)}/reference`),
  evaluate: (body: LandmarkClip & { sign_id: string; duration_seconds: number }) =>
    post<T.EvaluateResponse>("/learning/evaluate", body),
  progress: () => request<T.ProgressResponse>("/learning/progress"),
  history: (query: { modality?: T.Modality; limit?: number } = {}) => {
    const params = new URLSearchParams({ limit: String(query.limit ?? 20) });
    if (query.modality) params.set("modality", query.modality);
    return request<{ items: T.HistoryItem[]; total: number }>(`/history?${params}`);
  },
  saveHistory: (entry: { modality: T.Modality; text: string; confidence?: number | null; model?: string | null }) =>
    post<T.HistoryItem>("/history", entry),
  usage: () => request<{ counts: Record<string, number> }>("/history/stats").then((r) => r.counts),
  eraseHistory: () => request<void>("/history", { method: "DELETE" }),
  metrics: () => request<T.MetricsResponse>("/analytics/metrics"),
  comparison: () => request<{ comparisons: T.Comparison[] }>("/analytics/model-comparison").then((r) => r.comparisons),
  confusion: () => request<T.Confusion>("/analytics/confusion"),
};
