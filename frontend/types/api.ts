export type Modality = "sign" | "lip" | "speech" | "fusion";

export interface ApiErrorBody {
  error: { code: string; message: string };
}

export interface Health {
  status: "ok" | "degraded";
  version: string;
  environment: string;
  database: boolean;
  uptime_seconds: number;
}

export interface ModelStatus {
  task: "sign" | "lip" | "fusion" | "speech" | "synthesis" | "learning";
  label: string;
  state: "ready" | "not_trained" | "checkpoint_missing" | "disabled";
  detail: string;
  model: string | null;
  version: string | null;
  kind: "trained_here" | "pretrained" | "rule_based" | null;
}

export interface SignCandidate {
  id: string;
  label: string;
  category: string;
  confidence: number;
}

export interface StreamResponse {
  state: "no_person" | "waiting" | "signing" | "recognised" | "uncertain";
  message: string;
  live: SignCandidate[];
  committed: SignCandidate | null;
  threshold: number;
  model: string;
}

export interface LipResponse {
  text: string;
  confidence: number;
  reliable: boolean;
  message: string;
  quality: {
    frames: number;
    fps: number;
    duration_seconds: number;
    face_visible: number;
    lip_movement: number;
    warnings: string[];
  };
  mouth_preview: string[];
  model: string;
  domain: string;
  processing_ms: number;
}

export interface ModalityReading {
  modality: "sign" | "lip" | "speech";
  status: "used" | "low_confidence" | "not_provided" | "unavailable" | "failed";
  text: string | null;
  confidence: number | null;
  contribution: number;
  detail: string;
}

export interface MultimodalResponse {
  text: string | null;
  confidence: number;
  recognised: boolean;
  conflict: boolean;
  method: string;
  message: string;
  candidates: { id: string; label: string; confidence: number }[];
  modalities: ModalityReading[];
  processing_ms: number;
}

export interface SpeechResponse {
  text: string;
  language: string;
  language_confidence: number;
  confidence: number;
  duration_seconds: number;
  model: string;
  processing_ms: number;
}

export interface VocabularyItem {
  id: string;
  label: string;
  category: string;
  hands: number;
  duration_seconds: number;
  evaluable: boolean;
}

export interface VocabularyResponse {
  items: VocabularyItem[];
  categories: string[];
  total: number;
}

export interface ReferenceSign {
  sign: VocabularyItem;
  frames: number[][];
  hands_present: boolean[][];
  source: string;
}

export interface EvaluateResponse {
  sign_id: string;
  score: number;
  passed: boolean;
  components: Record<"position" | "handshape" | "orientation" | "movement", number>;
  feedback: string[];
  mirrored: boolean;
  reliable: boolean;
  model_opinion: { top_label: string; confidence: number; agrees: boolean; confident: boolean } | null;
}

export interface ProgressResponse {
  signs_practised: number;
  signs_passed: number;
  vocabulary_size: number;
  progress: { sign_id: string; label: string; attempts: number; best_score: number; last_practised_at: string }[];
  recent: { sign_id: string; label: string; score: number; created_at: string }[];
}

export interface HistoryItem {
  id: string;
  session_id: string;
  modality: Modality;
  text: string;
  confidence: number | null;
  model: string | null;
  created_at: string;
}

export interface ModelReport {
  name: string;
  version: string;
  task: "sign" | "lip" | "fusion";
  architecture: string;
  dataset: string;
  trained_at: string;
  training_seconds: number | null;
  parameters: number | null;
  available: boolean;
  serving: boolean;
  metrics: Record<string, Record<string, unknown>>;
  hyperparameters: Record<string, unknown>;
  history: Record<string, number>[];
  notes: string;
}

export interface MetricsResponse {
  trained: boolean;
  models: ModelReport[];
  practice: Record<string, number>;
}

export interface Comparison {
  task: "sign" | "lip";
  metrics: string[];
  rows: {
    name: string;
    architecture: string;
    protocol: string;
    serving: boolean;
    values: Record<string, number | null>;
  }[];
}

export interface Confusion {
  model: string;
  labels: string[];
  matrix: number[][];
  most_confused: { actual: string; predicted: string; count: number; of: number }[];
}
