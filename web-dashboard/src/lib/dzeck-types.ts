/** Tipe data bersama antara API routes dan komponen Web UI DZECK-1. */

export interface TrainEvent {
  type: "train" | "val";
  t?: string;
  step: number;
  epoch?: number;
  loss?: number;
  lr?: number;
  tps?: number;
  ram_mb?: number;
  tokens_seen?: number;
  sec_per_step?: number;
  val_loss?: number;
  val_ppl?: number;
}

export interface SampleEvent {
  t?: string;
  step: number;
  prompt: string;
  output: string;
  val_loss?: number;
  val_ppl?: number;
}

export interface TrainingStatus {
  state?: string;
  step?: number;
  max_steps?: number;
  epoch?: number;
  loss?: number;
  val_loss?: number;
  val_ppl?: number;
  best_val_loss?: number;
  lr?: number;
  tps?: number;
  ram_mb?: number;
  tokens_seen?: number;
  eta_seconds?: number;
  run_seconds?: number;
  params?: number;
  vocab_size?: number;
  context_len?: number;
  batch_size?: number;
  layers?: number;
  heads?: number;
  embed_dim?: number;
  corpus_tokens?: number;
  val_tokens?: number;
  train_docs?: number;
  val_docs?: number;
  message?: string;
  updated_at?: string;
}

export interface SysInfo {
  mem_total_mb: number;
  mem_used_mb: number;
  mem_avail_mb: number;
  disk_total_mb: number;
  disk_used_mb: number;
  disk_avail_mb: number;
}

export interface PipelineInfo {
  dataset: boolean;
  tokenizer: boolean;
  bins: boolean;
  bin_meta?: { vocab_size?: number; train_tokens?: number; val_tokens?: number; train_docs?: number; val_docs?: number };
  dataset_meta?: { source?: string; license?: string; n_docs_train?: number; n_docs_val?: number; n_chars_train?: number; fetched_at_utc?: string };
  fetch_running?: boolean;
}

export interface DzeckStatusResponse {
  machine: {
    state: string;
    name: string;
    vcpus?: number;
    memMiB?: number;
    diskGiB?: number;
    runStartedAt?: string;
    maxRunMinutes?: number;
    runMinutesLeft?: number | null;
    cooldownUntil?: string | null;
  } | null;
  training: TrainingStatus | null;
  proc: { training: boolean; api: boolean; prepare: boolean };
  sys: SysInfo | null;
  load: string | null;
  tail: TrainEvent[];
  checkpoints: { name: string; sizeBytes: number }[];
  eval: Record<string, unknown> | null;
  pipeline: PipelineInfo;
  error?: string | null;
}

export interface ControlResponse {
  ok: boolean;
  action?: string;
  message: string;
  machineState?: string;
}

/** Baris log real-time dari mini-service dzeck-live (atau fallback HTTP). */
export interface LogLine {
  /** train | pipeline | eval | data | kontrol | sistem */
  source: string;
  line: string;
  ts: string;
}

export interface LogsResponse {
  logs: LogLine[];
  machineState: string;
  error?: string | null;
}

export interface GenerateResponse {
  ok: boolean;
  output?: string;
  prompt?: string;
  gen_seconds?: number;
  meta?: Record<string, unknown>;
  error?: string;
}

/** Pesan chat dengan model DZECK-1. */
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  /** meta jawaban (detik, engine, mode, step checkpoint) */
  meta?: { gen_seconds?: number; engine?: string; mode?: string; step?: number };
}

export interface ChatApiResponse {
  ok: boolean;
  output?: string;
  prompt_built?: string;
  gen_seconds?: number;
  meta?: Record<string, unknown>;
  error?: string;
}
