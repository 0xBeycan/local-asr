// A typed client for the server's API (README.md, API). The optional access token lives in this browser only.

export type JobStatus = "queued" | "running" | "done" | "error" | "canceled";

export interface Job {
  id: string;
  filename: string;
  model: string;
  language: string | null;
  prompt: string | null;
  align: boolean;
  status: JobStatus;
  stage: string;
  progress: number;
  error: string | null;
  media: "audio" | "video";
  size: number;
  duration: number | null;
  detected_language: string | null;
  cost: number | null;
  created: number;
  started: number | null;
  finished: number | null;
}

export interface Model {
  id: string;
  name: string;
  engine: "local" | "openrouter";
  description: string;
  native_timestamps: { segment: boolean; word: boolean };
  pricing?: Record<string, unknown>;
}

export interface Language {
  code: string;
  name: string;
  align: boolean;
}

export interface Segment {
  id: number;
  start: number;
  end: number;
  text: string;
}

export interface Transcript {
  text: string;
  language: string | null;
  duration: number;
  model: string;
  segments: Segment[];
  words?: { word: string; start: number; end: number }[];
  usage: { seconds: number; cost?: number };
}

export interface Health {
  status: string;
  version: string;
  auth: boolean;
  default_model: string;
  device: string | null;
  local_loaded: string[];
  openrouter: { key: "env" | "settings" | null; catalog_error: string | null };
}

const TOKEN_KEY = "local-asr.token";

export const token = {
  get: () => localStorage.getItem(TOKEN_KEY) ?? "",
  set: (value: string) => (value ? localStorage.setItem(TOKEN_KEY, value) : localStorage.removeItem(TOKEN_KEY)),
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

function headers(extra?: HeadersInit): Headers {
  const h = new Headers(extra);
  const t = token.get();
  if (t) h.set("Authorization", `Bearer ${t}`);
  return h;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { ...init, headers: headers(init?.headers) });
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      message = body?.error?.message ?? body?.detail ?? message;
    } catch {
      // not JSON
    }
    throw new ApiError(typeof message === "string" ? message : JSON.stringify(message), res.status);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const api = {
  health: () => call<Health>("/api/health"),
  models: () => call<{ data: Model[] }>("/api/v1/audio/transcriptions/models").then((r) => r.data),
  languages: () => call<{ data: Language[] }>("/api/languages").then((r) => r.data),
  jobs: () => call<{ data: Job[] }>("/api/jobs").then((r) => r.data),
  transcript: (id: string) => call<Transcript>(`/api/jobs/${id}/transcript`),
  deleteJob: (id: string) => call<void>(`/api/jobs/${id}`, { method: "DELETE" }),
  createJob: (file: File, options: { model: string; language: string; prompt: string; align: boolean }) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model", options.model);
    form.append("language", options.language);
    form.append("prompt", options.prompt);
    form.append("align", String(options.align));
    return call<Job>("/api/jobs", { method: "POST", body: form });
  },
  settings: () => call<{ openrouter_key: Health["openrouter"]["key"] }>("/api/settings"),
  saveOpenRouterKey: (key: string | null) =>
    call<{ openrouter_key: Health["openrouter"]["key"] }>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ openrouter_api_key: key }),
    }),
};

/** A URL that carries the access token, for <audio>/<video> and downloads, which cannot send headers. */
export async function authedUrl(path: string): Promise<string> {
  if (!token.get()) return path;
  const res = await fetch(path, { headers: headers() });
  if (!res.ok) throw new ApiError(res.statusText, res.status);
  return URL.createObjectURL(await res.blob());
}
