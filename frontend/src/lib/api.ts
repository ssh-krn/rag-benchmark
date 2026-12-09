// src/lib/api.ts
// Typed REST client for the read-only FastAPI backend. No upload/delete calls
// exist anywhere in this module by design.

import type {
  ChatRequest,
  ChatResponse,
  CheckpointReport,
  CollectionsResponse,
  EvalRunRequest,
  EvalRunStartResponse,
  EvalSummary,
  HealthResponse,
  LiveEvalRequest,
  LiveEvalResponse,
} from "@/types/rag";

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

/** FastAPI errors arrive as `{ detail: "..." }` (or a validation array).
 * Surface the human-readable detail instead of dumping raw JSON. */
function errorMessageFromBody(body: string, path: string, status: number): string {
  const fallback = `Request to ${path} failed (${status})`;
  if (!body) return fallback;
  try {
    const parsed = JSON.parse(body) as { detail?: unknown; message?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail) return parsed.detail;
    if (Array.isArray(parsed.detail)) {
      const first = parsed.detail[0] as { msg?: string } | undefined;
      if (first?.msg) return first.msg;
    }
    if (typeof parsed.message === "string" && parsed.message) return parsed.message;
  } catch {
    // Not JSON — use the body itself, trimmed to a sane length.
  }
  return body.length > 220 ? `${body.slice(0, 220)}…` : body;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    });
  } catch {
    throw new ApiError(`Could not reach the backend at ${API_BASE_URL}. Is it running?`, 0);
  }
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new ApiError(errorMessageFromBody(body, path, res.status), res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>("/api/health"),

  getCollections: () => request<CollectionsResponse>("/api/collections"),

  chat: (payload: ChatRequest) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  startEvalRun: (payload: EvalRunRequest) =>
    request<EvalRunStartResponse>("/api/evals/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getEvalRun: (runId: string) => request<CheckpointReport>(`/api/evals/runs/${encodeURIComponent(runId)}`),

  /** Latest completed benchmark, pre-computed into eval_results/. 404s until
   * the first run completes — callers should treat that as "no summary yet". */
  getEvalSummary: () => request<EvalSummary>("/api/eval/summary"),

  /** Single-question live DeepEval quick-check (≤2 modes, server-capped). */
  liveEval: (payload: LiveEvalRequest) =>
    request<LiveEvalResponse>("/api/eval/live", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export { ApiError };
