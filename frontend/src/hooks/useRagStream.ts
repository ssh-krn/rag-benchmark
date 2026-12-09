// src/hooks/useRagStream.ts
// Manages streaming tokens, trace steps, derived grader verdicts and
// retrieved-context metadata for the chat workbench.
//
// Reconciled against the backend's actual /api/chat/stream contract
// (app/api/routes.py): frames are `trace` (one ExecutionStep), `context`
// (a bare SourceMetadata[] array), `token` ({ text }, currently the full
// answer in one frame, emitted only after the whole pipeline finishes),
// `final` (the complete ChatResponse) and `error` ({ error }). See the
// comment block above the SSE types in types/rag.ts for the full rationale.
// Falls back to POST /api/chat if the SSE transport fails or ends without
// a `final` frame (an in-band `error` frame is deterministic — no fallback).

import { useCallback, useRef, useState } from "react";
import { API_BASE_URL, api } from "@/lib/api";
import { streamSSE } from "@/lib/sse";
import { GROQ_MODELS } from "@/types/rag";
import type {
  ChatMessage,
  ChatResponse,
  ContextFrame,
  ErrorEvent,
  ExecutionStep,
  GradeRecord,
  ParsedSSEFrame,
  RagMode,
  TokenEvent,
  TraceFrame,
} from "@/types/rag";

function uid(prefix = "msg"): string {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

/** Trace step node names that represent a self-correction retry, used to
 * compute a client-side retry count since the backend doesn't send one.
 * Must match the backend's actual node names (corrective_rag.py /
 * agentic_rag.py): `query_rewriter`, `pop_rejected_draft`, `pop_and_retry`. */
const RETRY_NODE_PATTERN = /query_rewriter|rewrite_query|pop_rejected_draft|pop_and_retry/i;

/** Node names that represent a relevance/groundedness grader or auditor. */
const GRADER_NODE_PATTERNS: { match: RegExp; grader: string }[] = [
  { match: /relevance_grader/i, grader: "relevance" },
  { match: /groundedness_grader/i, grader: "groundedness" },
  { match: /groundedness_audit/i, grader: "groundedness" },
];

const VERDICT_PATTERN = /\b(GROUNDED|HALLUCINATED|NOT RELEVANT|RELEVANT)\b/i;

/** Derives GradeRecord[] from whatever execution_trace steps are available so
 * far. Recomputed (not appended) each time the trace grows, since backend
 * step descriptions are the only source of grader verdicts on the wire. */
function deriveGrades(steps: ExecutionStep[]): GradeRecord[] {
  const counters: Record<string, number> = {};
  const records: GradeRecord[] = [];

  steps.forEach((step, i) => {
    const found = GRADER_NODE_PATTERNS.find((p) => p.match.test(step.node));
    if (!found) return;
    const verdictMatch = step.description.match(VERDICT_PATTERN);
    const verdict = verdictMatch ? verdictMatch[1].toLowerCase() : "unknown";
    const attempt = counters[found.grader] ?? 0;
    records.push({
      id: `grade_${i}_${found.grader}`,
      grader: found.grader,
      verdict,
      retry_attempt: attempt,
      reasoning: step.description,
      timestamp: step.timestamp ?? Date.now(),
    });
    counters[found.grader] = attempt + 1;
  });

  return records;
}

function countRetries(steps: ExecutionStep[]): number {
  return steps.filter((s) => RETRY_NODE_PATTERN.test(s.node)).length;
}

interface SendParams {
  question: string;
  mode: RagMode;
  collectionName?: string;
  graphName?: string;
}

export function useRagStream() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const startRef = useRef<number>(0);
  const firstTokenRef = useRef<number | null>(null);

  const updateAssistant = useCallback((id: string, patch: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) => {
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== id) return m;
        const delta = typeof patch === "function" ? patch(m) : patch;
        return { ...m, ...delta };
      }),
    );
  }, []);

  const clear = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setIsStreaming(false);
  }, []);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages((prev) => {
      const idx = [...prev].reverse().findIndex((m) => m.role === "assistant" && m.isStreaming);
      if (idx === -1) return prev;
      const at = prev.length - 1 - idx;
      return prev.map((m, i) =>
        i === at
          ? {
              ...m,
              isStreaming: false,
              content: m.content ? `${m.content}\n\n_Stopped._` : "_Generation stopped._",
              rawFrames: m.rawFrames,
            }
          : m,
      );
    });
  }, []);

  const applyFinalResponse = useCallback(
    (assistantId: string, res: ChatResponse, totalLatencyMs: number, opts?: { transportFallback?: boolean }) => {
      updateAssistant(assistantId, (m) => ({
        content: res.answer,
        isStreaming: false,
        error: undefined,
        retrievedContext: res.retrieved_context,
        executionTrace: res.execution_trace,
        grades: deriveGrades(res.execution_trace ?? []),
        matchedEntities: res.matched_entities ?? undefined,
        relationships: res.relationships ?? undefined,
        subgraphNodes: res.subgraph_nodes ?? undefined,
        subgraphEdges: res.subgraph_edges ?? undefined,
        modelUsed: res.model_used ?? undefined,
        providerUsed: res.provider_used ?? undefined,
        // "Fallback" = the first model in the Groq chain was not the one that
        // ultimately answered (cooldown/quota/failure), or the synchronous
        // transport fallback had to be used.
        fallbackOccurred: (!!res.model_used && res.model_used !== GROQ_MODELS[0]) || !!opts?.transportFallback,
        totalLatencyMs,
        ttftMs: m.ttftMs,
        retryCount: countRetries(res.execution_trace ?? []),
      }));
    },
    [updateAssistant],
  );

  const sendMessage = useCallback(
    async ({ question, mode, collectionName, graphName }: SendParams) => {
      // Guard against concurrent sends (e.g. a starter prompt clicked while a
      // stream is running) — they would share startRef/abortRef and corrupt
      // each other's latency and trace state.
      if (abortRef.current) return;

      const userMsg: ChatMessage = {
        id: uid("user"),
        role: "user",
        content: question,
        mode,
        collectionName,
        graphName,
      };
      const assistantId = uid("assistant");
      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        mode,
        collectionName,
        graphName,
        isStreaming: true,
        executionTrace: [],
        toolCalls: [],
        grades: [],
        rawFrames: [],
        retrievedContext: [],
      };
      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setIsStreaming(true);

      startRef.current = performance.now();
      firstTokenRef.current = null;
      const controller = new AbortController();
      abortRef.current = controller;

      let gotFinalFrame = false;
      let gotErrorFrame = false;

      const requestBody = {
        query: question,
        mode,
        collection_name: collectionName,
        graph_name: graphName,
      };

      await streamSSE({
        url: `${API_BASE_URL}/api/chat/stream`,
        body: requestBody,
        signal: controller.signal,
        onFrame: (frame: ParsedSSEFrame) => {
          updateAssistant(assistantId, (m) => ({ rawFrames: [...(m.rawFrames ?? []), frame] }));

          switch (frame.event) {
            case "trace": {
              const step = frame.data as TraceFrame;
              updateAssistant(assistantId, (m) => {
                const prevTrace = m.executionTrace ?? [];
                const timestamp = step.timestamp ?? frame.receivedAt;
                const prev = prevTrace[prevTrace.length - 1];
                const durationMs =
                  prev?.timestamp != null && timestamp >= prev.timestamp ? timestamp - prev.timestamp : undefined;
                const nextTrace = [...prevTrace, { ...step, timestamp, durationMs }];
                return { executionTrace: nextTrace, grades: deriveGrades(nextTrace) };
              });
              break;
            }
            case "context": {
              const sources = frame.data as ContextFrame;
              updateAssistant(assistantId, { retrievedContext: Array.isArray(sources) ? sources : [] });
              break;
            }
            case "token": {
              if (firstTokenRef.current === null) {
                firstTokenRef.current = performance.now();
                updateAssistant(assistantId, { ttftMs: Math.round(firstTokenRef.current - startRef.current) });
              }
              const text = (frame.data as TokenEvent)?.text ?? "";
              // The backend currently sends the complete answer as a single
              // `token` frame (replace), but if it ever sends true incremental
              // deltas (append) both shapes are handled: a frame that extends
              // what we already have replaces, anything else appends.
              updateAssistant(assistantId, (m) => {
                const current = m.content ?? "";
                if (!text) return { content: current };
                if (!current || text.startsWith(current)) return { content: text };
                if (current.startsWith(text)) return { content: current };
                return { content: current + text };
              });
              break;
            }
            case "final": {
              gotFinalFrame = true;
              const res = frame.data as ChatResponse;
              const totalLatencyMs = Math.round(performance.now() - startRef.current);
              applyFinalResponse(assistantId, res, totalLatencyMs);
              break;
            }
            case "error": {
              gotErrorFrame = true;
              const d = frame.data as ErrorEvent;
              updateAssistant(assistantId, { error: d.error, isStreaming: false });
              break;
            }
          }
        },
      });

      // Fallback: the stream ended (network failure, or a clean close from a
      // truncated/proxied connection) without a `final` frame and without an
      // in-band `error` — retry once via synchronous POST /api/chat. Aborted
      // streams (Stop/Clear) never fall back.
      if (!gotFinalFrame && !gotErrorFrame && !controller.signal.aborted) {
        try {
          const res = await api.chat(requestBody);
          if (!controller.signal.aborted) {
            applyFinalResponse(assistantId, res, Math.round(performance.now() - startRef.current), {
              transportFallback: true,
            });
          }
        } catch (err) {
          if (!controller.signal.aborted) {
            updateAssistant(assistantId, {
              isStreaming: false,
              error: err instanceof Error ? err.message : "Both streaming and fallback requests failed.",
            });
          }
        }
      } else if (!gotFinalFrame && !controller.signal.aborted) {
        // In-band error frame already marked the message; just settle flags.
        updateAssistant(assistantId, { isStreaming: false });
      }

      if (abortRef.current === controller) abortRef.current = null;
      setIsStreaming(false);
    },
    [updateAssistant, applyFinalResponse],
  );

  const retryLast = useCallback(
    async (overrides?: Partial<SendParams>) => {
      const lastUser = [...messages].reverse().find((m) => m.role === "user");
      if (!lastUser) return;
      await sendMessage({
        question: lastUser.content,
        mode: overrides?.mode ?? lastUser.mode ?? "traditional_rag",
        collectionName: overrides?.collectionName ?? lastUser.collectionName,
        graphName: overrides?.graphName ?? lastUser.graphName,
      });
    },
    [messages, sendMessage],
  );

  return { messages, isStreaming, sendMessage, retryLast, clear, stop };
}
