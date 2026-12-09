// src/hooks/useEvalRunner.ts
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { CheckpointReport, EvalRunRequest, RagMode } from "@/types/rag";

const POLL_MS = 3000;
/** Give up polling after this many consecutive failures instead of hitting a
 * dead/removed run endpoint forever. */
const MAX_POLL_FAILURES = 5;

export function useEvalRunner() {
  const [runId, setRunId] = useState<string | null>(null);
  const [report, setReport] = useState<CheckpointReport | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pastRunIds, setPastRunIds] = useState<string[]>(() => {
    try {
      const parsed = JSON.parse(localStorage.getItem("rag.eval.pastRuns") || "[]");
      return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
    } catch {
      return [];
    }
  });
  const pollRef = useRef<number | null>(null);
  const failuresRef = useRef(0);
  const inFlightRef = useRef(false);

  const persistRunId = useCallback((id: string) => {
    setPastRunIds((prev) => {
      const next = [id, ...prev.filter((r) => r !== id)].slice(0, 20);
      try {
        localStorage.setItem("rag.eval.pastRuns", JSON.stringify(next));
      } catch {
        // Storage unavailable (private mode / quota) — the in-memory list still works.
      }
      return next;
    });
  }, []);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const poll = useCallback(
    async (id: string) => {
      if (inFlightRef.current) return; // a slow poll must not stack up
      inFlightRef.current = true;
      try {
        const r = await api.getEvalRun(id);
        failuresRef.current = 0;
        setReport(r);
        if (r.status === "completed" || r.status === "failed") {
          stopPolling();
        }
      } catch (err) {
        failuresRef.current += 1;
        const message = err instanceof Error ? err.message : "Failed to poll run status";
        if (failuresRef.current >= MAX_POLL_FAILURES) {
          stopPolling();
          setError(`Stopped polling run ${id} after repeated failures: ${message}`);
        } else {
          setError(message);
        }
      } finally {
        inFlightRef.current = false;
      }
    },
    [stopPolling],
  );

  const startPolling = useCallback(
    (id: string) => {
      stopPolling();
      failuresRef.current = 0;
      void poll(id);
      pollRef.current = window.setInterval(() => void poll(id), POLL_MS);
    },
    [poll, stopPolling],
  );

  const startRun = useCallback(
    async (opts: {
      datasetPath: string;
      targetModes: RagMode[];
      batchSize: number;
      sleepBetweenBatches: number;
      resumeRunId?: string;
    }) => {
      setStarting(true);
      setError(null);
      setReport(null); // never show the previous run's numbers under a new run
      try {
        const payload: EvalRunRequest = {
          dataset_path: opts.datasetPath,
          target_modes: opts.targetModes,
          batch_size: opts.batchSize,
          sleep_between_batches: opts.sleepBetweenBatches,
          resume_run_id: opts.resumeRunId,
        };
        const res = await api.startEvalRun(payload);
        setRunId(res.run_id);
        persistRunId(res.run_id);
        startPolling(res.run_id);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to start evaluation run");
      } finally {
        setStarting(false);
      }
    },
    [persistRunId, startPolling],
  );

  const resumeRun = useCallback(
    (id: string) => {
      setRunId(id);
      setError(null);
      setReport(null);
      persistRunId(id);
      startPolling(id);
    },
    [persistRunId, startPolling],
  );

  useEffect(() => () => stopPolling(), [stopPolling]);

  return { runId, report, starting, error, pastRunIds, startRun, resumeRun, stopPolling };
}
