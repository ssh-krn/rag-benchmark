// src/hooks/useSystemHealth.ts
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { CollectionsResponse, HealthResponse } from "@/types/rag";

export function useSystemHealth(pollIntervalMs = 30_000) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [collections, setCollections] = useState<CollectionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const seqRef = useRef(0);

  // `silent` refreshes (the 30s poll, the modal's Refresh button re-clicks)
  // must not flip `loading` back to true — that made the header pill flash
  // "Checking…" every poll even though we already had good data.
  const refresh = useCallback(async (opts?: { silent?: boolean }) => {
    const seq = ++seqRef.current;
    if (!opts?.silent) setLoading(true);
    const [h, c] = await Promise.allSettled([api.getHealth(), api.getCollections()]);
    if (seq !== seqRef.current) return; // a newer refresh superseded this one

    if (h.status === "fulfilled") setHealth(h.value);
    if (c.status === "fulfilled") setCollections(c.value);

    if (h.status === "rejected" || c.status === "rejected") {
      const reason = h.status === "rejected" ? h.reason : c.status === "rejected" ? c.reason : null;
      setError(reason instanceof Error ? reason.message : "Failed to reach backend");
      // If health itself failed, drop stale data so the pill/modal show the
      // unreachable state instead of a confident-looking old snapshot.
      if (h.status === "rejected") setHealth(null);
    } else {
      setError(null);
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    // Initial state is already `loading: true`, so the first fetch is silent;
    // only explicit user refreshes flip the loading flag. `refresh` only sets
    // state after its awaited fetches settle, so this is not a sync setState.
    // oxlint-disable-next-line
    void refresh({ silent: true });
    const id = window.setInterval(() => void refresh({ silent: true }), pollIntervalMs);
    return () => window.clearInterval(id);
  }, [refresh, pollIntervalMs]);

  return { health, collections, loading, error, refresh };
}
