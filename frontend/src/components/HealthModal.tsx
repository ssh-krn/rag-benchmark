// src/components/HealthModal.tsx
// System health — Groq-only by design. The /api/health payload still carries
// inert legacy provider keys for wire compatibility; they are never rendered.
import type { HealthResponse } from "@/types/rag";
import { GROQ_MODELS } from "@/types/rag";
import { AnimatePresence, motion } from "framer-motion";
import { Database, RefreshCcw, Share2, Timer, X } from "lucide-react";
import { useEffect, useRef } from "react";

interface HealthModalProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  error?: string | null;
  loading?: boolean;
  onRefresh: () => void;
}

type ModelStatus = { tone: "verified" | "failed" | "cooling" | "unchecked"; label: string; reason?: string };

function modelStatus(health: HealthResponse, model: string): ModelStatus {
  const report = health.preflight_verification?.groq;
  const cooldown = (health.active_cooldowns ?? []).find((c) => c.provider === "groq" && c.model === model);
  if (cooldown) {
    return {
      tone: "cooling",
      label: `cooling down · ${Math.ceil(cooldown.seconds_remaining)}s`,
      reason: cooldown.reason,
    };
  }
  if (report?.verified_models?.includes(model)) return { tone: "verified", label: "verified" };
  const rejected = report?.rejected_models?.[model];
  if (rejected) return { tone: "failed", label: "not available", reason: rejected };
  if (!report) return { tone: "unchecked", label: "not checked" };
  return { tone: "failed", label: "not available", reason: report.error ?? undefined };
}

const STATUS_DOT: Record<ModelStatus["tone"], string> = {
  verified: "bg-emerald",
  cooling: "bg-amber",
  failed: "bg-coral",
  unchecked: "bg-ink-faint",
};
const STATUS_TEXT: Record<ModelStatus["tone"], string> = {
  verified: "text-emerald",
  cooling: "text-amber",
  failed: "text-coral",
  unchecked: "text-ink-faint",
};

export function HealthModal({ open, onClose, health, error, loading, onRefresh }: HealthModalProps) {
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = prevOverflow;
    };
  }, [open, onClose]);

  const groqReachable = health?.preflight_verification?.groq?.reachable ?? false;
  const groqError = health?.preflight_verification?.groq?.error;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex items-start justify-center bg-ink/30 p-4 pt-10 backdrop-blur-sm sm:pt-16"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-labelledby="health-modal-title"
            className="max-h-[84vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-border-strong bg-panel shadow-[0_24px_70px_rgba(24,24,27,0.22)]"
            initial={{ opacity: 0, y: -10, scale: 0.99 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -10, scale: 0.99 }}
            transition={{ duration: 0.16 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sticky top-0 flex items-center justify-between border-b border-border bg-panel px-5 py-3.5">
              <div>
                <h2 id="health-modal-title" className="text-sm font-semibold tracking-tight text-ink">System health</h2>
                <p className="text-xs text-ink-faint">Groq models, vector store, and knowledge graph</p>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => onRefresh()}
                  disabled={loading}
                  className="flex items-center gap-1.5 rounded-lg border border-border px-2.5 py-1.5 text-xs font-medium text-ink-dim transition hover:border-border-strong hover:text-ink disabled:opacity-40"
                >
                  <RefreshCcw size={13} className={loading ? "animate-spin" : undefined} aria-hidden />
                  Refresh
                </button>
                <button ref={closeRef} onClick={onClose} aria-label="Close system health" className="rounded-lg p-1.5 text-ink-dim transition hover:bg-card-hover hover:text-ink">
                  <X size={16} aria-hidden />
                </button>
              </div>
            </div>

            <div className="space-y-6 p-5">
              {!health ? (
                <div className="rounded-xl border border-coral/25 bg-coral/[0.04] px-4 py-3.5">
                  <p className="text-sm font-medium text-coral">{loading ? "Loading health report…" : "Backend unreachable"}</p>
                  <p className="mt-1 text-xs leading-relaxed text-ink-dim">
                    {error ?? "Could not load /api/health. Make sure the FastAPI backend is running, then refresh."}
                  </p>
                  {!loading && (
                    <button onClick={() => onRefresh()} className="mt-2.5 rounded-lg border border-border bg-panel px-3 py-1.5 text-xs font-medium text-ink transition hover:border-border-strong">
                      Try again
                    </button>
                  )}
                </div>
              ) : (
                <>
                  {/* Groq chain */}
                  <section aria-labelledby="health-groq-heading">
                    <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2">
                      <h3 id="health-groq-heading" className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">
                        Groq model chain
                      </h3>
                      <span className={`text-xs ${groqReachable ? "text-emerald" : "text-coral"}`}>
                        {groqReachable ? "API reachable" : "API unreachable"}
                      </span>
                    </div>
                    <p className="mb-3 text-xs leading-relaxed text-ink-dim">
                      Every role walks this exact fallback order — synthesis, grading, and the DeepEval judge alike.
                      A model in cooldown is skipped and the next one answers.
                    </p>
                    {groqError && <p className="mb-3 text-xs text-coral">{groqError}</p>}
                    <ol className="divide-y divide-border overflow-hidden rounded-xl border border-border">
                      {GROQ_MODELS.map((model, i) => {
                        const status = modelStatus(health, model);
                        return (
                          <li key={model} className="flex items-center gap-3 bg-panel px-3.5 py-2.5">
                            <span className="tabular w-4 shrink-0 text-center text-xs text-ink-faint">{i + 1}</span>
                            <span aria-hidden className={`h-1.5 w-1.5 shrink-0 rounded-full ${STATUS_DOT[status.tone]}`} />
                            <span className="min-w-0 flex-1 truncate font-mono text-xs text-ink" title={model}>{model}</span>
                            <span className={`shrink-0 text-xs ${STATUS_TEXT[status.tone]}`} title={status.reason}>
                              {status.label}
                            </span>
                          </li>
                        );
                      })}
                    </ol>
                    {(health.active_cooldowns ?? []).filter((c) => c.provider === "groq").length === 0 ? (
                      <p className="mt-2 flex items-center gap-1.5 text-xs text-ink-faint">
                        <Timer size={12} aria-hidden /> No models are cooling down.
                      </p>
                    ) : (
                      <ul className="mt-2 space-y-1.5">
                        {(health.active_cooldowns ?? []).filter((c) => c.provider === "groq").map((cd, i) => (
                          <li key={`${cd.model}-${i}`} className="flex items-center justify-between gap-3 rounded-lg border border-amber/25 bg-amber/[0.05] px-3 py-1.5 text-xs">
                            <span className="min-w-0 truncate font-mono text-ink-dim" title={cd.reason}>{cd.model}</span>
                            <span className="tabular shrink-0 text-amber">{Math.ceil(cd.seconds_remaining)}s remaining</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </section>

                  {/* Stores */}
                  <section aria-labelledby="health-stores-heading" className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <h3 id="health-stores-heading" className="sr-only">Stores</h3>
                    <div className="rounded-xl border border-border p-3.5">
                      <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-ink">
                        <Database size={14} className="text-signal" aria-hidden /> ChromaDB
                        <span className={`ml-auto text-[11px] font-normal ${health.chromadb.status === "ok" ? "text-emerald" : "text-coral"}`}>
                          {health.chromadb.status}
                        </span>
                      </div>
                      <dl className="space-y-1 text-xs text-ink-dim">
                        <div className="flex gap-2">
                          <dt className="w-20 shrink-0 text-ink-faint">Path</dt>
                          <dd className="min-w-0 truncate font-mono" title={health.chromadb.path}>{health.chromadb.path ?? "—"}</dd>
                        </div>
                        <div className="flex gap-2">
                          <dt className="w-20 shrink-0 text-ink-faint">Collections</dt>
                          <dd className="truncate">{(health.chromadb.collections ?? []).join(", ") || "none"}</dd>
                        </div>
                        <div className="flex gap-2">
                          <dt className="w-20 shrink-0 text-ink-faint">Embeddings</dt>
                          <dd>all-MiniLM-L6-v2</dd>
                        </div>
                        <div className="flex gap-2">
                          <dt className="w-20 shrink-0 text-ink-faint">Reranker</dt>
                          <dd>ms-marco-MiniLM-L-12-v2 (FlashRank)</dd>
                        </div>
                      </dl>
                      {health.chromadb.error && <p className="mt-2 text-xs text-coral">{health.chromadb.error}</p>}
                    </div>

                    <div className="rounded-xl border border-border p-3.5">
                      <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-ink">
                        <Share2 size={14} className="text-violet" aria-hidden /> LightRAG graphs
                      </div>
                      {health.lightrag_graph.available_graphs.length === 0 ? (
                        <p className="text-xs leading-relaxed text-ink-faint">
                          No graphs found in <span className="font-mono">{health.lightrag_graph.graph_dir}</span>
                        </p>
                      ) : (
                        <ul className="space-y-1 text-xs text-ink-dim">
                          {health.lightrag_graph.available_graphs.map((g) => (
                            <li key={g.name} className="flex items-baseline justify-between gap-2">
                              <span className="min-w-0 truncate font-mono" title={g.name}>{g.name}</span>
                              <span className="tabular shrink-0 text-ink-faint">{g.nodes ?? "?"} nodes · {g.edges ?? "?"} edges</span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </section>
                </>
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
