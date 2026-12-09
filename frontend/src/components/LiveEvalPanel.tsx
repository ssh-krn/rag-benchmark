// src/components/LiveEvalPanel.tsx
// Single-question DeepEval quick-check wired to POST /api/eval/live:
// at most 2 strategies (server-capped), scored with reference-free
// Faithfulness + Answer Relevancy by the same Groq judge chain.
import { api, ApiError } from "@/lib/api";
import type { LiveModeResult, RagMode } from "@/types/rag";
import { GROQ_MODELS, RAG_MODE_LABELS, RAG_MODES } from "@/types/rag";
import { Loader2, Play, TriangleAlert } from "lucide-react";
import { useState } from "react";

const MAX_LIVE_MODES = 2;

function scoreLabel(value?: number | null): string {
  return value == null ? "—" : value.toFixed(2);
}

function LiveResultCard({ result }: { result: LiveModeResult }) {
  const label = RAG_MODE_LABELS[result.mode as RagMode] ?? result.mode;
  if (result.error) {
    return (
      <article className="rounded-xl border border-coral/25 bg-coral/[0.04] p-3.5">
        <p className="text-xs font-semibold text-ink">{label}</p>
        <p className="mt-1.5 text-xs leading-relaxed text-coral">{result.error}</p>
      </article>
    );
  }

  const faithfulness = result.metrics.find((m) => /faithful/i.test(m.metric_name));
  const relevancy = result.metrics.find((m) => /relevan/i.test(m.metric_name));

  return (
    <article className="rounded-xl border border-border bg-panel p-3.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-xs font-semibold text-ink">{label}</p>
        <p className="text-[11px] text-ink-faint">
          <span className="tabular">{result.retrieved_context_count} sources</span>
          {result.model_used && (
            <span className="ml-2 font-mono" title={result.model_used}>Groq · {result.model_used}</span>
          )}
        </p>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2">
        {[
          { name: "Faithfulness", metric: faithfulness },
          { name: "Answer relevancy", metric: relevancy },
        ].map(({ name, metric }) => (
          <div key={name} className="rounded-lg bg-canvas/70 px-2.5 py-2" title={metric?.reason ?? undefined}>
            <p className="text-[10px] font-medium uppercase tracking-[0.06em] text-ink-faint">{name}</p>
            <p className="tabular mt-0.5 text-base font-semibold text-ink">{scoreLabel(metric?.score)}</p>
            {metric?.error && <p className="mt-0.5 text-[10px] leading-snug text-coral">{metric.error}</p>}
          </div>
        ))}
      </div>

      {result.answer && (
        <p className="mt-3 line-clamp-4 text-xs leading-relaxed text-ink-dim">{result.answer}</p>
      )}
    </article>
  );
}

export function LiveEvalPanel({ collectionName, graphName }: { collectionName?: string; graphName?: string }) {
  const [question, setQuestion] = useState("");
  const [modes, setModes] = useState<RagMode[]>(["traditional_rag", "hybrid_rag"]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [warning, setWarning] = useState<string | null>(null);
  const [results, setResults] = useState<LiveModeResult[] | null>(null);

  const toggleMode = (m: RagMode) => {
    setModes((prev) => {
      if (prev.includes(m)) return prev.filter((x) => x !== m);
      if (prev.length >= MAX_LIVE_MODES) return prev; // server caps at 2 — mirror that here
      return [...prev, m];
    });
  };

  const run = async () => {
    const q = question.trim();
    if (!q || modes.length === 0 || running) return;
    setRunning(true);
    setError(null);
    setWarning(null);
    setResults(null);
    try {
      const res = await api.liveEval({
        question: q,
        modes,
        collection_name: collectionName,
        graph_name: graphName,
      });
      setResults(res.results);
      setWarning(res.warning ?? null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "Live evaluation failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <section aria-labelledby="live-eval-heading" className="rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
      <h3 id="live-eval-heading" className="text-sm font-semibold tracking-tight text-ink">Live quick-check</h3>
      <p className="mt-1 text-xs leading-relaxed text-ink-dim">
        Score one question on the spot with Faithfulness + Answer Relevancy (judge:{" "}
        <span className="font-mono text-[11px]">Groq · {GROQ_MODELS.join(" → ")}</span>). Capped at two
        strategies per run to protect free-tier quota — for a full benchmark use the run controls above.
      </p>

      <div className="mt-3.5 space-y-2.5">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Strategies to score live">
          {RAG_MODES.map((m) => {
            const selected = modes.includes(m);
            const atCap = !selected && modes.length >= MAX_LIVE_MODES;
            return (
              <button
                key={m}
                type="button"
                aria-pressed={selected}
                disabled={atCap}
                onClick={() => toggleMode(m)}
                title={atCap ? "Live checks are capped at two strategies" : undefined}
                className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                  selected
                    ? "border-signal-dim/50 bg-signal/[0.08] text-signal"
                    : "border-border text-ink-dim hover:border-border-strong hover:text-ink"
                } disabled:cursor-not-allowed disabled:opacity-35`}
              >
                {RAG_MODE_LABELS[m]}
              </button>
            );
          })}
        </div>

        <div className="flex flex-col gap-2 sm:flex-row">
          <label htmlFor="live-question" className="sr-only">Live evaluation question</label>
          <input
            id="live-question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && void run()}
            placeholder="Type a question to score live…"
            disabled={running}
            className="min-w-0 flex-1 rounded-lg border border-border bg-canvas/60 px-2.5 py-2 text-sm text-ink outline-none transition placeholder:text-ink-faint focus:border-signal-dim/60 disabled:opacity-60"
          />
          <button
            onClick={() => void run()}
            disabled={!question.trim() || modes.length === 0 || running}
            className="flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-ink px-3.5 py-2 text-sm font-medium text-white transition hover:bg-ink/85 disabled:cursor-not-allowed disabled:opacity-30"
          >
            {running ? <Loader2 size={14} className="animate-spin" aria-hidden /> : <Play size={14} aria-hidden />}
            {running ? "Scoring…" : "Score live"}
          </button>
        </div>

        {modes.length === 0 && <p className="text-[11px] text-amber">Pick at least one strategy to score.</p>}
        {error && (
          <p role="alert" className="flex items-start gap-2 rounded-xl border border-coral/25 bg-coral/[0.05] px-3 py-2.5 text-xs leading-relaxed text-coral">
            <TriangleAlert size={13} aria-hidden className="mt-px shrink-0" /> {error}
          </p>
        )}
        {warning && (
          <p role="status" className="flex items-start gap-2 rounded-xl border border-amber/25 bg-amber/[0.05] px-3 py-2.5 text-xs leading-relaxed text-amber">
            <TriangleAlert size={13} aria-hidden className="mt-px shrink-0" /> {warning}
          </p>
        )}

        {results && (
          <div className="grid grid-cols-1 gap-3 pt-1 md:grid-cols-2">
            {results.map((r) => (
              <LiveResultCard key={r.mode} result={r} />
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
