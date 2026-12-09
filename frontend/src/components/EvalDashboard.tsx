// src/components/EvalDashboard.tsx
import { useEvalRunner } from "@/hooks/useEvalRunner";
import { api, ApiError } from "@/lib/api";
import type { EvalSummary, RagMode, TestCaseResult } from "@/types/rag";
import { GROQ_MODELS, RAG_MODE_LABELS, RAG_MODES } from "@/types/rag";
import { ChevronDown, ChevronRight, History, Play, RotateCw } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { LiveEvalPanel } from "./LiveEvalPanel";

// One restrained metric palette on the paper theme.
const METRIC_COLORS: Record<string, string> = {
  faithfulness: "#0d9488",
  answer_relevancy: "#7a9e7e",
  contextual_precision: "#c08a3e",
  contextual_recall: "#c26d5c",
};

const METRIC_KEYS = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "answer_relevancy", label: "Answer Relevancy" },
  { key: "contextual_precision", label: "Contextual Precision" },
  { key: "contextual_recall", label: "Contextual Recall" },
] as const;

interface EvalDashboardProps {
  collectionName?: string;
  graphName?: string;
}

function TelemetryCard({ label, value, sub, valueClass }: { label: string; value: string | number; sub?: string; valueClass?: string }) {
  return (
    <div className="min-w-[9rem] flex-1 rounded-xl border border-border bg-panel px-3.5 py-3 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
      <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-ink-faint">{label}</p>
      <p className={`tabular mt-1 truncate text-lg font-semibold tracking-tight ${valueClass ?? "text-ink"}`} title={String(value)}>{value}</p>
      {sub && <p className="truncate text-[10.5px] text-ink-faint" title={sub}>{sub}</p>}
    </div>
  );
}

function DrilldownRow({ result }: { result: TestCaseResult }) {
  const [open, setOpen] = useState(false);
  const metrics = result.metrics ?? [];
  return (
    <>
      <tr className="border-t border-border">
        <td className="py-2 pl-2 pr-2">
          <button onClick={() => setOpen((o) => !o)} aria-expanded={open} className="flex items-center gap-1.5 text-left text-ink-dim transition hover:text-ink">
            {open ? <ChevronDown size={12} aria-hidden /> : <ChevronRight size={12} aria-hidden />}
            <span className="text-[11.5px]">{result.question}</span>
          </button>
        </td>
        <td className="py-2 text-center text-[11px] text-ink-dim">{RAG_MODE_LABELS[result.mode as RagMode] ?? result.mode}</td>
        <td className="py-2 text-center text-[11px] text-ink-faint">{result.cache_hit ? "cached" : "fresh"}</td>
        <td className="py-2 pr-2 text-right text-[11px]">
          {result.error ? <span className="text-coral">error</span> : <span className="text-emerald">ok</span>}
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={4} className="border-t border-border bg-canvas/70 px-3.5 py-3">
            {result.error ? (
              <p className="text-xs leading-relaxed text-coral">{result.error}</p>
            ) : (
              <div className="space-y-3 text-xs">
                <div>
                  <p className="font-semibold text-ink-faint">Actual output</p>
                  <p className="mt-1 whitespace-pre-wrap leading-relaxed text-ink-dim">{result.rag_output ?? "—"}</p>
                </div>
                {!!result.retrieved_contexts?.length && (
                  <div>
                    <p className="font-semibold text-ink-faint">Retrieved contexts ({result.retrieved_contexts.length})</p>
                    <ul className="mt-1 list-disc space-y-1 pl-4 text-ink-dim">
                      {result.retrieved_contexts.slice(0, 4).map((c, i) => (
                        <li key={i} className="line-clamp-2 leading-relaxed">{c}</li>
                      ))}
                    </ul>
                  </div>
                )}
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {metrics.map((m) => (
                    <div key={m.metric_name} title={m.reason ?? undefined} className="cursor-help rounded-lg border border-border bg-panel p-2.5">
                      <p className="text-[10px] text-ink-faint">{m.metric_name}</p>
                      <p className="tabular mt-0.5 text-sm font-semibold text-ink">{m.score != null ? m.score.toFixed(2) : "—"}</p>
                      {m.error && <p className="mt-0.5 text-[10px] text-coral">{m.error}</p>}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </td>
        </tr>
      )}
    </>
  );
}

/** Latest completed benchmark, served by the backend from
 * eval_results/frontend_eval_summary.json (the data behind EVAL_REPORT.md). */
function LatestSummarySection({ summary }: { summary: EvalSummary }) {
  const rows = Object.values(summary.strategies).sort((a, b) => (b.overall_score ?? -1) - (a.overall_score ?? -1));
  const generated = summary.generated_at ? new Date(summary.generated_at) : null;
  const fmtDate = generated && !Number.isNaN(generated.getTime())
    ? generated.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
    : null;

  const num = (v?: number | null) => (v == null ? "—" : v.toFixed(3));
  const ms = (v?: number | null) => (v == null ? "—" : v >= 10000 ? `${(v / 1000).toFixed(1)}s` : `${Math.round(v)}ms`);

  return (
    <section aria-labelledby="latest-summary-heading" className="rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h3 id="latest-summary-heading" className="text-sm font-semibold tracking-tight text-ink">Latest completed benchmark</h3>
        <p className="text-[11px] text-ink-faint">
          Run <span className="tabular">{summary.run_id}</span>
          {fmtDate && <> · {fmtDate}</>}
          {summary.dataset_size != null && <> · {summary.dataset_size} golden questions</>}
        </p>
      </div>
      <p className="mb-3 text-xs leading-relaxed text-ink-dim">
        Judge: <span className="font-mono text-[11px]">Groq · {GROQ_MODELS.join(" → ")}</span>
        {summary.corpus?.name && (
          <>
            {" "}· Corpus <span className="text-ink">{summary.corpus.name}</span>
            {summary.corpus.chunks != null && <> ({summary.corpus.chunks} chunks)</>}
            {summary.corpus.graph_nodes != null && (
              <> · Graph {summary.corpus.graph_nodes} nodes / {summary.corpus.graph_edges} edges</>
            )}
          </>
        )}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[38rem] text-xs">
          <thead>
            <tr className="text-left text-[10.5px] uppercase tracking-[0.06em] text-ink-faint">
              <th className="pb-2 pr-3 font-medium">Strategy</th>
              <th className="pb-2 text-center font-medium">Overall</th>
              <th className="pb-2 text-center font-medium">Faithfulness</th>
              <th className="pb-2 text-center font-medium">Relevancy</th>
              <th className="pb-2 text-center font-medium">Ctx. precision</th>
              <th className="pb-2 text-center font-medium">Ctx. recall</th>
              <th className="pb-2 text-center font-medium">Failed</th>
              <th className="pb-2 text-right font-medium">Avg latency</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.mode} className="border-t border-border">
                <td className="py-2 pr-3 font-medium text-ink">{RAG_MODE_LABELS[s.mode as RagMode] ?? s.mode}</td>
                <td className="tabular py-2 text-center font-semibold text-ink">{num(s.overall_score)}</td>
                <td className="tabular py-2 text-center text-ink-dim">{num(s.faithfulness)}</td>
                <td className="tabular py-2 text-center text-ink-dim">{num(s.answer_relevancy)}</td>
                <td className="tabular py-2 text-center text-ink-dim">{num(s.contextual_precision)}</td>
                <td className="tabular py-2 text-center text-ink-dim">{num(s.contextual_recall)}</td>
                <td className={`tabular py-2 text-center ${s.failed_count > 0 ? "text-coral" : "text-ink-dim"}`}>{s.failed_count}/{s.count}</td>
                <td className="tabular py-2 text-right text-ink-dim">{ms(s.avg_latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2.5 text-[11px] text-ink-faint">
        Full report: <span className="font-mono">eval_results/EVAL_REPORT.md</span> (generated with each completed run).
      </p>
    </section>
  );
}

export function EvalDashboard({ collectionName, graphName }: EvalDashboardProps) {
  const { runId, report, starting, error, pastRunIds, startRun, resumeRun } = useEvalRunner();
  const [datasetPath, setDatasetPath] = useState("data/golden_eval_dataset.json");
  const [selectedModes, setSelectedModes] = useState<RagMode[]>([...RAG_MODES]);
  const [batchSize, setBatchSize] = useState(3);
  const [cooldown, setCooldown] = useState(15);
  const [resumeId, setResumeId] = useState("");
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [summaryChecked, setSummaryChecked] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const s = await api.getEvalSummary();
        if (!cancelled) setSummary(s);
      } catch (err) {
        // 404 simply means no benchmark has completed yet — not an error state.
        if (!cancelled && !(err instanceof ApiError && err.status === 404)) {
          setSummary(null);
        }
      } finally {
        if (!cancelled) setSummaryChecked(true);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const toggleMode = (m: RagMode) => {
    setSelectedModes((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));
  };

  const chartData = useMemo(() => {
    if (!report) return [];
    return report.metrics_summary.map((s) => ({
      mode: RAG_MODE_LABELS[s.mode as RagMode] ?? s.mode,
      faithfulness: s.avg_faithfulness ?? undefined,
      answer_relevancy: s.avg_answer_relevancy ?? undefined,
      contextual_precision: s.avg_contextual_precision ?? undefined,
      contextual_recall: s.avg_contextual_recall ?? undefined,
    }));
  }, [report]);

  const runActive = starting || report?.status === "running" || report?.status === "pending";
  const progress = report && report.total > 0 ? Math.min(100, Math.round(((report.completed + report.failed) / report.total) * 100)) : 0;

  const clampBatch = () => setBatchSize((v) => (Number.isFinite(v) ? Math.min(10, Math.max(1, Math.round(v))) : 3));
  const clampCooldown = () => setCooldown((v) => (Number.isFinite(v) && v >= 0 ? v : 15));

  const handleStart = () => {
    clampBatch();
    clampCooldown();
    if (!datasetPath.trim() || selectedModes.length === 0 || runActive) return;
    void startRun({
      datasetPath: datasetPath.trim(),
      targetModes: selectedModes,
      batchSize: Number.isFinite(batchSize) ? Math.min(10, Math.max(1, Math.round(batchSize))) : 3,
      sleepBetweenBatches: Number.isFinite(cooldown) && cooldown >= 0 ? cooldown : 15,
    });
  };

  const inputClass =
    "w-full rounded-lg border border-border bg-canvas/60 px-2.5 py-2 text-xs text-ink outline-none transition placeholder:text-ink-faint focus:border-signal-dim/60";

  return (
    <div className="h-full overflow-y-auto p-4 sm:p-5">
      <div className="mx-auto max-w-6xl">
        <div className="mb-5">
          <h2 className="font-serif text-[22px] font-medium tracking-tight text-ink">DeepEval Lab</h2>
          <p className="mt-0.5 text-xs leading-relaxed text-ink-dim">
            Benchmark every strategy on the golden dataset with the Groq judge chain, or score a single
            question live. Runs are batched and cached (SHA-256) to respect free-tier limits.
          </p>
        </div>

        <div className="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-[1.1fr_1fr]">
          <section aria-labelledby="start-run-heading" className="rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
            <h3 id="start-run-heading" className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Start a benchmark run</h3>

            <div className="mt-3.5 space-y-3.5">
              <label className="block text-xs">
                <span className="mb-1 block font-medium text-ink-dim">Dataset path</span>
                <input value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)} className={`${inputClass} font-mono text-[11px]`} />
              </label>

              <div>
                <span className="mb-1.5 block text-xs font-medium text-ink-dim" id="eval-modes-label">Strategies to evaluate</span>
                <div className="flex flex-wrap gap-1.5" role="group" aria-labelledby="eval-modes-label">
                  {RAG_MODES.map((m) => {
                    const selected = selectedModes.includes(m);
                    return (
                      <button
                        key={m}
                        type="button"
                        aria-pressed={selected}
                        onClick={() => toggleMode(m)}
                        className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                          selected
                            ? "border-signal-dim/50 bg-signal/[0.08] text-signal"
                            : "border-border text-ink-dim hover:border-border-strong hover:text-ink"
                        }`}
                      >
                        {RAG_MODE_LABELS[m]}
                      </button>
                    );
                  })}
                </div>
                {selectedModes.length === 0 && <p className="mt-1.5 text-[11px] text-amber">Select at least one strategy.</p>}
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="block text-xs">
                  <span className="mb-1 block font-medium text-ink-dim">Batch size</span>
                  <input
                    type="number" min={1} max={10} step={1}
                    value={batchSize}
                    onChange={(e) => setBatchSize(e.target.valueAsNumber)}
                    onBlur={clampBatch}
                    className={`${inputClass} tabular`}
                  />
                </label>
                <label className="block text-xs">
                  <span className="mb-1 block font-medium text-ink-dim">Inter-batch cooldown (s)</span>
                  <input
                    type="number" min={0} step={1}
                    value={cooldown}
                    onChange={(e) => setCooldown(e.target.valueAsNumber)}
                    onBlur={clampCooldown}
                    className={`${inputClass} tabular`}
                  />
                </label>
              </div>

              <button
                onClick={handleStart}
                disabled={starting || selectedModes.length === 0 || !datasetPath.trim() || runActive}
                className="flex w-full items-center justify-center gap-1.5 rounded-xl bg-signal px-3.5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-signal/90 disabled:cursor-not-allowed disabled:bg-card-hover disabled:text-ink-faint disabled:shadow-none"
              >
                <Play size={14} aria-hidden /> {starting ? "Starting…" : runActive ? "Run in progress…" : "Start evaluation run"}
              </button>
              {error && <p role="alert" className="text-xs leading-relaxed text-coral">{error}</p>}
            </div>
          </section>

          <section aria-labelledby="resume-heading" className="rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
            <h3 id="resume-heading" className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">
              <History size={13} aria-hidden /> Resume an interrupted run
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-ink-dim">
              Benchmark runs checkpoint after every case. Resuming picks up where the previous run left off — completed cases are not re-scored.
            </p>
            <div className="mt-3.5 space-y-3">
              <label className="block text-xs">
                <span className="mb-1 block font-medium text-ink-dim">Run ID</span>
                <span className="flex gap-2">
                  <input
                    value={resumeId}
                    onChange={(e) => setResumeId(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && resumeId.trim() && resumeRun(resumeId.trim())}
                    placeholder="20261130-160255-b5f44808"
                    className={`${inputClass} min-w-0 flex-1 font-mono text-[11px]`}
                  />
                  <button
                    onClick={() => resumeId.trim() && resumeRun(resumeId.trim())}
                    disabled={!resumeId.trim() || runActive}
                    className="flex shrink-0 items-center gap-1.5 rounded-lg border border-border px-3 py-1.5 text-xs font-medium text-ink-dim transition hover:border-border-strong hover:text-ink disabled:opacity-40"
                  >
                    <RotateCw size={12} aria-hidden /> Resume
                  </button>
                </span>
              </label>

              {pastRunIds.length > 0 && (
                <div>
                  <span className="mb-1.5 block text-xs font-medium text-ink-dim">Past runs on this device</span>
                  <div className="flex flex-wrap gap-1.5">
                    {pastRunIds.map((id) => (
                      <button
                        key={id}
                        onClick={() => resumeRun(id)}
                        aria-current={id === runId ? "true" : undefined}
                        className={`rounded-full border px-2.5 py-1 font-mono text-[10.5px] transition ${
                          id === runId
                            ? "border-signal-dim/50 bg-signal/[0.08] text-signal"
                            : "border-border text-ink-dim hover:border-border-strong hover:text-ink"
                        }`}
                      >
                        {id}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>

        <div className="mb-4">
          <LiveEvalPanel collectionName={collectionName} graphName={graphName} />
        </div>

        {summary ? (
          <div className="mb-4"><LatestSummarySection summary={summary} /></div>
        ) : summaryChecked ? (
          <p className="mb-4 rounded-xl border border-dashed border-border px-4 py-3 text-xs text-ink-faint">
            No completed benchmark summary yet — run a batch or the offline eval script and the latest results (from{" "}
            <span className="font-mono">eval_results/EVAL_REPORT.md</span>) will appear here.
          </p>
        ) : null}

        {report && (
          <div className="space-y-4 pb-6">
            <div className="flex flex-wrap gap-2.5">
              <TelemetryCard label="Completed / Total" value={`${report.completed} / ${report.total}`} />
              <TelemetryCard label="Cache hits" value={report.cached_hits} />
              <TelemetryCard
                label="Failed"
                value={report.failed}
                valueClass={report.failed > 0 ? "text-coral" : undefined}
              />
              <TelemetryCard label="Judge" value="Groq" sub={GROQ_MODELS.join(" → ")} />
              <TelemetryCard
                label="Status"
                value={report.status}
                valueClass={report.status === "completed" ? "text-emerald" : report.status === "failed" ? "text-coral" : "text-amber"}
              />
            </div>

            {report.total > 0 && report.status !== "completed" && (
              <div>
                <div className="h-1.5 overflow-hidden rounded-full bg-card-hover" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100} aria-label="Run progress">
                  <div className="h-full rounded-full bg-signal transition-all duration-500" style={{ width: `${progress}%` }} />
                </div>
                <p className="tabular mt-1.5 text-[11px] text-ink-faint">{progress}% · {report.completed + report.failed} of {report.total} cases</p>
              </div>
            )}
            {report.error && <p role="alert" className="text-xs text-coral">{report.error}</p>}
            {runId && <p className="text-[11px] text-ink-faint">Run <span className="tabular">{runId}</span></p>}

            <section aria-labelledby="chart-heading" className="rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
              <h3 id="chart-heading" className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Metric comparison by strategy</h3>
              {chartData.length === 0 ? (
                <p className="text-xs text-ink-faint">No results yet — metrics will appear as cases complete.</p>
              ) : (
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={chartData} barCategoryGap="22%">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(24,24,27,0.08)" vertical={false} />
                    <XAxis dataKey="mode" tick={{ fill: "#565750", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "rgba(24,24,27,0.12)" }} />
                    <YAxis domain={[0, 1]} tick={{ fill: "#8f8f87", fontSize: 11 }} tickLine={false} axisLine={false} width={34} />
                    <Tooltip
                      cursor={{ fill: "rgba(24,24,27,0.04)" }}
                      formatter={(value) => {
                        const n = typeof value === "number" ? value : Number(value);
                        return Number.isFinite(n) ? n.toFixed(3) : "—";
                      }}
                      contentStyle={{ background: "#ffffff", border: "1px solid rgba(24,24,27,0.14)", borderRadius: 10, fontSize: 12, color: "#1b1c1a", boxShadow: "0 8px 24px rgba(24,24,27,0.10)" }}
                      labelStyle={{ color: "#1b1c1a", fontWeight: 600 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11, color: "#565750" }} />
                    <Bar dataKey="faithfulness" fill={METRIC_COLORS.faithfulness} name="Faithfulness" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="answer_relevancy" fill={METRIC_COLORS.answer_relevancy} name="Answer Relevancy" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="contextual_precision" fill={METRIC_COLORS.contextual_precision} name="Contextual Precision" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="contextual_recall" fill={METRIC_COLORS.contextual_recall} name="Contextual Recall" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </section>

            <section aria-labelledby="matrix-heading" className="overflow-x-auto rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
              <h3 id="matrix-heading" className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Detailed metrics</h3>
              <table className="w-full min-w-[34rem] text-xs">
                <thead>
                  <tr className="text-left text-[10.5px] uppercase tracking-[0.06em] text-ink-faint">
                    <th className="pb-2 pr-3 font-medium">Mode</th>
                    <th className="pb-2 text-center font-medium">Count</th>
                    {METRIC_KEYS.map((m) => (
                      <th key={m.key} className="pb-2 text-center font-medium">{m.label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.metrics_summary.slice().sort((a, b) => (b.avg_faithfulness ?? 0) - (a.avg_faithfulness ?? 0)).map((s) => (
                    <tr key={s.mode} className="border-t border-border">
                      <td className="py-2 pr-3 font-medium text-ink">{RAG_MODE_LABELS[s.mode as RagMode] ?? s.mode}</td>
                      <td className="tabular py-2 text-center text-ink-dim">{s.count}</td>
                      <td className="tabular py-2 text-center text-ink-dim">{s.avg_faithfulness?.toFixed(3) ?? "—"}</td>
                      <td className="tabular py-2 text-center text-ink-dim">{s.avg_answer_relevancy?.toFixed(3) ?? "—"}</td>
                      <td className="tabular py-2 text-center text-ink-dim">{s.avg_contextual_precision?.toFixed(3) ?? "—"}</td>
                      <td className="tabular py-2 text-center text-ink-dim">{s.avg_contextual_recall?.toFixed(3) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            {!!report.results?.length && (
              <section aria-labelledby="drilldown-heading" className="overflow-x-auto rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)] sm:p-5">
                <h3 id="drilldown-heading" className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Per-question drilldown</h3>
                <table className="w-full min-w-[30rem] text-xs">
                  <thead>
                    <tr className="text-left text-[10.5px] uppercase tracking-[0.06em] text-ink-faint">
                      <th className="pb-2 pl-2 pr-2 font-medium">Question</th>
                      <th className="pb-2 text-center font-medium">Mode</th>
                      <th className="pb-2 text-center font-medium">Cache</th>
                      <th className="pb-2 pr-2 text-right font-medium">Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.results.map((r) => (
                      <DrilldownRow key={`${r.golden_id}-${r.mode}`} result={r} />
                    ))}
                  </tbody>
                </table>
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
