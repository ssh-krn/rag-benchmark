// src/components/CompareView.tsx
import { api, ApiError } from "@/lib/api";
import type { ChatResponse, CollectionInfo, GraphInfo, RagMode } from "@/types/rag";
import { RAG_MODE_LABELS, RAG_MODES } from "@/types/rag";
import { ChevronDown, Loader2, Play } from "lucide-react";
import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { ExecutionTraceBar } from "./ExecutionTraceBar";

interface CompareViewProps {
  collections: CollectionInfo[];
  graphs: GraphInfo[];
}

interface Column {
  mode: RagMode;
  loading: boolean;
  totalMs: number | null;
  response: ChatResponse | null;
  error: string | null;
}

function emptyColumn(mode: RagMode): Column {
  return { mode, loading: false, totalMs: null, response: null, error: null };
}

function formatMs(ms: number): string {
  return ms >= 10000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
}

function ColumnPanel({ column, onModeChange }: { column: Column; onModeChange: (m: RagMode) => void }) {
  const { mode, loading, totalMs, response, error } = column;
  return (
    <section aria-label={`${RAG_MODE_LABELS[mode]} result`} className="flex min-w-0 flex-1 flex-col rounded-2xl border border-border bg-panel p-4 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
      <div className="mb-3 flex items-center justify-between gap-2">
        <label className="relative">
          <span className="sr-only">Strategy for this column</span>
          <select
            value={mode}
            onChange={(e) => onModeChange(e.target.value as RagMode)}
            className="cursor-pointer appearance-none rounded-lg border border-border bg-canvas/60 py-1.5 pl-2.5 pr-7 text-xs font-semibold text-ink outline-none transition hover:border-border-strong"
          >
            {RAG_MODES.map((m) => (
              <option key={m} value={m}>{RAG_MODE_LABELS[m]}</option>
            ))}
          </select>
          <ChevronDown size={12} aria-hidden className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-ink-faint" />
        </label>
        {loading && (
          <span className="flex items-center gap-1.5 text-[11px] text-ink-faint" role="status">
            <Loader2 size={13} className="animate-spin text-signal" aria-hidden /> Running…
          </span>
        )}
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-coral/25 bg-coral/[0.05] px-3 py-2.5 text-xs leading-relaxed text-coral">
          {error}
        </div>
      )}

      {response && (
        <div className="flex min-h-0 flex-1 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-ink-dim">
            {totalMs != null && <span className="tabular">{formatMs(totalMs)} total</span>}
            <span className="tabular">{response.retrieved_context.length} sources</span>
            {response.retrieved_context[0]?.score != null && (
              <span className="tabular">top score {response.retrieved_context[0].score?.toFixed(3)}</span>
            )}
            <span className="ml-auto max-w-full truncate font-mono text-[10.5px] text-ink-faint" title={response.model_used ?? undefined}>
              Groq · {response.model_used ?? "model not reported"}
            </span>
          </div>

          <ExecutionTraceBar steps={response.execution_trace} toolCalls={[]} grades={[]} />

          <div className="msg-prose min-h-0 flex-1 overflow-y-auto rounded-xl border border-border bg-canvas/60 p-3.5 text-[13px] leading-relaxed">
            <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
              {response.answer}
            </ReactMarkdown>
          </div>
        </div>
      )}

      {!response && !loading && !error && (
        <div className="flex flex-1 items-center justify-center rounded-xl border border-dashed border-border px-4 py-10 text-center">
          <p className="text-xs leading-relaxed text-ink-faint">Run a prompt to see this strategy's answer here.</p>
        </div>
      )}
      {loading && !response && (
        <div className="flex flex-1 items-center justify-center py-16" aria-hidden>
          <span className="space-y-2.5">
            <span className="block h-2.5 w-40 animate-pulse rounded bg-card-hover" />
            <span className="block h-2.5 w-56 animate-pulse rounded bg-card-hover" />
            <span className="block h-2.5 w-32 animate-pulse rounded bg-card-hover" />
          </span>
        </div>
      )}
    </section>
  );
}

export function CompareView({ collections, graphs }: CompareViewProps) {
  const [prompt, setPrompt] = useState("");
  const [collectionName, setCollectionName] = useState<string | undefined>(undefined);
  const [graphName, setGraphName] = useState<string | undefined>(undefined);
  const [left, setLeft] = useState<Column>(emptyColumn("traditional_rag"));
  const [right, setRight] = useState<Column>(emptyColumn("lightrag"));
  const runSeqRef = useRef(0);

  // Collections/graphs arrive asynchronously from /api/collections. Derive
  // the effective selection during render (falling back to the first entry)
  // instead of syncing state in an effect — previously the selectors only
  // read props[0] at mount, before the fetch resolved, leaving them empty.
  const defaultCollection = collections.find((c) => (c.chunk_count ?? 0) > 0)?.name ?? collections[0]?.name;
  const effectiveCollection =
    collectionName && collections.some((c) => c.name === collectionName) ? collectionName : defaultCollection;
  const effectiveGraph = graphName && graphs.some((g) => g.name === graphName) ? graphName : graphs[0]?.name;

  const busy = left.loading || right.loading;

  const runBoth = async () => {
    const q = prompt.trim();
    if (!q || busy) return;
    const seq = ++runSeqRef.current;
    const leftSnapshot = left;
    const rightSnapshot = right;
    setLeft((c) => ({ ...c, loading: true, error: null }));
    setRight((c) => ({ ...c, loading: true, error: null }));

    const run = async (col: Column, setter: typeof setLeft) => {
      const start = performance.now();
      try {
        const res = await api.chat({
          query: q,
          mode: col.mode,
          collection_name: effectiveCollection,
          graph_name: effectiveGraph,
        });
        if (runSeqRef.current !== seq) return;
        setter({ mode: col.mode, loading: false, totalMs: Math.round(performance.now() - start), response: res, error: null });
      } catch (err) {
        if (runSeqRef.current !== seq) return;
        setter({
          mode: col.mode,
          loading: false,
          totalMs: null,
          response: null,
          error: err instanceof ApiError ? err.message : err instanceof Error ? err.message : "Request failed",
        });
      }
    };

    await Promise.all([run(leftSnapshot, setLeft), run(rightSnapshot, setRight)]);
  };

  const dataSelect = (
    label: string,
    value: string | undefined,
    options: { name: string }[],
    onChange: (v: string) => void,
  ) => (
    <label className="relative shrink-0">
      <span className="sr-only">{label}</span>
      <select
        aria-label={label}
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        disabled={options.length === 0}
        className="max-w-[10rem] cursor-pointer appearance-none truncate rounded-lg border border-border bg-panel py-2 pl-2.5 pr-7 text-xs font-medium text-ink outline-none transition hover:border-border-strong disabled:opacity-50 sm:max-w-none"
      >
        {options.length === 0 && <option value="">none available</option>}
        {options.map((o) => (
          <option key={o.name} value={o.name}>{o.name}</option>
        ))}
      </select>
      <ChevronDown size={12} aria-hidden className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-ink-faint" />
    </label>
  );

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-4 sm:p-5">
      <div>
        <h2 className="font-serif text-[22px] font-medium tracking-tight text-ink">Side-by-side compare</h2>
        <p className="mt-0.5 text-xs leading-relaxed text-ink-dim">
          Run one prompt through two strategies against the same corpus and model chain.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-border bg-panel p-2 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
        <label htmlFor="compare-prompt" className="sr-only">Comparison prompt</label>
        <input
          id="compare-prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && void runBoth()}
          placeholder="Ask the same question of two strategies…"
          disabled={busy}
          className="min-w-[12rem] flex-1 bg-transparent px-2.5 py-2 text-sm text-ink outline-none placeholder:text-ink-faint disabled:opacity-60"
        />
        {dataSelect("Collection", effectiveCollection, collections, setCollectionName)}
        {dataSelect("Graph", effectiveGraph, graphs, setGraphName)}
        <button
          onClick={() => void runBoth()}
          disabled={!prompt.trim() || busy}
          className="flex shrink-0 items-center gap-1.5 rounded-xl bg-signal px-3.5 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-signal/90 disabled:cursor-not-allowed disabled:bg-card-hover disabled:text-ink-faint disabled:shadow-none"
        >
          {busy ? <Loader2 size={14} className="animate-spin" aria-hidden /> : <Play size={14} aria-hidden />}
          {busy ? "Running…" : "Run both"}
        </button>
      </div>

      <div className="flex flex-1 flex-col gap-4 lg:flex-row lg:overflow-hidden">
        <ColumnPanel column={left} onModeChange={(m) => setLeft(emptyColumn(m))} />
        <ColumnPanel column={right} onModeChange={(m) => setRight(emptyColumn(m))} />
      </div>
    </div>
  );
}
