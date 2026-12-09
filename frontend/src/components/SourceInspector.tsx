// src/components/SourceInspector.tsx
import type { ChatMessage, SourceMetadata } from "@/types/rag";
import { RAG_MODE_LABELS } from "@/types/rag";
import {
  Check,
  ChevronsRight,
  Copy,
  ExternalLink,
  Globe,
  GripVertical,
  Search,
  Share2,
  X,
} from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { LightRagGraphView } from "./LightRagGraphView";

interface SourceInspectorProps {
  message: ChatMessage | null;
  open: boolean;
  onToggle: () => void;
  focusedRef: string | null;
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <h4 className="mb-2 text-[10.5px] font-semibold uppercase tracking-[0.09em] text-ink-faint">{children}</h4>
  );
}

function ScoreBar({ value, max = 1 }: { value: number | null | undefined; max?: number }) {
  if (value == null) return null;
  const pct = Math.max(0, Math.min(1, value / max)) * 100;
  return (
    <div className="h-1 w-full overflow-hidden rounded-full bg-card-hover" aria-hidden>
      <div className="h-full rounded-full bg-signal/60" style={{ width: `${pct}%` }} />
    </div>
  );
}

function MetaRow({ items }: { items: [string, string][] }) {
  if (items.length === 0) return null;
  return (
    <p className="tabular text-[10.5px] leading-relaxed text-ink-faint">
      {items.map(([k, v], i) => (
        <span key={k}>
          {i > 0 && <span aria-hidden> · </span>}
          <span className="text-ink-dim">{k}</span> {v}
        </span>
      ))}
    </p>
  );
}

function useCopyFeedback(): [string | null, (key: string, text: string) => void] {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const timer = useRef<number | null>(null);
  const copy = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text).catch(() => undefined);
    setCopiedKey(key);
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopiedKey(null), 1500);
  };
  return [copiedKey, copy];
}

function cardClass(isFocused: boolean): string {
  return `rounded-xl border p-3 transition-colors ${
    isFocused
      ? "border-signal-dim/50 bg-signal/[0.05] shadow-[0_0_0_3px_rgba(13,148,136,0.10)]"
      : "border-border bg-panel"
  }`;
}

function ChunkCard({
  source,
  index,
  isFocused,
  copiedKey,
  onCopy,
}: {
  source: SourceMetadata;
  index: number;
  isFocused: boolean;
  copiedKey: string | null;
  onCopy: (key: string, text: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const copyKey = `passage-${index}`;
  const meta: [string, string][] = [];
  if (source.collection_name) meta.push(["collection", source.collection_name]);
  if (source.dense_rank != null) meta.push(["dense", `#${source.dense_rank}`]);
  if (source.bm25_rank != null) meta.push(["bm25", `#${source.bm25_rank}`]);
  if (source.rrf_score != null) meta.push(["rrf", source.rrf_score.toFixed(3)]);
  if (source.rerank_score != null) meta.push(["rerank", source.rerank_score.toFixed(3)]);
  else if (source.retrieval_method) meta.push(["method", source.retrieval_method]);

  return (
    <article id={`cite-passage-${index + 1}`} className={cardClass(isFocused)}>
      <div className="flex items-start justify-between gap-2">
        <p className="text-xs">
          <span className="font-semibold text-ink">Passage {index + 1}</span>
          {source.page != null && <span className="text-ink-faint"> · p.{source.page}</span>}
        </p>
        {source.text && (
          <button
            onClick={() => onCopy(copyKey, source.text ?? "")}
            title="Copy chunk text"
            aria-label={`Copy passage ${index + 1} text`}
            className="rounded-md p-1 text-ink-faint transition hover:bg-card-hover hover:text-ink"
          >
            {copiedKey === copyKey ? <Check size={12} className="text-emerald" aria-hidden /> : <Copy size={12} aria-hidden />}
          </button>
        )}
      </div>
      <p className="mt-0.5 truncate text-[11px] text-ink-faint" title={source.source ?? undefined}>{source.source ?? "unknown source"}</p>
      <div className="mt-1.5"><MetaRow items={meta} /></div>
      {source.score != null && (
        <div className="mt-2 flex items-center gap-2">
          <ScoreBar value={source.score} />
          <span className="tabular shrink-0 text-[10px] text-ink-faint">{source.score.toFixed(2)}</span>
        </div>
      )}
      {source.text && (
        <>
          <button
            onClick={() => setExpanded((e) => !e)}
            aria-expanded={expanded}
            className="mt-2 text-[11px] font-medium text-signal hover:underline"
          >
            {expanded ? "Show less" : "Show full text"}
          </button>
          {expanded && (
            <p className="mt-1.5 whitespace-pre-wrap text-[11.5px] leading-relaxed text-ink-dim">{source.text}</p>
          )}
        </>
      )}
    </article>
  );
}

function WebCard({ source, index, isFocused }: { source: SourceMetadata; index: number; isFocused: boolean }) {
  let domain = "";
  try {
    domain = source.url ? new URL(source.url).hostname.replace(/^www\./, "") : "";
  } catch {
    domain = source.url ?? "";
  }
  return (
    <article id={`cite-web-${index + 1}`} className={cardClass(isFocused)}>
      <div className="flex items-center justify-between gap-2">
        <p className="flex items-center gap-1.5 text-xs">
          <Globe size={12} className="text-ink-faint" aria-hidden />
          <span className="font-semibold text-ink">Web source {index + 1}</span>
        </p>
        {source.url && (
          <a
            href={source.url}
            target="_blank"
            rel="noreferrer"
            title={source.url}
            aria-label={`Open web source ${index + 1}: ${source.source ?? domain}`}
            className="rounded-md p-1 text-ink-faint transition hover:bg-card-hover hover:text-signal"
          >
            <ExternalLink size={12} aria-hidden />
          </a>
        )}
      </div>
      {source.source && <p className="mt-1 text-[11.5px] font-medium leading-snug text-ink">{source.source}</p>}
      {domain && <p className="text-[10.5px] text-ink-faint">{domain}</p>}
      {source.score != null && (
        <div className="mt-2 flex items-center gap-2">
          <ScoreBar value={source.score} />
          <span className="tabular shrink-0 text-[10px] text-ink-faint">{source.score.toFixed(2)}</span>
        </div>
      )}
      {source.text && <p className="mt-1.5 line-clamp-4 text-[11.5px] leading-relaxed text-ink-dim">{source.text}</p>}
    </article>
  );
}

function GraphSourceCard({ source, index }: { source: SourceMetadata; index: number }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <article className="rounded-xl border border-border bg-panel p-3">
      <p className="text-xs font-semibold break-words text-ink">{source.source ?? `Entity ${index + 1}`}</p>
      {source.text && (
        <>
          <button
            onClick={() => setExpanded((e) => !e)}
            aria-expanded={expanded}
            className="mt-1.5 text-[11px] font-medium text-signal hover:underline"
          >
            {expanded ? "Show less" : "Show description"}
          </button>
          {expanded && <p className="mt-1.5 whitespace-pre-wrap text-[11.5px] leading-relaxed text-ink-dim">{source.text}</p>}
        </>
      )}
    </article>
  );
}

export function SourceInspector({ message, open, onToggle, focusedRef }: SourceInspectorProps) {
  const [width, setWidth] = useState(360);
  const [entitySearch, setEntitySearch] = useState("");
  const draggingRef = useRef(false);
  const [copiedKey, copyText] = useCopyFeedback();

  const handleDragStart = () => {
    draggingRef.current = true;
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      const next = Math.min(560, Math.max(280, window.innerWidth - e.clientX));
      setWidth(next);
    };
    const onUp = () => {
      draggingRef.current = false;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const allSources = useMemo(() => message?.retrievedContext ?? [], [message]);
  const chunkSources = useMemo(
    () => allSources.filter((s) => s.retrieval_method !== "web_search" && s.retrieval_method !== "graph_traversal"),
    [allSources],
  );
  const webSources = useMemo(() => allSources.filter((s) => s.retrieval_method === "web_search"), [allSources]);
  const graphSources = useMemo(() => allSources.filter((s) => s.retrieval_method === "graph_traversal"), [allSources]);
  const isLightRag = message?.mode === "lightrag";

  const filteredEntities = useMemo(() => {
    const all = message?.matchedEntities ?? [];
    const q = entitySearch.trim().toLowerCase();
    if (!q) return all;
    return all.filter((e) => e.toLowerCase().includes(q));
  }, [message, entitySearch]);

  if (!open) {
    return (
      <button
        onClick={onToggle}
        title="Open source inspector (Cmd/Ctrl+I)"
        aria-label="Open source inspector"
        className="fixed right-0 top-1/2 z-20 -translate-y-1/2 rounded-l-lg border border-r-0 border-border bg-panel p-2 text-ink-faint shadow-sm transition hover:text-ink"
      >
        <ChevronsRight size={16} className="rotate-180" aria-hidden />
      </button>
    );
  }

  return (
    <>
      {/* Mobile / tablet: the inspector becomes a drawer over the chat. */}
      <div
        aria-hidden
        onClick={onToggle}
        className="fixed inset-0 z-30 bg-ink/25 backdrop-blur-[2px] lg:hidden"
      />
      <aside
        aria-label="Retrieved context inspector"
        style={{ width }}
        className="fixed inset-y-0 right-0 z-40 flex h-full shrink-0 flex-col border-l border-border bg-canvas shadow-[0_0_40px_rgba(24,24,27,0.12)] max-lg:w-[min(360px,92vw)]! lg:static lg:z-auto lg:shadow-none"
      >
        <div
          onMouseDown={handleDragStart}
          aria-hidden
          className="absolute left-0 top-0 z-10 hidden h-full w-2 -translate-x-1/2 cursor-col-resize items-center justify-center lg:flex"
        >
          <GripVertical size={12} className="text-ink-faint opacity-0 transition hover:opacity-100" />
        </div>

        <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-3">
          <div className="min-w-0">
            <h3 className="text-[13px] font-semibold tracking-tight text-ink">Sources</h3>
            {message && (
              <p className="truncate text-[11px] text-ink-faint">
                {RAG_MODE_LABELS[message.mode ?? "traditional_rag"]}
                {message.collectionName ? ` · ${message.collectionName}` : ""}
                {message.graphName ? ` · ${message.graphName}` : ""}
              </p>
            )}
          </div>
          <button onClick={onToggle} aria-label="Close source inspector (Cmd/Ctrl+I)" className="rounded-lg p-1.5 text-ink-faint transition hover:bg-card-hover hover:text-ink">
            <X size={15} aria-hidden />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {!message ? (
            <div className="rounded-xl border border-dashed border-border bg-panel/60 px-4 py-6 text-center">
              <p className="text-xs leading-relaxed text-ink-faint">
                Ask a question and the passages, web results, or graph entities behind the answer will appear here.
              </p>
            </div>
          ) : message.isStreaming && allSources.length === 0 && !isLightRag ? (
            <p className="flex items-center gap-2 text-xs text-ink-faint">
              <span aria-hidden className="tabular">…</span> Retrieving sources — they'll appear here as the run progresses.
            </p>
          ) : (
            <div className="space-y-6">
              {isLightRag && (
                <>
                  <section>
                    <SectionTitle>Query breakdown</SectionTitle>
                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-xl border border-border bg-panel p-2.5">
                        <p className="mb-1.5 text-[10px] font-medium text-ink-faint">Low-level entities</p>
                        {(message.matchedEntities ?? []).length === 0 ? (
                          <p className="text-[11px] text-ink-faint">None matched</p>
                        ) : (
                          <div className="flex flex-wrap gap-1">
                            {(message.matchedEntities ?? []).slice(0, 8).map((e) => (
                              <span key={e} className="rounded-full bg-card-hover px-1.5 py-0.5 text-[10px] text-ink-dim">{e}</span>
                            ))}
                          </div>
                        )}
                      </div>
                      <div className="rounded-xl border border-border bg-panel p-2.5">
                        <p className="mb-1.5 text-[10px] font-medium text-ink-faint">Subgraph nodes</p>
                        {(message.subgraphNodes ?? []).length === 0 ? (
                          <p className="text-[11px] text-ink-faint">None returned</p>
                        ) : (
                          <div className="flex flex-wrap gap-1">
                            {(message.subgraphNodes ?? []).slice(0, 8).map((n) => (
                              <span key={n.id} className="rounded-full bg-card-hover px-1.5 py-0.5 text-[10px] text-ink-dim">{String(n.entity_type || n.id)}</span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </section>

                  <section>
                    <SectionTitle>
                      <span className="flex items-center gap-1.5"><Share2 size={11} aria-hidden /> Subgraph</span>
                    </SectionTitle>
                    <LightRagGraphView
                      nodes={message.subgraphNodes ?? []}
                      edges={message.subgraphEdges ?? []}
                      matchedEntities={message.matchedEntities}
                    />
                  </section>

                  <section>
                    <SectionTitle>Matched entities</SectionTitle>
                    <div className="mb-2 flex items-center gap-1.5 rounded-lg border border-border bg-panel px-2.5 py-1.5">
                      <Search size={12} className="shrink-0 text-ink-faint" aria-hidden />
                      <label htmlFor="entity-search" className="sr-only">Search matched entities</label>
                      <input
                        id="entity-search"
                        value={entitySearch}
                        onChange={(e) => setEntitySearch(e.target.value)}
                        placeholder="Search entities…"
                        className="w-full bg-transparent text-[11px] text-ink outline-none placeholder:text-ink-faint"
                      />
                    </div>
                    {filteredEntities.length === 0 ? (
                      <p className="text-[11px] text-ink-faint">
                        {(message.matchedEntities ?? []).length === 0 ? "No entities matched this query." : "No entities match your search."}
                      </p>
                    ) : (
                      <ul className="space-y-1">
                        {filteredEntities.map((e) => (
                          <li key={e} className="rounded-lg border border-border bg-panel px-2.5 py-1.5 text-[11px] text-ink-dim">{e}</li>
                        ))}
                      </ul>
                    )}
                  </section>

                  <section>
                    <SectionTitle>Relationships</SectionTitle>
                    {(message.relationships ?? []).length === 0 ? (
                      <p className="text-[11px] text-ink-faint">No relationships returned for this query.</p>
                    ) : (
                      <ul className="space-y-1">
                        {(message.relationships ?? []).slice(0, 25).map((r, i) => (
                          <li key={i} className="rounded-lg border border-border bg-panel px-2.5 py-1.5 font-mono text-[10.5px] leading-relaxed text-ink-dim">
                            {r.source} <span className="text-signal">—[{r.relation ?? "related"}]→</span> {r.target}
                          </li>
                        ))}
                      </ul>
                    )}
                  </section>
                </>
              )}

              {chunkSources.length > 0 && (
                <section>
                  <SectionTitle>ChromaDB passages · {chunkSources.length}</SectionTitle>
                  <div className="space-y-2">
                    {chunkSources.map((s, i) => (
                      <ChunkCard key={s.chunk_id ?? `${s.source}-${i}`} source={s} index={i} isFocused={focusedRef === `passage-${i + 1}`} copiedKey={copiedKey} onCopy={copyText} />
                    ))}
                  </div>
                </section>
              )}

              {webSources.length > 0 && (
                <section>
                  <SectionTitle>Web sources · {webSources.length}</SectionTitle>
                  <div className="space-y-2">
                    {webSources.map((s, i) => (
                      <WebCard key={s.url ?? `${s.source}-${i}`} source={s} index={i} isFocused={focusedRef === `web-${i + 1}`} />
                    ))}
                  </div>
                </section>
              )}

              {graphSources.length > 0 && (
                <section>
                  <SectionTitle>Graph entities · {graphSources.length}</SectionTitle>
                  <div className="space-y-2">
                    {graphSources.map((s, i) => (
                      <GraphSourceCard key={`${s.source}-${i}`} source={s} index={i} />
                    ))}
                  </div>
                </section>
              )}

              {chunkSources.length === 0 && webSources.length === 0 && graphSources.length === 0 && !isLightRag && (
                <p className="text-xs leading-relaxed text-ink-faint">No retrieved context for this message yet.</p>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
