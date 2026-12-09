// src/components/HeaderBar.tsx
import type { CollectionInfo, GraphInfo, HealthResponse, RagMode } from "@/types/rag";
import { GROQ_MODELS, RAG_MODES, RAG_MODE_LABELS, RAG_MODE_SUBTITLES } from "@/types/rag";
import {
    Bot,
    ChevronDown,
    Database,
    GitMerge,
    RefreshCcw,
    Share2,
} from "lucide-react";
import { useState } from "react";

export type ViewKey = "workbench" | "compare" | "evals" | "about";

const MODE_ICONS: Record<RagMode, React.ComponentType<{ size?: number; className?: string }>> = {
  traditional_rag: Database,
  hybrid_rag: GitMerge,
  corrective_rag: RefreshCcw,
  agentic_rag: Bot,
  lightrag: Share2,
};

const VIEW_TABS: { key: ViewKey; label: string; short: string }[] = [
  { key: "workbench", label: "Workbench", short: "Workbench" },
  { key: "compare", label: "Compare", short: "Compare" },
  { key: "evals", label: "Eval Lab", short: "Evals" },
  { key: "about", label: "About", short: "About" },
];

interface HeaderBarProps {
  mode: RagMode;
  onModeChange: (m: RagMode) => void;
  collections: CollectionInfo[];
  graphs: GraphInfo[];
  collectionName?: string;
  graphName?: string;
  onCollectionChange: (name: string) => void;
  onGraphChange: (name: string) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError?: string | null;
  onOpenHealth: () => void;
  view: ViewKey;
  onViewChange: (v: ViewKey) => void;
}

type HealthState =
  | { tone: "checking" | "ok" | "warn" | "down"; label: string };

function healthState(health: HealthResponse | null, loading: boolean, error?: string | null): HealthState {
  if (loading && !health) return { tone: "checking", label: "Checking Groq…" };
  if (!health) return { tone: "down", label: error ? "Backend unreachable" : "Checking Groq…" };

  const verified = new Set(health.preflight_verification?.groq?.verified_models ?? []);
  const verifiedCount = GROQ_MODELS.filter((m) => verified.has(m)).length;
  const cooldowns = (health.active_cooldowns ?? []).filter((c) => c.provider === "groq").length;

  if (!health.preflight_verification?.groq?.reachable || verifiedCount === 0) {
    return { tone: "down", label: "No Groq models verified" };
  }
  if (cooldowns > 0) {
    return { tone: "warn", label: `Groq · ${verifiedCount} verified · ${cooldowns} cooling down` };
  }
  return { tone: "ok", label: `Groq · ${verifiedCount} of ${GROQ_MODELS.length} models verified` };
}

const DOT_CLASS: Record<HealthState["tone"], string> = {
  checking: "bg-ink-faint animate-pulse",
  ok: "bg-emerald",
  warn: "bg-amber",
  down: "bg-coral",
};

function HealthPill({ health, loading, error, onClick }: { health: HealthResponse | null; loading: boolean; error?: string | null; onClick: () => void }) {
  const state = healthState(health, loading, error);
  return (
    <button
      onClick={onClick}
      aria-label={`System health: ${state.label}. Open details.`}
      title="Groq model health, ChromaDB and graph status"
      className="flex shrink-0 items-center gap-2 rounded-full border border-border bg-panel px-3 py-1.5 text-xs text-ink-dim shadow-[0_1px_2px_rgba(24,24,27,0.04)] transition hover:border-border-strong hover:text-ink"
    >
      <span aria-hidden className={`h-1.5 w-1.5 rounded-full ${DOT_CLASS[state.tone]}`} />
      <span className="hidden sm:inline">{state.label}</span>
      <span className="sm:hidden">Groq</span>
    </button>
  );
}

function ReadOnlySelect({
  label,
  value,
  options,
  onChange,
  highlighted,
  disabled,
}: {
  label: string;
  value?: string;
  options: { value: string; badge?: string }[];
  onChange: (v: string) => void;
  highlighted?: boolean;
  disabled?: boolean;
}) {
  return (
    <label
      className={`flex shrink-0 items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs transition ${
        highlighted
          ? "border-signal-dim/40 bg-signal/[0.06]"
          : "border-border bg-panel"
      } ${disabled ? "opacity-50" : ""}`}
    >
      <span className="font-medium text-ink-faint">{label}</span>
      <span className="relative">
        <select
          aria-label={label}
          value={value ?? ""}
          disabled={disabled || options.length === 0}
          onChange={(e) => onChange(e.target.value)}
          className="max-w-[11rem] cursor-pointer appearance-none truncate bg-transparent pr-4 font-medium text-ink outline-none disabled:cursor-not-allowed sm:max-w-none"
        >
          {options.length === 0 && <option value="">none available</option>}
          {value && !options.some((o) => o.value === value) && <option value={value}>{value}</option>}
          {options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.value} {o.badge ? `(${o.badge})` : ""}
            </option>
          ))}
        </select>
        <ChevronDown size={12} aria-hidden className="pointer-events-none absolute right-0 top-1/2 -translate-y-1/2 text-ink-faint" />
      </span>
    </label>
  );
}

export function HeaderBar(props: HeaderBarProps) {
  const {
    mode,
    onModeChange,
    collections,
    graphs,
    collectionName,
    graphName,
    onCollectionChange,
    onGraphChange,
    health,
    healthLoading,
    healthError,
    onOpenHealth,
    view,
    onViewChange,
  } = props;
  const [hoveredMode, setHoveredMode] = useState<RagMode | null>(null);
  const [focusedMode, setFocusedMode] = useState<RagMode | null>(null);
  const tooltipMode = hoveredMode ?? focusedMode;

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-canvas/90 backdrop-blur-md">
      {/* Row 1 — brand, health, primary views */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 pt-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span aria-hidden className="flex h-7 w-7 items-center justify-center rounded-lg bg-ink">
            <svg viewBox="0 0 32 32" className="h-4.5 w-4.5" fill="none" aria-hidden>
              <circle cx="11" cy="16" r="2.6" fill="#f7f7f4" />
              <circle cx="21" cy="10.5" r="2.6" fill="#2dd4bf" />
              <circle cx="21" cy="21.5" r="2.6" fill="#f7f7f4" />
              <path d="M13.2 14.6 18.8 11.7M13.2 17.4l5.6 2.9" stroke="#f7f7f4" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </span>
          <span className="text-[15px] font-semibold tracking-tight text-ink">RAG Research Workbench</span>
        </div>

        <HealthPill health={health} loading={healthLoading} error={healthError} onClick={onOpenHealth} />

        <nav aria-label="Views" className="ml-auto flex items-center gap-0.5 rounded-full border border-border bg-panel p-1 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
          {VIEW_TABS.map((tab) => (
            <button
              key={tab.key}
              onClick={() => onViewChange(tab.key)}
              aria-current={view === tab.key ? "page" : undefined}
              title={tab.key === "compare" ? "Side-by-side compare" : tab.key === "evals" ? "DeepEval Lab" : tab.key === "about" ? "About & architecture" : tab.label}
              className={`rounded-full px-2.5 py-1.5 text-xs font-medium transition sm:px-3 ${
                view === tab.key
                  ? "bg-ink text-white shadow-sm"
                  : "text-ink-dim hover:bg-card-hover hover:text-ink"
              }`}
            >
              <span className="hidden md:inline">{tab.label}</span>
              <span className="md:hidden">{tab.short}</span>
            </button>
          ))}
        </nav>
      </div>

      {/* Row 2 — retrieval mode + data selectors (the "settings" of a run) */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-2.5 sm:px-5">
        <div role="radiogroup" aria-label="Retrieval strategy" className="-mx-1 flex max-w-full items-center gap-0.5 overflow-x-auto rounded-full border border-border bg-panel p-1 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
          {RAG_MODES.map((m) => {
            const Icon = MODE_ICONS[m];
            const active = m === mode;
            return (
              <div key={m} className="relative shrink-0">
                <button
                  role="radio"
                  aria-checked={active}
                  aria-label={`${RAG_MODE_LABELS[m]} — ${RAG_MODE_SUBTITLES[m]}`}
                  onClick={() => onModeChange(m)}
                  onMouseEnter={() => setHoveredMode(m)}
                  onMouseLeave={() => setHoveredMode((h) => (h === m ? null : h))}
                  onFocus={() => setFocusedMode(m)}
                  onBlur={() => setFocusedMode((f) => (f === m ? null : f))}
                  className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium whitespace-nowrap transition ${
                    active
                      ? "bg-signal/10 text-signal"
                      : "text-ink-dim hover:bg-card-hover hover:text-ink"
                  }`}
                >
                  <Icon size={14} aria-hidden />
                  <span className="hidden lg:inline">{RAG_MODE_LABELS[m]}</span>
                  <span className="lg:hidden">{RAG_MODE_LABELS[m].replace(" RAG", "")}</span>
                </button>
                {tooltipMode === m && (
                  <div className="pointer-events-none absolute left-1/2 top-full z-40 mt-2 w-60 -translate-x-1/2 rounded-xl border border-border-strong bg-panel p-3 text-xs shadow-[0_8px_30px_rgba(24,24,27,0.12)]">
                    <p className="font-semibold text-ink">{RAG_MODE_LABELS[m]}</p>
                    <p className="mt-0.5 leading-relaxed text-ink-dim">{RAG_MODE_SUBTITLES[m]}</p>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <ReadOnlySelect
            label="Collection"
            value={collectionName}
            options={collections.map((c) => ({ value: c.name, badge: c.chunk_count != null ? `${c.chunk_count} chunks` : c.error ?? undefined }))}
            onChange={onCollectionChange}
          />
          <ReadOnlySelect
            label="Graph"
            value={graphName}
            options={graphs.map((g) => ({ value: g.name, badge: g.nodes != null ? `${g.nodes} nodes · ${g.edges} edges` : g.error ?? undefined }))}
            onChange={onGraphChange}
            highlighted={mode === "lightrag"}
          />
        </div>

        <p className="ml-auto hidden items-center gap-1.5 text-[11px] text-ink-faint xl:flex" title="Groq fallback order">
          <span className="font-medium text-ink-dim">Groq</span>
          <span className="tabular">{GROQ_MODELS.join(" → ")}</span>
        </p>
      </div>
    </header>
  );
}
