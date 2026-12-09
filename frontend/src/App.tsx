// src/App.tsx
import { AboutView } from "@/components/AboutView";
import { ChatPanel } from "@/components/ChatPanel";
import { CompareView } from "@/components/CompareView";
import { HeaderBar, type ViewKey } from "@/components/HeaderBar";
import { HealthModal } from "@/components/HealthModal";
import { SourceInspector } from "@/components/SourceInspector";
import { useRagStream } from "@/hooks/useRagStream";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import type { RagMode } from "@/types/rag";
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";

// The Eval Lab (Recharts) is only needed on its own tab — code-split it so the
// workbench's first paint doesn't carry the charting bundle.
const EvalDashboard = lazy(() =>
  import("@/components/EvalDashboard").then((m) => ({ default: m.EvalDashboard })),
);

export default function App() {
  const { health, collections, loading: healthLoading, error: healthError, refresh } = useSystemHealth();
  const { messages, isStreaming, sendMessage, retryLast, clear, stop } = useRagStream();

  const [mode, setMode] = useState<RagMode>("traditional_rag");
  const [collectionName, setCollectionName] = useState<string | undefined>(undefined);
  const [graphName, setGraphName] = useState<string | undefined>(undefined);
  const [view, setView] = useState<ViewKey>("workbench");
  const [healthModalOpen, setHealthModalOpen] = useState(false);
  // On narrow viewports the inspector overlays the chat as a drawer, so it
  // starts closed there; it starts open on desktop as before.
  const [inspectorOpen, setInspectorOpen] = useState(
    () => typeof window !== "undefined" && window.innerWidth >= 1024,
  );
  const [focusedRef, setFocusedRef] = useState<string | null>(null);
  const focusTimer = useRef<number | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const collectionList = useMemo(() => collections?.collections ?? [], [collections]);
  const graphList = useMemo(() => collections?.lightrag_graphs ?? [], [collections]);

  // Effective selections default to the first available entry, derived
  // during render so the selectors are correct the moment options arrive.
  // Prefer a collection that actually has chunks — the first listed store
  // can be an empty placeholder, which would silently ground answers in nothing.
  const defaultCollection =
    collectionList.find((c) => (c.chunk_count ?? 0) > 0)?.name ?? collectionList[0]?.name;
  const effectiveCollection =
    collectionName && collectionList.some((c) => c.name === collectionName) ? collectionName : defaultCollection;
  const effectiveGraph =
    graphName && graphList.some((g) => g.name === graphName) ? graphName : graphList[0]?.name;

  const lastAssistant = useMemo(() => [...messages].reverse().find((m) => m.role === "assistant") ?? null, [messages]);

  const handleSend = useCallback(
    (question: string) => {
      sendMessage({ question, mode, collectionName: effectiveCollection, graphName: effectiveGraph });
    },
    [sendMessage, mode, effectiveCollection, effectiveGraph],
  );

  const handleSelectStarter = useCallback(
    (m: RagMode, prompt: string) => {
      setMode(m);
      sendMessage({ question: prompt, mode: m, collectionName: effectiveCollection, graphName: effectiveGraph });
    },
    [sendMessage, effectiveCollection, effectiveGraph],
  );

  const handleCiteClick = useCallback((ref: string) => {
    setInspectorOpen(true);
    setFocusedRef(ref);
    // Two frames: the first lets React mount/open the inspector, the second
    // runs after layout so the target card exists to scroll into view.
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        document.getElementById(`cite-${ref}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
    if (focusTimer.current) window.clearTimeout(focusTimer.current);
    focusTimer.current = window.setTimeout(() => setFocusedRef((r) => (r === ref ? null : r)), 2500);
  }, []);

  // Global keyboard shortcuts: Cmd/Ctrl+K clear chat, Cmd/Ctrl+I toggle inspector.
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const key = e.key.toLowerCase();
      if (key !== "k" && key !== "i") return;

      const target = e.target as HTMLElement | null;
      const editing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.isContentEditable === true;

      if (key === "k") {
        // Clearing the whole conversation is destructive — don't hijack it
        // from inside a text field (e.g. while typing an eval run ID).
        if (editing) return;
        e.preventDefault();
        clear();
      } else if (key === "i") {
        e.preventDefault();
        setInspectorOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [clear]);

  return (
    <div className="flex h-screen flex-col bg-canvas text-ink">
      <HeaderBar
        mode={mode}
        onModeChange={setMode}
        collections={collectionList}
        graphs={graphList}
        collectionName={effectiveCollection}
        graphName={effectiveGraph}
        onCollectionChange={setCollectionName}
        onGraphChange={setGraphName}
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        onOpenHealth={() => setHealthModalOpen(true)}
        view={view}
        onViewChange={setView}
      />

      <main className="flex flex-1 overflow-hidden">
        {view === "workbench" && (
          <>
            <div className="min-w-0 flex-1 overflow-hidden">
              <ChatPanel
                messages={messages}
                isStreaming={isStreaming}
                onSend={handleSend}
                onRetry={() => retryLast()}
                onStop={stop}
                onClear={clear}
                mode={mode}
                onSelectStarter={handleSelectStarter}
                onCiteClick={handleCiteClick}
                inputRef={inputRef}
              />
            </div>
            <SourceInspector message={lastAssistant} open={inspectorOpen} onToggle={() => setInspectorOpen((o) => !o)} focusedRef={focusedRef} />
          </>
        )}

        {view === "compare" && <CompareView collections={collectionList} graphs={graphList} />}
        {view === "evals" && (
          <Suspense
            fallback={
              <div className="flex flex-1 items-center justify-center text-sm text-ink-faint" role="status">
                Loading DeepEval Lab…
              </div>
            }
          >
            <EvalDashboard collectionName={effectiveCollection} graphName={effectiveGraph} />
          </Suspense>
        )}
        {view === "about" && <AboutView />}
      </main>

      <HealthModal
        open={healthModalOpen}
        onClose={() => setHealthModalOpen(false)}
        health={health}
        error={healthError}
        loading={healthLoading}
        onRefresh={() => void refresh()}
      />
    </div>
  );
}
