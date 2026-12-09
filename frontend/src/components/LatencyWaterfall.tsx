// src/components/LatencyWaterfall.tsx
// Quiet run footer: latency, source count, retries, and the Groq model that
// answered. The retrieval/generation split renders only if the backend ever
// sends it — it is not guessed at client-side.
import type { ChatMessage } from "@/types/rag";
import { Boxes, Clock, RotateCcw, Zap } from "lucide-react";

interface LatencyWaterfallProps {
  message: ChatMessage;
}

function Stat({ icon: Icon, label, value, tone }: { icon: React.ComponentType<{ size?: number; className?: string }>; label: string; value: string; tone?: string }) {
  return (
    <span className="flex items-center gap-1.5 text-[11px] text-ink-dim">
      <Icon size={12} aria-hidden className={tone ?? "text-ink-faint"} />
      <span className="text-ink-faint">{label}</span>
      <span className="tabular font-medium text-ink">{value}</span>
    </span>
  );
}

function formatMs(ms: number): string {
  if (ms >= 10000) return `${(ms / 1000).toFixed(1)}s`;
  return `${ms}ms`;
}

export function LatencyWaterfall({ message }: LatencyWaterfallProps) {
  const { totalLatencyMs, ttftMs, retrievalMs, generationMs, modelUsed, fallbackOccurred, retryCount, retrievedContext } = message;

  if (totalLatencyMs == null && ttftMs == null && !modelUsed) return null;

  const retrieval = retrievalMs ?? 0;
  const generation = generationMs ?? Math.max(0, (totalLatencyMs ?? 0) - retrieval);
  const totalForBar = Math.max(retrieval + generation, 1);
  const retrievalPct = (retrieval / totalForBar) * 100;
  const generationPct = 100 - retrievalPct;

  return (
    <div className="space-y-2 px-0.5 pt-1">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
        {totalLatencyMs != null && <Stat icon={Clock} label="total" value={formatMs(totalLatencyMs)} />}
        {ttftMs != null && <Stat icon={Zap} label="first token" value={formatMs(ttftMs)} tone="text-signal" />}
        {retrievedContext && retrievedContext.length > 0 && (
          <Stat icon={Boxes} label="sources" value={`${retrievedContext.length}`} />
        )}
        {retryCount != null && retryCount > 0 && <Stat icon={RotateCcw} label="retries" value={`${retryCount}`} tone="text-amber" />}
        {modelUsed && (
          <span className="ml-auto flex items-center gap-1.5 text-[11px] text-ink-dim">
            <span className="font-medium">Groq</span>
            <span className="font-mono">{modelUsed}</span>
            {fallbackOccurred && (
              <span className="rounded-full border border-amber/30 bg-amber/[0.07] px-1.5 py-px text-[10px] font-medium text-amber">
                fallback
              </span>
            )}
          </span>
        )}
      </div>

      {(retrievalMs != null || generationMs != null) && (
        <div>
          <div className="flex h-1.5 overflow-hidden rounded-full bg-card-hover" role="img" aria-label={`Retrieval ${retrieval}ms, generation ${generation}ms`}>
            <div className="bg-violet/60" style={{ width: `${retrievalPct}%` }} title={`Retrieval: ${retrieval}ms`} />
            <div className="bg-signal/70" style={{ width: `${generationPct}%` }} title={`Generation: ${generation}ms`} />
          </div>
          <div className="mt-1 flex gap-4 text-[10px] leading-none text-ink-faint">
            <span>Retrieval <span className="tabular">{retrieval}ms</span></span>
            <span>Generation <span className="tabular">{generation}ms</span></span>
          </div>
        </div>
      )}
    </div>
  );
}
