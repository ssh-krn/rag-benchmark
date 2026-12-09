// src/components/ExecutionTraceBar.tsx
import type { ExecutionStep, GradeRecord, ToolCallRecord } from "@/types/rag";
import { ChevronDown, ShieldAlert, ShieldCheck, Wrench } from "lucide-react";
import { useState } from "react";

function NodeStepper({ steps }: { steps: ExecutionStep[] }) {
  if (steps.length === 0) return null;
  return (
    <ol className="space-y-0" aria-label="Execution trace">
      {steps.map((step, i) => (
        <li key={`${step.node}-${i}`} className="relative flex gap-2.5 pb-2 last:pb-0">
          {/* timeline rail */}
          {i < steps.length - 1 && (
            <span aria-hidden className="absolute left-[3px] top-3.5 h-full w-px bg-border" />
          )}
          <span aria-hidden className="relative z-[1] mt-1.5 h-[7px] w-[7px] shrink-0 rounded-full border border-border-strong bg-panel" />
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-mono text-[11.5px] font-medium text-ink">{step.node}</span>
              {step.durationMs != null && step.durationMs > 0 && (
                <span className="tabular text-[10.5px] text-ink-faint">{step.durationMs}ms</span>
              )}
            </div>
            <p className="mt-0.5 text-[11.5px] leading-snug text-ink-dim">{step.description}</p>
          </div>
        </li>
      ))}
    </ol>
  );
}

function ToolCallPill({ call }: { call: ToolCallRecord }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-border bg-panel text-xs">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-ink-dim transition hover:text-ink"
      >
        <Wrench size={12} className="shrink-0 text-signal" aria-hidden />
        <span className="font-mono text-ink">{call.tool}</span>
        <span className="ml-auto tabular text-[11px] text-ink-faint">
          {call.result_chunks != null ? `${call.result_chunks} chunks` : ""}
          {call.result_chars != null ? ` · ${call.result_chars} chars` : ""}
        </span>
        <ChevronDown size={13} aria-hidden className={`shrink-0 text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className="border-t border-border px-2.5 py-2 font-mono text-[11px] text-ink-dim">
          <pre className="whitespace-pre-wrap break-words">{JSON.stringify(call.args, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}

function GradeBadge({ grade }: { grade: GradeRecord }) {
  // Verdicts are derived client-side from execution_trace descriptions (see
  // useRagStream's deriveGrades) and normalized to lowercase: "relevant",
  // "not relevant", "grounded", "hallucinated", or "unknown".
  const positive = grade.verdict === "relevant" || grade.verdict === "grounded";
  const Icon = positive ? ShieldCheck : ShieldAlert;
  const color = positive
    ? "text-emerald border-emerald/25 bg-emerald/[0.06]"
    : "text-coral border-coral/25 bg-coral/[0.06]";
  return (
    <div title={grade.reasoning} className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] ${color}`}>
      <Icon size={12} aria-hidden />
      <span className="font-medium capitalize">{grade.grader}</span>
      <span className="font-mono">{grade.verdict}</span>
      {grade.retry_attempt > 0 && <span className="tabular opacity-70">retry {grade.retry_attempt}</span>}
    </div>
  );
}

interface ExecutionTraceBarProps {
  steps: ExecutionStep[];
  toolCalls: ToolCallRecord[];
  grades: GradeRecord[];
}

export function ExecutionTraceBar({ steps, toolCalls, grades }: ExecutionTraceBarProps) {
  const [open, setOpen] = useState(true);
  if (steps.length === 0 && toolCalls.length === 0 && grades.length === 0) return null;

  const summary = steps.length > 0 ? steps[steps.length - 1].node : "run";

  return (
    <div className="rounded-xl border border-border bg-panel/70 px-3.5 py-2.5">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 text-left"
      >
        <span className="text-[10.5px] font-semibold uppercase tracking-[0.08em] text-ink-faint">Trace</span>
        <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-ink-dim">{summary}</span>
        {grades.length > 0 && (
          <span className="flex shrink-0 flex-wrap items-center gap-1.5">
            {grades.map((g) => (
              <GradeBadge key={g.id} grade={g} />
            ))}
          </span>
        )}
        <ChevronDown size={13} aria-hidden className={`shrink-0 text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
      </button>

      {open && (
        <div className="mt-2.5 space-y-2.5 border-t border-border pt-2.5">
          <NodeStepper steps={steps} />
          {toolCalls.length > 0 && (
            <div className="grid gap-1.5 sm:grid-cols-2">
              {toolCalls.map((c) => (
                <ToolCallPill key={c.id} call={c} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
