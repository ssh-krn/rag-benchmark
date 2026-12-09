// src/components/ChatPanel.tsx
import type { ChatMessage, RagMode } from "@/types/rag";
import { RAG_MODE_LABELS, RAG_MODE_SUBTITLES } from "@/types/rag";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowDown,
  Check,
  Copy,
  FileJson,
  Loader2,
  RotateCcw,
  Send,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { ExecutionTraceBar } from "./ExecutionTraceBar";
import { LatencyWaterfall } from "./LatencyWaterfall";

const STARTER_PROMPTS: { mode: RagMode; label: string; prompt: string }[] = [
  {
    mode: "traditional_rag",
    label: "L1 vs L2 regularization",
    prompt: "What is the mathematical difference between L1 and L2 regularization penalties, and how does L1 induce sparsity in model weights?",
  },
  {
    mode: "hybrid_rag",
    label: "RRF formula lookup",
    prompt: "How does Reciprocal Rank Fusion (RRF) combine dense vector similarity scores with BM25 lexical rankings without requiring score normalization?",
  },
  {
    mode: "corrective_rag",
    label: "Self-reflective loop",
    prompt: "Explain the hallucination and relevance grading loop used to correct an insufficient retrieval before generation.",
  },
  {
    mode: "agentic_rag",
    label: "AdamW vs Adam",
    prompt: "How does PyTorch's AdamW optimizer decouple weight decay from the adaptive gradient update compared to standard L2 regularization in Adam?",
  },
  {
    mode: "lightrag",
    label: "Transformer block multi-hop",
    prompt: "Trace the architectural relationship between attention heads, layer normalization, residual connections, and feed-forward networks across a multi-layer Transformer encoder block.",
  },
];

/** Converts [Passage N] / [Web Source N] / [Web N] citation markers into
 *  markdown links with a `cite:` pseudo-scheme so they can be intercepted
 *  and rendered as interactive pills by the custom `a` component below. */
function preprocessCitations(markdown: string): string {
  return markdown
    .replace(/\[Passage\s+(\d+)\]/gi, (m, n) => `[${m}](cite:passage-${n})`)
    .replace(/\[Web Source\s+(\d+)\]/gi, (m, n) => `[${m}](cite:web-${n})`)
    .replace(/\[Web\s+(\d+)\]/gi, (m, n) => `[${m}](cite:web-${n})`);
}

interface ChatPanelProps {
  messages: ChatMessage[];
  isStreaming: boolean;
  onSend: (question: string) => void;
  onRetry: () => void;
  onStop: () => void;
  onClear: () => void;
  mode: RagMode;
  onSelectStarter: (mode: RagMode, prompt: string) => void;
  onCiteClick: (ref: string) => void;
  inputRef: React.RefObject<HTMLTextAreaElement | null>;
}

function MessageToolbar({ message }: { message: ChatMessage }) {
  const [showRaw, setShowRaw] = useState(false);
  const [copied, setCopied] = useState(false);

  const copyMarkdown = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable (permissions / insecure context) — fail quietly.
    }
  };

  const exportJson = () => {
    const payload = {
      content: message.content,
      executionTrace: message.executionTrace,
      retrievedContext: message.retrievedContext,
      toolCalls: message.toolCalls,
      grades: message.grades,
      totalLatencyMs: message.totalLatencyMs,
      ttftMs: message.ttftMs,
      modelUsed: message.modelUsed,
      providerUsed: message.providerUsed,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `trace-${message.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const frames = message.rawFrames ?? [];

  return (
    <>
      <div className="mt-2.5 flex items-center gap-0.5 text-ink-faint">
        <button
          onClick={copyMarkdown}
          title="Copy answer as Markdown"
          aria-label="Copy answer as Markdown"
          className="rounded-md p-1.5 transition hover:bg-card-hover hover:text-ink"
        >
          {copied ? <Check size={13} className="text-emerald" aria-hidden /> : <Copy size={13} aria-hidden />}
        </button>
        <button
          onClick={exportJson}
          title="Export trace + metadata as JSON"
          aria-label="Export trace and metadata as JSON"
          className="rounded-md p-1.5 transition hover:bg-card-hover hover:text-ink"
        >
          <FileJson size={13} aria-hidden />
        </button>
        <button
          onClick={() => setShowRaw((s) => !s)}
          title="Toggle raw SSE event log"
          aria-label="Toggle raw SSE event log"
          aria-expanded={showRaw}
          className={`rounded-md p-1.5 transition hover:bg-card-hover hover:text-ink ${showRaw ? "text-signal" : ""}`}
        >
          <Terminal size={13} aria-hidden />
        </button>
        {copied && <span className="ml-1 text-[11px] text-emerald" role="status">Copied</span>}
      </div>
      {showRaw && (
        <div className="mt-2 max-h-56 overflow-y-auto rounded-xl border border-border bg-panel p-3 font-mono text-[11px] text-ink-dim">
          {frames.length === 0 && <p>No raw frames captured (synchronous fallback was used).</p>}
          {frames.map((f, i) => (
            <div key={i} className="border-b border-border py-1.5 last:border-b-0">
              <span className="font-medium text-signal">event: {f.event}</span>
              <pre className="whitespace-pre-wrap break-all">{f.raw}</pre>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

function AssistantBubble({ message, onCiteClick }: { message: ChatMessage; onCiteClick: (ref: string) => void }) {
  return (
    <div className="w-full space-y-3">
      {(message.executionTrace?.length || message.toolCalls?.length || message.grades?.length) ? (
        <ExecutionTraceBar steps={message.executionTrace ?? []} toolCalls={message.toolCalls ?? []} grades={message.grades ?? []} />
      ) : null}

      <div>
        {message.error && (
          <div role="alert" className="mb-2.5 flex items-start gap-2 rounded-xl border border-coral/25 bg-coral/[0.05] px-3 py-2 text-xs leading-relaxed text-coral">
            <AlertTriangle size={13} aria-hidden className="mt-px shrink-0" />
            <span>{message.error}</span>
          </div>
        )}
        <div className="msg-prose text-[14px] leading-[1.7] text-ink">
          <ReactMarkdown
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[rehypeKatex]}
            components={{
              a: ({ href, children }) => {
                if (href?.startsWith("cite:")) {
                  const ref = href.slice("cite:".length);
                  return (
                    <button
                      onClick={() => onCiteClick(ref)}
                      aria-label={`Show source ${String(children)} in the inspector`}
                      className="mx-0.5 inline rounded-full border border-signal-dim/35 bg-signal/[0.08] px-1.5 py-px align-baseline font-mono text-[11px] font-medium text-signal transition hover:bg-signal/[0.16]"
                    >
                      {children}
                    </button>
                  );
                }
                return (
                  <a href={href} target="_blank" rel="noreferrer">
                    {children}
                  </a>
                );
              },
              table: ({ children }) => (
                <div className="table-scroll">
                  <table>{children}</table>
                </div>
              ),
            }}
          >
            {preprocessCitations(message.content || (message.isStreaming ? "" : "_No content returned._"))}
          </ReactMarkdown>
          {message.isStreaming && (
            <span aria-hidden className="ml-1 inline-block h-3.5 w-[7px] animate-pulse rounded-[1px] bg-signal align-middle" />
          )}
        </div>
        {!message.isStreaming && message.content && <MessageToolbar message={message} />}
      </div>

      <LatencyWaterfall message={message} />
    </div>
  );
}

export function ChatPanel({ messages, isStreaming, onSend, onRetry, onStop, onClear, mode, onSelectStarter, onCiteClick, inputRef }: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);
  const nearBottomRef = useRef(true);
  const [showJump, setShowJump] = useState(false);
  const lastContent = messages[messages.length - 1]?.content;

  const scrollToBottom = (behavior: ScrollBehavior = "smooth") => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior });
  };

  useEffect(() => {
    // Only follow the stream when the reader is already at the bottom —
    // never yank someone reading history back down on every token.
    if (nearBottomRef.current) scrollToBottom("smooth");
  }, [messages.length, lastContent]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
    nearBottomRef.current = nearBottom;
    setShowJump(!nearBottom && messages.length > 0);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const submit = () => {
    const q = draft.trim();
    if (!q || isStreaming) return;
    onSend(q);
    setDraft("");
    nearBottomRef.current = true;
  };

  const autoResize = (el: HTMLTextAreaElement | null) => {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  };

  useEffect(() => {
    autoResize(inputRef.current);
  }, [draft, inputRef]);

  const hasMessages = messages.length > 0;

  return (
    <div className="flex h-full flex-col bg-canvas">
      <p className="px-5 pt-3 text-center text-[11.5px] leading-relaxed text-ink-faint">
        New-document upload is disabled on this deployment — retrieval runs over the pre-indexed{" "}
        <span className="font-medium text-ink-dim">Hundred-Page Machine Learning Book</span> corpus.
      </p>

      <div className="relative flex-1 overflow-hidden">
        <div ref={scrollRef} onScroll={handleScroll} className="h-full overflow-y-auto px-4 pb-6 pt-4 sm:px-6" aria-live="polite">
          <div className="mx-auto w-full max-w-3xl">
            {messages.length === 0 && (
              <div className="pt-8 sm:pt-14">
                <p className="font-serif text-[26px] font-medium leading-tight tracking-tight text-ink sm:text-[32px]">
                  What would you like to understand?
                </p>
                <p className="mt-2 max-w-xl text-sm leading-relaxed text-ink-dim">
                  Five retrieval strategies, one corpus. Each starter below runs in the mode that
                  showcases it best — or pick a strategy in the header and ask your own question.
                </p>
                <ul className="mt-7 divide-y divide-border border-y border-border">
                  {STARTER_PROMPTS.map((s) => (
                    <li key={s.label}>
                      <button
                        onClick={() => onSelectStarter(s.mode, s.prompt)}
                        disabled={isStreaming}
                        className="group flex w-full items-baseline gap-3 py-3 text-left transition disabled:opacity-40"
                      >
                        <span className="tabular w-28 shrink-0 text-[10.5px] font-medium uppercase tracking-[0.06em] text-ink-faint group-hover:text-signal">
                          {RAG_MODE_LABELS[s.mode]}
                        </span>
                        <span className="min-w-0">
                          <span className="block text-sm font-medium text-ink group-hover:underline group-hover:decoration-signal-dim group-hover:underline-offset-4">{s.label}</span>
                          <span className="mt-0.5 block truncate text-xs text-ink-faint">{RAG_MODE_SUBTITLES[s.mode]}</span>
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="space-y-7">
              {messages.map((m) =>
                m.role === "user" ? (
                  <div key={m.id} className="flex justify-end">
                    <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-lg bg-ink px-4 py-2.5 text-[13.5px] leading-relaxed text-white sm:max-w-[70%]">
                      {m.content}
                    </div>
                  </div>
                ) : (
                  <motion.div key={m.id} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.18 }}>
                    <AssistantBubble message={m} onCiteClick={onCiteClick} />
                  </motion.div>
                ),
              )}

              {isStreaming && (
                <p className="flex items-center gap-2 text-xs text-ink-faint" role="status">
                  <Loader2 size={13} className="animate-spin" aria-hidden />
                  Running {RAG_MODE_LABELS[mode]}…
                </p>
              )}
            </div>
          </div>
        </div>

        {showJump && (
          <button
            onClick={() => {
              nearBottomRef.current = true;
              setShowJump(false);
              scrollToBottom();
            }}
            aria-label="Scroll to latest message"
            className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-border bg-panel px-3 py-1.5 text-xs font-medium text-ink-dim shadow-[0_4px_16px_rgba(24,24,27,0.10)] transition hover:text-ink"
          >
            <ArrowDown size={13} aria-hidden /> Latest
          </button>
        )}
      </div>

      <div className="px-4 pb-4 pt-1 sm:px-6 sm:pb-5">
        <div className="mx-auto w-full max-w-3xl">
          <div
            className={`flex items-end gap-1.5 rounded-2xl border bg-panel p-1.5 shadow-[0_2px_12px_rgba(24,24,27,0.05)] transition ${
              isStreaming ? "border-border" : "border-border-strong/70 hover:border-border-strong focus-within:border-signal-dim/60"
            }`}
          >
            <label htmlFor="chat-input" className="sr-only">Ask a question</label>
            <textarea
              id="chat-input"
              ref={inputRef}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={`Message ${RAG_MODE_LABELS[mode]}…`}
              rows={1}
              aria-describedby="composer-hint"
              className="max-h-40 flex-1 resize-none bg-transparent px-2.5 py-2 text-sm leading-relaxed text-ink outline-none placeholder:text-ink-faint"
            />
            <button
              onClick={() => onRetry()}
              title="Retry last question"
              aria-label="Retry last question"
              disabled={!hasMessages || isStreaming}
              className="rounded-lg p-2 text-ink-faint transition hover:bg-card-hover hover:text-ink disabled:opacity-30"
            >
              <RotateCcw size={16} aria-hidden />
            </button>
            <button
              onClick={onClear}
              title="Clear conversation (Cmd/Ctrl+K)"
              aria-label="Clear conversation"
              disabled={!hasMessages}
              className="rounded-lg p-2 text-ink-faint transition hover:bg-card-hover hover:text-ink disabled:opacity-30"
            >
              <Trash2 size={16} aria-hidden />
            </button>
            {isStreaming ? (
              <button
                onClick={onStop}
                title="Stop generation"
                aria-label="Stop generation"
                className="flex items-center gap-1.5 rounded-xl bg-ink px-3.5 py-2 text-sm font-medium text-white transition hover:bg-ink/85"
              >
                <Square size={13} aria-hidden fill="currentColor" />
                <span className="hidden sm:inline">Stop</span>
              </button>
            ) : (
              <button
                onClick={submit}
                disabled={!draft.trim()}
                aria-label="Send message"
                className="flex items-center gap-1.5 rounded-xl bg-signal px-3.5 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-signal/90 disabled:cursor-not-allowed disabled:bg-card-hover disabled:text-ink-faint disabled:shadow-none"
              >
                <Send size={14} aria-hidden />
                <span className="hidden sm:inline">Send</span>
              </button>
            )}
          </div>
          <p id="composer-hint" className="mt-2 px-1 text-center text-[11px] text-ink-faint">
            Enter to send · Shift+Enter for a new line · Answers are grounded in retrieved passages — click a{" "}
            <span className="font-mono text-signal">[Passage N]</span> chip to inspect its source.
          </p>
        </div>
      </div>
    </div>
  );
}
