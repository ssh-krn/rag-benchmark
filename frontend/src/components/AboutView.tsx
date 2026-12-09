// src/components/AboutView.tsx
// Content mirrors the actual backend in this repo: app/config.py,
// app/core/resilient_llm.py, app/graphs/*.py, app/evals/*, and the latest
// eval_results/EVAL_REPORT.md run. The deployment is Groq-only.
import { GROQ_MODELS } from "@/types/rag";
import { ArrowRight, Bot, Database, GitMerge, RefreshCcw, Share2 } from "lucide-react";

interface ArchCardProps {
  icon: React.ComponentType<{ size?: number; className?: string }>;
  title: string;
  subtitle: string;
  flow: string;
  strengths: string;
  weaknesses: string;
}

function ArchCard({ icon: Icon, title, subtitle, flow, strengths, weaknesses }: ArchCardProps) {
  return (
    <article className="rounded-2xl border border-border bg-panel p-5 shadow-[0_1px_2px_rgba(24,24,27,0.04)]">
      <div className="flex items-center gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border bg-canvas/70 text-signal">
          <Icon size={17} aria-hidden />
        </span>
        <div className="min-w-0">
          <h3 className="text-sm font-semibold tracking-tight text-ink">{title}</h3>
          <p className="text-xs text-ink-faint">{subtitle}</p>
        </div>
      </div>

      <p className="tabular mt-4 rounded-lg bg-canvas/80 px-3 py-2 font-mono text-[11px] leading-relaxed text-ink-dim">
        {flow}
      </p>

      <dl className="mt-4 space-y-2.5 text-[13px] leading-relaxed">
        <div className="flex gap-3">
          <dt className="w-24 shrink-0 pt-px text-[10.5px] font-semibold uppercase tracking-[0.08em] text-emerald">Best when</dt>
          <dd className="text-ink-dim">{strengths}</dd>
        </div>
        <div className="flex gap-3">
          <dt className="w-24 shrink-0 pt-px text-[10.5px] font-semibold uppercase tracking-[0.08em] text-coral">Limits</dt>
          <dd className="text-ink-dim">{weaknesses}</dd>
        </div>
      </dl>
    </article>
  );
}

const METRICS = [
  {
    name: "Faithfulness",
    desc: "Whether every claim in the answer is supported by the retrieved context — the core defence against hallucination.",
  },
  {
    name: "Answer Relevancy",
    desc: "Whether the answer actually addresses the question asked, independent of grounding — penalises off-topic or evasive responses.",
  },
  {
    name: "Contextual Precision",
    desc: "Whether the most relevant retrieved chunks are ranked at the top, rewarding well-ordered retrieval. Requires a golden expected answer.",
  },
  {
    name: "Contextual Recall",
    desc: "Whether the retrieved context contains everything the expected answer needs — penalises retrieval that misses necessary information. Also requires the expected answer.",
  },
];

/** Latest completed run, transcribed from backend/eval_results/EVAL_REPORT.md
 * (run 20261130-160255-b5f44808, generated 2026-12-05). The Eval Lab also
 * loads this live from GET /api/eval/summary; this table is the snapshot
 * shipped with the frontend. */
const LATEST_RUN = {
  runId: "20261130-160255-b5f44808",
  corpus: "The Hundred-Page Machine Learning Book",
  collection: "machine-learning (376 chunks)",
  graph: "machine-learning_graph.graphml (2,188 nodes / 1,989 edges)",
  datasetSize: 15,
  rows: [
    { mode: "Traditional RAG", count: 5, failed: 0, faithfulness: "1.000", relevancy: "1.000", precision: "0.923", recall: "0.933", overall: "0.964", latency: "23.0s" },
    { mode: "Hybrid Search", count: 9, failed: 0, faithfulness: "1.000", relevancy: "0.925", precision: "0.830", recall: "0.833", overall: "0.897", latency: "87.7s" },
    { mode: "Corrective RAG", count: 16, failed: 9, faithfulness: "1.000", relevancy: "0.900", precision: "0.381", recall: "0.429", overall: "0.677", latency: "75.5s" },
    { mode: "LightRAG", count: 15, failed: 12, faithfulness: "1.000", relevancy: "0.898", precision: "0.246", recall: "0.333", overall: "0.619", latency: "146.7s" },
    { mode: "Agentic RAG", count: 39, failed: 33, faithfulness: "1.000", relevancy: "0.400", precision: "0.509", recall: "0.467", overall: "0.594", latency: "193.8s" },
  ],
};

const FLOW_STEPS = [
  { title: "Retrieve", body: "Dense vectors, BM25, a knowledge graph, or live web search — depending on the strategy." },
  { title: "Verify (optional)", body: "Corrective and agentic modes grade relevance and groundedness, and can rewrite, retry, or discard a draft." },
  { title: "Synthesise", body: "Groq answers strictly from the retrieved evidence and cites it inline — [Passage N], [Web N], or named graph entities." },
  { title: "Inspect", body: "Every run leaves an execution trace, grader verdicts, source metadata, and the model that answered." },
];

export function AboutView() {
  return (
    <div className="h-full overflow-y-auto p-4 sm:p-6">
      <div className="mx-auto max-w-4xl space-y-10 pb-12">
        <header>
          <h2 className="font-serif text-[26px] font-medium tracking-tight text-ink">About this workbench</h2>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ink-dim">
            A research instrument for comparing five retrieval-augmented generation strategies on the
            same questions, the same pre-indexed corpus, and the same Groq model chain — then scoring
            the results with DeepEval. Everything is read-only: collections and graphs are built
            offline and selected here, never modified.
          </p>
        </header>

        <section aria-labelledby="about-flow">
          <h3 id="about-flow" className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">How a run flows</h3>
          <ol className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {FLOW_STEPS.map((s, i) => (
              <li key={s.title} className="flex gap-3 rounded-xl border border-border bg-panel px-4 py-3.5">
                <span className="tabular pt-px font-mono text-xs text-signal">{String(i + 1).padStart(2, "0")}</span>
                <span>
                  <span className="block text-[13px] font-semibold text-ink">{s.title}</span>
                  <span className="mt-0.5 block text-xs leading-relaxed text-ink-dim">{s.body}</span>
                </span>
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="about-models">
          <h3 id="about-models" className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Model architecture — Groq only</h3>
          <p className="max-w-3xl text-sm leading-relaxed text-ink-dim">
            Live chat and DeepEval judging run exclusively on <span className="font-medium text-ink">Groq</span>,
            called directly through the official Groq Python SDK by a resilient router. Every role —
            synthesis, grading, and judging — tries the same three models in the same order; roles
            differ only in temperature. If a model is rate-limited, quota-exhausted, or fails, it is
            cooled down (briefly for burst 429s, longer for quota exhaustion or hard failures) and the
            next model in the chain answers. Identical prompts are served from a SHA-256-keyed SQLite
            completion cache, keyed per model so a cached answer is never credited to the wrong model.
          </p>
          <ol className="mt-4 divide-y divide-border overflow-hidden rounded-2xl border border-border bg-panel">
            {GROQ_MODELS.map((model, i) => (
              <li key={model} className="flex items-center gap-3 px-4 py-3">
                <span className="tabular w-5 shrink-0 text-center font-mono text-xs text-ink-faint">{i + 1}</span>
                <span className="min-w-0 flex-1 truncate font-mono text-[13px] text-ink" title={model}>{model}</span>
                <span className="shrink-0 text-[11px] text-ink-faint">{i === 0 ? "first choice" : i === 1 ? "on failure / cooldown" : "last resort"}</span>
              </li>
            ))}
          </ol>
          <p className="mt-2.5 text-xs leading-relaxed text-ink-faint">
            The header pill and System Health dialog show live verification and cooldown status for this chain.
          </p>
        </section>

        <section aria-labelledby="about-retrieval">
          <h3 id="about-retrieval" className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Retrieval backends</h3>
          <div className="max-w-3xl space-y-2 text-sm leading-relaxed text-ink-dim">
            <p>
              Four strategies read from a local, read-only <span className="font-medium text-ink">ChromaDB</span> store —
              chunks embedded with <span className="font-mono text-[12.5px] text-ink">all-MiniLM-L6-v2</span> and, where the
              strategy calls for it, reranked by FlashRank's{" "}
              <span className="font-mono text-[12.5px] text-ink">ms-marco-MiniLM-L-12-v2</span> cross-encoder.
              Hybrid search keeps an in-memory BM25Okapi index over the same chunks for exact lexical matching.
            </p>
            <p>
              <span className="font-medium text-ink">LightRAG</span> is the only mode that reads the pre-built{" "}
              <span className="font-medium text-ink">NetworkX knowledge graph</span> (entities and relations extracted
              offline), and <span className="font-medium text-ink">Agentic RAG</span> is the only mode with live web access,
              via Tavily — used when the textbook corpus is not enough.
            </p>
          </div>
        </section>

        <section aria-labelledby="about-strategies">
          <h3 id="about-strategies" className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">The five strategies</h3>
          <div className="space-y-3">
            <ArchCard
              icon={Database}
              title="Traditional RAG"
              subtitle="Pure dense vector search"
              flow="query → dense search (k=5) → synthesis with [Passage X] citations"
              strengths="Direct semantic lookups where the answer paraphrases a single well-matched passage — fast, simple, predictable."
              weaknesses="Misses exact keyword, formula, and acronym matches that dense embeddings capture poorly, and cannot self-correct a weak retrieval."
            />
            <ArchCard
              icon={GitMerge}
              title="Hybrid Search"
              subtitle="Dense + BM25 + RRF + FlashRank"
              flow="dense (k=10) + BM25 (k=10) → reciprocal rank fusion → FlashRank rerank (k=4) → synthesis"
              strengths="BM25 lexical matching complements dense embeddings for exact terms and formulas. RRF merges the two rankings by rank position alone — 1/(60 + rank) per list — so no score calibration is needed, and the cross-encoder then keeps only the strongest passages."
              weaknesses="More moving parts than Traditional RAG, and still no self-correction if the fused context is genuinely insufficient."
            />
            <ArchCard
              icon={RefreshCcw}
              title="Corrective RAG"
              subtitle="Self-reflective relevance & groundedness loop"
              flow="retrieve + rerank → relevance grader → rewrite query? → generate → groundedness grader → pop draft + retry?"
              strengths="Two-stage verification: the relevance grader can trigger an automatic query rewrite (up to 2 retries) before generation, and the groundedness auditor can force regeneration. Rejected drafts are removed from the conversation before each retry, so the model never anchors on its own bad answer."
              weaknesses="More model calls per question than a single-pass mode, so higher latency — and bounded retries mean it can still return an imperfect answer when nothing in the corpus is relevant."
            />
            <ArchCard
              icon={Bot}
              title="Agentic RAG"
              subtitle="ReAct tool use + web search + audit"
              flow="agent reasons → tool call (textbook chunks or Tavily web) → …loop, ≤4 calls… → groundedness audit → retry?"
              strengths="Routes dynamically between local textbook chunks and live web results — ideal for questions that bridge classical theory with current library practice — with a final groundedness audit before answering."
              weaknesses="The least predictable latency (tool budget, web variance, audit retries) and the most exposed to free-tier rate limits over a long session."
            />
            <ArchCard
              icon={Share2}
              title="LightRAG"
              subtitle="Graph traversal over a pre-built knowledge graph"
              flow="dual-level keyword extraction → entity matching → 1–2 hop traversal → synthesis from entities + relations"
              strengths="Low-level entity neighbourhoods and high-level themes work together, which suits multi-hop questions — tracing how attention, residuals, and normalisation interrelate across a Transformer block — that chunk retrieval tends to flatten."
              weaknesses="Bounded by the offline graph build: a concept never extracted as an entity cannot be found, and the graph cannot resolve arbitrary numeric or formula lookups the way BM25 can."
            />
          </div>
        </section>

        <section aria-labelledby="about-evals">
          <h3 id="about-evals" className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">DeepEval evaluation</h3>
          <p className="max-w-3xl text-sm leading-relaxed text-ink-dim">
            The Eval Lab has two paths. The <span className="font-medium text-ink">benchmark runner</span> scores a golden
            dataset in small batches with inter-batch cooldowns, SHA-256 caching of both RAG outputs and metric
            verdicts, and per-case checkpointing — an interrupted run can be resumed without re-scoring completed
            cases. The <span className="font-medium text-ink">live quick-check</span> scores a single question on demand:
            up to two strategies, Faithfulness and Answer Relevancy only. In both paths the judge is the same
            Groq chain above, throttled for free-tier limits.
          </p>
          <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {METRICS.map((m) => (
              <div key={m.name} className="rounded-xl border border-border bg-panel px-4 py-3.5">
                <p className="text-[13px] font-semibold text-ink">{m.name}</p>
                <p className="mt-1 text-xs leading-relaxed text-ink-dim">{m.desc}</p>
              </div>
            ))}
          </div>
        </section>

        <section aria-labelledby="about-latest">
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
            <h3 id="about-latest" className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Latest benchmark run</h3>
            <span className="tabular text-[11px] text-ink-faint">run {LATEST_RUN.runId}</span>
          </div>
          <p className="mb-3 max-w-3xl text-xs leading-relaxed text-ink-dim">
            From <span className="font-mono text-[11px]">eval_results/EVAL_REPORT.md</span> — {LATEST_RUN.corpus},{" "}
            {LATEST_RUN.collection}, graph {LATEST_RUN.graph}, {LATEST_RUN.datasetSize} golden questions,
            judged by the Groq chain. Metrics are averaged over successful cases; the Failed column counts
            cases that errored before producing a score, which is why latency and failure counts matter
            alongside the scores.
          </p>
          <div className="overflow-x-auto rounded-2xl border border-border bg-panel">
            <table className="w-full min-w-[36rem] text-xs">
              <thead>
                <tr className="text-left text-[10.5px] uppercase tracking-[0.06em] text-ink-faint">
                  <th className="px-4 py-2.5 font-medium">Strategy</th>
                  <th className="px-2 py-2.5 text-center font-medium">Overall</th>
                  <th className="px-2 py-2.5 text-center font-medium">Faithfulness</th>
                  <th className="px-2 py-2.5 text-center font-medium">Relevancy</th>
                  <th className="px-2 py-2.5 text-center font-medium">Ctx. precision</th>
                  <th className="px-2 py-2.5 text-center font-medium">Ctx. recall</th>
                  <th className="px-2 py-2.5 text-center font-medium">Failed</th>
                  <th className="px-4 py-2.5 text-right font-medium">Avg latency</th>
                </tr>
              </thead>
              <tbody>
                {LATEST_RUN.rows.map((r) => (
                  <tr key={r.mode} className="border-t border-border">
                    <td className="px-4 py-2 font-medium text-ink">{r.mode}</td>
                    <td className="tabular px-2 py-2 text-center font-semibold text-ink">{r.overall}</td>
                    <td className="tabular px-2 py-2 text-center text-ink-dim">{r.faithfulness}</td>
                    <td className="tabular px-2 py-2 text-center text-ink-dim">{r.relevancy}</td>
                    <td className="tabular px-2 py-2 text-center text-ink-dim">{r.precision}</td>
                    <td className="tabular px-2 py-2 text-center text-ink-dim">{r.recall}</td>
                    <td className={`tabular px-2 py-2 text-center ${r.failed > 0 ? "text-coral" : "text-ink-dim"}`}>{r.failed}/{r.count}</td>
                    <td className="tabular px-4 py-2 text-right text-ink-dim">{r.latency}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2.5 flex items-center gap-1.5 text-xs text-ink-faint">
            Reading: on this run the simplest strategy scored best overall — Traditional RAG led on quality and
            cost, while the agentic and graph modes paid for their flexibility in failures and latency.
            <ArrowRight size={12} aria-hidden className="shrink-0" />
            <span>Reproduce it from the Eval Lab.</span>
          </p>
        </section>

        <section aria-labelledby="about-stack">
          <h3 id="about-stack" className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Technology</h3>
          <dl className="grid grid-cols-1 gap-x-8 gap-y-2.5 text-[13px] sm:grid-cols-2">
            {[
              ["Frontend", "React 19 · TypeScript · Vite · Tailwind CSS 4"],
              ["Backend", "FastAPI (SSE streaming) · Pydantic"],
              ["Orchestration", "LangGraph loops for Corrective & Agentic modes"],
              ["Models", "Groq exclusively — gpt-oss-20b → qwen3.8-27b → gpt-oss-120b"],
              ["Vector store", "ChromaDB (read-only) · all-MiniLM-L6-v2 embeddings"],
              ["Lexical + rerank", "BM25Okapi · FlashRank ms-marco-MiniLM-L-12-v2"],
              ["Knowledge graph", "NetworkX, pre-built offline · LightRAG retrieval"],
              ["Web search", "Tavily (Agentic mode only)"],
              ["Evaluation", "DeepEval — Faithfulness, Answer Relevancy, Contextual Precision/Recall"],
              ["Reliability", "Per-model cooldowns · SHA-256 completion + eval caches · checkpointed runs"],
            ].map(([k, v]) => (
              <div key={k} className="flex gap-3">
                <dt className="w-28 shrink-0 pt-px text-[10.5px] font-semibold uppercase tracking-[0.08em] text-ink-faint">{k}</dt>
                <dd className="leading-relaxed text-ink-dim">{v}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section aria-labelledby="about-limits">
          <h3 id="about-limits" className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-ink-faint">Known limitations</h3>
          <ul className="max-w-3xl list-disc space-y-1.5 pl-5 text-[13px] leading-relaxed text-ink-dim">
            <li>
              The backend completes the full pipeline before streaming, so trace steps arrive together and the
              answer text arrives as a single frame rather than token-by-token; first-token time therefore
              tracks total time. The client already handles true incremental deltas if the backend adds them.
            </li>
            <li>Each question is independent — no conversation history is sent, so follow-ups should restate context.</li>
            <li>
              Corpus and graph are fixed at build time (no upload in this deployment), and free-tier Groq limits
              mean long agentic runs can queue behind model cooldowns.
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
}
