# RAG Research Workbench — Frontend

React 19 + TypeScript + Vite + Tailwind CSS v4 frontend for the multi-strategy
RAG & DeepEval benchmarking platform. Connects to an existing FastAPI backend —
**no backend/server code lives here**, and there is no upload/delete UI anywhere
(collections and graphs are read-only selectors sourced from `GET /api/collections`).

The deployment is **Groq-only**: live chat and DeepEval judging use exactly one
model chain, in this order (mirrored in `src/types/rag.ts` as `GROQ_MODELS`):

1. `openai/gpt-oss-20b`
2. `qwen/qwen3.8-27b`
3. `openai/gpt-oss-120b`

No other provider is referenced or displayed anywhere in the UI. The header pill
and System Health dialog report live verification/cooldown state for this chain.

## Setup

```bash
cd frontend
npm install
cp .env.example .env   # set VITE_API_BASE_URL if your backend isn't on :8000
npm run dev
```

```bash
npm run build      # tsc -b && vite build
npm run typecheck  # tsc -b
npm run lint       # oxlint (config: .oxlintrc.json)
```

## Structure

```
src/
├── types/rag.ts        # Wire types (REST + SSE), GROQ_MODELS chain, eval summary/live types
├── lib/api.ts          # Typed REST client (health, collections, chat, evals, summary, live)
├── lib/sse.ts          # Chunk-safe fetch+ReadableStream SSE parser
├── hooks/useRagStream.ts        # Streaming chat state, TTFT/latency, traces, fallback
├── hooks/useSystemHealth.ts     # /health + /collections polling (silent refresh)
├── hooks/useEvalRunner.ts       # DeepEval run trigger/resume + 3s polling
└── components/         # HeaderBar, HealthModal, ChatPanel, SourceInspector,
                        # LightRagGraphView, CompareView, EvalDashboard,
                        # LiveEvalPanel, ExecutionTraceBar, LatencyWaterfall, AboutView
```

Views: **Workbench** (chat + source inspector), **Compare** (two strategies,
one prompt), **Eval Lab** (batch DeepEval runs, resume, live quick-check, and
the latest completed benchmark from `GET /api/eval/summary`), **About**
(architecture, Groq chain, and the latest `EVAL_REPORT.md` results).

## API contract this frontend expects

Reconciled against the actual FastAPI backend (`app/api/routes.py`,
`app/schemas/chat.py`, `app/schemas/evals.py`):

- `GET /api/health`, `GET /api/collections` — matched field-for-field. The
  health payload's legacy inert provider keys are ignored; only `groq` renders.
- `POST /api/chat` — `{ query, mode, collection_name?, graph_name? }` → `ChatResponse`.
  Also the synchronous fallback if the SSE stream fails or ends without a `final` frame.
- `POST /api/chat/stream` — five named frames: `trace`, `context`, `token`, `final`, `error`.
  The backend currently completes the pipeline before emitting, so the answer arrives
  as a single `token` frame; the client handles both replace-style full answers and
  true incremental deltas. Latency/TTFT/retry counts are derived client-side
  (retry nodes matched against the backend's real node names: `query_rewriter`,
  `pop_rejected_draft`, `pop_and_retry`); grader verdicts are parsed from
  `relevance_grader` / `groundedness_grader` / `groundedness_audit` trace steps.
- `POST /api/evals/run`, `GET /api/evals/runs/{run_id}` — batch benchmark trigger/status;
  the dashboard polls every 3s while pending/running. The live `CheckpointReport`
  carries no per-case `results` today, so the drilldown table renders only if a
  future backend revision adds that optional field (the type is already wired).
- `GET /api/eval/summary` — latest completed benchmark, pre-computed by the backend
  into `eval_results/frontend_eval_summary.json` (the data behind `EVAL_REPORT.md`).
  404 until the first run completes; the Eval Lab renders it when present.
- `POST /api/eval/live` — single-question quick-check, capped server-side at two
  strategies, scored with Faithfulness + Answer Relevancy.

If SSE event names or field names change on the backend, update `src/types/rag.ts`
and `VALID_EVENTS` in `src/lib/sse.ts` — they are the single source of truth for
the wire contract.
