# RAG Research Workbench

A multi-strategy Retrieval-Augmented Generation (RAG) research platform: ask the
same question through **five different retrieval strategies**, inspect exactly
what each one retrieved and how it reasoned, compare answers side-by-side, and
benchmark all of them with **DeepEval**.

Live chat and evaluation run **exclusively on Groq** through a single resilient
model chain — no other LLM provider is involved anywhere in the live path.

```
openai/gpt-oss-20b  →  qwen/qwen3.8-27b  →  openai/gpt-oss-120b
```

---

## Highlights

- **Five strategies, one corpus, one model chain** — every answer is
  comparable, because only the retrieval strategy changes.
- **Full transparency per answer** — execution trace, grader verdicts, retrieved
  passages with scores/ranks, latency, retries, and the exact model that answered.
- **Rate-limit resilient by design** — per-model cooldowns and automatic
  fallback down the Groq chain, SHA-256 completion caching, and batched,
  checkpointed, resumable evaluations.
- **Read-only at runtime** — collections and knowledge graphs are built offline
  and only *selected* in the UI. There are deliberately no upload/ingest/delete
  endpoints.

## The five strategies

| Mode (API value) | How it works | Data source |
|---|---|---|
| **Traditional RAG** (`traditional_rag`) | Pure dense vector search (k=5) → grounded synthesis with `[Passage X]` citations | ChromaDB |
| **Hybrid Search** (`hybrid_rag`) | Dense (k=10) + BM25 (k=10) → Reciprocal Rank Fusion → FlashRank rerank (k=4) → synthesis | ChromaDB |
| **Corrective RAG** (`corrective_rag`) | Retrieve + rerank → relevance grader (query rewrite loop, ≤2 retries) → generate → groundedness grader (rejected drafts are popped and regenerated) | ChromaDB |
| **Agentic RAG** (`agentic_rag`) | ReAct agent choosing between textbook search and live web search (≤4 tool calls), then a groundedness audit with corrective retries | ChromaDB + Tavily web |
| **LightRAG** (`lightrag`) | Dual-level keyword extraction → entity matching → 1–2 hop traversal of a pre-built knowledge graph → synthesis from entities + relationships | NetworkX graph |

Embeddings: `all-MiniLM-L6-v2` · Reranker: FlashRank `ms-marco-MiniLM-L-12-v2` ·
Default corpus in this repo: *The Hundred-Page Machine Learning Book*
(376 chunks; graph: 2,188 nodes / 1,989 edges).

## Architecture

```
┌──────────────────────────── Frontend (React 19 · Vite :5173) ────────────────────────────┐
│  Workbench (chat + source inspector) · Compare · Eval Lab · About                        │
│  SSE client (trace / context / token / final / error) · health polling · eval polling    │
└──────────────────────────────┬───────────────────────────────────────────────────────────┘
                               │  REST + SSE (VITE_API_BASE_URL, default :8000)
┌──────────────────────────────▼──────────── Backend (FastAPI :8000) ──────────────────────┐
│  app/api/routes.py        health · collections · chat · chat/stream · evals              │
│  app/graphs/              traditional · hybrid · corrective · agentic · lightrag         │
│  app/core/resilient_llm.py  Groq SDK router: 3-model failover, cooldowns, SHA-256 cache  │
│  app/core/vector_store.py   read-only ChromaDB + in-memory BM25                          │
│  app/core/graph_store.py    read-only NetworkX .graphml graphs                           │
│  app/evals/               DeepEval runner: batching, caching, checkpoints, report export │
└───┬───────────────┬──────────────────┬────────────────────┬──────────────────────────────┘
    │               │                  │                    │
  Groq API      ChromaDB           Tavily web          DeepEval judge
 (only LLM)   (pre-indexed)     (agentic only)     (same Groq chain)
```

### Groq-only model routing

All roles — synthesis/reasoning, graders, and the DeepEval judge — walk the
**same fixed chain** (`openai/gpt-oss-20b → qwen/qwen3.8-27b → openai/gpt-oss-120b`);
roles differ only in temperature. Calls go directly through the official `groq`
Python SDK (no LangChain chat-model wrapper). Failures are classified and acted
on per model:

| Failure | Behaviour |
|---|---|
| Burst 429 (transient throttle) | Short cooldown (60 s), then next model |
| Quota-exhausted 429 | Longer cooldown (300 s), skip to next model |
| Hard failure (404, 503, timeout, empty content) | Long cooldown (1800 s) so a dead model stops being retried |
| Success | Cached in SQLite keyed by `sha256(role:model:prompts:temperature)` |

At startup the backend pre-flight-verifies all three models against Groq's
`/models` endpoint; live status is exposed at `GET /api/health` and in the UI's
System Health dialog.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite 6, Tailwind CSS 4, Framer Motion, Recharts, React Markdown + KaTeX |
| Backend | Python, FastAPI, Pydantic v2, sse-starlette, Uvicorn |
| Orchestration | LangGraph (Corrective/Agentic loops), LangChain core tools |
| Retrieval | ChromaDB, BM25Okapi (`rank-bm25`), sentence-transformers, FlashRank |
| Knowledge graph | NetworkX (`.graphml`), LightRAG-style dual-level retrieval |
| Web search | Tavily (Agentic mode only) |
| Evaluation | DeepEval (Faithfulness, Answer Relevancy, Contextual Precision/Recall) |
| LLM | Groq exclusively (see chain above) |

> **Note:** `langgraph` is pinned `<0.3.0` in `backend/requirements.txt` —
> LangGraph 1.x changed `ToolNode`'s invocation contract and breaks the
> agentic mode. See the comment in that file before upgrading.

## Repository structure

```
rag-app/
├── README.md                  ← you are here
├── frontend/                  ← React + Vite app (see frontend/README.md)
│   ├── src/
│   │   ├── components/        HeaderBar, ChatPanel, SourceInspector, CompareView,
│   │   │                      EvalDashboard, LiveEvalPanel, HealthModal, AboutView, …
│   │   ├── hooks/             useRagStream, useSystemHealth, useEvalRunner
│   │   ├── lib/               api.ts (REST client), sse.ts (SSE parser)
│   │   └── types/rag.ts       wire types + GROQ_MODELS chain
│   └── index.html · vite.config.ts · package.json
└── backend/                   ← FastAPI app (see backend/README.md)
    ├── app/
    │   ├── api/routes.py      all HTTP + SSE endpoints
    │   ├── graphs/            the five strategy implementations (+ prompt budgeting)
    │   ├── core/              resilient_llm, vector_store, graph_store, embeddings, model_validator
    │   ├── evals/             DeepEval runner, checkpointing, caches, summary export
    │   ├── tools/             ChromaDB search + Tavily web search tools
    │   ├── schemas/           Pydantic request/response contracts
    │   └── config.py          all settings (env-driven)
    ├── scripts/               offline_ingest_chroma.py · offline_build_graph.py · offline_run_eval.py
    ├── data/                  golden eval datasets
    ├── chroma_db/             pre-built vector store (this repo's corpus)
    ├── lightrag_graphs/       pre-built .graphml knowledge graph
    └── eval_results/          EVAL_REPORT.md + frontend_eval_summary.json + raw outputs
```

## Quick start

**Prerequisites:** Python 3.11+, Node.js 18+, a [Groq API key](https://console.groq.com),
and (optionally, for Agentic mode's web search) a [Tavily API key](https://tavily.com).
This repo ships a pre-indexed corpus and graph, so both services run as-is.

### 1 · Backend (:8000)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # fill in GROQ_API_KEY (and TAVILY_API_KEY for Agentic mode)
uvicorn app.main:app --reload --port 8000
```

On startup you'll see the pre-flight Groq verification. Swagger UI: <http://localhost:8000/docs>.

### 2 · Frontend (:5173)

```bash
cd frontend
npm install
cp .env.example .env        # VITE_API_BASE_URL=http://localhost:8000 (default as-is)
npm run dev
```

Open <http://localhost:5173>. The header pill shows live Groq health (click it
for model-by-model status, ChromaDB, and graph info).

## Configuration

Backend settings live in `backend/.env` (see `backend/.env.example` for the full
annotated list). The essentials:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | **Required.** The only LLM provider key |
| `TAVILY_API_KEY` | Enables live web search in Agentic mode (empty = textbook-only) |
| `GROQ_MODEL_CHAIN` | Fallback order (fixed: `gpt-oss-20b → qwen3.8-27b → gpt-oss-120b`) |
| `CHROMA_DIR` / `GRAPH_DIR` | Where pre-built stores live (`./chroma_db`, `./lightrag_graphs`) |
| `EMBEDDING_MODEL_NAME` / `RERANKER_MODEL_NAME` | Local models (CPU-safe, `LOCAL_FILES_ONLY=true`) |
| `LLM_CACHE_ENABLED` | SQLite completion cache on/off |
| `*_COOLDOWN_SECONDS` | Rate-limit cooldown tiers (60 / 300 / 1800) |
| `EVAL_BATCH_SIZE`, `EVAL_BATCH_SLEEP_SECONDS` | Benchmark throttling for free-tier limits |
| `CORS_ORIGINS` | Allowed frontend origins |

Frontend: only `VITE_API_BASE_URL` (backend origin, default `http://localhost:8000`).

## Building your own corpus (offline)

The API never ingests — data is prepared once with the standalone scripts in
`backend/scripts/` (neither is imported by the app):

```bash
cd backend && source .venv/bin/activate

# 1. Chunk documents (PDF/txt/md) into ChromaDB
python scripts/offline_ingest_chroma.py --input ./docs/my-corpus --collection my-corpus
#    --dry-run previews chunking · --reset rebuilds from scratch

# 2. Build the LightRAG knowledge graph from that collection
#    (default: fully offline local model — zero Groq quota)
ollama pull qwen2.5:14b
python scripts/offline_build_graph.py --collection my-corpus \
    --output ./lightrag_graphs/my-corpus_graph.graphml
#    --allow-cloud-fallback instead builds with the Groq chain (spends quota)
```

Then point `DEFAULT_COLLECTION_NAME` / `DEFAULT_GRAPH_NAME` in `.env` at the new
artifacts — or just pick them in the UI selectors.

## Evaluation

Two ways to measure the strategies with DeepEval (judge = the same Groq chain):

**From the UI** — open the **Eval Lab** tab: run a full golden-dataset benchmark
(batched, cached, resumable), or use the **live quick-check** to score a single
question (≤2 strategies, Faithfulness + Answer Relevancy) on the spot. The
latest completed benchmark is loaded automatically from `GET /api/eval/summary`.

**Offline / CLI:**

```bash
cd backend && source .venv/bin/activate
python scripts/offline_run_eval.py                                   # all modes, cached
python scripts/offline_run_eval.py --no-cache                        # fresh generations + scores
python scripts/offline_run_eval.py --modes traditional_rag hybrid_rag
python scripts/offline_run_eval.py --resume-run-id <run_id>          # resume a crashed run
```

Outputs per run: `eval_runs/<run_id>/results.jsonl` (checkpoint),
`eval_results/raw_outputs/<mode>.json` (saved *before* scoring, so metrics can
be re-tuned without re-running RAG), `eval_results/frontend_eval_summary.json`,
and `eval_results/EVAL_REPORT.md`.

### Latest benchmark (from `backend/eval_results/EVAL_REPORT.md`)

Run `20261130-160255-b5f44808` · 15 golden questions · corpus `machine-learning`
(376 chunks, graph 2,188 nodes / 1,989 edges):

| Strategy | Overall | Faithfulness | Relevancy | Failed | Avg latency |
|---|---:|---:|---:|---:|---:|
| Traditional RAG | **0.964** | 1.000 | 1.000 | 0/5 | 23.0 s |
| Hybrid Search | 0.897 | 1.000 | 0.925 | 0/9 | 87.7 s |
| Corrective RAG | 0.677 | 1.000 | 0.900 | 9/16 | 75.5 s |
| LightRAG | 0.619 | 1.000 | 0.898 | 12/15 | 146.7 s |
| Agentic RAG | 0.594 | 1.000 | 0.400 | 33/39 | 193.8 s |

(Full metrics incl. contextual precision/recall: [`backend/eval_results/EVAL_REPORT.md`](backend/eval_results/EVAL_REPORT.md).)

## Frontend views

| View | What it does |
|---|---|
| **Workbench** | Chat against any strategy; streaming trace, grader verdicts, citation chips that focus the source in the inspector; copy/export answers; Cmd/Ctrl+K clears, Cmd/Ctrl+I toggles the inspector |
| **Compare** | Run one prompt through two strategies simultaneously (same corpus/model) |
| **Eval Lab** | Benchmark runs + resume, live quick-check, metric charts/matrix, latest-report summary |
| **About** | Architecture, Groq chain, strategy rundowns, metrics glossary, latest results |

## API reference

| Endpoint | Description |
|---|---|
| `GET /api/health` | Groq verification per model, active cooldowns, ChromaDB + graph status |
| `GET /api/collections` | Available collections (with chunk counts) and graphs (nodes/edges) |
| `POST /api/chat` | Run one strategy: `{ query, mode, collection_name?, graph_name? }` → answer + sources + trace |
| `POST /api/chat/stream` | Same, as SSE frames: `trace` · `context` · `token` · `final` · `error` |
| `POST /api/evals/run` | Start/resume a DeepEval benchmark run (background task) |
| `GET /api/evals/runs/{run_id}` | Run status + per-mode metric averages (poll ~3 s) |
| `POST /api/eval/live` | Single-question live check: ≤2 modes, Faithfulness + Relevancy, serialized |
| `GET /api/eval/summary` | Latest pre-computed benchmark (`eval_results/…`); 404 until the first run completes |

Modes: `traditional_rag` · `hybrid_rag` · `corrective_rag` · `agentic_rag` · `lightrag`.

## Development

```bash
# Frontend — typecheck, lint, production build
cd frontend && npm run typecheck && npm run lint && npm run build

# Backend — run, then hit the health endpoint
cd backend && uvicorn app.main:app --reload --port 8000
curl http://localhost:8000/api/health
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Header pill: “No Groq models verified” / backend log warning at startup | `GROQ_API_KEY` missing or invalid in `backend/.env` — the chain needs a working Groq key |
| Frontend stuck on “Backend unreachable” | Backend not running, or `VITE_API_BASE_URL` wrong; check CORS origins include your frontend origin |
| Collection shows 0 chunks / answers find nothing | That store is empty — ingest into it (see *Building your own corpus*) or select the populated collection |
| Answers very slow or in cooldown | Free-tier Groq limits: check System Health for cooling-down models; shorter modes (Traditional/Hybrid) and the caches help |
| Agentic mode never uses the web | `TAVILY_API_KEY` unset — it falls back to textbook-only results |
| `ToolNode` / `Missing required config key … for 'tools'` errors | `langgraph` got upgraded past 0.3 — reinstall from `requirements.txt` (pinned intentionally) |

## Notes & limitations

- **Read-only runtime:** no ingestion, upload, or deletion endpoints exist by design.
- **Streaming granularity:** the backend completes the pipeline before emitting,
  so trace frames arrive in a burst and the answer arrives as a single `token`
  frame (client already handles true incremental deltas). Latency/TTFT figures
  in the UI are derived client-side from wall-clock time.
- **Stateless chat:** each question is independent — no conversation history is
  sent, so follow-ups should restate context.
- **Free-tier friendly:** expect higher latency under cooldowns and during
  evaluations; batching + caching keep benchmark runs within quota.
- **Deep dive docs:** [`backend/README.md`](backend/README.md) (architecture,
  offline scripts, eval internals) · [`frontend/README.md`](frontend/README.md)
  (UI structure, wire contract, known frontend↔backend gaps).
