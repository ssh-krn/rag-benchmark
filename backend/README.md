# Advanced Multi-Strategy RAG Platform — Backend

Python + FastAPI backend only (no frontend code). Implements 5 selectable RAG
modes plus a rate-limit-resilient DeepEval evaluation suite, per the spec.

## Setup

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in GROQ_API_KEY / TAVILY_API_KEY
```

**Architecture note:** this backend is Groq-only. Every live chat call, every
grader/router call, and every DeepEval judge call goes through exactly one
provider — Groq — called directly via the official `groq` Python SDK (not
through LangChain's `ChatGroq` wrapper). The complete model fallback chain is:

```
openai/gpt-oss-20b  ->  qwen/qwen3.8-27b  ->  openai/gpt-oss-120b
```

in that fixed order (`GROQ_MODEL_CHAIN` in `.env`) — if the first model's
tokens/quota are exhausted (or it fails for any other reason), the router
falls through to the next one. Every role (`fast`/`synthesis`/`eval_judge`)
tries the same 3 models in the same order; roles only vary temperature and
max_tokens. See `app/core/resilient_llm.py`.

Pre-populate `./chroma_db` (ChromaDB) and `./lightrag_graphs/*.graphml` yourself
offline — this backend never ingests data via its API. Two standalone CLI
scripts handle this (neither is imported by `app/`, so they don't violate the
no-ingestion-endpoint constraint):

```bash
# 1. Chunk PDFs/txt/md and load them into ChromaDB. Reuses the backend's own
#    embedding singleton (app/core/embeddings.py) so ingestion-time and
#    query-time vectors are produced by the exact same model/config.
python scripts/offline_ingest_chroma.py --input ./docs/machine-learning \
    --collection machine-learning
# add --dry-run to preview chunking first, --reset to rebuild from scratch

# 2. Build a LightRAG knowledge graph from an existing ChromaDB collection
#    (run this after step 1). By default this uses a LOCAL Ollama model only
#    (zero Groq quota spent) — pull one first:
ollama pull qwen2.5:14b
python scripts/offline_build_graph.py --collection machine-learning \
    --output ./lightrag_graphs/machine-learning_graph.graphml
# --ollama-model / --ollama-base-url override the model/host; pass
# --allow-cloud-fallback to use the same Groq 3-model chain as live chat
# instead (costs real Groq quota across potentially hundreds of chunks).
# The script fails fast with an actionable message if Ollama isn't running
# or the model hasn't been pulled, rather than silently cascading through
# every candidate in a fallback chain.
```

Local Ollama here is a deliberately separate, zero-cloud-cost concern from
the Groq-only chat/eval architecture — no API key, no cloud routing, used
only for this one offline graph-building step.

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

On startup, a pre-flight check hits Groq's `/models` to confirm all 3 models
in `GROQ_MODEL_CHAIN` are actually accessible, building the verified
`active_judge_chain`. See `GET /api/health` for the live report and any active
cooldowns. (The response still includes `gemini`/`ollama_cloud` keys,
permanently reported as "not used" placeholders — this keeps the existing
frontend's HealthModal working unchanged, since it renders a card for each
of the three.)

## Key endpoints

- `GET /api/health` — provider/model verification report, ChromaDB + graph status, cooldowns
- `GET /api/collections` — pre-populated Chroma collections + LightRAG graphs
- `POST /api/chat` / `POST /api/chat/stream` — run any of the 5 RAG modes (unchanged wire contract)
- `POST /api/evals/run` / `GET /api/evals/runs/{run_id}` — DeepEval benchmark, resumable (unchanged wire contract)
- `POST /api/eval/live` — **new**: hardened single-question, ≤2-strategy live evaluation for the
  DeepEval Lab's quick-check button. Scored with reference-free Faithfulness + Answer Relevancy only
  (2 judge calls per strategy), serialized behind a process-wide `asyncio.Semaphore(1)`, and degrades
  gracefully (`"warning"` field, not a crash) if every judge provider is rate-limited or times out.
- `GET /api/eval/summary` — **new**: serves `./eval_results/frontend_eval_summary.json` if present
  (404 with a helpful message otherwise), so the frontend can fetch the pre-computed golden benchmark
  without re-running it.

## Groq-only architecture (reconstructed)

Everything below is internal — no FastAPI route path, request schema, response schema
(`ChatResponse`/`SourceMetadata`/`ExecutionStep`), or SSE frame name changed. The frontend
needs zero changes.

**Direct Groq SDK, no LangChain chat-model wrapper** (`app/core/resilient_llm.py`) — the
`_GroqSDKModel` adapter calls `groq.Groq`/`groq.AsyncGroq` directly and hand-constructs a
genuine `langchain_core.messages.AIMessage` from the raw response (content + parsed
`tool_calls`). This is what keeps `agentic_rag.py`'s `ToolNode`-based tool execution and
`corrective_rag.py`'s `isinstance(msg, AIMessage)` draft-rejection logic working completely
unchanged — both are `langchain-core` primitives, not something owned by the now-removed
`langchain-groq` package.

**One model chain, three roles** — `fast` (alias `grader`), `synthesis` (alias `reasoning`),
`eval_judge` all try the exact same `GROQ_MODEL_CHAIN` in the exact same order; roles only vary
temperature/max_tokens (short & deterministic for `fast`/`eval_judge`, longer & slightly warmer
for `synthesis`). `"reasoning"`/`"grader"` are kept as exact aliases so every call site in
`app/graphs/*.py` works unchanged.

**Failure classification & cooldowns** — four buckets, each handled differently:
- quota-exhausted 429 (session/hourly/weekly limit) → long cooldown, skip to next candidate.
- transient 429 (burst/concurrency throttle) → in-process retry with backoff, no cooldown.
- **empty content** (reasoning-token exhaustion) → short cooldown, next candidate.
- **any other hard failure** (404/deprecated model, timeout, 503, "all connection attempts failed")
  → long cooldown (`HARD_FAILURE_COOLDOWN_SECONDS`, default 30 min), next model in the chain. This
  is the fix for a dead/unstable model being silently retried on every single subsequent call
  instead of being avoided for a while — originally found against a crashed local Ollama model,
  the same classification now applies uniformly to any Groq model in the chain too.

**SHA-256 disk cache** (sqlite, `./.cache/llm_cache.sqlite`) — every candidate attempt is preceded
by a cache lookup keyed on `sha256(role:model:system_prompt:user_prompt:temperature)`, so an identical
call against the same candidate model never pays for a real completion twice, including across
process restarts. Cache hits log `0ms, 0 tokens`. Automatically disabled for `bind_tools()`-bound
calls (agentic_rag), where caching raw text would silently discard structured `tool_calls`.

**Internal prompt-budgeting** (`app/graphs/_prompt_budget.py`) — `prompt_top_k`/`prompt_char_limit`
optional parameters threaded through every `run_*_rag()` function, defaulting to `None` (= existing
live-UI behavior, unchanged). Only `app/evals/runner.py` passes tighter values
(`EVAL_PROMPT_TOP_K=3`, `EVAL_PROMPT_CHUNK_CHAR_LIMIT=1200`). LightRAG's compact subgraph
serialization (deduped edges, capped to `LIGHTRAG_MAX_NODES=8`/`LIGHTRAG_MAX_EDGES=12`, compact
`A --[REL]--> B: desc` triples) applies unconditionally to prompt assembly only — the full,
uncapped `subgraph_nodes`/`subgraph_edges` are always what `ChatResponse` returns, untouched.

**Offline DeepEval runner** (`scripts/offline_run_eval.py`, wrapping `app/evals/runner.py`):
```bash
python scripts/offline_run_eval.py                      # cache-enabled, all 5 modes, eval_dataset_mini.json
python scripts/offline_run_eval.py --no-cache            # fresh run, bypasses both eval caches AND the LLM cache
python scripts/offline_run_eval.py --resume-run-id <id>  # resume an interrupted run
python scripts/offline_run_eval.py --modes traditional_rag hybrid_rag
```
Writes `./eval_runs/<run_id>/results.jsonl` (resumable checkpoint), `./eval_results/raw_outputs/<mode>.json`
(raw `ChatResponse` per question, saved **before** DeepEval scoring — decouples generation from judging,
so metrics can be re-tuned without re-running the RAG pipeline), `./eval_results/frontend_eval_summary.json`,
and `./eval_results/EVAL_REPORT.md`. Judge calls are throttled with `EVAL_JUDGE_MAX_CONCURRENT=2` +
`EVAL_JUDGE_THROTTLE_SECONDS=1.5` between calls, independent of the RAG-generation batch concurrency.

`data/eval_dataset_mini.json` is a stratified 15-question set grounded in *The Hundred-Page Machine
Learning Book*: 5 single-hop factual, 4 keyword/formula-exact, 3 out-of-scope/ambiguous, 3 multi-hop
conceptual.

## Notes on scope

- No `/ingest` or upload endpoints exist by design — bring your own pre-built
  ChromaDB store and `.graphml` graph.
- `lightrag` is the only mode touching the NetworkX graph; all others
  (`traditional_rag`, `hybrid_rag`, `corrective_rag`, `agentic_rag`) read only
  from ChromaDB (+ Tavily, `agentic_rag` only).
- `app/core/resilient_llm.py` is the single place that classifies failures and drives
  Groq-chain failover for both inference and DeepEval judging.

## Important: `langgraph` is pinned `<0.3.0` — don't bump it casually

While reconstructing this backend, installing an unpinned `langgraph` (which
resolves to 1.x today) broke `agentic_rag.py`'s tool execution with
`ValueError: Missing required config key 'N/A' for 'tools'.` — LangGraph 1.x
changed `ToolNode`'s invocation contract in a way that's incompatible with
the standalone `ToolNode([...]).ainvoke({"messages": [...]})` call pattern
used in `node_tools`. This is pre-existing (unrelated to the Groq rewrite)
and was only caught because of the test suite below. Confirmed by direct
testing: `langgraph==0.2.76` works, `langgraph==1.2.24` does not, for this
exact usage. If you ever want to upgrade past `0.3.0`, `node_tools` will need
rewriting to match the new `ToolNode` contract first.
