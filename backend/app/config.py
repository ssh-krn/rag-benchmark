"""
app/config.py
Centralized configuration via pydantic-settings. All values are overridable
through environment variables / a .env file (see .env.example).

RECONSTRUCTED: the chat/eval LLM architecture is now Groq-only, called
directly through the official `groq` Python SDK (see app/core/resilient_llm.py)
rather than through any LangChain chat-model wrapper or any other cloud
provider. Local Ollama is kept ONLY for scripts/offline_build_graph.py's
genuinely-offline knowledge-graph construction — a separate, explicitly
zero-cloud-cost concern unrelated to the live chat/eval architecture.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---- The ONLY LLM provider for live chat + DeepEval judging ----
    GROQ_API_KEY: str = ""
    TAVILY_API_KEY: str = ""

    # The entire model fallback chain, in order. Every role (fast/synthesis/
    # eval_judge) uses this exact chain of 3 models — if the first model's
    # tokens/quota are exhausted (or it fails for any other reason), the
    # router falls through to the next one in this list. Roles only vary
    # temperature/max_tokens, never which models are tried or in what order.
    GROQ_MODEL_CHAIN: List[str] = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

    # ---- Role default sampling params (also folded into the LLM cache key) ----
    FAST_ROLE_TEMPERATURE: float = 0.0
    SYNTHESIS_ROLE_TEMPERATURE: float = 0.2
    EVAL_JUDGE_ROLE_TEMPERATURE: float = 0.0
    FAST_ROLE_MAX_TOKENS: int = 64
    SYNTHESIS_ROLE_MAX_TOKENS: int = 512

    # ---- LLM completion disk cache (SHA-256 keyed, sqlite-backed) ----
    LLM_CACHE_PATH: str = "./.cache/llm_cache.sqlite"
    LLM_CACHE_ENABLED: bool = True

    # ---- Cooldowns ----
    # Transient burst/concurrency 429 throttle (see resilient_llm.classify_429).
    RATE_LIMIT_COOLDOWN_SECONDS: int = 60
    # Session/hourly/weekly quota exhaustion (a 429 that isn't just a brief
    # burst throttle) — skip straight to the next model in the chain and
    # don't retry this one again for a while.
    QUOTA_EXHAUSTED_COOLDOWN_SECONDS: int = 300
    # Hard failures that aren't rate-limit-shaped at all — 404 (deprecated
    # model), 503, timeout, "all connection attempts failed", empty content —
    # get a much longer cooldown so a dead/misconfigured model stops being
    # retried on every single request.
    HARD_FAILURE_COOLDOWN_SECONDS: int = 1800

    # ---- Local Ollama — used ONLY by scripts/offline_build_graph.py for
    # fully-offline LightRAG knowledge-graph construction. Unrelated to the
    # Groq-only chat/eval architecture above; no API key, no cloud routing. ----
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_LOCAL_MODEL: str = "qwen2.5:14b"
    OLLAMA_FAST_LOCAL_MODEL: str = "qwen2.5:3b"

    # ---- Storage paths (pre-populated offline) ----
    CHROMA_DIR: str = "./chroma_db"
    DEFAULT_COLLECTION_NAME: str = "machine-learning"
    GRAPH_DIR: str = "./lightrag_graphs"
    DEFAULT_GRAPH_NAME: str = "machine-learning_graph.graphml"

    # ---- Local embeddings / reranker ----
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL_NAME: str = "ms-marco-MiniLM-L-12-v2"
    RERANKER_CACHE_DIR: str = "./cache"
    LOCAL_FILES_ONLY: bool = True

    # ---- DeepEval rate-limit / caching settings ----
    EVAL_CACHE_DIR: str = "./eval_cache"
    EVAL_RUNS_DIR: str = "./eval_runs"
    EVAL_BATCH_SIZE: int = 3
    EVAL_BATCH_SLEEP_SECONDS: float = 15.0
    LLM_MAX_RETRIES: int = 3
    LLM_TIMEOUT_SECONDS: float = 45.0

    # ---- CORS ----
    CORS_ORIGINS: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    # ---- RAG tuning knobs ----
    TRADITIONAL_RAG_K: int = 5
    HYBRID_DENSE_K: int = 10
    HYBRID_BM25_K: int = 10
    HYBRID_RERANK_K: int = 4
    CORRECTIVE_MAX_RETRIES: int = 2
    AGENTIC_MAX_TOOL_CALLS: int = 4
    AGENTIC_CHUNK_TRUNCATE_CHARS: int = 1200
    AGENTIC_WEB_MAX_RESULTS: int = 2
    LIGHTRAG_HOPS: int = 2
    LIGHTRAG_MAX_NODES: int = 8
    LIGHTRAG_MAX_EDGES: int = 12

    # ---- Offline DeepEval runner: export + throttling ----
    EVAL_RESULTS_DIR: str = "./eval_results"
    EVAL_JUDGE_MAX_CONCURRENT: int = 2
    EVAL_JUDGE_THROTTLE_SECONDS: float = 1.5
    # Tighter prompt budgets used ONLY by the eval runner (never by live
    # /api/chat or /api/chat/stream requests) — see the `prompt_top_k` /
    # `prompt_char_limit` optional params threaded through app/graphs/*.py.
    EVAL_PROMPT_TOP_K: int = 3
    EVAL_PROMPT_CHUNK_CHAR_LIMIT: int = 1200

    # ---- Live browser evaluation endpoint guardrails (/api/eval/*) ----
    LIVE_EVAL_MAX_STRATEGIES: int = 2
    LIVE_EVAL_METRICS: List[str] = ["faithfulness", "answer_relevancy"]

    @field_validator("CORS_ORIGINS", "GROQ_MODEL_CHAIN", "LIVE_EVAL_METRICS", mode="before")
    @classmethod
    def _parse_json_list(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return [item.strip() for item in v.split(",") if item.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
