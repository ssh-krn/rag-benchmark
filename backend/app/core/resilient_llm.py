"""
app/core/resilient_llm.py

RECONSTRUCTED: Groq-only LLM architecture, called directly through the
official `groq` Python SDK (no langchain-groq, no Gemini, no Mistral, no
Ollama:cloud). Exactly three models are ever used, in this fixed order —
if one's tokens/quota are exhausted (or it fails for any other reason), the
router falls through to the next:

    1. openai/gpt-oss-20b
    2. qwen/qwen3.8-27b
    3. openai/gpt-oss-120b

(see Settings.GROQ_MODEL_CHAIN in app/config.py)

Three roles still exist — "fast" (alias "grader"), "synthesis" (alias
"reasoning"), "eval_judge" — but they now only vary temperature/max_tokens;
every role tries the exact same 3 models in the exact same order.

Why this still works with LangGraph's ToolNode and the corrective/agentic
graphs' `isinstance(msg, AIMessage)` checks: `_GroqSDKModel.invoke/ainvoke`
call the raw `groq` SDK directly, then hand-construct a genuine
`langchain_core.messages.AIMessage` from the raw response (content +
parsed tool_calls). AIMessage is a `langchain-core` primitive, not something
owned by the (now-removed) langchain-groq package, so every LangGraph node
that inspects `.content`, `.tool_calls`, or does `isinstance(x, AIMessage)`
keeps working exactly as before, completely unaware the HTTP transport
underneath changed.

Responsibilities:
  * Classify failures into four buckets, each with its own cooldown:
      - quota-exhausted 429 (session/hourly/weekly limit)  -> long cooldown
        (QUOTA_EXHAUSTED_COOLDOWN_SECONDS), skip straight to next model.
      - transient 429 (burst/concurrency throttle)          -> in-process
        retry with exponential backoff + jitter, no cooldown.
      - empty content (reasoning-token exhaustion)          -> short cooldown
        (RATE_LIMIT_COOLDOWN_SECONDS), next model.
      - anything else (404/deprecated model, timeout, 503,
        "all connection attempts failed", ...)              -> long cooldown
        (HARD_FAILURE_COOLDOWN_SECONDS), next model.
  * SHA-256 disk cache (sqlite-backed): every candidate attempt is preceded
    by a cache lookup keyed on sha256(role:model:system_prompt:user_prompt:
    temperature). Cache hits return in ~0ms, logged as "0ms, 0 tokens".
    Disabled automatically for tool-bound (bind_tools) calls.
  * Expose `get_chat_model(role)` for LangGraph nodes needing a plain chat
    model with automatic failover baked in via `ResilientChatRouter`.
  * Expose `ResilientDeepEvalJudge`, a `DeepEvalBaseLLM` implementation
    supporting DeepEval's schema-aware `generate`/`a_generate`, via a manual
    JSON-extraction fallback (the raw Groq SDK adapter deliberately does not
    implement `.with_structured_output()`, so this path is always used).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger("resilient_llm")

# ---------------------------------------------------------------------------
# Role aliasing — "reasoning"/"grader" are the original role names used
# throughout app/graphs/*.py; they keep working unchanged. Roles now only
# control temperature/max_tokens — every role uses the same Groq model chain.
# ---------------------------------------------------------------------------

_ROLE_ALIASES = {"reasoning": "synthesis", "grader": "fast"}


def _normalize_role(role: str) -> str:
    return _ROLE_ALIASES.get(role, role)


def _role_sampling_params(role: str) -> Tuple[float, Optional[int]]:
    """(temperature, max_tokens) defaults for a role — also folded into the
    LLM cache key, so changing these invalidates old cache entries safely."""
    settings = get_settings()
    role = _normalize_role(role)
    if role == "fast":
        return settings.FAST_ROLE_TEMPERATURE, settings.FAST_ROLE_MAX_TOKENS
    if role == "synthesis":
        return settings.SYNTHESIS_ROLE_TEMPERATURE, settings.SYNTHESIS_ROLE_MAX_TOKENS
    if role == "eval_judge":
        return settings.EVAL_JUDGE_ROLE_TEMPERATURE, None  # judge needs full-length JSON, no cap
    return settings.SYNTHESIS_ROLE_TEMPERATURE, None


# ---------------------------------------------------------------------------
# 429 / failure classification
# ---------------------------------------------------------------------------

QUOTA_EXHAUSTION_PATTERNS = [
    r"session usage limit", r"hourly usage limit", r"weekly usage limit",
    r"quota exceeded", r"insufficient_quota", r"upgrade for higher limits",
    r"billing", r"exceeded your current quota", r"daily limit",
]
_QUOTA_RE = re.compile("|".join(QUOTA_EXHAUSTION_PATTERNS), re.IGNORECASE)


def classify_429(error_message: str) -> str:
    """Return 'quota_exhausted' or 'transient_throttle' for a 429-style error."""
    if _QUOTA_RE.search(error_message or ""):
        return "quota_exhausted"
    return "transient_throttle"


def is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc)
    status_code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return status_code == 429 or "429" in msg or "rate limit" in msg.lower() or "too many requests" in msg.lower()


class EmptyContentError(RuntimeError):
    """Raised when a model returns a successful-but-empty response (common
    with reasoning models like gpt-oss-* when max_tokens is too low and the
    whole budget is consumed by hidden reasoning tokens)."""


def assert_non_empty_content(result: Any) -> None:
    content = getattr(result, "content", None)
    tool_calls = getattr(result, "tool_calls", None)

    # Empty text is valid when the model is requesting a tool call.
    if tool_calls:
        return

    if content is None:
        raise EmptyContentError("Model response has no `.content` attribute")

    if isinstance(content, str) and content.strip() == "":
        raise EmptyContentError("Model returned empty content with no tool calls")

    if isinstance(content, list) and len(content) == 0:
        raise EmptyContentError("Model returned an empty content list with no tool calls")


# ---------------------------------------------------------------------------
# SHA-256 disk cache for LLM completions (sqlite-backed, zero extra deps)
# ---------------------------------------------------------------------------


def _canonicalize_messages(messages: Any) -> Tuple[str, str]:
    """Best-effort extraction of (system_prompt, user_prompt) text from
    whatever shape `messages` is — a plain string, a list of
    {"role":..., "content":...} dicts, or LangChain BaseMessage objects.
    Used ONLY to build a stable cache key; never sent to a model."""
    if isinstance(messages, str):
        return "", messages

    system_parts: List[str] = []
    user_parts: List[str] = []
    try:
        for m in messages:
            if isinstance(m, dict):
                role = m.get("role", "user")
                content = str(m.get("content", ""))
            else:
                role = getattr(m, "type", "user")  # BaseMessage.type: "system"|"human"|"ai"|"tool"
                content = str(getattr(m, "content", ""))
            if role == "system":
                system_parts.append(content)
            elif role in ("user", "human"):
                user_parts.append(content)
            else:
                user_parts.append(f"[{role}] {content}")
    except TypeError:
        return "", str(messages)

    return "\n".join(system_parts), "\n".join(user_parts)


def _cache_key(role: str, model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    raw = f"{role}:{model}:{system_prompt}:{user_prompt}:{temperature}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class _CachedResponse:
    """Mimics the subset of AIMessage every call site reads
    (`getattr(response, "content", str(response))`), for a cache hit."""
    content: str


class LLMCompletionCache:
    """SHA-256-keyed, sqlite-backed cache of LLM completions. One row per
    (role, model, system_prompt, user_prompt, temperature) combination —
    deliberately per-model so a cache hit never silently credits a different
    model's past answer to one that's actually being invoked now."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache ("
            "key TEXT PRIMARY KEY, content TEXT NOT NULL, provider TEXT, model TEXT, created_at TEXT)"
        )
        self._conn.commit()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT content FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, content: str, provider: str, model: str) -> None:
        if not content:
            return  # never cache an empty response
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, content, provider, model, created_at) VALUES (?,?,?,?,?)",
                (key, content, provider, model, datetime.now(timezone.utc).isoformat()),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]


_cache_instance: Optional[LLMCompletionCache] = None
_cache_lock = threading.Lock()


def get_llm_cache() -> Optional[LLMCompletionCache]:
    global _cache_instance
    settings = get_settings()
    if not settings.LLM_CACHE_ENABLED:
        return None
    if _cache_instance is None:
        with _cache_lock:
            if _cache_instance is None:
                _cache_instance = LLMCompletionCache(settings.LLM_CACHE_PATH)
    return _cache_instance


def disable_cache_globally() -> None:
    """Used by the `--no-cache` CLI flag on the offline eval runner."""
    get_settings().LLM_CACHE_ENABLED = False
    logger.info("LLM completion cache disabled for this process (--no-cache).")


# ---------------------------------------------------------------------------
# Circuit breaker / cooldown bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class ModelCooldown:
    provider: str
    model: str
    cooldown_until: float = 0.0
    reason: str = ""

    def active(self) -> bool:
        return time.time() < self.cooldown_until


class CooldownRegistry:
    def __init__(self) -> None:
        self._cooldowns: Dict[Tuple[str, str], ModelCooldown] = {}

    def trip(self, provider: str, model: str, seconds: float, reason: str) -> None:
        key = (provider, model)
        self._cooldowns[key] = ModelCooldown(provider, model, time.time() + seconds, reason)
        logger.warning("Cooldown tripped for %s/%s (%ss): %s", provider, model, seconds, reason)

    def is_blocked(self, provider: str, model: str) -> bool:
        cd = self._cooldowns.get((provider, model))
        return bool(cd and cd.active())

    def snapshot(self) -> List[Dict[str, Any]]:
        return [
            {
                "provider": cd.provider,
                "model": cd.model,
                "seconds_remaining": max(0, int(cd.cooldown_until - time.time())),
                "reason": cd.reason,
            }
            for cd in self._cooldowns.values()
            if cd.active()
        ]


COOLDOWNS = CooldownRegistry()


# ---------------------------------------------------------------------------
# Groq-SDK-direct model adapter
#
# Exposes .invoke()/.ainvoke()/.bind_tools() — the exact surface the rest of
# this file (and LangGraph's ToolNode) expects from a chat model — backed
# entirely by the official `groq` package (AsyncGroq/Groq), with zero
# LangChain chat-model wrapper involved in the actual HTTP call.
# ---------------------------------------------------------------------------


def _convert_messages_for_groq(messages: Any) -> List[Dict[str, Any]]:
    """Converts a plain string, a list of {"role","content"} dicts, or a list
    of LangChain BaseMessage objects (including AIMessage with tool_calls and
    ToolMessage tool results, as used by the agentic_rag/corrective_rag
    LangGraph state) into the OpenAI-compatible message list the Groq chat
    completions API expects."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]

    out: List[Dict[str, Any]] = []
    for m in messages:
        if isinstance(m, dict):
            out.append({"role": m.get("role", "user"), "content": m.get("content", "")})
            continue

        msg_type = getattr(m, "type", None)
        content = getattr(m, "content", "") or ""

        if msg_type == "system":
            out.append({"role": "system", "content": content})
        elif msg_type in ("human", "user"):
            out.append({"role": "user", "content": content})
        elif msg_type == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": getattr(m, "tool_call_id", "") or "",
                "content": content,
            })
        elif msg_type == "ai":
            entry: Dict[str, Any] = {"role": "assistant", "content": content}
            tool_calls = getattr(m, "tool_calls", None) or []
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("args", {})),
                        },
                    }
                    for i, tc in enumerate(tool_calls)
                ]
            out.append(entry)
        else:
            out.append({"role": "user", "content": str(content)})
    return out


def _parse_groq_tool_calls(message: Any) -> List[Dict[str, Any]]:
    """Converts a Groq SDK response message's `.tool_calls` into the dict
    shape `langchain_core.messages.AIMessage.tool_calls` expects:
    [{"name": ..., "args": {...}, "id": ...}]."""
    raw_tool_calls = getattr(message, "tool_calls", None) or []
    parsed = []
    for tc in raw_tool_calls:
        try:
            args = json.loads(tc.function.arguments) if tc.function.arguments else {}
        except (json.JSONDecodeError, AttributeError):
            args = {}
        parsed.append({"name": tc.function.name, "args": args, "id": tc.id})
    return parsed


class _GroqSDKModel:
    """Thin, directly-testable adapter around the official `groq` SDK. Every
    call site in this codebase that expects a LangChain-chat-model-shaped
    object (`.invoke`, `.ainvoke`, `.bind_tools`) gets one, without any
    LangChain chat-model wrapper actually making the HTTP call."""

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float,
        max_tokens: Optional[int],
        timeout: float,
        tools: Optional[List[dict]] = None,
        _sync_client: Optional[Any] = None,
        _async_client: Optional[Any] = None,
    ):
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.tools = tools
        # Test-only injection points — production code never sets these,
        # letting real Groq/AsyncGroq clients be constructed lazily below.
        self._sync_client = _sync_client
        self._async_client = _async_client

    def bind_tools(self, lc_tools: List[Any]) -> "_GroqSDKModel":
        from langchain_core.utils.function_calling import convert_to_openai_tool

        return _GroqSDKModel(
            self.model, self.api_key, self.temperature, self.max_tokens, self.timeout,
            tools=[convert_to_openai_tool(t) for t in lc_tools],
            _sync_client=self._sync_client, _async_client=self._async_client,
        )

    def with_structured_output(self, schema: Type[BaseModel]):
        # Deliberately unsupported: ResilientDeepEvalJudge's except
        # NotImplementedError branch exists specifically for this, falling
        # through to its manual JSON-extraction path (_extract_json_block),
        # which works reliably with all three Groq models in the chain.
        raise NotImplementedError("Raw Groq SDK adapter does not implement structured output")

    def _get_sync_client(self):
        if self._sync_client is not None:
            return self._sync_client
        from groq import Groq
        return Groq(api_key=self.api_key, timeout=self.timeout)

    def _get_async_client(self):
        if self._async_client is not None:
            return self._async_client
        from groq import AsyncGroq
        return AsyncGroq(api_key=self.api_key, timeout=self.timeout)

    def _call_kwargs(self, oa_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": oa_messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_tokens
        if self.tools:
            kwargs["tools"] = self.tools
            kwargs["tool_choice"] = "auto"
        return kwargs

    def invoke(self, messages: Any, **_: Any) -> AIMessage:
        client = self._get_sync_client()
        oa_messages = _convert_messages_for_groq(messages)
        response = client.chat.completions.create(**self._call_kwargs(oa_messages))
        choice = response.choices[0]
        choice_message = choice.message

        return AIMessage(
            content=choice_message.content or "",
            tool_calls=_parse_groq_tool_calls(choice_message),
            response_metadata={"finish_reason": choice.finish_reason},
        )

    async def ainvoke(self, messages: Any, **_: Any) -> AIMessage:
        client = self._get_async_client()
        oa_messages = _convert_messages_for_groq(messages)

        response = await client.chat.completions.create(
            **self._call_kwargs(oa_messages)
        )

        choice = response.choices[0]
        choice_message = choice.message
        usage = response.usage

        logger.warning(
            "GROQ RESPONSE DIAGNOSTIC | model=%s | max_tokens=%s | "
            "finish_reason=%s | completion_tokens=%s | reasoning_tokens=%s | "
            "content_length=%s | tool_calls=%s",
            self.model,
            self.max_tokens,
            choice.finish_reason,
            usage.completion_tokens if usage else None,
            getattr(
                getattr(usage, "completion_tokens_details", None),
                "reasoning_tokens",
                None,
            ) if usage else None,
            len(choice_message.content or ""),
            len(choice_message.tool_calls or []),
        )

        return AIMessage(
            content=choice_message.content or "",
            tool_calls=_parse_groq_tool_calls(choice_message),
            response_metadata={"finish_reason": choice.finish_reason},
        )

@dataclass
class ModelCandidate:
    provider: str  # always "groq" in this architecture
    model_name: str
    factory: Callable[[], Any]


def build_candidate_chain(role: str = "reasoning") -> List[ModelCandidate]:
    """The ONE Groq chain, used identically by every role — only temperature/
    max_tokens differ by role (see _role_sampling_params)."""
    settings = get_settings()
    if not settings.GROQ_API_KEY:
        return []
    temperature, max_tokens = _role_sampling_params(role)
    return [
        ModelCandidate(
            provider="groq",
            model_name=m,
            factory=lambda m=m: _GroqSDKModel(
                model=m, api_key=settings.GROQ_API_KEY, temperature=temperature,
                max_tokens=max_tokens, timeout=settings.LLM_TIMEOUT_SECONDS,
            ),
        )
        for m in settings.GROQ_MODEL_CHAIN
    ]


def _build_ollama_local_candidates(models: List[str], base_url: Optional[str] = None,
                                    temperature: float = 0.0, max_tokens: Optional[int] = None) -> List[ModelCandidate]:
    """Genuinely local Ollama models — used ONLY by
    scripts/offline_build_graph.py, entirely separate from the Groq-only
    chat/eval architecture above. Requires `ollama pull <model>`."""
    from langchain_ollama import ChatOllama

    settings = get_settings()
    url = base_url or settings.OLLAMA_BASE_URL
    candidates = []
    for m in models:
        candidates.append(
            ModelCandidate(
                provider="ollama_local",
                model_name=m,
                factory=lambda m=m: ChatOllama(
                    model=m, base_url=url, timeout=settings.LLM_TIMEOUT_SECONDS,
                    temperature=temperature, num_predict=max_tokens,
                ),
            )
        )
    return candidates


def build_local_ollama_router(
    models: Optional[List[str]] = None,
    base_url: Optional[str] = None,
    role: str = "reasoning",
) -> "ResilientChatRouter":
    """Router restricted to local Ollama model(s) ONLY — for
    scripts/offline_build_graph.py's fully-offline knowledge-graph building.
    Completely separate from (and never mixed with) the Groq-only chain."""
    settings = get_settings()
    temperature, max_tokens = _role_sampling_params(role)
    model_list = models or [settings.OLLAMA_LOCAL_MODEL]
    candidates = _build_ollama_local_candidates(model_list, base_url=base_url, temperature=temperature, max_tokens=max_tokens)
    return ResilientChatRouter(role=role, candidates=candidates)


# ---------------------------------------------------------------------------
# ResilientChatRouter — provider-agnostic failover loop (works for the
# Groq-SDK adapter above, or for the local-Ollama-only candidates used by
# the offline graph builder; it only ever needs `.factory()` to return
# something with `.invoke`/`.ainvoke`, and optionally `.bind_tools`).
# ---------------------------------------------------------------------------


class AllProvidersExhaustedError(RuntimeError):
    pass


class ResilientChatRouter:
    def __init__(
        self,
        role: str = "reasoning",
        candidates: Optional[List[ModelCandidate]] = None,
        cache_disabled: bool = False,
    ):
        self.role = role
        self.candidates = candidates if candidates is not None else build_candidate_chain(role)
        self.settings = get_settings()
        self.temperature, self.max_tokens = _role_sampling_params(role)
        self.cache_disabled = cache_disabled
        self.last_provider: Optional[str] = None
        self.last_model: Optional[str] = None
        self.last_cache_hit: bool = False

    def _available_candidates(self) -> List[ModelCandidate]:
        return [c for c in self.candidates if not COOLDOWNS.is_blocked(c.provider, c.model_name)]

    def _backoff_sleep(self, attempt: int) -> float:
        base = min(2 ** attempt, 20)
        return base + random.uniform(0, 1.5)

    def _cache(self) -> Optional[LLMCompletionCache]:
        return None if self.cache_disabled else get_llm_cache()

    def invoke(self, messages: Any, **kwargs) -> Any:
        return asyncio.get_event_loop().run_until_complete(self.ainvoke(messages, **kwargs)) \
            if not asyncio.get_event_loop().is_running() else self._sync_invoke(messages, **kwargs)

    def _sync_invoke(self, messages: Any, **kwargs) -> Any:
        system_prompt, user_prompt = _canonicalize_messages(messages)
        cache = self._cache()
        last_exc: Optional[Exception] = None

        for candidate in self._available_candidates():
            cache_key = (
                _cache_key(self.role, candidate.model_name, system_prompt, user_prompt, self.temperature)
                if cache else None
            )
            if cache is not None and cache_key is not None:
                cached = cache.get(cache_key)
                if cached is not None:
                    logger.info("LLM cache HIT role=%s provider=%s model=%s — 0ms, 0 tokens",
                                self.role, candidate.provider, candidate.model_name)
                    self.last_provider, self.last_model, self.last_cache_hit = candidate.provider, candidate.model_name, True
                    return _CachedResponse(content=cached)

            llm = candidate.factory()
            for attempt in range(self.settings.LLM_MAX_RETRIES):
                try:
                    result = llm.invoke(messages, **kwargs)
                    assert_non_empty_content(result)
                    self.last_provider, self.last_model, self.last_cache_hit = candidate.provider, candidate.model_name, False
                    if cache is not None and cache_key is not None:
                        cache.set(cache_key, getattr(result, "content", str(result)), candidate.provider, candidate.model_name)
                    return result
                except EmptyContentError as exc:
                    last_exc = exc
                    logger.warning("Empty content from %s/%s: %s", candidate.provider, candidate.model_name, exc)
                    COOLDOWNS.trip(candidate.provider, candidate.model_name, self.settings.RATE_LIMIT_COOLDOWN_SECONDS, "empty content")
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if is_rate_limit_error(exc):
                        kind = classify_429(str(exc))
                        if kind == "quota_exhausted":
                            COOLDOWNS.trip(candidate.provider, candidate.model_name,
                                            self.settings.QUOTA_EXHAUSTED_COOLDOWN_SECONDS, str(exc)[:300])
                            break
                        time.sleep(self._backoff_sleep(attempt))
                        continue
                    else:
                        logger.warning("Non-rate-limit error on %s/%s: %s", candidate.provider, candidate.model_name, exc)
                        COOLDOWNS.trip(candidate.provider, candidate.model_name, self.settings.HARD_FAILURE_COOLDOWN_SECONDS, str(exc)[:300])
                        break
        if last_exc is None:
            raise AllProvidersExhaustedError(
                f"No providers available for role={self.role}. "
                "All configured models are currently in cooldown."
            )

        raise AllProvidersExhaustedError(
            f"All providers exhausted for role={self.role}: {last_exc}"
        )

    async def ainvoke(self, messages: Any, **kwargs) -> Any:
        system_prompt, user_prompt = _canonicalize_messages(messages)
        cache = self._cache()
        last_exc: Optional[Exception] = None

        for candidate in self._available_candidates():
            cache_key = (
                _cache_key(self.role, candidate.model_name, system_prompt, user_prompt, self.temperature)
                if cache else None
            )
            if cache is not None and cache_key is not None:
                cached = cache.get(cache_key)
                if cached is not None:
                    logger.info("LLM cache HIT role=%s provider=%s model=%s — 0ms, 0 tokens",
                                self.role, candidate.provider, candidate.model_name)
                    self.last_provider, self.last_model, self.last_cache_hit = candidate.provider, candidate.model_name, True
                    return _CachedResponse(content=cached)

            llm = candidate.factory()
            for attempt in range(self.settings.LLM_MAX_RETRIES):
                try:
                    result = await llm.ainvoke(messages, **kwargs)
                    assert_non_empty_content(result)
                    self.last_provider, self.last_model, self.last_cache_hit = candidate.provider, candidate.model_name, False
                    if cache is not None and cache_key is not None:
                        cache.set(cache_key, getattr(result, "content", str(result)), candidate.provider, candidate.model_name)
                    return result
                except EmptyContentError as exc:
                    last_exc = exc
                    logger.warning("Empty content from %s/%s: %s", candidate.provider, candidate.model_name, exc)
                    COOLDOWNS.trip(candidate.provider, candidate.model_name, self.settings.RATE_LIMIT_COOLDOWN_SECONDS, "empty content")
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if is_rate_limit_error(exc):
                        kind = classify_429(str(exc))
                        if kind == "quota_exhausted":
                            COOLDOWNS.trip(candidate.provider, candidate.model_name,
                                            self.settings.QUOTA_EXHAUSTED_COOLDOWN_SECONDS, str(exc)[:300])
                            break
                        await asyncio.sleep(self._backoff_sleep(attempt))
                        continue
                    else:
                        logger.warning("Non-rate-limit error on %s/%s: %s", candidate.provider, candidate.model_name, exc)
                        COOLDOWNS.trip(candidate.provider, candidate.model_name, self.settings.HARD_FAILURE_COOLDOWN_SECONDS, str(exc)[:300])
                        break
        raise AllProvidersExhaustedError(f"All providers exhausted for role={self.role}: {last_exc}")

    def bind_tools(self, tools: List[Any]):
        """Returns a thin proxy whose .invoke/.ainvoke route through failover
        while delegating tool-binding to each underlying candidate lazily.
        Caching is disabled here deliberately — a tool-bound response's
        `.tool_calls` would be lost if we only cached `.content` text."""
        return _ToolBoundRouter(self, tools)


class _ToolBoundRouter:
    def __init__(self, router: ResilientChatRouter, tools: List[Any]):
        self._router = router
        self._tools = tools

    def _bound_candidates(self) -> List[ModelCandidate]:
        bound = []
        for c in self._router.candidates:
            def factory(c=c):
                return c.factory().bind_tools(self._tools)
            bound.append(ModelCandidate(c.provider, c.model_name, factory))
        return bound

    def invoke(self, messages: Any, **kwargs) -> Any:
        router = ResilientChatRouter(self._router.role, self._bound_candidates(), cache_disabled=True)
        result = router._sync_invoke(messages, **kwargs)
        self._router.last_provider, self._router.last_model = router.last_provider, router.last_model
        return result

    async def ainvoke(self, messages: Any, **kwargs) -> Any:
        router = ResilientChatRouter(self._router.role, self._bound_candidates(), cache_disabled=True)
        result = await router.ainvoke(messages, **kwargs)
        self._router.last_provider, self._router.last_model = router.last_provider, router.last_model
        return result


def get_chat_model(role: str = "reasoning") -> ResilientChatRouter:
    """Factory used by LangGraph nodes. role in {"reasoning"/"synthesis",
    "grader"/"fast", "eval_judge"} — "reasoning" and "grader" are the
    original role names and keep working exactly as before. Every role now
    uses the same 3-model Groq chain; only temperature/max_tokens differ."""
    return ResilientChatRouter(role=role)


# ---------------------------------------------------------------------------
# ResilientDeepEvalJudge
# ---------------------------------------------------------------------------

try:
    from deepeval.models.base_model import DeepEvalBaseLLM
except ImportError:  # pragma: no cover - allows import without deepeval installed
    class DeepEvalBaseLLM:  # type: ignore
        def __init__(self, model=None):
            self.model = model

        def load_model(self):
            return self.model

        def get_model_name(self):
            return "resilient-judge"


def _extract_json_block(text: str) -> str:
    """Best-effort extraction of a JSON object from free-form model text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text

def _judge_failure_cooldown_seconds(
    exc: Exception,
    settings: Any,
) -> Optional[int]:
    """Choose cooldown based on the actual judge failure type."""
    if is_rate_limit_error(exc):
        if classify_429(str(exc)) == "quota_exhausted":
            return settings.QUOTA_EXHAUSTED_COOLDOWN_SECONDS
        return settings.RATE_LIMIT_COOLDOWN_SECONDS

    # Invalid, truncated, or schema-incompatible JSON is not proof
    # that the provider itself is unavailable.
    if isinstance(exc, ValueError):
        return None

    if isinstance(exc, EmptyContentError):
        return settings.RATE_LIMIT_COOLDOWN_SECONDS

    return settings.HARD_FAILURE_COOLDOWN_SECONDS


class ResilientDeepEvalJudge(DeepEvalBaseLLM):
    """
    A DeepEval-compatible judge model that fails over across the same 3-model
    Groq chain as everything else, and supports DeepEval's schema-aware
    `generate(prompt, schema)` / `a_generate(prompt, schema)` signatures via
    manual JSON extraction (the Groq SDK adapter never implements
    `.with_structured_output()`, so this path is always used), with the same
    SHA-256 disk cache applied to structured (schema) results.
    """

    def __init__(self, role: str = "eval_judge"):
        self.router = ResilientChatRouter(role=role)
        super().__init__(model=self.router)

    def load_model(self):
        return self.router

    def get_model_name(self) -> str:
        return f"ResilientDeepEvalJudge({self.router.last_provider or 'unrouted'}/{self.router.last_model or 'unrouted'})"

    def _structured_sync(self, prompt: str, schema: Optional[Type[BaseModel]]):
        if schema is None:
            response = self.router._sync_invoke(prompt)
            return getattr(response, "content", str(response))

        cache = self.router._cache()
        schema_tag = f"schema:{schema.__name__}"
        last_exc = None

        for candidate in self.router._available_candidates():
            cache_key = _cache_key(self.router.role, candidate.model_name, schema_tag, prompt, self.router.temperature) if cache else None
            if cache is not None and cache_key is not None:
                cached = cache.get(cache_key)
                if cached is not None:
                    try:
                        parsed = schema(**json.loads(cached))
                        logger.info("LLM cache HIT (judge) role=%s provider=%s model=%s schema=%s — 0ms, 0 tokens",
                                    self.router.role, candidate.provider, candidate.model_name, schema.__name__)
                        self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                        return parsed
                    except Exception:  # noqa: BLE001
                        pass  # stale/corrupt cache entry — fall through to a real call

            llm = candidate.factory()
            try:
                structured_llm = llm.with_structured_output(schema)
                result = structured_llm.invoke(prompt)
                self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                if cache is not None and cache_key is not None:
                    cache.set(cache_key, result.model_dump_json(), candidate.provider, candidate.model_name)
                return result
            except NotImplementedError:
                pass  # expected — the Groq SDK adapter always raises this; fall through below
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if is_rate_limit_error(exc) and classify_429(str(exc)) == "quota_exhausted":
                    COOLDOWNS.trip(candidate.provider, candidate.model_name,
                                    get_settings().QUOTA_EXHAUSTED_COOLDOWN_SECONDS, str(exc)[:300])
                    continue
            # Manual JSON extraction fallback (always used in this architecture)
            try:
                raw = llm.invoke(prompt)
                text = getattr(raw, "content", str(raw))
                finish_reason = (
                    getattr(raw, "response_metadata", {}) or {}
                ).get("finish_reason")

                if finish_reason == "length":
                    raise ValueError(
                        "Judge response was truncated by the provider output limit"
                    )
                if not text or not text.strip():
                    raise EmptyContentError("empty judge fallback content")
                parsed = json.loads(_extract_json_block(text))
                self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                result = schema(**parsed)
                if cache is not None and cache_key is not None:
                    cache.set(cache_key, result.model_dump_json(), candidate.provider, candidate.model_name)
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                settings = get_settings()
                cooldown = _judge_failure_cooldown_seconds(exc, settings)

                if cooldown is not None:
                    COOLDOWNS.trip(
                        candidate.provider,
                        candidate.model_name,
                        cooldown,
                        str(exc)[:300],
                    )

                logger.warning(
                    "Judge structured-output attempt failed; moving to next model: "
                    "%s/%s: %s",
                    candidate.provider,
                    candidate.model_name,
                    exc,
                )
                continue
        raise AllProvidersExhaustedError(f"Judge generation failed on all providers: {last_exc}")

    async def _structured_async(self, prompt: str, schema: Optional[Type[BaseModel]]):
        if schema is None:
            response = await self.router.ainvoke(prompt)
            return getattr(response, "content", str(response))

        cache = self.router._cache()
        schema_tag = f"schema:{schema.__name__}"
        last_exc = None

        for candidate in self.router._available_candidates():
            cache_key = _cache_key(self.router.role, candidate.model_name, schema_tag, prompt, self.router.temperature) if cache else None
            if cache is not None and cache_key is not None:
                cached = cache.get(cache_key)
                if cached is not None:
                    try:
                        parsed = schema(**json.loads(cached))
                        logger.info("LLM cache HIT (judge) role=%s provider=%s model=%s schema=%s — 0ms, 0 tokens",
                                    self.router.role, candidate.provider, candidate.model_name, schema.__name__)
                        self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                        return parsed
                    except Exception:  # noqa: BLE001
                        pass

            llm = candidate.factory()
            try:
                structured_llm = llm.with_structured_output(schema)
                result = await structured_llm.ainvoke(prompt)
                self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                if cache is not None and cache_key is not None:
                    cache.set(cache_key, result.model_dump_json(), candidate.provider, candidate.model_name)
                return result
            except NotImplementedError:
                pass
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if is_rate_limit_error(exc) and classify_429(str(exc)) == "quota_exhausted":
                    COOLDOWNS.trip(candidate.provider, candidate.model_name,
                                    get_settings().QUOTA_EXHAUSTED_COOLDOWN_SECONDS, str(exc)[:300])
                    continue
            try:
                raw = await llm.ainvoke(prompt)
                text = getattr(raw, "content", str(raw))
                if not text or not text.strip():
                    raise EmptyContentError("empty judge fallback content")
                parsed = json.loads(_extract_json_block(text))
                self.router.last_provider, self.router.last_model = candidate.provider, candidate.model_name
                result = schema(**parsed)
                if cache is not None and cache_key is not None:
                    cache.set(cache_key, result.model_dump_json(), candidate.provider, candidate.model_name)
                return result
            except Exception as exc2:  # noqa: BLE001
                last_exc = exc2
                settings = get_settings()
                cooldown = _judge_failure_cooldown_seconds(exc2, settings)

                if cooldown is not None:
                    COOLDOWNS.trip(
                        candidate.provider,
                        candidate.model_name,
                        cooldown,
                        str(exc2)[:200],
                    )

                logger.warning(
                    "Judge response failed; moving to next model: %s/%s: %s",
                    candidate.provider,
                    candidate.model_name,
                    exc2,
                )
                continue
        raise AllProvidersExhaustedError(f"Judge generation failed on all providers: {last_exc}")

    # -- DeepEvalBaseLLM required interface --
    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        return self._structured_sync(prompt, schema)

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        return await self._structured_async(prompt, schema)
