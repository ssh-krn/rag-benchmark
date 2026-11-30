"""
app/core/model_validator.py

Pre-flight verification run at startup (and callable from /api/health) that
checks Groq's API to confirm all 3 models in GROQ_MODEL_CHAIN actually exist
and are currently accessible, before any inference/grading/judging is
attempted.

RECONSTRUCTED: this architecture is Groq-only. `gemini` and `ollama_cloud`
are kept as explicit, always-inert entries in VerificationReport/to_dict()
rather than removed — GET /api/health's response shape stays byte-for-byte
unchanged (groq / gemini / ollama_cloud / active_judge_chain keys always
present), so the already-built frontend's HealthModal (which renders a
ProviderTable for each of the three) needs zero changes. They simply always
report reachable=False with a clear "not part of this architecture" message.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger("model_validator")

_NOT_USED_MESSAGE = "Not used — this deployment's architecture is Groq-only (see app/core/resilient_llm.py)."


@dataclass
class ProviderReport:
    provider: str
    reachable: bool
    verified_models: List[str] = field(default_factory=list)
    rejected_models: Dict[str, str] = field(default_factory=dict)  # model -> reason
    error: Optional[str] = None


@dataclass
class VerificationReport:
    groq: ProviderReport
    gemini: ProviderReport
    ollama_cloud: ProviderReport
    active_judge_chain: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "groq": self.groq.__dict__,
            "gemini": self.gemini.__dict__,
            "ollama_cloud": self.ollama_cloud.__dict__,
            "active_judge_chain": self.active_judge_chain,
        }


async def _check_groq() -> ProviderReport:
    settings = get_settings()
    candidates = settings.GROQ_MODEL_CHAIN
    if not settings.GROQ_API_KEY:
        return ProviderReport("groq", reachable=False, error="GROQ_API_KEY not set")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
            )
        if resp.status_code != 200:
            return ProviderReport("groq", reachable=False, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        available_ids = {m["id"] for m in resp.json().get("data", [])}
        verified, rejected = [], {}
        for m in candidates:
            if m in available_ids:
                verified.append(m)
            else:
                rejected[m] = "not present in /models listing (deprecated or unauthenticated)"
        return ProviderReport("groq", reachable=True, verified_models=verified, rejected_models=rejected)
    except Exception as exc:  # noqa: BLE001
        return ProviderReport("groq", reachable=False, error=str(exc))


def _inert_report(provider: str) -> ProviderReport:
    return ProviderReport(provider, reachable=False, error=_NOT_USED_MESSAGE)


async def run_preflight_verification() -> VerificationReport:
    groq = await _check_groq()
    gemini = _inert_report("gemini")
    ollama_cloud = _inert_report("ollama_cloud")

    # Preserves GROQ_MODEL_CHAIN's exact order — if the first model's tokens
    # are exhausted, the router (app/core/resilient_llm.py) falls through to
    # the next verified model in this same order.
    chain: List[Dict[str, str]] = [{"provider": "groq", "model": m} for m in groq.verified_models]

    report = VerificationReport(groq=groq, gemini=gemini, ollama_cloud=ollama_cloud, active_judge_chain=chain)
    if not chain:
        logger.error(
            "Pre-flight verification found NO usable Groq models from GROQ_MODEL_CHAIN=%s. "
            "Check GROQ_API_KEY.", get_settings().GROQ_MODEL_CHAIN,
        )
    else:
        logger.info("Pre-flight verification succeeded. active_judge_chain=%s", chain)
    return report


_cached_report: Optional[VerificationReport] = None


async def get_cached_or_refresh_report(force_refresh: bool = False) -> VerificationReport:
    global _cached_report
    if _cached_report is None or force_refresh:
        _cached_report = await run_preflight_verification()
    return _cached_report
