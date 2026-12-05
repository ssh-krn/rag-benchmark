"""
app/evals/eval_cache.py

Disk-backed JSON caches keyed by sha256(question + mode + model + retrieved_contexts)
so re-running an evaluation never wastes free-tier or :cloud quota on cases that
were already generated / scored.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any, Dict, Optional

from app.config import get_settings

_lock = threading.Lock()


def _cache_key(question: str, mode: str, model: str, retrieved_contexts: list[str]) -> str:
    payload = json.dumps(
        {"question": question, "mode": mode, "model": model, "contexts": retrieved_contexts},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JSONDiskCache:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                json.dump({}, f)

    def _read_all(self) -> Dict[str, Any]:
        with open(self.path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}

    def _write_all(self, data: Dict[str, Any]) -> None:
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, self.path)

    def get(self, key: str) -> Optional[Any]:
        with _lock:
            return self._read_all().get(key)

    def set(self, key: str, value: Any) -> None:
        with _lock:
            data = self._read_all()
            data[key] = value
            self._write_all(data)


def get_rag_output_cache() -> JSONDiskCache:
    settings = get_settings()
    return JSONDiskCache(os.path.join(settings.EVAL_CACHE_DIR, "rag_outputs_cache.json"))


def save_raw_output(mode: str, golden_id: str, question: str, chat_response_dict: Dict[str, Any]) -> None:
    """Persists one strategy's raw ChatResponse for one question to
    ./eval_results/raw_outputs/<mode>.json, BEFORE DeepEval metrics run —
    decoupling generation from judging so metrics can be re-run or tweaked
    later without re-executing the RAG pipeline for that case."""
    settings = get_settings()
    path = os.path.join(settings.EVAL_RESULTS_DIR, "raw_outputs", f"{mode}.json")
    cache = JSONDiskCache(path)
    cache.set(golden_id, {"question": question, **chat_response_dict})


def get_metrics_cache() -> JSONDiskCache:
    settings = get_settings()
    return JSONDiskCache(os.path.join(settings.EVAL_CACHE_DIR, "deepeval_metrics_cache.json"))


def make_key(question: str, mode: str, model: str, retrieved_contexts: list[str]) -> str:
    return _cache_key(question, mode, model, retrieved_contexts)


def dedupe_test_cases(goldens: list[dict], target_modes: list[str]) -> list[dict]:
    """Deduplicate identical (question, mode, collection_name) combinations before
    running RAG generation, preserving the first occurrence's metadata.

    Mode selection per golden:
      - No `target_modes` override given -> use the golden's own
        additional_metadata.target_modes (the stratified dataset design).
      - `target_modes` override given AND the golden declares its own modes
        -> INTERSECT the two, so a global --modes filter narrows the
        stratified design rather than overriding it (a golden whose own
        target_modes is ["corrective_rag","agentic_rag"] passed
        --modes traditional_rag hybrid_rag corrective_rag runs ONLY
        corrective_rag for that golden, not all three).
      - `target_modes` override given AND the golden declares no modes of
        its own (e.g. a hand-written dataset with no additional_metadata)
        -> use the override directly, so simple datasets still work.
    """
    seen = set()
    deduped = []
    for golden in goldens:
        own_modes = golden.get("additional_metadata", {}).get("target_modes", [])
        if target_modes:
            modes = [m for m in target_modes if m in own_modes] if own_modes else list(target_modes)
        else:
            modes = own_modes
        for mode in modes:
            key = (golden["input"], mode, golden.get("collection_name", ""))
            if key in seen:
                continue
            seen.add(key)
            deduped.append({**golden, "_mode": mode})
    return deduped
