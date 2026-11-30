"""
app/evals/eval_cache.py

Persistent, disk-backed caches for evaluation runs.

Public API expected by app.evals.runner:
    dedupe_test_cases(goldens, target_modes)
    get_rag_output_cache() -> cache with .get(key) and .set(key, value)
    get_metrics_cache() -> cache with .get(key) and .set(key, value)
    make_key(question, mode, model, retrieved_contexts)
    save_raw_output(mode, golden_id, question, payload)

The two caches are deliberately separate:
- RAG output cache: generated answer and retrieval metadata.
- Metrics cache: DeepEval metric results.

Set EVAL_CACHE_DIR to change the default storage directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "eval_cache"
_CACHE_DIR = Path(os.getenv("EVAL_CACHE_DIR", str(_DEFAULT_CACHE_DIR))).expanduser()

# One lock per cache instance protects the shared SQLite connection from
# concurrent asyncio tasks running in the same process.
class SQLiteJSONCache:
    """Small synchronous JSON cache backed by SQLite.

    Values are JSON-serialized, so callers should store JSON-compatible
    dictionaries/lists/scalars (as the benchmark runner does).
    """

    def __init__(self, database_path: Path, namespace: str) -> None:
        self.database_path = Path(database_path)
        self.namespace = namespace
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(self.database_path),
            timeout=30,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS cache_entries (
                namespace TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (namespace, cache_key)
            )
            """
        )
        self._connection.commit()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT value_json FROM cache_entries "
                "WHERE namespace = ? AND cache_key = ?",
                (self.namespace, str(key)),
            ).fetchone()

        if row is None:
            return None

        try:
            return json.loads(row[0])
        except (TypeError, json.JSONDecodeError):
            logger.warning(
                "Ignoring invalid JSON cache entry: namespace=%s key=%s",
                self.namespace,
                key,
            )
            return None

    def set(self, key: str, value: Any) -> None:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO cache_entries (namespace, cache_key, value_json, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(namespace, cache_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (self.namespace, str(key), serialized),
            )
            self._connection.commit()

    def delete(self, key: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM cache_entries WHERE namespace = ? AND cache_key = ?",
                (self.namespace, str(key)),
            )
            self._connection.commit()
            return cursor.rowcount > 0

    def clear(self) -> None:
        with self._lock:
            self._connection.execute(
                "DELETE FROM cache_entries WHERE namespace = ?",
                (self.namespace,),
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()


_rag_output_cache: Optional[SQLiteJSONCache] = None
_metrics_cache: Optional[SQLiteJSONCache] = None
_cache_init_lock = threading.Lock()


def _get_cache_dir() -> Path:
    """Resolve the cache directory at call time (also supports env overrides)."""
    configured = Path(os.getenv("EVAL_CACHE_DIR", str(_CACHE_DIR))).expanduser()
    configured.mkdir(parents=True, exist_ok=True)
    return configured


def _get_cache(namespace: str) -> SQLiteJSONCache:
    global _rag_output_cache, _metrics_cache

    with _cache_init_lock:
        if namespace == "rag_outputs":
            if _rag_output_cache is None:
                _rag_output_cache = SQLiteJSONCache(
                    _get_cache_dir() / "rag_outputs.sqlite3", namespace
                )
            return _rag_output_cache

        if namespace == "metrics":
            if _metrics_cache is None:
                _metrics_cache = SQLiteJSONCache(
                    _get_cache_dir() / "metrics.sqlite3", namespace
                )
            return _metrics_cache

    raise ValueError(f"Unknown evaluation cache namespace: {namespace}")


def get_rag_output_cache() -> SQLiteJSONCache:
    """Return the persistent cache for generated RAG answers."""
    return _get_cache("rag_outputs")


def get_metrics_cache() -> SQLiteJSONCache:
    """Return the persistent cache for DeepEval metric results."""
    return _get_cache("metrics")


def make_key(
    question: str,
    mode: str,
    model: str,
    retrieved_contexts: Sequence[str],
) -> str:
    """Create a stable SHA-256 key for a question/mode/model/context tuple.

    Context order is preserved because retrieval ranking can affect the prompt
    and therefore the generated answer and evaluation score.
    """
    payload = {
        "question": question,
        "mode": mode,
        "model": model,
        "retrieved_contexts": list(retrieved_contexts),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dedupe_test_cases(
    goldens: Iterable[Dict[str, Any]],
    target_modes: Sequence[str],
) -> List[Dict[str, Any]]:
    """Expand goldens across modes and remove duplicate (golden ID, mode) pairs.

    Each returned case is a shallow copy of its golden with an additional
    `_mode` field, matching the runner's expected input shape.
    """
    deduped: List[Dict[str, Any]] = []
    seen = set()

    for golden in goldens:
        if not isinstance(golden, dict):
            logger.warning("Skipping malformed golden test case: %r", golden)
            continue

        golden_id = golden.get("id")
        if golden_id is None:
            logger.warning("Skipping golden test case without an 'id': %r", golden)
            continue

        for mode in target_modes:
            if not isinstance(mode, str) or not mode:
                logger.warning("Skipping invalid evaluation mode: %r", mode)
                continue

            identity = (str(golden_id), mode)
            if identity in seen:
                continue

            seen.add(identity)
            case = dict(golden)
            case["_mode"] = mode
            deduped.append(case)

    return deduped


def save_raw_output(
    mode: str,
    golden_id: Any,
    question: str,
    payload: Dict[str, Any],
) -> Path:
    """Persist the raw RAG response for later inspection/debugging.

    Files are stored under:
        EVAL_CACHE_DIR/raw_outputs/<mode>/<golden_id>.json

    The question is included for traceability. The write is atomic so an
    interrupted process does not leave a partially-written JSON document.
    """
    safe_mode = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(mode)).strip("._") or "unknown"
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(golden_id)).strip("._") or "unknown"

    output_dir = _get_cache_dir() / "raw_outputs" / safe_mode
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_id}.json"
    temporary_path = output_dir / f".{safe_id}.json.tmp"

    document = {
        "golden_id": golden_id,
        "mode": mode,
        "question": question,
        **payload,
    }

    try:
        temporary_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
    finally:
        # Clean up a leftover temp file if serialization or replacement fails.
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove temporary cache file %s", temporary_path)

    return output_path
