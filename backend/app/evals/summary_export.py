"""
app/evals/summary_export.py

Aggregates a benchmark run's TestCaseResult rows into:
  - ./eval_results/frontend_eval_summary.json — a clean, self-contained
    artifact meant to be pasted directly into the React "About & Architecture"
    and "DeepEval Lab" views.
  - ./eval_results/EVAL_REPORT.md — the same data as a readable Markdown report.

This module is additive: it never touches the live-polling CheckpointReport
schema or the /api/evals/* route contracts. It's invoked once at the end of
app.evals.runner.run_benchmark().
"""
from __future__ import annotations

import json
import os
import statistics
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.core.graph_store import get_graph_store_manager
from app.core.vector_store import get_vector_store_manager
from app.schemas.evals import TestCaseResult

METRIC_NAME_TO_KEY = {
    "Faithfulness": "faithfulness",
    "Answer Relevancy": "answer_relevancy",
    "Contextual Precision": "contextual_precision",
    "Contextual Recall": "contextual_recall",
}


def _avg(values: List[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def _p95(values: List[float]) -> Optional[float]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = max(0, int(round(0.95 * (len(vals) - 1))))
    return round(vals[idx], 2)


def _corpus_stats(dataset: dict) -> Dict[str, Any]:
    collection_name = dataset.get("collection_name")
    graph_name = dataset.get("graph_name")
    stats: Dict[str, Any] = {
        "name": dataset.get("corpus_name", "Unknown corpus"),
        "collection_name": collection_name,
        "graph_name": graph_name,
    }
    try:
        handle = get_vector_store_manager().get_collection(collection_name)
        stats["chunks"] = handle.chunk_count
    except Exception:  # noqa: BLE001
        stats["chunks"] = None
    try:
        graph = get_graph_store_manager().get_graph(graph_name)
        stats["graph_nodes"] = graph.node_count
        stats["graph_edges"] = graph.edge_count
    except Exception:  # noqa: BLE001
        stats["graph_nodes"] = None
        stats["graph_edges"] = None
    return stats


def _per_mode_summary(mode: str, results: List[TestCaseResult]) -> Dict[str, Any]:
    ok_results = [r for r in results if r.error is None]
    metric_scores: Dict[str, List[float]] = {}
    for r in ok_results:
        for m in r.metrics:
            key = METRIC_NAME_TO_KEY.get(m.metric_name, m.metric_name.lower().replace(" ", "_"))
            if m.score is not None:
                metric_scores.setdefault(key, []).append(m.score)

    means = {k: _avg(v) for k, v in metric_scores.items()}
    overall_candidates = [v for v in means.values() if v is not None]
    overall_score = round(statistics.mean(overall_candidates), 4) if overall_candidates else None

    latencies = [r.latency_ms for r in ok_results if r.latency_ms is not None]
    hits = [r.retrieval_hit_count for r in ok_results if r.retrieval_hit_count is not None]
    retries = [r.retry_count for r in ok_results if r.retry_count is not None]

    category_breakdown: Dict[str, Any] = {}
    by_category: Dict[str, List[TestCaseResult]] = {}
    for r in ok_results:
        by_category.setdefault(r.category or "uncategorized", []).append(r)
    for cat, cat_results in by_category.items():
        cat_scores = []
        for r in cat_results:
            for m in r.metrics:
                if m.score is not None:
                    cat_scores.append(m.score)
        category_breakdown[cat] = {"count": len(cat_results), "avg_score": _avg(cat_scores)}

    return {
        "mode": mode,
        "count": len(results),
        "failed_count": len(results) - len(ok_results),
        "faithfulness": means.get("faithfulness"),
        "answer_relevancy": means.get("answer_relevancy"),
        "contextual_precision": means.get("contextual_precision"),
        "contextual_recall": means.get("contextual_recall"),
        "overall_score": overall_score,
        "avg_latency_ms": _avg(latencies),
        "p95_latency_ms": _p95(latencies),
        "avg_retrieval_hits": _avg(hits),
        "avg_retries": _avg(retries),
        "category_breakdown": category_breakdown,
    }


def _sample_comparisons(all_results: List[TestCaseResult], max_samples: int = 4) -> List[Dict[str, Any]]:
    by_question: Dict[str, List[TestCaseResult]] = {}
    for r in all_results:
        if r.error is None:
            by_question.setdefault(r.golden_id, []).append(r)

    # Prefer questions answered by the most modes, for the richest comparison.
    candidates = sorted(by_question.items(), key=lambda kv: len(kv[1]), reverse=True)
    samples = []
    for golden_id, results in candidates[:max_samples]:
        scores_by_mode = {}
        for r in results:
            overall = _avg([m.score for m in r.metrics if m.score is not None])
            scores_by_mode[r.mode] = {
                "overall_score": overall,
                "faithfulness": next((m.score for m in r.metrics if m.metric_name == "Faithfulness"), None),
                "latency_ms": r.latency_ms,
            }
        best_mode = max(scores_by_mode, key=lambda m: (scores_by_mode[m]["overall_score"] or -1))
        samples.append({
            "golden_id": golden_id,
            "question": results[0].question,
            "scores_by_mode": scores_by_mode,
            "key_takeaway": f"'{best_mode}' scored highest overall "
                            f"({scores_by_mode[best_mode]['overall_score']})" if scores_by_mode[best_mode]["overall_score"] is not None
                            else "No complete scores available for this question.",
        })
    return samples


def build_summary(run_id: str, dataset: dict, all_results: List[TestCaseResult], judge_model: Optional[str]) -> Dict[str, Any]:
    by_mode: Dict[str, List[TestCaseResult]] = {}
    for r in all_results:
        by_mode.setdefault(r.mode, []).append(r)

    return {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": _corpus_stats(dataset),
        "dataset_size": len(dataset.get("goldens", [])),
        "judge_model": judge_model,
        "strategies": {mode: _per_mode_summary(mode, results) for mode, results in by_mode.items()},
        "sample_comparisons": _sample_comparisons(all_results),
    }


def _render_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        f"# DeepEval Benchmark Report — run `{summary['run_id']}`",
        "",
        f"Generated: {summary['generated_at']}",
        f"Judge model: `{summary.get('judge_model') or 'unknown'}`",
        "",
        "## Corpus",
        f"- Name: {summary['corpus'].get('name')}",
        f"- ChromaDB collection: `{summary['corpus'].get('collection_name')}` ({summary['corpus'].get('chunks')} chunks)",
        f"- LightRAG graph: `{summary['corpus'].get('graph_name')}` "
        f"({summary['corpus'].get('graph_nodes')} nodes / {summary['corpus'].get('graph_edges')} edges)",
        f"- Dataset size: {summary['dataset_size']} golden questions",
        "",
        "## Per-strategy results",
        "",
        "| Strategy | Count | Failed | Faithfulness | Answer Rel. | Ctx. Precision | Ctx. Recall | Overall | Avg Latency (ms) | p95 Latency (ms) | Avg Retries |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    fully_failed_modes = []
    for mode, s in sorted(summary["strategies"].items(), key=lambda kv: kv[1]["overall_score"] or 0, reverse=True):
        failed_marker = f"**{s['failed_count']}**" if s["failed_count"] == s["count"] and s["count"] > 0 else s["failed_count"]
        if s["failed_count"] == s["count"] and s["count"] > 0:
            fully_failed_modes.append(mode)
        lines.append(
            f"| {mode} | {s['count']} | {failed_marker} | {s['faithfulness']} | {s['answer_relevancy']} | "
            f"{s['contextual_precision']} | {s['contextual_recall']} | {s['overall_score']} | "
            f"{s['avg_latency_ms']} | {s['p95_latency_ms']} | {s['avg_retries']} |"
        )

    if fully_failed_modes:
        lines.insert(
            lines.index("## Per-strategy results") + 1,
            f"\n> ⚠️ **{', '.join(fully_failed_modes)}** had 100% of cases fail (every attempt errored before "
            f"producing a score) — the blank metric columns above mean total failure, not a score of zero. "
            f"Check `./eval_runs/{summary['run_id']}/results.jsonl` for each case's `error` field.\n",
        )

    lines += ["", "## Sample question comparisons", ""]
    for sample in summary["sample_comparisons"]:
        lines.append(f"### {sample['question']}")
        lines.append("")
        for mode, scores in sample["scores_by_mode"].items():
            lines.append(f"- **{mode}**: overall={scores['overall_score']}, "
                          f"faithfulness={scores['faithfulness']}, latency={scores['latency_ms']}ms")
        lines.append(f"\n> {sample['key_takeaway']}\n")

    return "\n".join(lines)


def export_summary(run_id: str, dataset: dict, all_results: List[TestCaseResult], judge_model: Optional[str]) -> None:
    settings = get_settings()
    os.makedirs(settings.EVAL_RESULTS_DIR, exist_ok=True)

    summary = build_summary(run_id, dataset, all_results, judge_model)

    json_path = os.path.join(settings.EVAL_RESULTS_DIR, "frontend_eval_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_path = os.path.join(settings.EVAL_RESULTS_DIR, "EVAL_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_render_markdown(summary))
