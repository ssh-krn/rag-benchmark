"""
scripts/offline_run_eval.py

STANDALONE CLI SCRIPT (not an API endpoint, never imported by the FastAPI
app). Runs the exact same DeepEval benchmark pipeline the frontend's
DeepEval Lab triggers via POST /api/evals/run — just from the command line,
for unattended/offline runs against the stratified mini dataset.

Usage:
    # Default: cache-enabled, all 5 modes, data/eval_dataset_mini.json
    python scripts/offline_run_eval.py

    # Fresh run ignoring both eval caches AND the LLM completion cache
    python scripts/offline_run_eval.py --no-cache

    # Resume an interrupted run
    python scripts/offline_run_eval.py --resume-run-id 20261127-091200-ab12cd34

    # Only benchmark specific modes
    python scripts/offline_run_eval.py --modes traditional_rag hybrid_rag

At the end, writes/updates:
    ./eval_results/frontend_eval_summary.json
    ./eval_results/EVAL_REPORT.md
    ./eval_results/raw_outputs/<mode>.json   (one file per strategy)
    ./eval_runs/<run_id>/results.jsonl       (per-case checkpoint, resumable)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import get_settings  # noqa: E402
from app.core.resilient_llm import disable_cache_globally  # noqa: E402
from app.evals.runner import run_benchmark  # noqa: E402
from app.schemas.chat import RagMode  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("offline_run_eval")

ALL_MODES = [m.value for m in RagMode]


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Offline DeepEval benchmark runner")
    parser.add_argument("--dataset", default="./data/eval_dataset_mini.json",
                         help="Path to a golden eval dataset JSON (default: the 15-question stratified mini set)")
    parser.add_argument("--modes", nargs="*", default=None, choices=ALL_MODES,
                         help="Restrict to specific RAG modes (default: each golden's own target_modes)")
    parser.add_argument("--resume-run-id", default=None, help="Resume a previous run_id instead of starting fresh")
    parser.add_argument("--batch-size", type=int, default=None,
                         help=f"Cases processed concurrently per batch (default: EVAL_BATCH_SIZE={settings.EVAL_BATCH_SIZE})")
    parser.add_argument("--sleep-between-batches", type=float, default=None,
                         help=f"Seconds to sleep between batches (default: EVAL_BATCH_SLEEP_SECONDS={settings.EVAL_BATCH_SLEEP_SECONDS})")
    parser.add_argument("--no-cache", action="store_true",
                         help="Disable BOTH the eval output/metrics caches (re-run every case fresh) AND the "
                              "underlying per-model LLM completion cache (re-pay for every real completion).")
    args = parser.parse_args()

    if args.no_cache:
        disable_cache_globally()  # flips the LLM-level cache off for this process

    run_id = asyncio.run(run_benchmark(
        dataset_path=args.dataset,
        target_modes=args.modes,
        resume_run_id=args.resume_run_id,
        batch_size=args.batch_size,
        sleep_between_batches=args.sleep_between_batches,
        use_cache=not args.no_cache,
    ))

    logger.info("Run complete: %s", run_id)
    logger.info("Results: ./eval_runs/%s/results.jsonl", run_id)
    logger.info("Summary: %s/frontend_eval_summary.json and %s/EVAL_REPORT.md",
                settings.EVAL_RESULTS_DIR, settings.EVAL_RESULTS_DIR)


if __name__ == "__main__":
    main()
