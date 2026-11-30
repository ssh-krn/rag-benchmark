"""
app/api/routes.py
All HTTP routes for the RAG platform backend.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.core.graph_store import get_graph_store_manager
from app.core.model_validator import get_cached_or_refresh_report
from app.core.resilient_llm import COOLDOWNS
from app.core.vector_store import get_vector_store_manager
from app.evals.runner import MODE_RUNNERS as EVAL_MODE_RUNNERS, _run_deepeval_metrics, get_checkpoint, run_benchmark
from app.graphs.agentic_rag import run_agentic_rag
from app.graphs.corrective_rag import run_corrective_rag
from app.graphs.hybrid_rag import run_hybrid_rag
from app.graphs.lightrag import run_lightrag
from app.graphs.traditional_rag import run_traditional_rag
from app.schemas.chat import ChatRequest, ChatResponse, RagMode, SSEEvent
from app.schemas.evals import CheckpointReport, EvalRunRequest, LiveEvalRequest, LiveEvalResponse, LiveModeResult

logger = logging.getLogger("routes")
router = APIRouter()

# Guards POST /api/eval/live so at most one live browser-triggered evaluation
# runs at a time (independent of the offline /api/evals/run batch runner,
# which has its own EVAL_JUDGE_MAX_CONCURRENT semaphore).
_LIVE_EVAL_SEMAPHORE = asyncio.Semaphore(1)

MODE_DISPATCH = {
    RagMode.TRADITIONAL_RAG: lambda req: run_traditional_rag(req.query, collection_name=req.collection_name),
    RagMode.HYBRID_RAG: lambda req: run_hybrid_rag(req.query, collection_name=req.collection_name),
    RagMode.CORRECTIVE_RAG: lambda req: run_corrective_rag(req.query, collection_name=req.collection_name),
    RagMode.AGENTIC_RAG: lambda req: run_agentic_rag(req.query, collection_name=req.collection_name),
    RagMode.LIGHTRAG: lambda req: run_lightrag(req.query, graph_name=req.graph_name),
}


@router.get("/api/health")
async def health():
    settings = get_settings()
    vector_health = get_vector_store_manager().health()
    graph_health = get_graph_store_manager().health()
    verification = await get_cached_or_refresh_report()

    return {
        "status": "ok",
        "chromadb": vector_health,
        "lightrag_graph": graph_health,
        "active_cooldowns": COOLDOWNS.snapshot(),
        "preflight_verification": verification.to_dict(),
    }


@router.get("/api/collections")
async def list_collections():
    manager = get_vector_store_manager()
    graph_manager = get_graph_store_manager()
    return {
        "collections": manager.list_collections(),
        "lightrag_graphs": graph_manager.list_graphs(),
    }


@router.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if req.mode not in MODE_DISPATCH:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {req.mode}")
    try:
        return await MODE_DISPATCH[req.mode](req)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    if req.mode not in MODE_DISPATCH:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {req.mode}")

    async def event_generator():
        yield {"event": "trace", "data": json.dumps({"node": "dispatch", "description": f"Starting mode={req.mode}"})}
        try:
            response = await MODE_DISPATCH[req.mode](req)
            for step in response.execution_trace:
                yield {"event": "trace", "data": step.model_dump_json()}
            yield {"event": "context", "data": json.dumps([c.model_dump() for c in response.retrieved_context], default=str)}
            # Stream the final answer as a single token chunk (true token streaming
            # would require per-provider streaming callbacks wired into each graph).
            yield {"event": "token", "data": json.dumps({"text": response.answer})}
            yield {"event": "final", "data": response.model_dump_json()}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming chat request failed")
            yield {"event": "error", "data": json.dumps({"error": str(exc)})}

    return EventSourceResponse(event_generator())


@router.post("/api/evals/run")
async def start_eval_run(req: EvalRunRequest, background_tasks: BackgroundTasks):
    from app.evals.runner import new_run_id
    from app.evals.checkpoint_manager import CheckpointManager

    run_id = req.resume_run_id or new_run_id()
    background_tasks.add_task(
        run_benchmark,
        dataset_path=req.dataset_path,
        target_modes=req.target_modes,
        resume_run_id=run_id,
        batch_size=req.batch_size,
        sleep_between_batches=req.sleep_between_batches,
        use_cache=req.use_cache,
    )
    return {"run_id": run_id, "status": "started"}


@router.get("/api/evals/runs/{run_id}", response_model=CheckpointReport)
async def get_eval_run(run_id: str):
    checkpoint = get_checkpoint(run_id)
    meta = checkpoint.read_meta()
    total = meta.get("total", 0)
    return checkpoint.build_report(total=total)


@router.post("/api/eval/live", response_model=LiveEvalResponse)
async def live_eval(req: LiveEvalRequest):
    """Hardened live browser evaluation for the DeepEval Lab's single-question
    quick-check, NOT a replacement for the pre-computed golden benchmark
    (POST /api/evals/run). Capped to LIVE_EVAL_MAX_STRATEGIES strategies,
    scored with reference-free Faithfulness + Answer Relevancy only (2 judge
    calls per strategy), and serialized behind a single-run semaphore so a
    burst of visitors can't pile concurrent judge calls onto a free-tier quota."""
    settings = get_settings()

    if len(req.modes) > settings.LIVE_EVAL_MAX_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Live evaluation is capped at {settings.LIVE_EVAL_MAX_STRATEGIES} strategies per request "
                f"(got {len(req.modes)}). For a full multi-strategy comparison, use the pre-computed golden "
                f"benchmark instead: POST /api/evals/run."
            ),
        )
    for m in req.modes:
        if m not in EVAL_MODE_RUNNERS:
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {m}")

    if _LIVE_EVAL_SEMAPHORE.locked():
        raise HTTPException(
            status_code=429,
            detail="A live evaluation is already running for another visitor — please wait a moment and retry.",
        )

    async with _LIVE_EVAL_SEMAPHORE:
        results: list[LiveModeResult] = []
        warning: Optional[str] = None

        for mode in req.modes:
            try:
                chat_response = await EVAL_MODE_RUNNERS[mode](
                    req.question, req.collection_name, req.graph_name, None, None,  # full live fidelity, no eval-mode truncation
                )
                retrieved_texts = [c.text for c in chat_response.retrieved_context if c.text]

                try:
                    metrics = await _run_deepeval_metrics(req.question, chat_response.answer, retrieved_texts, None)
                except Exception as judge_exc:  # noqa: BLE001
                    logger.warning("Live eval judge call failed/exhausted for mode=%s: %s", mode, judge_exc)
                    metrics = []
                    warning = "Live judge quota temporarily reached; showing cached/partial results."

                results.append(LiveModeResult(
                    mode=mode,
                    answer=chat_response.answer,
                    retrieved_context_count=len(chat_response.retrieved_context),
                    metrics=metrics,
                    provider_used=chat_response.provider_used,
                    model_used=chat_response.model_used,
                ))
            except Exception as exc:  # noqa: BLE001
                logger.exception("Live eval RAG generation failed for mode=%s", mode)
                results.append(LiveModeResult(mode=mode, error=str(exc)))

        return LiveEvalResponse(results=results, warning=warning)


@router.get("/api/eval/summary")
async def eval_summary():
    """Serves the pre-computed golden benchmark summary (written by
    app.evals.summary_export after a POST /api/evals/run completes, or by
    scripts/offline_run_eval.py), if one exists on disk yet."""
    settings = get_settings()
    path = os.path.join(settings.EVAL_RESULTS_DIR, "frontend_eval_summary.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="No pre-computed eval summary found yet. Run `python scripts/offline_run_eval.py` or "
                   "POST /api/evals/run to completion first.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
