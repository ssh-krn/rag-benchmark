"""
app/schemas/evals.py
Contracts for DeepEval benchmark triggering/status endpoints.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EvalStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class EvalRunRequest(BaseModel):
    dataset_path: str = Field(default="./data/golden_eval_dataset.json")
    target_modes: Optional[List[str]] = None  # defaults to each golden's own target_modes
    resume_run_id: Optional[str] = None
    batch_size: Optional[int] = None
    sleep_between_batches: Optional[float] = None
    # New, additive, optional — defaults preserve existing behavior exactly.
    use_cache: bool = True


class MetricResult(BaseModel):
    metric_name: str
    score: Optional[float] = None
    reason: Optional[str] = None
    success: Optional[bool] = None
    error: Optional[str] = None


class TestCaseResult(BaseModel):
    golden_id: str
    mode: str
    question: str
    cache_hit: bool = False
    rag_output: Optional[str] = None
    retrieved_contexts: Optional[List[str]] = None
    metrics: List[MetricResult] = Field(default_factory=list)
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    error: Optional[str] = None
    # New, additive, optional fields used for the frontend_eval_summary.json /
    # EVAL_REPORT.md export — never populated before, so always None/absent
    # for any consumer that doesn't know about them.
    category: Optional[str] = None
    latency_ms: Optional[float] = None
    retrieval_hit_count: Optional[int] = None
    retry_count: Optional[int] = None


class ModeMetricsSummary(BaseModel):
    mode: str
    count: int = 0
    avg_faithfulness: Optional[float] = None
    avg_answer_relevancy: Optional[float] = None
    avg_contextual_precision: Optional[float] = None
    avg_contextual_recall: Optional[float] = None


class LiveEvalRequest(BaseModel):
    """POST /api/eval/live — hardened live browser evaluation, NOT the same
    endpoint as /api/evals/run (the pre-computed golden benchmark runner).
    Capped to 1 question and at most settings.LIVE_EVAL_MAX_STRATEGIES modes,
    scored with reference-free Faithfulness + Answer Relevancy only."""
    question: str
    modes: List[str] = Field(..., min_length=1)
    collection_name: Optional[str] = None
    graph_name: Optional[str] = None


class LiveModeResult(BaseModel):
    mode: str
    answer: Optional[str] = None
    retrieved_context_count: int = 0
    metrics: List[MetricResult] = Field(default_factory=list)
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    cache_hit: bool = False
    error: Optional[str] = None


class LiveEvalResponse(BaseModel):
    results: List[LiveModeResult]
    warning: Optional[str] = None


class CheckpointReport(BaseModel):
    run_id: str
    status: EvalStatus
    total: int
    completed: int
    failed: int
    cached_hits: int
    active_provider: Optional[str] = None
    metrics_summary: List[ModeMetricsSummary] = Field(default_factory=list)
    started_at: Optional[str] = None
    updated_at: Optional[str] = None
    error: Optional[str] = None
