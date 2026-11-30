"""
app/graphs/_prompt_budget.py

Shared helper for the optional internal prompt-budgeting parameters threaded
through every app/graphs/*.py mode (`prompt_top_k`, `prompt_char_limit`).

IMPORTANT: both parameters default to `None`, which means "use the mode's
existing live-UI behavior, unchanged" — this file never changes what
/api/chat or /api/chat/stream send to the model unless a caller (currently
only the DeepEval eval runner) explicitly opts in with tighter values. This
is what the task's guardrail means by "apply compression only inside
internal prompt assembly and the evaluation runner ... via optional internal
parameters that default to existing behavior for live UI requests."
"""
from __future__ import annotations

from typing import List, Optional, TypeVar

from app.schemas.chat import SourceMetadata

T = TypeVar("T")


def budget_passages(
    passages: List[SourceMetadata],
    prompt_top_k: Optional[int] = None,
    prompt_char_limit: Optional[int] = None,
) -> List[SourceMetadata]:
    """Returns a list of passages for PROMPT ASSEMBLY ONLY, optionally capped
    to the first `prompt_top_k` items with `.text` truncated to
    `prompt_char_limit` characters. The ORIGINAL, untruncated `passages` list
    (with full `.text`) is what every graph still returns in `ChatResponse.
    retrieved_context` / the `context` SSE frame — this function's output is
    only ever used to build the string handed to the LLM, never the
    response payload the frontend sees."""
    working = passages[:prompt_top_k] if prompt_top_k is not None else list(passages)

    if prompt_char_limit is None:
        return working

    budgeted: List[SourceMetadata] = []
    for p in working:
        if p.text and len(p.text) > prompt_char_limit:
            budgeted.append(p.model_copy(update={"text": p.text[:prompt_char_limit]}))
        else:
            budgeted.append(p)
    return budgeted
