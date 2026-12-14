"""Observability: LangSmith tracing (optional) plus a small in-session trace log for the UI.

LangSmith
  Set LANGSMITH_TRACING=true, LANGSMITH_API_KEY and LANGSMITH_PROJECT in .env. Every chat turn
  then appears in LangSmith as one trace with child spans for guardrail classification,
  retrieval, sentiment, the LLM calls and the output review. Only sanitised text (card numbers and
  passwords already masked) is ever passed to traced functions. To keep message content out of
  LangSmith entirely, also set LANGSMITH_HIDE_INPUTS=true and LANGSMITH_HIDE_OUTPUTS=true.
  When tracing is off, the decorators cost almost nothing.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from support_assist.models import TurnResult

try:
    from langsmith import traceable as _traceable
    from langsmith.utils import ContextThreadPoolExecutor
except ImportError:  # pragma: no cover - langsmith is a declared dependency
    _traceable = None
    ContextThreadPoolExecutor = ThreadPoolExecutor  # type: ignore[misc,assignment]


def traced(
    name: str, run_type: str = "chain"
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Record the function as a LangSmith span (a no-op when tracing is disabled)."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if _traceable is None:  # pragma: no cover
            return fn
        return _traceable(name=name, run_type=run_type, tags=["support-assist"])(fn)

    return decorator


def _env(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def tracing_enabled() -> bool:
    flag = _env("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2").lower() in {"1", "true", "yes", "on"}
    return flag and bool(_env("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"))


def tracing_status() -> str:
    """Short human-readable description for the sidebar and /ready."""
    if tracing_enabled():
        project = _env("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT") or "default"
        return f"LangSmith (project {project})"
    return "In-session only (LangSmith off)"


@dataclass(frozen=True)
class Trace:
    timestamp: str
    query_preview: str
    mode: str
    guardrail: str
    retrieval_ms: int
    generation_ms: int
    total_ms: int
    retrieved: tuple[tuple[str, float, float, float], ...]  # (doc id, dense, bm25, fused)


@dataclass
class TraceLog:
    """Per-session record of recent turns, shown in the sidebar."""

    traces: list[Trace] = field(default_factory=list)

    def record(self, query: str, turn: TurnResult) -> Trace:
        trace = Trace(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            query_preview=(turn.sanitized_query or query)[:60],
            mode=turn.generation_mode,
            guardrail=turn.guardrail,
            retrieval_ms=turn.retrieval_ms,
            generation_ms=turn.generation_ms,
            total_ms=turn.total_ms,
            retrieved=tuple(
                (r.document.id, r.dense_score, r.bm25_score, r.fused_score) for r in turn.retrieved
            ),
        )
        self.traces.append(trace)
        return trace

    @property
    def avg_latency_ms(self) -> int:
        return int(sum(t.total_ms for t in self.traces) / len(self.traces)) if self.traces else 0
