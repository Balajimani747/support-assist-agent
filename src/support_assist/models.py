"""Domain models shared across layers. Pure data, no framework dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SentimentLabel = Literal["Positive", "Neutral", "Negative"]
GenerationMode = Literal["llm", "fallback", "no_context", "smalltalk", "guardrail"]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    dense_score: float  # cosine similarity from the vector store (0 if outside candidate pool)
    bm25_score: float  # keyword relevance (0 if no term overlap)
    fused_score: float  # Reciprocal Rank Fusion score used for the final ordering


@dataclass(frozen=True)
class Sentiment:
    label: SentimentLabel
    score: float  # -1.0 (very negative) .. +1.0 (very positive)
    source: Literal["llm", "lexicon", "external"]
    emotion: str = ""  # e.g. calm, frustrated, grateful


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallSummary:
    summary: str
    intent: str
    next_best_action: str
    resolved: bool
    source: Literal["llm", "rules"]


@dataclass(frozen=True)
class TurnResult:
    """Everything produced while handling one customer message."""

    answer: str
    sources: tuple[str, ...]
    sentiment: Sentiment
    generation_mode: GenerationMode
    retrieved: tuple[RetrievedDocument, ...]
    retrieval_ms: int
    generation_ms: int
    total_ms: int
    guardrail: str = ""  # category of the guardrail that shaped this turn, if any
    handover: bool = False  # True when a human agent should take over
    sanitized_query: str = ""  # customer text with sensitive data masked


def label_from_score(score: float) -> SentimentLabel:
    if score > 0.15:
        return "Positive"
    if score < -0.15:
        return "Negative"
    return "Neutral"
