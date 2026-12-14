"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from support_assist.models import CallSummary, RetrievedDocument, Sentiment, TurnResult


class MessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, examples=["What is the late payment policy?"])
    history: list[MessageIn] = Field(
        default_factory=list, max_length=40, description="Earlier turns, oldest first"
    )


class SentimentOut(BaseModel):
    label: Literal["Positive", "Neutral", "Negative"]
    score: float = Field(description="-1.0 (very negative) to 1.0 (very positive)")
    emotion: str
    source: Literal["llm", "lexicon", "external"]

    @classmethod
    def from_model(cls, s: Sentiment) -> SentimentOut:
        return cls(label=s.label, score=s.score, emotion=s.emotion, source=s.source)


class RetrievedOut(BaseModel):
    id: str
    title: str
    text: str
    dense_score: float
    bm25_score: float
    fused_score: float

    @classmethod
    def from_model(cls, r: RetrievedDocument) -> RetrievedOut:
        d = r.document
        return cls(
            id=d.id, title=d.title, text=d.text, dense_score=r.dense_score,
            bm25_score=r.bm25_score, fused_score=r.fused_score,
        )


class LatencyOut(BaseModel):
    retrieval_ms: int
    generation_ms: int
    total_ms: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    mode: Literal["llm", "fallback", "no_context", "smalltalk", "guardrail"]
    guardrail: str | None = Field(description="Guardrail category that shaped the reply, if any")
    handover: bool = Field(description="True when a human agent should take over")
    sentiment: SentimentOut
    retrieved: list[RetrievedOut]
    latency: LatencyOut
    sanitized_message: str = Field(description="Customer text with sensitive data masked")

    @classmethod
    def from_turn(cls, t: TurnResult) -> ChatResponse:
        return cls(
            answer=t.answer,
            sources=list(t.sources),
            mode=t.generation_mode,
            guardrail=t.guardrail or None,
            handover=t.handover,
            sentiment=SentimentOut.from_model(t.sentiment),
            retrieved=[RetrievedOut.from_model(r) for r in t.retrieved],
            latency=LatencyOut(
                retrieval_ms=t.retrieval_ms, generation_ms=t.generation_ms, total_ms=t.total_ms
            ),
            sanitized_message=t.sanitized_query,
        )


class SentimentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    context: str = Field(default="", max_length=4000, description="Optional earlier turns")


class SummaryRequest(BaseModel):
    messages: list[MessageIn] = Field(min_length=1, max_length=80)
    sentiment_scores: list[float] = Field(default_factory=list, max_length=80)


class SummaryOut(BaseModel):
    summary: str
    intent: str
    next_best_action: str
    resolved: bool
    source: Literal["llm", "rules"]

    @classmethod
    def from_model(cls, s: CallSummary) -> SummaryOut:
        return cls(
            summary=s.summary, intent=s.intent, next_best_action=s.next_best_action,
            resolved=s.resolved, source=s.source,
        )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)


class SearchResponse(BaseModel):
    results: list[RetrievedOut]


class DocumentIn(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=10000)


class DocumentsIn(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=100)


class DocumentOut(BaseModel):
    id: str
    title: str
    text: str


class DocumentList(BaseModel):
    total: int
    documents: list[DocumentOut]


class SimulateRequest(BaseModel):
    scenario_id: str
    history: list[MessageIn] = Field(default_factory=list, max_length=40)
    turn_index: int = Field(default=0, ge=0, le=50)


class SimulateResponse(BaseModel):
    message: str


class ScenarioOut(BaseModel):
    id: str
    title: str
    description: str
    mode: Literal["llm", "scripted"]
    max_turns: int


class ScenarioList(BaseModel):
    preset_questions: list[str]
    scenarios: list[ScenarioOut]
