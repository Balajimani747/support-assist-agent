"""Orchestrates one conversational turn.

Pipeline
  1. sanitize (mask card numbers and secrets) and deterministic checks
  2. small talk (greetings, thanks, goodbyes) is answered without any model call
  3. IN PARALLEL: LLM guardrail classification, hybrid retrieval, real-time sentiment
  4. blocked categories get their configured reply; everything else is answered by the LLM
  5. an LLM reviewer checks the drafted answer before it is shown
Every step is a LangSmith span when tracing is enabled.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from support_assist.guardrails import GuardrailDecision, GuardrailEngine
from support_assist.knowledge import KnowledgeBase
from support_assist.llm import LLMClient, LLMError
from support_assist.models import (
    ChatMessage,
    GenerationMode,
    RetrievedDocument,
    Sentiment,
    TurnResult,
)
from support_assist.observability import ContextThreadPoolExecutor, traced
from support_assist.prompts import PromptLibrary
from support_assist.services.sentiment import SentimentAnalyzer
from support_assist.services.smalltalk import detect_small_talk, small_talk_reply

logger = logging.getLogger(__name__)

_HISTORY_TURNS = 6
_NO_CONTEXT_ANSWER = """I am sorry, I do not have information on that.

### I can help with
- Billing, payments and late fees
- Payment plans and support schemes
- Power outages and safety
- Meter readings, tariffs and moving home

Would you like me to connect you with a human agent?"""


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _transcript(messages: Sequence[ChatMessage], turns: int = _HISTORY_TURNS) -> str:
    return "\n".join(f"{m.role.upper()}: {m.content}" for m in messages[-turns:])


def _knowledge_text(retrieved: Sequence[RetrievedDocument]) -> str:
    return "\n\n".join(f"{r.document.title}: {r.document.text}" for r in retrieved)


class ChatService:
    def __init__(
        self,
        knowledge: KnowledgeBase,
        llm: LLMClient | None,
        sentiment: SentimentAnalyzer,
        prompts: PromptLibrary,
        guardrails: GuardrailEngine,
        company_name: str,
    ) -> None:
        self._knowledge = knowledge
        self._llm = llm
        self._sentiment = sentiment
        self._prompts = prompts
        self._guardrails = guardrails
        self._company = company_name

    def respond(self, query: str, history: Sequence[ChatMessage]) -> TurnResult:
        """Handle one customer message. The raw text never goes past `sanitize`."""
        sanitized = self._guardrails.sanitize(query)
        pre = self._guardrails.pre_decision(sanitized)
        return self._run_turn(sanitized.text, pre, history)

    @traced("chat_turn")
    def _run_turn(
        self, clean: str, pre: GuardrailDecision | None, history: Sequence[ChatMessage]
    ) -> TurnResult:
        started = time.perf_counter()
        context = _transcript(history, 4)

        # 1. Decisions that need no model, then small talk.
        if pre is not None:
            return self._direct(pre.response, "guardrail", clean, context, started, pre)
        small_talk = detect_small_talk(clean)
        if small_talk:
            return self._direct(
                small_talk_reply(small_talk, self._company), "smalltalk", clean, context, started
            )

        # 2. Guardrail classification, retrieval and sentiment run concurrently.
        with ContextThreadPoolExecutor(max_workers=2) as pool:
            decision_future = pool.submit(self._guardrails.decide, clean, context)
            sentiment_future = pool.submit(self._sentiment.analyze, clean, context)
            t = time.perf_counter()
            retrieved = self._knowledge.search(clean)
            retrieval_ms = _ms(t)
            decision = decision_future.result()
            sentiment = sentiment_future.result()

        # 3. Blocked categories: send the configured reply, never call the answering LLM.
        if decision.action == "respond":
            return self._build(
                decision.response, "guardrail", clean, sentiment, started,
                guardrail=decision.category, handover=decision.handover,
            )
        upset = decision.action == "deescalate"
        if upset and not self._knowledge.is_confident(retrieved):  # nothing real to answer
            return self._build(
                decision.response, "guardrail", clean, sentiment, started,
                guardrail=decision.category, handover=decision.handover,
            )

        # 4. Grounded answer. If guardrails could not run, answer from the knowledge text only.
        t = time.perf_counter()
        answer, mode = self._generate(clean, retrieved, history, upset, decision.degraded)
        generation_ms = _ms(t)

        # 5. Review the drafted answer.
        guardrail = decision.category if upset else ""
        if mode == "llm":
            review = self._guardrails.check_output(answer, clean, _knowledge_text(retrieved))
            if review.blocked:
                answer, mode, guardrail = review.answer, "guardrail", "output_blocked"
            elif review.unavailable:  # cannot verify the answer: fall back to the knowledge text
                answer, mode = self._extractive(retrieved)
                guardrail = "review_unavailable"
            else:
                answer = review.answer

        logger.info(
            "turn complete mode=%s guardrail=%s docs=%d retrieval_ms=%d generation_ms=%d",
            mode, guardrail or "-", len(retrieved), retrieval_ms, generation_ms,
        )
        return self._build(
            answer, mode, clean, sentiment, started,
            retrieved=retrieved if mode != "guardrail" else (),
            all_retrieved=retrieved, retrieval_ms=retrieval_ms, generation_ms=generation_ms,
            guardrail=guardrail, handover=decision.handover,
        )

    # ---------------------------------------------------------------- helpers
    def _build(
        self,
        answer: str,
        mode: GenerationMode,
        clean: str,
        sentiment: Sentiment,
        started: float,
        *,
        retrieved: Sequence[RetrievedDocument] = (),
        all_retrieved: Sequence[RetrievedDocument] | None = None,
        retrieval_ms: int = 0,
        generation_ms: int = 0,
        guardrail: str = "",
        handover: bool = False,
    ) -> TurnResult:
        shown = all_retrieved if all_retrieved is not None else retrieved
        return TurnResult(
            answer=answer,
            sources=tuple(r.document.id for r in retrieved),
            sentiment=sentiment,
            generation_mode=mode,
            retrieved=tuple(shown),
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=_ms(started),
            guardrail=guardrail,
            handover=handover,
            sanitized_query=clean,
        )

    def _direct(
        self,
        answer: str,
        mode: GenerationMode,
        clean: str,
        context: str,
        started: float,
        decision: GuardrailDecision | None = None,
    ) -> TurnResult:
        """A turn answered without retrieval or generation (sentiment is still scored)."""
        return self._build(
            answer, mode, clean, self._sentiment.analyze(clean, context), started,
            guardrail=decision.category if decision else "",
            handover=decision.handover if decision else False,
        )

    def _generate(
        self,
        query: str,
        retrieved: list[RetrievedDocument],
        history: Sequence[ChatMessage],
        upset: bool,
        guardrails_degraded: bool,
    ) -> tuple[str, GenerationMode]:
        if not retrieved:
            return _NO_CONTEXT_ANSWER, "no_context"
        if self._llm is not None and not guardrails_degraded:
            try:
                answer = self._llm.complete(
                    self._prompts.chatbot_system(self._company, retrieved, abusive=upset),
                    self._prompts.chatbot_user(query, _transcript(history) or "(none)"),
                )
                if answer:
                    return answer, "llm"
            except LLMError:
                logger.info("Answer LLM unavailable, using extractive fallback")
        return self._extractive(retrieved)

    @staticmethod
    def _extractive(retrieved: Sequence[RetrievedDocument]) -> tuple[str, GenerationMode]:
        best = retrieved[0].document
        return f"Here is what our **{best.title}** says:\n\n{best.text}", "fallback"
