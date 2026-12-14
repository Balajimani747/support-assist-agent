"""Agentic post-call summary: summary, detected intent and next best action."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from support_assist.llm import LLMClient, LLMError, extract_json
from support_assist.models import CallSummary, ChatMessage, Sentiment
from support_assist.observability import traced
from support_assist.prompts import PromptLibrary

logger = logging.getLogger(__name__)

# (intent label, trigger keywords, recommended action) used when the LLM is unavailable.
_INTENT_RULES: list[tuple[str, tuple[str, ...], str]] = [
    ("Payment Plan / Hardship Support", ("plan", "hardship", "afford", "installment", "assist"),
     "Offer a 6-month installment plan and check Energy Assist eligibility."),
    ("Late Payment Enquiry", ("late", "overdue", "fee", "grace", "missed"),
     "Send the Late Payment Policy and offer a one-time late fee waiver if eligible."),
    ("Disconnection / Reconnection", ("disconnect", "cut off", "reconnect", "shut"),
     "Escalate to the collections team and confirm the disconnection timeline."),
    ("Outage Report", ("outage", "power cut", "blackout", "no power"),
     "Log the outage ticket and send the crew ETA by SMS."),
    ("Billing Dispute", ("dispute", "incorrect", "wrong", "overcharged", "meter"),
     "Open a billing dispute case and schedule a meter check."),
    ("Move / Account Transfer", ("move", "moving", "transfer", "new address"),
     "Schedule the final meter reading and start the account transfer."),
    ("Refund / Credit", ("refund", "credit", "overpaid"),
     "Verify the credit balance and submit a refund request."),
]


class SummaryAgent:
    def __init__(self, llm: LLMClient | None, prompts: PromptLibrary) -> None:
        self._llm = llm
        self._prompts = prompts

    @traced("post_call_summary")
    def summarise(
        self, messages: Sequence[ChatMessage], sentiments: Sequence[Sentiment]
    ) -> CallSummary:
        if self._llm is not None:
            transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
            try:
                raw = self._llm.complete(
                    self._prompts.get("summary.system"),
                    self._prompts.summary_user(transcript),
                    json_mode=True,
                )
                parsed = extract_json(raw)
                if parsed and {"summary", "intent", "next_best_action"} <= parsed.keys():
                    return CallSummary(
                        summary=str(parsed["summary"]),
                        intent=str(parsed["intent"]),
                        next_best_action=str(parsed["next_best_action"]),
                        resolved=bool(parsed.get("resolved", True)),
                        source="llm",
                    )
            except LLMError:
                logger.info("Summary LLM unavailable, using rule-based summary")
        return self._rule_based(messages, sentiments)

    @staticmethod
    def _rule_based(
        messages: Sequence[ChatMessage], sentiments: Sequence[Sentiment]
    ) -> CallSummary:
        user_text = " ".join(m.content.lower() for m in messages if m.role == "user")
        intent, best = "General Enquiry", 0
        action = "No follow-up needed; send a satisfaction survey."
        for name, keywords, recommended in _INTENT_RULES:
            hits = sum(k in user_text for k in keywords)
            if hits > best:
                best, intent, action = hits, name, recommended
        avg = sum(s.score for s in sentiments) / len(sentiments) if sentiments else 0.0
        if avg < -0.15:
            action += " Flag for supervisor callback due to negative sentiment."
        questions = sum(m.role == "user" for m in messages)
        return CallSummary(
            summary=(
                f"The customer asked {questions} question(s), mainly about "
                f"{intent.lower()}. Answers were grounded in retrieved policy documents. "
                f"Average sentiment was {avg:+.2f}."
            ),
            intent=intent,
            next_best_action=action,
            resolved=avg >= -0.15,
            source="rules",
        )
