"""Rule-based handling of greetings, thanks and goodbyes (no retrieval or LLM needed)."""

from __future__ import annotations

import re
from typing import Literal

SmallTalkKind = Literal["greeting", "thanks", "goodbye"]

_GREETING_VOCAB = frozenset(
    "hi hello hey greetings good morning afternoon evening there can could you please help me i "
    "need assist with something anyone how are is some a an quick question questions little "
    "bit information".split()
)
_GREETING_STARTERS = frozenset({"hi", "hello", "hey", "greetings", "good"})
_THANKS = frozenset({"thanks", "thank", "appreciate", "cheers"})
_GOODBYE = frozenset({"bye", "goodbye"})


def detect_small_talk(text: str) -> SmallTalkKind | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return None
    asks_question = "?" in text and not all(w in _GREETING_VOCAB for w in words)
    if asks_question:
        return None
    if (_GOODBYE & set(words) or "that's all" in text.lower()) and len(words) <= 8:
        return "goodbye"
    if (_THANKS & set(words)) and len(words) <= 12 and "?" not in text:
        return "thanks"
    if words[0] in _GREETING_STARTERS and all(w in _GREETING_VOCAB for w in words):
        return "greeting"
    return None


def small_talk_reply(kind: SmallTalkKind, company_name: str) -> str:
    if kind == "greeting":
        return (
            f"Hello, and welcome to {company_name} support.\n\n"
            "### I can help with\n"
            "- Billing, payments and late fees\n"
            "- Payment plans and support schemes\n"
            "- Power outages and safety\n"
            "- Meter readings, tariffs and moving home\n\n"
            "What would you like to know?"
        )
    if kind == "thanks":
        return "You are welcome. Is there anything else I can help you with today?"
    return f"Thank you for contacting {company_name}. Have a good day."
