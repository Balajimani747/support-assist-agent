"""LLM-driven simulated customer for the automated demo.

Instead of replaying fixed questions, an LLM plays a persona (defined in scenarios.yaml) and writes
each next message after reading the assistant's real answers. Scripted scenarios and the no-API-key
case use the fixed `fallback_messages` instead.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from support_assist.llm import LLMClient, LLMError
from support_assist.models import ChatMessage
from support_assist.observability import traced
from support_assist.prompts import PromptLibrary
from support_assist.scenarios import Scenario

logger = logging.getLogger(__name__)

_LABEL_PREFIX = re.compile(r"^\s*(customer|user|me)\s*:\s*", re.IGNORECASE)
_MAX_CHARS = 280
_HISTORY_TURNS = 8


def _clean(text: str) -> str:
    text = _LABEL_PREFIX.sub("", text.strip()).strip().strip("\"'`").strip()
    text = text.split("\n\n", 1)[0].replace("\n", " ")
    return text[:_MAX_CHARS].strip()


class CustomerSimulator:
    def __init__(self, llm: LLMClient | None, prompts: PromptLibrary, company_name: str) -> None:
        self._llm = llm
        self._prompts = prompts
        self._company = company_name

    @traced("simulated_customer")
    def next_message(
        self, scenario: Scenario, history: Sequence[ChatMessage], turn_index: int
    ) -> str:
        fallback = scenario.fallback_messages[min(turn_index, len(scenario.fallback_messages) - 1)]
        if scenario.mode == "scripted" or self._llm is None:
            return fallback

        transcript = "\n".join(
            f"{'CUSTOMER' if m.role == 'user' else 'ASSISTANT'}: {m.content}"
            for m in history[-_HISTORY_TURNS:]
        )
        system = self._prompts.simulator_system(self._company, scenario.persona, scenario.goal)
        user = self._prompts.simulator_user(
            transcript, self._turn_instruction(scenario, turn_index)
        )
        try:
            raw = self._llm.complete(system, user, temperature=0.8)
        except LLMError:
            logger.info("Customer simulator LLM unavailable, using scripted message")
            return fallback
        return _clean(raw) or fallback

    @staticmethod
    def _turn_instruction(scenario: Scenario, turn_index: int) -> str:
        if turn_index == 0:
            return f"Write your opening message. {scenario.opening_hint}".strip()
        if turn_index >= scenario.max_turns - 1:
            return (
                "This is your final message. React to the assistant's last answer and politely "
                "wrap up the conversation."
            )
        return (
            "Write your next message. React to the assistant's last answer: ask a relevant "
            "follow-up, raise a related concern, or push back if you are not satisfied."
        )
