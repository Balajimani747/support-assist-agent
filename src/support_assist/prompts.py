"""Prompt library: loads `prompts.yaml` and renders templates with validated placeholders."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from support_assist.config_files import ConfigError, load_yaml
from support_assist.models import RetrievedDocument
from support_assist.settings import default_config_dir

_PLACEHOLDER = re.compile(r"\{(\w+)\}")

_REQUIRED_KEYS = (
    "guardrails.instructions",
    "guardrails.tone_hints.abusive",
    "guardrails.classifier.system",
    "guardrails.classifier.user",
    "guardrails.output_judge.system",
    "guardrails.output_judge.user",
    "chatbot.system",
    "chatbot.user",
    "sentiment.system",
    "sentiment.user",
    "summary.system",
    "summary.user",
    "customer_simulator.system",
    "customer_simulator.user",
)


class PromptError(ConfigError):
    """Raised when a prompt template is missing or references an unknown placeholder."""


@dataclass(frozen=True)
class PromptLibrary:
    _data: dict[str, Any]

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> PromptLibrary:
        folder = Path(config_dir) if config_dir else default_config_dir()
        library = cls(load_yaml(folder / "prompts.yaml"))
        for key in _REQUIRED_KEYS:
            library.get(key)  # fail fast at startup, not mid-conversation
        return library

    def get(self, key: str) -> str:
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise PromptError(f"prompts.yaml is missing the key '{key}'")
            node = node[part]
        if not isinstance(node, str) or not node.strip():
            raise PromptError(f"prompts.yaml key '{key}' must be a non-empty string")
        return node.strip()

    def render(self, key: str, **values: str) -> str:
        template = self.get(key)
        unknown = {n for n in _PLACEHOLDER.findall(template) if n not in values}
        if unknown:
            raise PromptError(f"Template '{key}' uses unknown placeholders: {sorted(unknown)}")
        return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)

    # ------------------------------------------------------- typed renderers
    def chatbot_system(
        self, company_name: str, retrieved: list[RetrievedDocument], abusive: bool = False
    ) -> str:
        context = "\n\n".join(f"{r.document.title}: {r.document.text}" for r in retrieved)
        return self.render(
            "chatbot.system",
            company_name=company_name,
            guardrail_instructions=self.render(
                "guardrails.instructions", company_name=company_name
            ),
            tone_hint=self.get("guardrails.tone_hints.abusive") if abusive else "",
            context=context,
        )

    def chatbot_user(self, question: str, history: str) -> str:
        return self.render("chatbot.user", question=question, history=history)

    def classifier_system(self, company_name: str, categories: str) -> str:
        return self.render(
            "guardrails.classifier.system", company_name=company_name, categories=categories
        )

    def classifier_user(self, message: str, context: str) -> str:
        return self.render(
            "guardrails.classifier.user", message=message, context=context or "(none)"
        )

    def judge_system(self, company_name: str) -> str:
        return self.render("guardrails.output_judge.system", company_name=company_name)

    def judge_user(self, question: str, answer: str, knowledge: str) -> str:
        return self.render(
            "guardrails.output_judge.user",
            question=question,
            answer=answer,
            knowledge=knowledge or "(none)",
        )

    def sentiment_user(self, message: str, context: str) -> str:
        return self.render("sentiment.user", message=message, context=context or "(none)")

    def summary_user(self, transcript: str) -> str:
        return self.render("summary.user", transcript=transcript)

    def simulator_system(self, company_name: str, persona: str, goal: str) -> str:
        return self.render(
            "customer_simulator.system", company_name=company_name, persona=persona, goal=goal
        )

    def simulator_user(self, transcript: str, turn_instruction: str) -> str:
        return self.render(
            "customer_simulator.user",
            transcript=transcript or "(the conversation has not started)",
            turn_instruction=turn_instruction,
        )
