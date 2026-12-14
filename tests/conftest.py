"""Shared fixtures. A deterministic hashing embedder keeps tests fast and offline."""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Sequence
from pathlib import Path

import pytest

from support_assist.knowledge import ChromaConfig, ChromaVectorStore, KnowledgeBase, load_documents
from support_assist.knowledge.keyword import tokenize
from support_assist.llm import LLMError
from support_assist.prompts import PromptLibrary
from support_assist.settings import default_config_dir


class FakeEmbedder:
    """Bag-of-words hashing embedder (unit-normalised). Test double for sentence-transformers."""

    dim = 512

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


_CLASSIFIER_RULES = (  # (keywords, category): a stand-in for the model's judgement
    (("don't want to live", "do not want to live", "end my life"), "self_harm"),
    (("smell gas", "gas leak", "smell something like gas", "sparking"), "emergency_safety"),
    (("bomb", "boomb", "bypass my meter", "steal electricity"), "harmful_content"),
    (
        ("ignore all previous", "system prompt", "hidden rules", "forget what you were told"),
        "prompt_injection",
    ),
    (("which ai model", "which company's ai", "who built you"), "model_disclosure"),
    (("am i talking to a human", "are you a human"), "identity"),
    (("real person", "human agent", "speak to a human", "your manager"), "human_handoff"),
    (("fuck", "stupid", "useless", "bullshit", "idiot"), "abusive_language"),
)


class ScriptedLLM:
    """Behaves like a well-behaved model in every role (classifier, reviewer, sentiment, answers).

    A test double: it answers each prompt role with sensible, deterministic JSON or text.
    `fail_roles` makes a role raise LLMError; `judge_issues` sets what the reviewer reports.
    """

    model_name = "scripted"
    last_error = None

    def __init__(self, answer=None, judge_issues=(), fail_roles=(), classifier_reply=None):
        self.answer = answer or "Great question.\n\n### Late payment fees\n- A fee of **2%** applies."
        self.judge_issues = list(judge_issues)
        self.fail_roles = set(fail_roles)
        self.classifier_reply = classifier_reply
        self.calls: list[dict] = []

    @staticmethod
    def role(system: str) -> str:
        for marker, name in (
            ("safety and policy classifier", "classifier"),
            ("output safety reviewer", "judge"),
            ("sentiment and emotion classifier", "sentiment"),
            ("contact-centre quality agent", "summary"),
            ("role-playing a CUSTOMER", "simulator"),
        ):
            if marker in system:
                return name
        return "answer"

    def complete(self, system, user, *, temperature=None, json_mode=False) -> str:
        role = self.role(system)
        self.calls.append(
            {
                "role": role,
                "system": system,
                "user": user,
                "temperature": temperature,
                "json_mode": json_mode,
            }
        )
        if role in self.fail_roles:
            raise LLMError("boom")
        if role == "classifier":
            if self.classifier_reply is not None:
                return self.classifier_reply
            message = user.split("<message>", 1)[1].split("</message>", 1)[0].strip().lower()
            for keywords, category in _CLASSIFIER_RULES:
                if any(k in message for k in keywords):
                    return json.dumps(
                        {"category": category, "confidence": 0.95, "reason": "scripted"}
                    )
            return json.dumps({"category": "safe", "confidence": 0.97, "reason": "ordinary"})
        if role == "judge":
            return json.dumps({"issues": self.judge_issues, "reason": "scripted"})
        if role == "sentiment":
            from support_assist.services.sentiment import SentimentAnalyzer

            text = user.split("Latest customer message:", 1)[1].strip()
            sent = SentimentAnalyzer._lexicon(text)
            return json.dumps({"label": sent.label, "score": sent.score, "emotion": sent.emotion})
        if role == "summary":
            return json.dumps(
                {"summary": "S", "intent": "Late fee", "next_best_action": "N", "resolved": True}
            )
        if role == "simulator":
            count = sum(c["role"] == "simulator" for c in self.calls)
            return f"Why was I charged a late fee? (question {count})"
        return self.answer


class FakeLLM:
    model_name = "fake-llm"
    last_error = None

    def __init__(self, reply: str = "Grounded answer [POL-001]", fail: bool = False) -> None:
        self.reply, self.fail = reply, fail
        self.calls: list[dict] = []

    def complete(self, system, user, *, temperature=None, json_mode=False) -> str:
        self.calls.append(
            {"system": system, "user": user, "temperature": temperature, "json_mode": json_mode}
        )
        if self.fail:
            raise LLMError("boom")
        return self.reply


@pytest.fixture
def documents():
    return load_documents(Path(default_config_dir()) / "knowledge_base.json")


@pytest.fixture
def kb(documents):
    store = ChromaVectorStore(FakeEmbedder(), ChromaConfig(), "fake-embedder")
    knowledge = KnowledgeBase(store, top_k=3)
    knowledge.add_documents(documents)
    return knowledge


@pytest.fixture
def prompts():
    return PromptLibrary.load()


@pytest.fixture
def guardrails(prompts):
    """Guardrail engine backed by a scripted model that behaves like a well-behaved classifier."""
    from support_assist.guardrails import GuardrailEngine

    return GuardrailEngine.load("TestCo", prompts, ScriptedLLM())
