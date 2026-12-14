"""Real-time, per-message sentiment and emotion analysis: LLM first, lexicon fallback."""

from __future__ import annotations

import logging
import re

from support_assist.llm import LLMClient, LLMError, extract_json
from support_assist.models import Sentiment, label_from_score
from support_assist.observability import traced
from support_assist.prompts import PromptLibrary

logger = logging.getLogger(__name__)

_EMOTIONS = frozenset("calm curious satisfied grateful anxious frustrated angry".split())

_POSITIVE = frozenset(
    "thanks thank great good happy love perfect excellent helpful appreciate awesome resolved "
    "pleased wonderful nice".split()
)
_NEGATIVE = frozenset(
    "angry terrible awful bad worst hate frustrated frustrating annoyed ridiculous unacceptable "
    "furious disappointed useless scam unfair cancel complaint upset stressed worried cannot "
    "never wrong overcharged stupid idiot pathetic damn crap wtf".split()
)
_NEGATIVE_PREFIXES = ("fuck", "shit", "bullshit")


def _default_emotion(score: float) -> str:
    if score <= -0.6:
        return "angry"
    if score < -0.15:
        return "frustrated"
    if score > 0.15:
        return "satisfied"
    return "calm"


class SentimentAnalyzer:
    def __init__(self, llm: LLMClient | None, prompts: PromptLibrary) -> None:
        self._llm = llm
        self._prompts = prompts

    @traced("sentiment")
    def analyze(self, text: str, context: str = "") -> Sentiment:
        if self._llm is not None:
            try:
                raw = self._llm.complete(
                    self._prompts.get("sentiment.system"),
                    self._prompts.sentiment_user(text, context),
                    json_mode=True,
                )
                parsed = extract_json(raw)
                if parsed and "score" in parsed:
                    score = max(-1.0, min(1.0, float(parsed["score"])))
                    emotion = str(parsed.get("emotion", "")).strip().lower()
                    if emotion not in _EMOTIONS:
                        emotion = _default_emotion(score)
                    return Sentiment(label_from_score(score), round(score, 2), "llm", emotion)
                logger.info("Sentiment reply was not valid JSON, using lexicon fallback")
            except (LLMError, TypeError, ValueError):
                logger.info("Sentiment LLM unavailable, using lexicon fallback")
        return self._lexicon(text)

    @staticmethod
    def _lexicon(text: str) -> Sentiment:
        tokens = re.findall(r"[a-z']+", text.lower().replace("can't", "cannot"))
        pos = sum(t in _POSITIVE for t in tokens)
        neg = sum(t in _NEGATIVE or t.startswith(_NEGATIVE_PREFIXES) for t in tokens)
        neg += text.count("!") // 2
        if pos + neg == 0:
            return Sentiment("Neutral", 0.0, "lexicon", "calm")
        raw = (pos - neg) / (pos + neg)
        score = round(max(-1.0, min(1.0, raw * min(1.0, 0.4 + 0.3 * (pos + neg)))), 2)
        return Sentiment(label_from_score(score), score, "lexicon", _default_emotion(score))
