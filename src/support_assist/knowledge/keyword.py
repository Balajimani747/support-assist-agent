"""Keyword (sparse) search: tokenizer and BM25 ranking."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from support_assist.models import Document

STOPWORDS = frozenset(
    "a an the is are was were be been to of in on for and or if it its my me i we you your our "
    "what how do does can will with at by from this that there any about as so not no get have "
    "has who when which where why".split()
)


def _stem(token: str) -> str:
    """Minimal plural stripping so 'fees' matches 'fee'. Not a full stemmer, by design."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in tokens if t not in STOPWORDS]


class BM25Index:
    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        self._tokens = {d.id: tokenize(f"{d.title} {d.text}") for d in documents}
        self._n = len(self._tokens)
        self._avg_len = sum(len(t) for t in self._tokens.values()) / max(1, self._n)
        self._df = Counter(tok for toks in self._tokens.values() for tok in set(toks))

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score for every indexed document (0.0 when there is no term overlap)."""
        query_tokens = tokenize(query)
        result: dict[str, float] = {}
        for doc_id, tokens in self._tokens.items():
            tf = Counter(tokens)
            score = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                idf = math.log(1 + (self._n - self._df[q] + 0.5) / (self._df[q] + 0.5))
                norm = tf[q] + self._k1 * (1 - self._b + self._b * len(tokens) / self._avg_len)
                score += idf * tf[q] * (self._k1 + 1) / norm
            result[doc_id] = score
        return result
