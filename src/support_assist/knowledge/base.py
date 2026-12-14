"""KnowledgeBase: hybrid retrieval (dense + BM25, merged with Reciprocal Rank Fusion) plus
document management on top of ChromaDB."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

from support_assist.knowledge.chroma_store import ChromaVectorStore
from support_assist.knowledge.keyword import BM25Index
from support_assist.models import Document, RetrievedDocument
from support_assist.observability import traced

logger = logging.getLogger(__name__)


class KnowledgeBase:
    def __init__(
        self,
        store: ChromaVectorStore,
        top_k: int = 3,
        rrf_k: int = 60,
        min_dense_similarity: float = 0.25,
        candidate_pool: int = 10,
    ) -> None:
        self._store = store
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._min_dense = min_dense_similarity
        self._pool = max(candidate_pool, top_k)
        self._write_lock = threading.Lock()
        self._snapshot: tuple[dict[str, Document], BM25Index] = ({}, BM25Index([]))
        self._reload()

    @property
    def description(self) -> str:
        return self._store.description

    # ---------------------------------------------------------- state sync
    def _reload(self) -> None:
        documents = self._store.get_all()
        self._snapshot = ({d.id: d for d in documents}, BM25Index(documents))

    def _sync_if_stale(self) -> None:
        """Pick up documents added or removed by another process (for example an ingest run)."""
        if self._store.count() != len(self._snapshot[0]):
            with self._write_lock:
                if self._store.count() != len(self._snapshot[0]):
                    logger.info("knowledge base changed externally, reloading")
                    self._reload()

    # ----------------------------------------------------------- management
    def count(self) -> int:
        self._sync_if_stale()
        return len(self._snapshot[0])

    def add_documents(self, documents: Sequence[Document]) -> None:
        with self._write_lock:
            self._store.upsert(documents)
            self._reload()

    def delete_documents(self, ids: Sequence[str]) -> int:
        with self._write_lock:
            existing = [i for i in ids if i in self._snapshot[0]]
            self._store.delete(existing)
            self._reload()
        return len(existing)

    def reset(self) -> None:
        with self._write_lock:
            self._store.reset()
            self._reload()

    def list_documents(self, limit: int = 50, offset: int = 0) -> tuple[int, list[Document]]:
        self._sync_if_stale()
        documents = sorted(self._snapshot[0].values(), key=lambda d: d.id)
        return len(documents), documents[offset : offset + limit]

    # -------------------------------------------------------------- search
    def is_confident(self, results: Sequence[RetrievedDocument]) -> bool:
        """True when at least one result is semantically close, not just a stray keyword match."""
        return any(r.dense_score >= self._min_dense for r in results)

    @traced("hybrid_retrieval", run_type="retriever")
    def search(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
        """Top results, or [] when the query is out of the knowledge base's scope."""
        self._sync_if_stale()
        documents, bm25 = self._snapshot
        k = top_k or self._top_k

        dense = [(i, s) for i, s in self._store.search(query, self._pool) if i in documents]
        dense_scores = dict(dense)
        dense_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(dense)}

        sparse_scores = bm25.scores(query)
        sparse_ranked = sorted(
            (d for d, s in sparse_scores.items() if s > 0), key=sparse_scores.get, reverse=True
        )[: self._pool]
        sparse_rank = {doc_id: rank for rank, doc_id in enumerate(sparse_ranked)}

        fused: dict[str, float] = {}
        for ranks in (dense_rank, sparse_rank):
            for doc_id, rank in ranks.items():
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self._rrf_k + rank + 1)

        ordered = sorted(fused, key=fused.get, reverse=True)[:k]
        results = [
            RetrievedDocument(
                document=documents[doc_id],
                dense_score=round(dense_scores.get(doc_id, 0.0), 3),
                bm25_score=round(sparse_scores.get(doc_id, 0.0), 3),
                fused_score=round(fused[doc_id], 5),
            )
            for doc_id in ordered
        ]

        # Grounding guard: no keyword evidence and weak semantic similarity means "out of scope".
        if results and not sparse_ranked and max(r.dense_score for r in results) < self._min_dense:
            return []
        return results
