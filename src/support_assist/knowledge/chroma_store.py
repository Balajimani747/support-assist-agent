"""ChromaDB vector store. Supports an in-memory, a local persistent or a remote server database."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import chromadb

from support_assist.config_files import ConfigError
from support_assist.knowledge.embeddings import Embedder
from support_assist.models import Document

logger = logging.getLogger(__name__)

_BATCH = 100


@dataclass(frozen=True)
class ChromaConfig:
    mode: str = "memory"  # memory | persistent | http
    path: str = "./chroma_data"
    host: str = "localhost"
    port: int = 8000
    ssl: bool = False
    token: str = ""
    collection: str = "knowledge_base"


def _make_client(config: ChromaConfig):
    if config.mode == "memory":
        return chromadb.EphemeralClient()
    if config.mode == "persistent":
        return chromadb.PersistentClient(path=config.path)
    if config.mode == "http":
        headers = {"Authorization": f"Bearer {config.token}"} if config.token else None
        try:
            return chromadb.HttpClient(
                host=config.host, port=config.port, ssl=config.ssl, headers=headers
            )
        except Exception as exc:
            raise ConfigError(
                f"Cannot connect to ChromaDB at {config.host}:{config.port} "
                f"({type(exc).__name__}). Is the Chroma server running?"
            ) from exc
    raise ConfigError(f"Unknown CHROMA_MODE {config.mode!r}")


class ChromaVectorStore:
    """Stores documents with embeddings and answers similarity queries."""

    def __init__(self, embedder: Embedder, config: ChromaConfig, embedding_model: str) -> None:
        self._embedder = embedder
        self._client = _make_client(config)
        # In-memory clients share state inside a process, so give each store its own collection.
        self._name = (
            f"{config.collection}_{uuid.uuid4().hex[:8]}"
            if config.mode == "memory"
            else config.collection
        )
        self._metadata = {"hnsw:space": "cosine", "embedding_model": embedding_model}
        try:
            self._collection = self._client.get_or_create_collection(
                name=self._name, metadata=self._metadata
            )
        except Exception as exc:
            raise ConfigError(f"Cannot open ChromaDB collection {self._name!r}: {exc}") from exc
        stored = (self._collection.metadata or {}).get("embedding_model")
        if stored and stored != embedding_model:
            raise ConfigError(
                f"Collection {self._name!r} was built with embedding model {stored!r}, but "
                f"EMBEDDING_MODEL is {embedding_model!r}. Use a new CHROMA_COLLECTION name or "
                "re-ingest with `support-assist ingest --reset`."
            )
        self.description = {
            "memory": "ChromaDB (in-memory)",
            "persistent": f"ChromaDB (local folder {config.path})",
            "http": f"ChromaDB server {config.host}:{config.port}",
        }[config.mode]

    # ------------------------------------------------------------------ write
    def upsert(self, documents: Sequence[Document]) -> None:
        for start in range(0, len(documents), _BATCH):
            batch = documents[start : start + _BATCH]
            self._collection.upsert(
                ids=[d.id for d in batch],
                documents=[d.text for d in batch],
                metadatas=[{"title": d.title} for d in batch],
                embeddings=self._embedder.embed_documents([f"{d.title}. {d.text}" for d in batch]),
            )

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._collection.delete(ids=list(ids))

    def reset(self) -> None:
        """Remove every document from the collection."""
        self.delete([d.id for d in self.get_all()])

    # ------------------------------------------------------------------- read
    def count(self) -> int:
        return self._collection.count()

    def get_all(self) -> list[Document]:
        documents: list[Document] = []
        offset = 0
        while True:
            batch = self._collection.get(include=["documents", "metadatas"], limit=500, offset=offset)
            ids = batch["ids"]
            if not ids:
                break
            for doc_id, text, meta in zip(ids, batch["documents"], batch["metadatas"], strict=True):
                documents.append(Document(id=doc_id, title=(meta or {}).get("title", ""), text=text or ""))
            offset += len(ids)
        return sorted(documents, key=lambda d: d.id)

    def search(self, query: str, n_results: int) -> list[tuple[str, float]]:
        """Return (document_id, cosine_similarity) pairs, best first."""
        n = min(n_results, self.count())
        if n == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)], n_results=n
        )
        return [
            (doc_id, 1.0 - float(distance))
            for doc_id, distance in zip(result["ids"][0], result["distances"][0], strict=True)
        ]
