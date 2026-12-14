"""Knowledge base: ChromaDB vector store, BM25 keyword search and hybrid retrieval."""

from support_assist.knowledge.base import KnowledgeBase
from support_assist.knowledge.chroma_store import ChromaConfig, ChromaVectorStore
from support_assist.knowledge.embeddings import Embedder, SentenceTransformerEmbedder
from support_assist.knowledge.ingest import load_documents

__all__ = [
    "ChromaConfig",
    "ChromaVectorStore",
    "Embedder",
    "KnowledgeBase",
    "SentenceTransformerEmbedder",
    "load_documents",
]
