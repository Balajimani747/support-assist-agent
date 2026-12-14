"""Composition root: wires settings, embeddings, ChromaDB, LLM, guardrails and services.

Both entry points (Streamlit UI and FastAPI) call `build_container`, so they share all logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from support_assist.guardrails import GuardrailEngine
from support_assist.knowledge import (
    ChromaConfig,
    ChromaVectorStore,
    Embedder,
    KnowledgeBase,
    SentenceTransformerEmbedder,
    load_documents,
)
from support_assist.llm import LLMClient, create_llm_client
from support_assist.prompts import PromptLibrary
from support_assist.scenarios import ScenarioCatalog
from support_assist.services.chat import ChatService
from support_assist.services.sentiment import SentimentAnalyzer
from support_assist.services.simulator import CustomerSimulator
from support_assist.services.summary import SummaryAgent
from support_assist.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppContainer:
    settings: Settings
    knowledge: KnowledgeBase
    chat_service: ChatService
    sentiment: SentimentAnalyzer
    summary_agent: SummaryAgent
    customer_simulator: CustomerSimulator
    scenarios: ScenarioCatalog
    llm: LLMClient | None
    guardrail_category_count: int


def build_knowledge_base(settings: Settings, embedder: Embedder | None = None) -> KnowledgeBase:
    """Connect to ChromaDB and seed it with the sample documents when it is empty."""
    embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
    store = ChromaVectorStore(
        embedder,
        ChromaConfig(
            mode=settings.chroma_mode,
            path=settings.chroma_path,
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            token=settings.chroma_token,
            collection=settings.chroma_collection,
        ),
        settings.embedding_model,
    )
    knowledge = KnowledgeBase(
        store, top_k=settings.top_k, min_dense_similarity=settings.min_dense_similarity
    )
    if settings.seed_sample_data and knowledge.count() == 0:
        sample = Path(settings.config_dir) / "knowledge_base.json"
        documents = load_documents(sample)
        knowledge.add_documents(documents)
        logger.info("seeded knowledge base with %d sample documents", len(documents))
    return knowledge


def _guardrail_llm(settings: Settings, main_llm: LLMClient | None) -> LLMClient | None:
    """The guardrail classifier uses the main model unless GUARDRAIL_MODEL names a faster one."""
    if main_llm is None or not settings.guardrail_model:
        return main_llm
    if settings.guardrail_model == settings.groq_model:
        return main_llm
    effort = settings.guardrail_reasoning_effort
    separate = create_llm_client(settings, model=settings.guardrail_model, reasoning_effort=effort)
    return separate or main_llm


def build_container(
    settings: Settings, embedder: Embedder | None = None, llm: LLMClient | None = None
) -> AppContainer:
    """Build all long-lived components. `embedder` and `llm` can be injected for tests."""
    knowledge = build_knowledge_base(settings, embedder)
    prompts = PromptLibrary.load(settings.config_dir)
    scenarios = ScenarioCatalog.load(settings.config_dir)
    llm = llm or create_llm_client(settings)
    guardrails = GuardrailEngine.load(
        settings.company_name, prompts, _guardrail_llm(settings, llm), settings.config_dir
    )
    sentiment = SentimentAnalyzer(llm, prompts)
    return AppContainer(
        settings=settings,
        knowledge=knowledge,
        chat_service=ChatService(
            knowledge, llm, sentiment, prompts, guardrails, settings.company_name
        ),
        sentiment=sentiment,
        summary_agent=SummaryAgent(llm, prompts),
        customer_simulator=CustomerSimulator(llm, prompts, settings.company_name),
        scenarios=scenarios,
        llm=llm,
        guardrail_category_count=guardrails.category_count,
    )
