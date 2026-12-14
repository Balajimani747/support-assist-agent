"""Sidebar: system status, live sentiment, observability and architecture notes."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from support_assist.container import AppContainer
from support_assist.observability import tracing_status
from support_assist.ui.state import Conversation

_ARCHITECTURE = """
This proof of concept mirrors the architecture of the production platform, using mock data.

**Hybrid-RAG retrieval.** A dense vector search (sentence-transformer embeddings in ChromaDB) and a
BM25 keyword search run in parallel. Results are merged with Reciprocal Rank Fusion, so answers are
grounded in, and cite, the underlying policy documents.

**LLM guardrails.** Each message is classified by an LLM into safety categories defined in
YAML (prompt injection, model probing, harmful requests, safety emergencies, abusive language,
human handover and more), so misspellings, paraphrases and other languages are handled. Card
numbers are masked before any model sees them. A guardrail section in the prompt constrains the
answering LLM, and an LLM reviewer checks each drafted answer before it is shown. If guardrails
cannot run, the bot answers from the knowledge text only.

**Real-time sentiment.** Every customer message is scored by the LLM, with emotion, so a human agent
can be alerted to deteriorating conversations early.

**Agentic post-call summary.** An LLM agent produces the call summary, the customer intent and the
next best action when the session ends.

**Configurable behaviour.** Prompts, guardrails and demo scenarios live in YAML files that can be
edited without code changes.

**Observability.** Each turn is traced in LangSmith (guardrail, retrieval, sentiment, LLM calls and
output review as nested spans), and the sidebar shows latency, relevance scores and guardrail
events per session. This corresponds to the tracing layer of the real product.

**Production differences.** Managed vector database, authentication, rate limiting, and
evaluation pipelines built on the traces.
"""


def _status_rows(container: AppContainer) -> str:
    settings = container.settings
    env_name = Path(settings.env_file).name if settings.env_file else ""
    llm_label = (
        f"Groq / {container.llm.model_name}" if container.llm else "Offline fallback (no API key)"
    )
    rows = {
        "LLM": llm_label,
        "Embeddings": settings.embedding_model.split("/")[-1],
        "Vector store": container.knowledge.description,
        "Retrieval": "Hybrid (dense + BM25, RRF)",
        "Guardrails": (
            f"LLM classifier ({container.guardrail_category_count} categories) + output review"
        ),
        "Tracing": tracing_status(),
        "Documents indexed": str(container.knowledge.count()),
        "Configuration": f"{env_name} loaded" if env_name else ".env not found",
    }
    if container.llm is not None:
        error = container.llm.last_error
        rows["LLM health"] = "connected" if error is None else f"degraded ({error})"
    return "<br>".join(f"<span>{escape(k)}</span> {escape(v)}" for k, v in rows.items())


def render_sidebar(container: AppContainer, conversation: Conversation) -> None:
    with st.sidebar:
        st.subheader("System status")
        st.markdown(
            f'<div class="status-row">{_status_rows(container)}</div>', unsafe_allow_html=True
        )
        if container.llm is None:
            st.caption(
                "No API key detected. Add GROQ_API_KEY to the .env file in the project folder "
                "and restart the app."
            )

        st.divider()
        st.subheader("Live customer sentiment")
        sentiments = conversation.sentiments
        if sentiments:
            current = sentiments[-1]
            previous = sentiments[-2].score if len(sentiments) > 1 else current.score
            st.metric("Current", current.label, delta=f"{current.score - previous:+.2f}")
            col_a, col_b = st.columns(2)
            col_a.metric("Score", f"{current.score:+.2f}")
            col_b.metric("Session avg", f"{conversation.avg_sentiment:+.2f}")
            scorer = "LLM" if current.source == "llm" else "lexicon fallback"
            st.caption(f"Emotion: {current.emotion or 'n/a'}. Scored by: {scorer}.")
            st.line_chart([s.score for s in sentiments], height=120)
        else:
            st.metric("Current", "Neutral")
            st.caption("Waiting for the first customer message.")
        if conversation.escalation_recommended:
            st.warning(
                "Agent alert: escalation recommended. The customer asked for a person or "
                "their sentiment is clearly deteriorating."
            )

        st.divider()
        st.subheader("Observability")
        traces = conversation.traces
        col_a, col_b = st.columns(2)
        col_a.metric("Requests", len(traces.traces))
        col_b.metric("Avg latency", f"{traces.avg_latency_ms} ms")
        st.metric("Guardrail events", len(conversation.guardrail_events))
        if conversation.guardrail_events:
            st.caption("Triggered: " + ", ".join(conversation.guardrail_events[-6:]))
        with st.expander("Recent traces"):
            if not traces.traces:
                st.caption("No traces recorded yet.")
            for trace in reversed(traces.traces[-5:]):
                flag = f" | guardrail `{trace.guardrail}`" if trace.guardrail else ""
                st.markdown(
                    f"**{trace.timestamp}** | mode `{trace.mode}`{flag} | {trace.total_ms} ms"
                )
                st.caption(
                    f"retrieval {trace.retrieval_ms} ms, generation {trace.generation_ms} ms. "
                    f"Query: {trace.query_preview}"
                )
                if trace.retrieved:
                    st.dataframe(
                        [
                            {"document": d, "dense": dn, "bm25": bm, "rrf": rrf}
                            for d, dn, bm, rrf in trace.retrieved
                        ],
                        hide_index=True,
                        width="stretch",
                    )

        with st.expander("System architecture", expanded=True):
            st.markdown(_ARCHITECTURE)
