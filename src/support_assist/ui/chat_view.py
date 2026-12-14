"""Main chat panel, quick actions (preset questions, automated demo) and post-call summary."""

from __future__ import annotations

import json
import time
from dataclasses import asdict

import streamlit as st

from support_assist.container import AppContainer
from support_assist.models import ChatMessage
from support_assist.ui.state import Conversation, get_conversation, reset_conversation


def safe_markdown(text: str) -> str:
    """Escape dollar signs so amounts like $25 are not parsed as LaTeX by Streamlit."""
    return text.replace("$", "\\$")


_AUTOPLAY_PAUSE_SECONDS = 1.5  # lets the audience read each answer before the next question


def _render_message(message: ChatMessage) -> None:
    with st.chat_message(message.role):
        st.markdown(safe_markdown(message.content))
        if message.sources:
            st.caption("Sources: " + ", ".join(message.sources))


def _end_session(conversation: Conversation, container: AppContainer) -> None:
    with st.spinner("Generating call summary"):
        conversation.summary = container.summary_agent.summarise(
            conversation.messages, conversation.sentiments
        )
    conversation.ended = True
    conversation.autoplay = False
    conversation.pending.clear()


def render_header(conversation: Conversation, container: AppContainer) -> None:
    left, right = st.columns([5, 1.4])
    with left:
        st.title("Support Assist Agent")
        st.markdown(
            f'<div class="subtitle">Customer interaction intelligence. Demo environment for '
            f"{container.settings.company_name} (mock data).</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.write("")
        if conversation.autoplay:
            if st.button("Stop demo", width="stretch"):
                conversation.autoplay = False
                conversation.pending.clear()
                st.rerun()
        elif not conversation.ended:
            if st.button(
                "End session",
                type="primary",
                width="stretch",
                disabled=not conversation.messages,
            ):
                _end_session(conversation, container)
                st.rerun()
        elif st.button("New session", width="stretch"):
            reset_conversation()
            st.rerun()


def _render_quick_actions(conversation: Conversation, container: AppContainer) -> None:
    """Preset questions (one click) and the automated customer demo."""
    catalog = container.scenarios
    with st.expander("Suggested questions and automated demo", expanded=not conversation.messages):
        st.caption("Click a question to send it as the customer.")
        columns = st.columns(2)
        for index, question in enumerate(catalog.preset_questions):
            if columns[index % 2].button(question, key=f"preset_{index}", width="stretch"):
                conversation.pending = [question]
                st.rerun()

        st.divider()
        titles = {s.id: s.title for s in catalog.scenarios}
        scenario_id = st.selectbox(
            "Automated customer scenario",
            options=list(titles),
            format_func=titles.get,
            key="scenario_choice",
        )
        scenario = catalog.get(scenario_id)
        if scenario.mode == "llm" and container.llm is None:
            note = " No API key is set, so a prepared fallback conversation is used."
        elif scenario.mode == "llm":
            note = " The customer's messages are written live by the LLM."
        else:
            note = " Fixed script, identical on every run."
        st.caption(scenario.description + note)
        if st.button("Run automated customer demo", type="primary"):
            reset_conversation()
            fresh = get_conversation()
            fresh.scenario_id = scenario.id
            fresh.autoplay = True
            st.rerun()


def _next_automated_prompt(conversation: Conversation, container: AppContainer) -> str | None:
    """Return the next customer message from a queued preset or the simulated customer."""
    if conversation.pending:
        return conversation.pending.pop(0)
    if not conversation.autoplay:
        return None

    scenario = container.scenarios.get(conversation.scenario_id)
    time.sleep(_AUTOPLAY_PAUSE_SECONDS)
    if conversation.autoplay_turn >= scenario.max_turns:
        _end_session(conversation, container)  # conversation finished: wrap up the call
        st.rerun()
    with st.spinner("The simulated customer is typing"):
        message = container.customer_simulator.next_message(
            scenario, conversation.messages, conversation.autoplay_turn
        )
    conversation.autoplay_turn += 1
    return message


def _handle_prompt(prompt: str, conversation: Conversation, container: AppContainer) -> None:
    _render_message(ChatMessage("user", prompt))
    with st.chat_message("assistant"):
        with st.spinner("Thinking"):
            turn = container.chat_service.respond(prompt, conversation.messages)
        st.markdown(safe_markdown(turn.answer))
        titles = tuple(
            dict.fromkeys(r.document.title for r in turn.retrieved if r.document.id in turn.sources)
        )
        if titles:
            st.caption("Sources: " + ", ".join(titles))

    # Store the sanitised text (card numbers and secrets masked), never the raw input.
    conversation.messages.append(ChatMessage("user", turn.sanitized_query or prompt))
    conversation.messages.append(ChatMessage("assistant", turn.answer, titles))
    conversation.sentiments.append(turn.sentiment)
    conversation.traces.record(prompt, turn)
    if turn.guardrail:
        conversation.guardrail_events.append(turn.guardrail)
    if turn.handover:
        conversation.handover_requested = True
    st.rerun()  # refresh sidebar metrics with the new turn


def render_chat(conversation: Conversation, container: AppContainer) -> None:
    if not conversation.messages and not conversation.ended:
        with st.chat_message("assistant"):
            st.write(
                "Hello, I am the virtual assistant. I can help with billing, payments, "
                "outages and moving home."
            )
    for message in conversation.messages:
        _render_message(message)

    prompt = st.chat_input(
        "Type your question", disabled=conversation.ended or conversation.autoplay
    )
    if not prompt and not conversation.ended:
        prompt = _next_automated_prompt(conversation, container)

    if prompt:
        _handle_prompt(prompt, conversation, container)
    elif not conversation.ended:
        _render_quick_actions(conversation, container)


def render_summary(conversation: Conversation) -> None:
    summary = conversation.summary
    if not (conversation.ended and summary):
        return
    st.divider()
    st.subheader("Post-call summary")
    st.caption("Detected intent")
    st.markdown(f"#### {safe_markdown(summary.intent)}")

    col_a, col_b = st.columns(2)
    col_a.metric("Average sentiment", f"{conversation.avg_sentiment:+.2f}")
    col_b.metric("Status", "Resolved" if summary.resolved else "Needs follow-up")
    st.info(safe_markdown(f"**Summary.** {summary.summary}"))
    st.success(safe_markdown(f"**Next best action.** {summary.next_best_action}"))
    if conversation.handover_requested:
        st.warning("A human handover was requested during this session.")

    export = {
        "summary": asdict(summary),
        "transcript": [asdict(m) for m in conversation.messages],
        "sentiment_scores": [s.score for s in conversation.sentiments],
        "guardrail_events": conversation.guardrail_events,
    }
    st.download_button(
        "Download session report (JSON)",
        data=json.dumps(export, indent=2),
        file_name="support_assist_session_report.json",
        mime="application/json",
    )
