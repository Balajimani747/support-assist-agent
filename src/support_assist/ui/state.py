"""Typed per-browser-session state stored in `st.session_state`."""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from support_assist.models import CallSummary, ChatMessage, Sentiment
from support_assist.observability import TraceLog

_KEY = "conversation"


@dataclass
class Conversation:
    messages: list[ChatMessage] = field(default_factory=list)
    sentiments: list[Sentiment] = field(default_factory=list)
    traces: TraceLog = field(default_factory=TraceLog)
    summary: CallSummary | None = None
    ended: bool = False
    pending: list[str] = field(default_factory=list)  # queued customer messages
    autoplay: bool = False  # True while the simulated demo customer is running
    scenario_id: str = ""
    autoplay_turn: int = 0
    handover_requested: bool = False
    guardrail_events: list[str] = field(default_factory=list)

    @property
    def avg_sentiment(self) -> float:
        if not self.sentiments:
            return 0.0
        return sum(s.score for s in self.sentiments) / len(self.sentiments)


    @property
    def escalation_recommended(self) -> bool:
        """True when a human agent should be alerted: handover asked, or mood clearly worsening."""
        if self.handover_requested:
            return True
        scores = [s.score for s in self.sentiments]
        if not scores:
            return False
        sustained = len(scores) >= 2 and scores[-1] <= -0.4 and scores[-2] <= -0.4
        return scores[-1] <= -0.7 or sustained


def get_conversation() -> Conversation:
    if _KEY not in st.session_state:
        st.session_state[_KEY] = Conversation()
    return st.session_state[_KEY]


def reset_conversation() -> None:
    st.session_state[_KEY] = Conversation()
