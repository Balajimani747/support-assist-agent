"""Streamlit page composition."""

from __future__ import annotations

import logging

import streamlit as st

from support_assist.config_files import ConfigError
from support_assist.container import AppContainer, build_container
from support_assist.settings import Settings, configure_logging
from support_assist.ui.chat_view import render_chat, render_header, render_summary
from support_assist.ui.sidebar import render_sidebar
from support_assist.ui.state import get_conversation

logger = logging.getLogger(__name__)

_CSS = """
<style>
  footer {visibility: hidden;}
  .block-container {padding-top: 2rem; max-width: 1100px;}
  h1 {font-weight: 650; letter-spacing: -0.01em; margin-bottom: 0;}
  .subtitle {color: #5B6776; margin-bottom: 1.25rem; font-size: 0.95rem;}
  [data-testid="stMetricLabel"] {color: #5B6776;}
  section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {font-size: 1rem;}
  .status-row {font-size: 0.85rem; line-height: 1.7; color: #1B2430;}
  .status-row span {color: #5B6776;}
</style>
"""


@st.cache_resource(show_spinner="Loading embedding model and connecting to ChromaDB")
def _get_container() -> AppContainer:
    """Built once per server process and shared by all sessions (stateless components only)."""
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    return build_container(settings)


def run() -> None:
    st.set_page_config(page_title="Support Assist Agent", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    try:
        container = _get_container()
    except ConfigError as exc:  # configuration problems carry a safe, actionable message
        st.error(f"Configuration problem: {exc}")
        st.stop()
    except Exception:
        logger.exception("Application failed to start")
        st.error(
            "The application could not start. Check that the embedding model is available and "
            "review the server logs for details."
        )
        st.stop()

    conversation = get_conversation()
    render_sidebar(container, conversation)
    render_header(conversation, container)
    render_chat(conversation, container)
    render_summary(conversation)
