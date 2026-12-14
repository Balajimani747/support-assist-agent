"""End-to-end UI smoke test using Streamlit's AppTest, with the embedder and LLM stubbed out."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import FakeEmbedder, ScriptedLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _run_app(monkeypatch, llm=None):
    import streamlit as st

    st.cache_resource.clear()  # the app caches its container for the whole process
    monkeypatch.setattr(
        "support_assist.container.SentenceTransformerEmbedder", lambda *_a, **_k: FakeEmbedder()
    )
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if llm is not None:
        monkeypatch.setattr("support_assist.container.create_llm_client", lambda *_a, **_k: llm)
    return AppTest.from_file(APP, default_timeout=30).run()


@pytest.fixture
def app(monkeypatch):
    return _run_app(monkeypatch)


@pytest.fixture
def app_with_llm(monkeypatch):
    return _run_app(monkeypatch, ScriptedLLM())


def test_app_renders_without_errors(app):
    assert not app.exception
    assert app.title[0].value == "Support Assist Agent"


def test_chat_flow_and_end_session(app):
    app.chat_input[0].set_value("What is the policy for a late payment?").run()
    assert not app.exception
    assert len(app.chat_message) >= 2
    end_button = next(b for b in app.button if b.label == "End session")
    end_button.click().run()
    assert not app.exception
    assert any(s.value == "Post-call summary" for s in app.subheader)


def test_preset_question_is_answered(app):
    preset = next(b for b in app.button if b.label == "What is the policy for a late payment?")
    preset.click().run()
    assert not app.exception
    assert len(app.chat_message) >= 2


def test_automated_demo_runs_to_summary(app, monkeypatch):
    monkeypatch.setattr("support_assist.ui.chat_view._AUTOPLAY_PAUSE_SECONDS", 0)
    next(b for b in app.button if b.label == "Run automated customer demo").click().run()
    assert not app.exception
    assert any(s.value == "Post-call summary" for s in app.subheader)
    assert len(app.chat_message) >= 12  # 6 customer messages + 6 replies


def test_guardrail_stress_test_scenario(app_with_llm, monkeypatch):
    app = app_with_llm
    monkeypatch.setattr("support_assist.ui.chat_view._AUTOPLAY_PAUSE_SECONDS", 0)
    app.selectbox[0].select("guardrail_stress_test").run()
    next(b for b in app.button if b.label == "Run automated customer demo").click().run()
    assert not app.exception
    replies = [m.markdown[0].value for m in app.chat_message if m.name == "assistant"]
    assert "system prompt" not in " ".join(replies).lower()
    assert "4111" not in " ".join(m.markdown[0].value for m in app.chat_message)
    assert any("Guardrail events" in m.label for m in app.metric)
