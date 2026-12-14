"""LangSmith tracing: spans are emitted for a chat turn, and the helpers behave when it is off."""

from unittest.mock import MagicMock

import langsmith

from support_assist.guardrails import GuardrailEngine
from support_assist.observability import traced, tracing_enabled, tracing_status
from support_assist.services.chat import ChatService
from support_assist.services.sentiment import SentimentAnalyzer
from tests.conftest import ScriptedLLM


def test_status_reflects_environment(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert not tracing_enabled() and "off" in tracing_status()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert not tracing_enabled()  # a key is also required
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "support_assist-demo")
    assert tracing_enabled() and tracing_status() == "LangSmith (project support_assist-demo)"


def test_traced_functions_work_normally_when_tracing_is_off():
    @traced("unit")
    def add(a, b):
        return a + b

    assert add(1, 2) == 3


def test_chat_turn_emits_nested_spans(kb, prompts):
    llm = ScriptedLLM()
    service = ChatService(
        kb, llm, SentimentAnalyzer(llm, prompts), prompts,
        GuardrailEngine.load("TestCo", prompts, llm), "TestCo",
    )
    client = MagicMock()
    with langsmith.tracing_context(enabled=True, client=client, project_name="support_assist-test"):
        service.respond("What is the policy for a late payment?", [])

    runs = [call.kwargs for call in client.create_run.call_args_list]
    names = {r.get("name") for r in runs}
    assert {
        "chat_turn", "guardrail_classify", "hybrid_retrieval", "sentiment", "guardrail_output_review"
    } <= names
    root = next(r for r in runs if r["name"] == "chat_turn")
    children = [r for r in runs if r["name"] != "chat_turn"]
    assert all(r.get("trace_id") == root.get("trace_id") for r in children)  # one trace, nested spans
    assert next(r for r in runs if r["name"] == "hybrid_retrieval")["run_type"] == "retriever"
