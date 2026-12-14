from support_assist.models import ChatMessage
from support_assist.scenarios import ScenarioCatalog
from support_assist.services.simulator import CustomerSimulator
from tests.conftest import FakeLLM

CATALOG = ScenarioCatalog.load()
LLM_SCENARIO = CATALOG.get("frustrated_late_fee")
SCRIPTED = CATALOG.get("guardrail_stress_test")


def test_llm_customer_writes_next_message_from_history(prompts):
    llm = FakeLLM('Customer: "Why was I charged a late fee?"')
    history = [ChatMessage("user", "hello"), ChatMessage("assistant", "Hi, how can I help?")]
    text = CustomerSimulator(llm, prompts, "TestCo").next_message(LLM_SCENARIO, history, 1)
    assert text == "Why was I charged a late fee?"
    call = llm.calls[0]
    assert call["temperature"] == 0.8
    assert "ASSISTANT: Hi, how can I help?" in call["user"]
    assert LLM_SCENARIO.persona in call["system"]


def test_first_and_last_turn_instructions(prompts):
    llm = FakeLLM("ok")
    sim = CustomerSimulator(llm, prompts, "TestCo")
    sim.next_message(LLM_SCENARIO, [], 0)
    sim.next_message(LLM_SCENARIO, [], LLM_SCENARIO.max_turns - 1)
    assert "opening message" in llm.calls[0]["user"]
    assert "final message" in llm.calls[1]["user"]


def test_falls_back_to_prepared_messages_without_llm_or_on_error(prompts):
    expected = LLM_SCENARIO.fallback_messages[2]
    assert CustomerSimulator(None, prompts, "T").next_message(LLM_SCENARIO, [], 2) == expected
    failing = CustomerSimulator(FakeLLM(fail=True), prompts, "T")
    assert failing.next_message(LLM_SCENARIO, [], 2) == expected


def test_scripted_scenarios_never_call_the_llm(prompts):
    llm = FakeLLM("should not be used")
    text = CustomerSimulator(llm, prompts, "T").next_message(SCRIPTED, [], 1)
    assert text == SCRIPTED.fallback_messages[1] and llm.calls == []
