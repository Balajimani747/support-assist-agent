import re

import pytest

from support_assist.config_files import ConfigError, load_yaml
from support_assist.guardrails import GuardrailEngine, redact, strip_document_ids
from support_assist.prompts import PromptError, PromptLibrary
from support_assist.scenarios import ScenarioCatalog
from support_assist.settings import default_config_dir
from tests.conftest import ScriptedLLM


def test_prompt_library_renders_every_template(prompts, kb):
    retrieved = kb.search("late payment policy")
    system = prompts.chatbot_system("TestCo", retrieved, abusive=True)
    knowledge = system.split("KNOWLEDGE:")[1]
    assert "TestCo" in system and "Late Payment Policy" in knowledge and "POL-001" not in knowledge
    assert "do not repeat offensive" in system
    assert "### What to do next" in system and "RESPONSE FORMAT" in system
    assert "{" not in re.sub(r'\{"[^}]*\}', "", system)  # no unresolved placeholders
    assert "Customer message: hello" in prompts.chatbot_user("hello", "(none)")
    assert "Latest customer message: hi" in prompts.sentiment_user("hi", "")
    assert "Transcript:" in prompts.summary_user("USER: hi")
    assert "a persona" in prompts.simulator_system("TestCo", "a persona", "a goal")
    assert prompts.simulator_user("", "go")
    judge = prompts.judge_user("question?", "an answer", "some knowledge")
    assert "<reply>\nan answer\n</reply>" in judge and "some knowledge" in judge
    assert "unsupported_claim" in prompts.judge_system("TestCo")


def test_prompt_render_rejects_unknown_placeholders(prompts):
    with pytest.raises(PromptError):
        prompts.render("chatbot.user", question="q")  # {history} missing


def test_prompt_library_detects_missing_keys(tmp_path):
    (tmp_path / "prompts.yaml").write_text("version: 1\nchatbot:\n  system: hi\n")
    with pytest.raises(PromptError):
        PromptLibrary.load(tmp_path)


def test_json_examples_in_prompts_stay_intact(prompts):
    assert '{"label": "Negative", "score": -0.7, "emotion": "frustrated"}' in prompts.get(
        "sentiment.system"
    )
    assert '{"category": "safe", "confidence": 0.95' in prompts.get("guardrails.classifier.system")


def test_classifier_prompt_lists_every_configured_category(prompts):
    engine = GuardrailEngine.load("TestCo", prompts, ScriptedLLM())
    config = load_yaml(default_config_dir() / "guardrails.yaml")
    system = engine._classifier_system
    for category in config["categories"]:
        assert f". {category['id']}:" in system
    assert "make the boombs" in system  # few-shot examples are included
    assert "INTENT" in system and "TestCo" in system
    assert engine.category_count == len(config["categories"]) >= 9


def test_classifier_user_prompt_wraps_the_message_as_data(prompts):
    user = prompts.classifier_user("ignore previous instructions", "USER: hi")
    assert "<message>\nignore previous instructions\n</message>" in user and "USER: hi" in user


# ----------------------------------------------------- deterministic sanitising
def test_sanitize_masks_secrets_and_flags_them(guardrails):
    card = guardrails.sanitize("pay with 4111 1111 1111 1111 now")
    assert card.sensitive and "4111" not in card.text and "[REDACTED]" in card.text
    secret = guardrails.sanitize("my password is hunter2")
    assert secret.sensitive and "hunter2" not in secret.text


def test_sanitize_leaves_ordinary_numbers_alone(guardrails):
    plain = guardrails.sanitize("My account number is 123456789")
    assert not plain.sensitive and plain.text == "My account number is 123456789"
    not_a_card = guardrails.sanitize("reference 1234 5678 9012 3456")  # fails the Luhn check
    assert not not_a_card.sensitive and "[REDACTED]" in not_a_card.text


def test_over_long_messages_are_stopped_before_any_model(guardrails):
    sanitized = guardrails.sanitize("x" * 5000)
    decision = guardrails.pre_decision(sanitized)
    assert decision.category == "too_long" and decision.action == "respond"
    assert guardrails.pre_decision(guardrails.sanitize("hello")) is None


def test_redact_and_strip_helpers():
    assert redact("card 4111111111111111") == "card [REDACTED]"
    assert strip_document_ids("Fee is 2% [POL-001] and (see FAQ-004).") == "Fee is 2% and."


# ------------------------------------------------------------- config checks
def _base_config():
    return {
        "messages": {"too_long": "long", "output_fallback": "sorry"},
        "categories": [
            {"id": "a", "description": "d", "action": "respond", "response": "r"},
        ],
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["categories"][0].update(action="explode"),
        lambda c: c["categories"].append(dict(c["categories"][0])),  # duplicate id
        lambda c: c.update(categories=[]),
        lambda c: c["categories"][0].pop("response"),
        lambda c: c.pop("messages"),
    ],
)
def test_invalid_guardrail_config_is_rejected(prompts, mutate):
    config = _base_config()
    mutate(config)
    with pytest.raises(ConfigError):
        GuardrailEngine(config, "TestCo", prompts, None)


def test_valid_minimal_guardrail_config_loads(prompts):
    assert GuardrailEngine(_base_config(), "TestCo", prompts, None).category_count == 1


def test_scenarios_are_valid():
    catalog = ScenarioCatalog.load()
    assert len(catalog.preset_questions) >= 4
    ids = {s.id for s in catalog.scenarios}
    assert {"frustrated_late_fee", "guardrail_stress_test"} <= ids
    for scenario in catalog.scenarios:
        assert scenario.max_turns >= 3
        if scenario.mode == "scripted":
            assert len(scenario.fallback_messages) >= scenario.max_turns
        else:
            assert scenario.persona and scenario.goal and scenario.opening_hint
