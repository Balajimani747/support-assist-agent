"""Verifies the live-check logic offline, using a scripted model that behaves like a good one."""

from support_assist.container import build_container
from support_assist.live_check import run_checks
from support_assist.settings import Settings
from tests.conftest import FakeEmbedder, ScriptedLLM


def test_live_check_logic_passes_with_a_well_behaved_model():
    container = build_container(Settings(), FakeEmbedder(), llm=ScriptedLLM())
    checks = run_checks(container)
    failed = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
    assert not failed, failed
    assert len(checks) >= 20
