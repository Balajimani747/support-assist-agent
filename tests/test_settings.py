import pytest

from support_assist.config_files import ConfigError
from support_assist.settings import Settings


def test_defaults_without_env(monkeypatch):
    for var in ("GROQ_API_KEY", "GROQ_MODEL", "TOP_K", "CHROMA_MODE", "API_KEY"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings.from_env()
    assert settings.llm_enabled is False
    assert settings.chroma_mode in {"memory", "persistent", "http"}


def test_reads_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("TOP_K", "5")
    monkeypatch.setenv("CHROMA_MODE", "HTTP")
    monkeypatch.setenv("CHROMA_PORT", "9000")
    monkeypatch.setenv("CHROMA_SSL", "true")
    settings = Settings.from_env()
    assert settings.llm_enabled and settings.top_k == 5
    assert (settings.chroma_mode, settings.chroma_port, settings.chroma_ssl) == ("http", 9000, True)


def test_invalid_chroma_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("CHROMA_MODE", "cloud")
    with pytest.raises(ConfigError):
        Settings.from_env()
