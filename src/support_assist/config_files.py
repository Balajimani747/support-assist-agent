"""Loading of the YAML files in `config/`."""

from __future__ import annotations

from pathlib import Path

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file or setting is missing, malformed or invalid."""


def load_yaml(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a YAML mapping")
    return data
