"""Demo scenarios and preset questions, loaded from `scenarios.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from support_assist.config_files import ConfigError, load_yaml
from support_assist.settings import default_config_dir


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    description: str
    mode: str  # "llm": an LLM plays the customer; "scripted": fixed messages (deterministic)
    max_turns: int
    persona: str
    goal: str
    opening_hint: str
    fallback_messages: tuple[str, ...]  # used when mode is "scripted" or the LLM is unavailable


@dataclass(frozen=True)
class ScenarioCatalog:
    preset_questions: tuple[str, ...]
    scenarios: tuple[Scenario, ...]

    def get(self, scenario_id: str) -> Scenario:
        for scenario in self.scenarios:
            if scenario.id == scenario_id:
                return scenario
        raise KeyError(scenario_id)

    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> ScenarioCatalog:
        folder = Path(config_dir) if config_dir else default_config_dir()
        data = load_yaml(folder / "scenarios.yaml")
        try:
            scenarios = tuple(
                Scenario(
                    id=s["id"],
                    title=s["title"],
                    description=s["description"].strip(),
                    mode=s.get("mode", "llm"),
                    max_turns=int(s["max_turns"]),
                    persona=s.get("persona", "").strip(),
                    goal=s.get("goal", "").strip(),
                    opening_hint=s.get("opening_hint", "").strip(),
                    fallback_messages=tuple(s["fallback_messages"]),
                )
                for s in data["scenarios"]
            )
            presets = tuple(data["preset_questions"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid scenarios configuration: {exc!r}") from exc
        for s in scenarios:
            if s.mode not in ("llm", "scripted"):
                raise ConfigError(f"Scenario {s.id}: mode must be 'llm' or 'scripted'")
            if not s.fallback_messages:
                raise ConfigError(f"Scenario {s.id}: fallback_messages must not be empty")
        if not scenarios:
            raise ConfigError("scenarios.yaml defines no scenarios")
        return cls(preset_questions=presets, scenarios=scenarios)
