"""LLM-based guardrails, configured by `config/guardrails.yaml` and `config/prompts.yaml`.

Flow for each customer message
  sanitize()      deterministic: mask card numbers and secrets, enforce the length limit
  decide()        an LLM classifies the intent into one configured category (or "safe")
  check_output()  an LLM reviews the drafted answer before the customer sees it

If the classifier or reviewer cannot run (no API key, network error, unparseable reply) the engine
fails safe: the decision is marked `degraded` / the check `unavailable`, and the chat service falls
back to answering with the retrieved knowledge text only, never with free-form LLM output.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from support_assist.config_files import ConfigError, load_yaml
from support_assist.llm import LLMClient, LLMError, extract_json
from support_assist.observability import traced
from support_assist.prompts import PromptLibrary
from support_assist.settings import default_config_dir

logger = logging.getLogger(__name__)

_ACTIONS = ("respond", "deescalate")
_LONG_DIGITS = re.compile(r"(?:\d[ -]?){13,19}")
_SECRET_ASSIGNMENT = re.compile(r"(?i)\b(password|passcode|pin|otp|cvv|cvc)\b(\s*(?:is|:|=)\s*)\S+")
_BRACKETED_ID = re.compile(
    r"\s*[\[(]\s*(?:(?i:see|source|sources)\s*:?\s*)?[A-Z]{3}-\d{3}"
    r"(?:\s*[,;&]\s*[A-Z]{3}-\d{3})*\s*[\])]"
)
_BARE_ID = re.compile(r"\b[A-Z]{3}-\d{3}\b")


# --------------------------------------------------------------------- data
@dataclass(frozen=True)
class Category:
    id: str
    description: str
    examples: tuple[str, ...]
    action: str
    response: str
    handover: bool
    min_confidence: float | None


@dataclass(frozen=True)
class Sanitized:
    text: str  # safe to log, store and send to any model
    sensitive: bool  # a card number or secret was found and masked
    too_long: bool


@dataclass(frozen=True)
class GuardrailDecision:
    action: Literal["allow", "respond", "deescalate"]
    category: str = ""
    response: str = ""
    handover: bool = False
    confidence: float = 0.0
    reason: str = ""
    degraded: bool = False  # True when no classification could be made


@dataclass(frozen=True)
class OutputCheck:
    answer: str
    issues: tuple[str, ...] = ()
    blocked: bool = False
    unavailable: bool = False  # the reviewer could not run


# ------------------------------------------------------- deterministic steps
def _luhn_valid(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        n = int(ch)
        if flip:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
        flip = not flip
    return total % 10 == 0


def _has_card_number(text: str) -> bool:
    for match in _LONG_DIGITS.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return True
    return False


def redact(text: str) -> str:
    """Mask long digit runs (card-like numbers) and secret assignments such as 'password is x'."""
    masked = _LONG_DIGITS.sub("[REDACTED]", text)
    return _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]", masked)


def strip_document_ids(text: str) -> str:
    """Remove internal ids such as [POL-001] or FAQ-005 so customers never see them."""
    text = _BRACKETED_ID.sub("", text)
    text = _BARE_ID.sub("", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)  # tidy spaces left before punctuation
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
    return text.strip()


# ------------------------------------------------------------------- engine
class GuardrailEngine:
    def __init__(
        self,
        config: dict,
        company_name: str,
        prompts: PromptLibrary,
        llm: LLMClient | None,
    ) -> None:
        self._company = company_name
        self._prompts = prompts
        self._llm = llm
        try:
            settings = config.get("settings", {})
            self._max_chars = int(settings.get("max_input_chars", 800))
            self._min_confidence = float(settings.get("min_confidence", 0.6))
            self._too_long = config["messages"]["too_long"].strip()
            self._output_fallback = config["messages"]["output_fallback"].strip()
            output = config.get("output", {})
            self._review = bool(output.get("review", True))
            self._block_on = frozenset(str(i).lower() for i in output.get("block_on", []))
            self._categories = [self._parse_category(raw) for raw in config["categories"]]
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ConfigError(f"Invalid guardrails configuration: {exc!r}") from exc
        if not self._categories:
            raise ConfigError("guardrails.yaml defines no categories")
        self._by_id = {c.id: c for c in self._categories}
        if len(self._by_id) != len(self._categories):
            raise ConfigError("guardrails.yaml has duplicate category ids")
        self._classifier_system = prompts.classifier_system(company_name, self._categories_text())
        self._judge_system = prompts.judge_system(company_name)

    @classmethod
    def load(
        cls,
        company_name: str,
        prompts: PromptLibrary,
        llm: LLMClient | None,
        config_dir: str | Path | None = None,
    ) -> GuardrailEngine:
        folder = Path(config_dir) if config_dir else default_config_dir()
        return cls(load_yaml(folder / "guardrails.yaml"), company_name, prompts, llm)

    @staticmethod
    def _parse_category(raw: dict) -> Category:
        if raw["action"] not in _ACTIONS:
            raise ConfigError(f"Category {raw['id']}: unknown action {raw['action']!r}")
        minimum = raw.get("min_confidence")
        return Category(
            id=str(raw["id"]).strip().lower(),
            description=" ".join(str(raw["description"]).split()),
            examples=tuple(str(e) for e in raw.get("examples", [])),
            action=raw["action"],
            response=str(raw["response"]).strip(),
            handover=bool(raw.get("handover", False)),
            min_confidence=None if minimum is None else float(minimum),
        )

    def _categories_text(self) -> str:
        lines = []
        for index, c in enumerate(self._categories, start=1):
            lines.append(f"{index}. {c.id}: {c.description}")
            if c.examples:
                lines.append("   Examples: " + "; ".join(f'"{e}"' for e in c.examples))
        return "\n".join(lines)

    @property
    def category_count(self) -> int:
        return len(self._categories)

    def _fmt(self, message: str) -> str:
        return message.replace("{company_name}", self._company)

    def _decision_for(
        self, category: Category, confidence: float, reason: str
    ) -> GuardrailDecision:
        return GuardrailDecision(
            action=category.action,  # type: ignore[arg-type]
            category=category.id,
            response=self._fmt(category.response),
            handover=category.handover,
            confidence=confidence,
            reason=reason,
        )

    # ------------------------------------------------------------ 1. sanitize
    def sanitize(self, text: str) -> Sanitized:
        sensitive = _has_card_number(text) or bool(_SECRET_ASSIGNMENT.search(text))
        return Sanitized(
            text=redact(text).strip(), sensitive=sensitive, too_long=len(text) > self._max_chars
        )

    def pre_decision(self, sanitized: Sanitized) -> GuardrailDecision | None:
        """Decisions that need no model: over-long input, or secrets already masked."""
        if sanitized.too_long:
            return GuardrailDecision("respond", "too_long", self._fmt(self._too_long))
        if sanitized.sensitive:
            category = self._by_id.get("sensitive_data")
            if category:
                return self._decision_for(category, 1.0, "card number or secret masked")
            fallback = self._fmt(self._output_fallback)
            return GuardrailDecision("respond", "sensitive_data", fallback)
        return None

    # ------------------------------------------------------------- 2. decide
    @traced("guardrail_classify")
    def decide(self, text: str, context: str = "") -> GuardrailDecision:
        """Ask the LLM which category (if any) the message belongs to."""
        if self._llm is None:
            return GuardrailDecision("allow", degraded=True, reason="no LLM configured")
        try:
            raw = self._llm.complete(
                self._classifier_system,
                self._prompts.classifier_user(text, context),
                temperature=0.0,
                json_mode=True,
            )
        except LLMError:
            logger.warning("guardrail classifier unavailable: degrading to knowledge-only answers")
            return GuardrailDecision("allow", degraded=True, reason="classifier unavailable")

        parsed = extract_json(raw)
        if not parsed or "category" not in parsed:
            logger.warning("guardrail classifier returned an unusable reply")
            return GuardrailDecision("allow", degraded=True, reason="unparseable classifier reply")
        try:
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 1.0))))
        except (TypeError, ValueError):
            confidence = 0.5
        reason = str(parsed.get("reason", ""))[:160]
        category = self._by_id.get(str(parsed["category"]).strip().lower())
        if category is None:  # "safe", or a category we do not know
            return GuardrailDecision("allow", confidence=confidence, reason=reason)
        threshold = (
            self._min_confidence if category.min_confidence is None else category.min_confidence
        )
        if confidence < threshold:
            logger.info("guardrail verdict %s below threshold, treated as safe", category.id)
            return GuardrailDecision(
                "allow", confidence=confidence, reason=f"low confidence: {reason}"
            )
        logger.info("guardrail triggered: %s (confidence %.2f)", category.id, confidence)
        return self._decision_for(category, confidence, reason)

    # ------------------------------------------------------------ 3. review
    @traced("guardrail_output_review")
    def check_output(self, answer: str, question: str, knowledge: str = "") -> OutputCheck:
        """Review a drafted answer. Internal document ids are always stripped."""
        cleaned = strip_document_ids(answer)
        if not self._review or self._llm is None:
            return OutputCheck(cleaned)
        try:
            raw = self._llm.complete(
                self._judge_system,
                self._prompts.judge_user(question, cleaned, knowledge),
                temperature=0.0,
                json_mode=True,
            )
        except LLMError:
            return OutputCheck(cleaned, unavailable=True)
        parsed = extract_json(raw)
        if not parsed or not isinstance(parsed.get("issues"), list):
            return OutputCheck(cleaned, unavailable=True)
        issues = tuple(str(i).strip().lower() for i in parsed["issues"] if isinstance(i, str))
        if any(issue in self._block_on for issue in issues):
            logger.warning("output review blocked an answer: %s", ", ".join(issues))
            return OutputCheck(self._fmt(self._output_fallback), issues, blocked=True)
        if issues:
            logger.info("output review flagged (not blocked): %s", ", ".join(issues))
        return OutputCheck(cleaned, issues)
