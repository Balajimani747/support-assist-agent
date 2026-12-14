"""LLM access behind a small interface. Groq is the production provider."""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from support_assist.settings import Settings

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove inline <think>...</think> blocks that some reasoning models emit."""
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" in cleaned:  # opening tag omitted by the model
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def extract_json(text: str | None) -> dict | None:
    """Parse a JSON object out of model output, tolerating code fences and surrounding prose."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class LLMError(RuntimeError):
    """Raised when the provider call fails (network, auth, rate limit, timeout)."""


class LLMClient(Protocol):
    model_name: str
    last_error: str | None  # None while the most recent call succeeded

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str: ...


class GroqLLMClient:
    """LangChain `ChatGroq` wrapper: deterministic by default, with timeout, retries and health."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 2,
        reasoning_effort: str = "",
    ) -> None:
        from langchain_groq import ChatGroq

        self.model_name = model
        self.last_error: str | None = None
        kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self._llm = ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0.0,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        call_kwargs: dict = {}
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if json_mode:
            call_kwargs["response_format"] = {"type": "json_object"}
        runnable = self._llm.bind(**call_kwargs) if call_kwargs else self._llm
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        try:
            response = runnable.invoke(messages)
        except Exception as exc:
            if json_mode:  # some models reject JSON mode: retry once as plain text
                logger.info("JSON mode failed (%s); retrying without it", type(exc).__name__)
                return self.complete(system, user, temperature=temperature, json_mode=False)
            self.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
            logger.warning("Groq request failed: %s", type(exc).__name__)
            raise LLMError(str(exc)) from exc
        self.last_error = None
        return strip_reasoning(str(response.content))


def create_llm_client(
    settings: Settings, model: str | None = None, reasoning_effort: str | None = None
) -> LLMClient | None:
    """Return a Groq client, or None when no API key is configured."""
    if not settings.llm_enabled:
        logger.warning(
            "GROQ_API_KEY not set (env file: %s): running with the offline fallback responder",
            settings.env_file or "none found",
        )
        return None
    return GroqLLMClient(
        api_key=settings.groq_api_key,
        model=model or settings.groq_model,
        timeout=settings.llm_timeout_seconds,
        reasoning_effort=(
            settings.groq_reasoning_effort if reasoning_effort is None else reasoning_effort
        ),
    )
