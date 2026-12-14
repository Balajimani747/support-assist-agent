"""Application settings (environment variables / .env) and logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from support_assist.config_files import ConfigError

try:  # python-dotenv is a local-development convenience
    from dotenv import find_dotenv, load_dotenv
except ImportError:  # pragma: no cover
    find_dotenv = load_dotenv = None

CHROMA_MODES = ("memory", "persistent", "http")


def default_config_dir() -> Path:
    """`./config` if it exists, otherwise the `config/` folder next to `src/` (source checkout)."""
    local = Path.cwd() / "config"
    return local if local.is_dir() else Path(__file__).resolve().parents[2] / "config"


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    company_name: str = "BrightGrid Energy"

    # LLM (Groq)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_reasoning_effort: str = ""  # e.g. "none" for qwen/qwen3.8-27b; empty = not sent
    llm_timeout_seconds: float = 30.0
    # Optional separate (smaller, faster) model for guardrail decisions; empty = same as above
    guardrail_model: str = ""
    guardrail_reasoning_effort: str = ""

    # Retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 3
    min_dense_similarity: float = 0.25

    # ChromaDB: memory (demo), persistent (local folder) or http (remote Chroma server)
    chroma_mode: str = "memory"
    chroma_path: str = "./chroma_data"
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_ssl: bool = False
    chroma_token: str = ""
    chroma_collection: str = "knowledge_base"
    seed_sample_data: bool = True  # load config/knowledge_base.json when the collection is empty

    # API
    api_key: str = ""  # when set, /v1 endpoints require the X-API-Key header
    cors_origins: str = ""  # comma-separated list

    # Misc
    config_dir: str = field(default_factory=lambda: str(default_config_dir()))
    log_level: str = "INFO"
    env_file: str = ""  # path of the .env file that was loaded, if any

    @property
    def llm_enabled(self) -> bool:
        return bool(self.groq_api_key)

    @classmethod
    def from_env(cls) -> Settings:
        env_file = ""
        if load_dotenv is not None and find_dotenv is not None:
            env_file = find_dotenv(usecwd=True) or find_dotenv()
            if env_file:
                load_dotenv(env_file)
        d = cls()
        mode = os.getenv("CHROMA_MODE", d.chroma_mode).strip().lower()
        if mode not in CHROMA_MODES:
            raise ConfigError(f"CHROMA_MODE must be one of {CHROMA_MODES}, got {mode!r}")
        return cls(
            company_name=os.getenv("COMPANY_NAME", d.company_name),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", d.groq_model),
            groq_reasoning_effort=os.getenv("GROQ_REASONING_EFFORT", "").strip().lower(),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", d.llm_timeout_seconds)),
            guardrail_model=os.getenv("GUARDRAIL_MODEL", "").strip(),
            guardrail_reasoning_effort=os.getenv("GUARDRAIL_REASONING_EFFORT", "").strip().lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", d.embedding_model),
            top_k=int(os.getenv("TOP_K", d.top_k)),
            min_dense_similarity=float(os.getenv("MIN_DENSE_SIMILARITY", d.min_dense_similarity)),
            chroma_mode=mode,
            chroma_path=os.getenv("CHROMA_PATH", d.chroma_path),
            chroma_host=os.getenv("CHROMA_HOST", d.chroma_host),
            chroma_port=int(os.getenv("CHROMA_PORT", d.chroma_port)),
            chroma_ssl=_bool("CHROMA_SSL", d.chroma_ssl),
            chroma_token=os.getenv("CHROMA_TOKEN", "").strip(),
            chroma_collection=os.getenv("CHROMA_COLLECTION", d.chroma_collection),
            seed_sample_data=_bool("SEED_SAMPLE_DATA", d.seed_sample_data),
            api_key=os.getenv("API_KEY", "").strip(),
            cors_origins=os.getenv("CORS_ORIGINS", "").strip(),
            config_dir=os.getenv("CONFIG_DIR", d.config_dir),
            log_level=os.getenv("LOG_LEVEL", d.log_level).upper(),
            env_file=env_file,
        )


def configure_logging(level: str = "INFO") -> None:
    """Basic logging. Customer message text is never logged anywhere in the code base."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    root.setLevel(level)
