"""Reading documents from files (JSON, Markdown, text) and splitting long text into chunks."""

from __future__ import annotations

import json
import re
from pathlib import Path

from support_assist.config_files import ConfigError
from support_assist.models import Document

_SUPPORTED = {".json", ".md", ".txt"}


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Split text on paragraph boundaries into chunks of roughly `max_chars` characters."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = current[-overlap:].strip() + "\n\n" if overlap else ""
        current = f"{current}{paragraph}\n\n" if paragraph else current
        while len(current) > max_chars * 2:  # a single very long paragraph
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap :]
    if current.strip():
        chunks.append(current.strip())
    return [c.strip() for c in chunks if c.strip()]


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-").lower() or "doc"


def _from_json(path: Path) -> list[Document]:
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
        return [Document(id=r["id"], title=r["title"], text=r["text"]) for r in records]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ConfigError(
            f"{path} must be a JSON list of objects with id, title and text ({exc!r})"
        ) from exc


def _from_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8")
    heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = heading.group(1).strip() if heading else path.stem.replace("_", " ").replace("-", " ")
    stem = _slug(path.stem)
    return [
        Document(id=f"{stem}-{index:03d}", title=title, text=chunk)
        for index, chunk in enumerate(chunk_text(text), start=1)
    ]


def load_documents(path: Path) -> list[Document]:
    """Load a JSON file, a Markdown/text file or a folder of them (recursively)."""
    if not path.exists():
        raise ConfigError(f"Path not found: {path}")
    files = (
        sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in _SUPPORTED)
        if path.is_dir()
        else [path]
    )
    documents: list[Document] = []
    for file in files:
        suffix = file.suffix.lower()
        if suffix not in _SUPPORTED:
            raise ConfigError(f"Unsupported file type {suffix!r}. Use .json, .md or .txt")
        documents.extend(_from_json(file) if suffix == ".json" else _from_text(file))
    if not documents:
        raise ConfigError(f"No documents found in {path}")
    return documents
