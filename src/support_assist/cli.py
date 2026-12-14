"""Command line tools:  support-assist ingest [PATH] [--reset]   |   support-assist live-check"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from support_assist.config_files import ConfigError
from support_assist.settings import Settings, configure_logging


def _ingest(args: argparse.Namespace) -> int:
    from support_assist.container import build_knowledge_base
    from support_assist.knowledge import load_documents

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    # Seeding is skipped here: ingest decides what goes into the collection.
    knowledge = build_knowledge_base(replace(settings, seed_sample_data=False))
    source = Path(args.path) if args.path else Path(settings.config_dir) / "knowledge_base.json"
    documents = load_documents(source)
    if args.reset:
        knowledge.reset()
        print("Existing documents removed.")
    knowledge.add_documents(documents)
    print(f"Ingested {len(documents)} document(s) from {source}")
    print(f"Collection '{settings.chroma_collection}' now holds {knowledge.count()} document(s) "
          f"in {knowledge.description}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support-assist", description="Support Assist Agent command line tools")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Load documents (.json, .md, .txt or a folder) into ChromaDB")
    ingest.add_argument("path", nargs="?", help="File or folder (default: config/knowledge_base.json)")
    ingest.add_argument("--reset", action="store_true", help="Remove existing documents first")
    sub.add_parser("live-check", help="End-to-end test against the real LLM (needs GROQ_API_KEY)")
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            return _ingest(args)
        from support_assist.live_check import main as live_check_main

        return live_check_main()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
