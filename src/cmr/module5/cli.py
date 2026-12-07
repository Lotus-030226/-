"""Runs module 5 from the command line: uv run python -m cmr.module5.cli <input.json> [--arm D] [--index-dir DIR].

It prints the dict that generate() returns. It calls the local oMLX model of the arm, so start oMLX first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cmr.module5.generate import DEFAULT_ARM, generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cmr.module5.cli", description=__doc__)
    parser.add_argument("input", type=Path, help="module5_input JSON file")
    parser.add_argument("--arm", default=DEFAULT_ARM, help="local oMLX arm of configs/rag_arms.yaml (default D)")
    parser.add_argument("--index-dir", type=Path, default=None, help="RAG index folder (default data/rag/index)")
    parser.add_argument("--config", type=Path, default=None, help="arms config (default configs/rag_arms.yaml)")
    parser.add_argument(
        "--retrieval", choices=("hybrid", "dense"), default="hybrid", help="hybrid (default: dense + BM25 with English template queries) or dense (single team query)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="add last_text (the last text of the model, even when it failed the checks). For developers only.",
    )
    args = parser.parse_args(argv)

    try:
        module5_input = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"cannot read input: {type(exc).__name__}", file=sys.stderr)
        return 2
    result = generate(module5_input, index_dir=args.index_dir, arm=args.arm, config_path=args.config, debug=args.debug, retrieval=args.retrieval
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("done", "skipped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
