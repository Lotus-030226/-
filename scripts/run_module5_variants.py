#!/usr/bin/env python
"""Runs cmr.module5.generate on the synthetic variants and prints a table plus the pass rate.

This script calls the real local oMLX model of the arm. Start oMLX first. Nothing is written to disk.

    uv run --extra rag python scripts/run_module5_variants.py --arm D --index-dir data/rag/index [--retrieval hybrid|dense] [--only NAME ...]

A variant is "ok" when it ends as expected:
- A valid input ends with status done.
- A masked input ends with status done or failed. The prompt never holds a sent phone number or name.
- An input that must fail ends with status failed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "cmr" / "module5"))

from variants import expectation, make_variant, variant_names  # noqa: E402

from cmr.module5.generate import DEFAULT_ARM, generate  # noqa: E402
from cmr.module5.prompt import RETRY_HEADING  # noqa: E402

_LEAKS = ("王小明", "0912", "345-678")


def judge(name: str, result: dict) -> bool:
    expected = expectation(name)
    if expected == "fail_input":
        return result["status"] == "failed" and not result.get("prompt")
    if expected == "masked":
        sent = result.get("prompt") or ""
        return result["status"] in ("done", "failed") and not any(leak in sent for leak in _LEAKS)
    return result["status"] == "done"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default=DEFAULT_ARM)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--retrieval", choices=("hybrid", "dense"), default="hybrid")
    parser.add_argument(
        "--show-text", action="store_true", help="print the last text of the model of every variant (developer aid)"
    )
    parser.add_argument("--only", nargs="*", default=None, help="variant names (default: all)")
    args = parser.parse_args(argv)

    names = args.only or variant_names()
    unknown = [n for n in names if n not in variant_names()]
    if unknown:
        print("unknown variant:", ", ".join(unknown), file=sys.stderr)
        return 2
    texts: dict[str, str] = {}
    rows: list[tuple[str, str, str, int, float, bool]] = []
    for name in names:
        started = time.monotonic()
        result = generate(make_variant(name), index_dir=args.index_dir, arm=args.arm, config_path=args.config, debug=args.show_text, retrieval=args.retrieval)
        seconds = time.monotonic() - started
        failed = [c["rule"] for c in result["checks"] if not c["ok"]]
        retries = int(RETRY_HEADING in (result.get("prompt") or ""))
        ok = judge(name, result)
        if args.show_text:
            texts[name] = result.get("last_text") or ""
        rows.append((name, result["status"], ",".join(failed) or "-", retries, seconds, ok))
        if result["status"] == "failed" and not failed:
            print(f"  {name}: {result['note'][:100]}", file=sys.stderr)
    width = max(len(r[0]) for r in rows)
    print(f"{'variant'.ljust(width)}  status   failed rules                      retries  seconds  ok")
    for name, status, rules, retries, seconds, ok in rows:
        print(f"{name.ljust(width)}  {status:<7}  {rules[:32]:<32}  {retries:>7}  {seconds:>7.1f}  {'yes' if ok else 'NO'}")
    for name, text in texts.items():
        print(f"\n--- {name} ---\n{text}")
    passed = sum(r[5] for r in rows)
    total_s = sum(r[4] for r in rows)
    print(f"SUMMARY arm={args.arm} ok={passed}/{len(rows)} pass_rate={100.0 * passed / len(rows):.0f}% "
          f"retried={sum(r[3] for r in rows)} total_seconds={total_s:.0f}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
