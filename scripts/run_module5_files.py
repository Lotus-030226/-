"""Runs module 5 on a folder of module5_input JSON files and prints a result table.

Needs the local oMLX server (loopback only). One model at a time.

Usage: uv run --extra rag python scripts/run_module5_files.py <folder> --arm D --index-dir data/rag/index [--retrieval hybrid|dense] [--show-text]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cmr.module5.check import failed_rules
from cmr.module5.generate import generate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arm", default="D")
    ap.add_argument("--index-dir", type=Path, default=Path("data/rag/index"))
    ap.add_argument("--retrieval", choices=("hybrid", "dense"), default="hybrid")
    ap.add_argument("--show-text", action="store_true")
    args = ap.parse_args()
    rows = []
    for path in sorted(args.folder.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        t0 = time.time()
        res = generate(data, arm=args.arm, index_dir=args.index_dir, retrieval=args.retrieval)
        dt = time.time() - t0
        failed = failed_rules(res.get("checks") or [])
        rows.append((path.stem, res["status"], ",".join(failed) or "-", dt, len(res.get("citations") or []), res.get("note", "")))
        if args.show_text and res.get("text"):
            print(f"--- {path.stem} ---\n{res['text']}\n", flush=True)
    print(f"{'file':40} {'status':8} {'failed rules':24} {'sec':>6} {'cit':>4}")
    for r in rows:
        print(f"{r[0][:40]:40} {r[1]:8} {r[2][:24]:24} {r[3]:6.1f} {r[4]:4d}  {r[5][:60]}")
    ok = sum(1 for r in rows if r[1] in ("done", "skipped"))
    print(f"SUMMARY files={len(rows)} ok={ok} done={sum(1 for r in rows if r[1]=='done')} skipped={sum(1 for r in rows if r[1]=='skipped')} failed={sum(1 for r in rows if r[1]=='failed')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
