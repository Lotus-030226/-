"""Calibrates the support judge on built pairs, then judges the drafted recommendation table.

Local oMLX only. Guideline text only (no patient data). Usage:
  uv run --extra rag python scripts/run_judge_calibration.py --out docs/results/rag/judge --arm D
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from cmr.rag.clients import build_client_for_arm
from cmr.rag.judge import calibrate, judge_claim, make_calibration_pairs
from cmr.rag.run import load_arms_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", default="D")
    ap.add_argument("--n-passages", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--table", type=Path, default=Path("docs/results/rag/table/table_v1.json"))
    ap.add_argument("--index-dir", type=Path, default=Path("data/rag/index"))
    args = ap.parse_args()

    cfg = load_arms_config()
    client = build_client_for_arm(cfg["arms"][args.arm], cfg.get("providers", {}), cfg.get("defaults", {}))
    model = str(cfg["arms"][args.arm]["model"])
    passages = [json.loads(line) for line in (args.index_dir / "passages.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = [p for p in passages if 120 <= p["token_count"] <= 350 and p["page"] > 3 and any(ch.isdigit() for ch in p["text"])]
    rng = random.Random(args.seed)
    chosen = rng.sample(pool, args.n_passages)
    pairs = make_calibration_pairs([(p["doc_id"], p["text"]) for p in chosen], rng)
    rep = calibrate(client, pairs, model=model)
    args.out.mkdir(parents=True, exist_ok=True)
    cal = {"n": rep.n, "accuracy": rep.accuracy, "confusion": rep.confusion}
    (args.out / "calibration.json").write_text(json.dumps(cal, ensure_ascii=False, indent=1))
    print("CAL", json.dumps(cal, ensure_ascii=False), flush=True)

    table = json.loads(args.table.read_text(encoding="utf-8"))
    by_id = {p["passage_id"]: p["text"] for p in passages}
    rows = []
    for it in table:
        res = judge_claim(client, it["recommendation"], by_id[it["passage_id"]], model=model)
        rows.append({**it, "judge_label": res.label, "judge_quote": res.quote, "judge_reason": res.reason, "judge_flags": list(res.flags)})
        print(it["id"], res.label, flush=True)
    (args.out / "table_judged.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("TABLE_LABELS", dict(Counter(r["judge_label"] for r in rows)), flush=True)
    print("JUDGE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
