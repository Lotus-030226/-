"""Judges whether each cited guideline passage is about the candidate disease it supports (topic support).

Compares two run folders of the same arm (v1 retrieval vs hybrid). Local oMLX only; guideline text only.
Usage: uv run --extra rag python scripts/judge_citation_topic.py --arm D --runs A=outputs/rag/full/runs B=outputs/rag/runs_hybrid --out docs/results/rag/judge/citation_topic.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cmr.rag.clients import build_client_for_arm
from cmr.rag.judge import judge_claim
from cmr.rag.run import load_arms_config

NAMES = {
    "NOR": "a normal heart without cardiomyopathy, including normal reference values",
    "MINF": "ischaemic cardiomyopathy or myocardial infarction",
    "DCM": "dilated cardiomyopathy",
    "HCM": "hypertrophic cardiomyopathy",
    "RV": "arrhythmogenic right ventricular cardiomyopathy or right ventricular abnormality",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="D")
    ap.add_argument("--runs", nargs=2, required=True, help="LABEL=DIR LABEL=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--index-dir", type=Path, default=Path("data/rag/index"))
    args = ap.parse_args()
    cfg = load_arms_config()
    client = build_client_for_arm(cfg["arms"][args.arm], cfg.get("providers", {}), cfg.get("defaults", {}))
    model = str(cfg["arms"][args.arm]["model"])
    text_by_id = {}
    for line in (args.index_dir / "passages.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            text_by_id[p["passage_id"]] = p["text"]
    cache: dict[tuple[str, str], dict] = {}
    result: dict[str, dict] = {}
    for spec in args.runs:
        label, folder = spec.split("=", 1)
        rows = []
        for level in ("measurements_only", "with_classifier"):
            for line in (Path(folder) / f"{args.arm}_{level}.jsonl").read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                for cand in (rec.get("parsed") or {}).get("candidates", []) or []:
                    name = str(cand.get("name", "")).upper()
                    for pid in cand.get("citations", []) or []:
                        if name not in NAMES or pid not in text_by_id:
                            continue
                        key = (name, pid)
                        if key not in cache:
                            claim = f"The passage addresses {NAMES[name]}, including its diagnosis, evaluation or management."
                            res = judge_claim(client, claim, text_by_id[pid], model=model)
                            cache[key] = {"label": res.label, "flags": list(res.flags)}
                            print(label, name, pid, res.label, flush=True)
                        rows.append({"level": level, "candidate": name, "passage_id": pid, **cache[key]})
        c = Counter(r["label"] for r in rows)
        n = len(rows)
        result[label] = {"n_citations": n, "labels": dict(c),
                         "supported_rate": round(c["supported"] / n, 3) if n else None,
                         "supported_or_partial_rate": round((c["supported"] + c["partially"]) / n, 3) if n else None,
                         "rows": rows}
        print(label, "n", n, dict(c), flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print("CIT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
