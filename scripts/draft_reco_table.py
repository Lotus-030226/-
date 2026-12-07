"""Drafts the candidate -> recommendation table from retrieved guideline passages with a local LLM.

Input is guideline text only (no patient data). The program checks that every quote exists in its passage.
Usage: uv run --extra rag python scripts/draft_reco_table.py --out docs/results/rag/table/draft.json [--model NAME]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx

from cmr.rag.clients import load_rag_env
from cmr.rag.index import BgeM3Embedder, VectorIndex
from cmr.rag.retrieve import load_retrieval_config, retrieve_query

CLASSES = {
    "NOR": ["normal cardiac magnetic resonance reference values and when no further testing is needed",
            "cardiac magnetic resonance recommended indications unexplained symptoms normal findings follow-up"],
    "MINF": ["myocardial infarction cardiac magnetic resonance scar viability revascularization recommendations",
             "ischemic cardiomyopathy left ventricular dysfunction next steps coronary evaluation",
             "late gadolinium enhancement infarct scar differentiate ischemic from non-ischemic cardiomyopathy",
             "left ventricular ejection fraction after myocardial infarction implantable cardioverter-defibrillator evaluation"],
    "DCM": ["dilated cardiomyopathy diagnostic work-up recommendations genetic testing family screening",
            "dilated cardiomyopathy implantable cardioverter-defibrillator primary prevention LVEF"],
    "HCM": ["hypertrophic cardiomyopathy recommendations cardiac magnetic resonance late gadolinium enhancement",
            "hypertrophic cardiomyopathy sudden cardiac death risk stratification family screening genetic testing",
            "In patients with HCM, it is recommended that echocardiography and cardiac magnetic resonance imaging",
            "hypertrophic cardiomyopathy septal reduction therapy obstruction symptoms treatment"],
    "RV": ["arrhythmogenic right ventricular cardiomyopathy diagnosis recommendations cardiac magnetic resonance",
           "right ventricular dysfunction evaluation next steps"],
}
SYSTEM = (
    "You read ONE passage from a cardiology guideline. List up to 3 concrete next-step recommendations that the passage "
    "states for patients with the given condition (tests, referrals, follow-up, therapy to consider, family screening). "
    "Do not add anything the passage does not say. Reply with JSON only: "
    "{\"items\": [{\"recommendation\": \"one short English sentence\", \"strength\": \"as worded in the passage "
    "(e.g. recommended / should / may be considered / not stated)\", \"quote\": \"an exact 6-25 word span copied from the passage\"}]}. "
    "If the passage has no such recommendation, reply {\"items\": []}."
)


CLASS_DOCS = {"HCM": {"hcm_2024_aha_acc"}, "MINF": {"hf_2022_aha_acc_hfsa", "scmr_reporting_2022", "esc_cardiomyopathies_2023"}}
RECO = re.compile(r"recommend|should|may be considered|is indicated|reasonable", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen3.8-27B-Uncensored-MLX-4bit")
    ap.add_argument("--index-dir", type=Path, default=Path("data/rag/index"))
    ap.add_argument("--only", default="")
    ap.add_argument("--per-class", type=int, default=14)
    args = ap.parse_args()

    env = load_rag_env()
    base = env.get("OMLX_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    assert base.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")), "loopback only"
    headers = {"Authorization": f"Bearer {env['OMLX_API_KEY']}"} if env.get("OMLX_API_KEY") else {}
    index = VectorIndex(args.index_dir, embedder=BgeM3Embedder(device="cpu"))
    cfg = load_retrieval_config()
    out, stats = [], {"passages": 0, "items": 0, "quote_ok": 0, "errors": 0}
    with httpx.Client(timeout=600, trust_env=False) as http:
        for code, queries in CLASSES.items():
            if args.only and code not in args.only.split(","):
                continue
            seen: dict[str, object] = {}
            for q in queries:
                for p in retrieve_query(q, index, cfg, top_k=(150 if code in CLASS_DOCS else args.per_class)):
                    if code in CLASS_DOCS and (p.doc_id not in CLASS_DOCS[code] or not RECO.search(p.text)):
                        continue
                    seen.setdefault(p.passage_id, p)
            for p in list(seen.values())[: args.per_class]:
                stats["passages"] += 1
                msgs = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Condition: {code}\nPassage:\n{p.text}"}]
                try:
                    r = http.post(f"{base}/chat/completions", headers=headers, json={
                        "model": args.model, "messages": msgs, "temperature": 0.2, "max_tokens": 1500,
                        "chat_template_kwargs": {"enable_thinking": False}})
                    r.raise_for_status()
                    text = r.json()["choices"][0]["message"].get("content") or ""
                    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), flags=re.S)
                    items = json.loads(m.group(0)).get("items", [])
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += 1
                    print("ERR", code, p.passage_id, type(exc).__name__, flush=True)
                    continue
                for it in items:
                    quote = str(it.get("quote", "")).strip()
                    ok = bool(quote) and norm(quote) in norm(p.text)
                    stats["items"] += 1
                    stats["quote_ok"] += int(ok)
                    out.append({"candidate": code, "recommendation": it.get("recommendation", ""),
                                "strength": it.get("strength", ""), "quote": quote, "quote_verified": ok,
                                "passage_id": p.passage_id, "doc_id": p.doc_id, "page": p.page})
                print(code, p.passage_id, len(items), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"stats": stats, "model": args.model, "items": out}, ensure_ascii=False, indent=1))
    print("DRAFT_DONE", stats, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
