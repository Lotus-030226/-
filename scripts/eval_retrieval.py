"""Compares retrieval strategies on a gold set, or inspects candidate-aware queries on cases.

Gold mode:  eval_retrieval.py --gold FILE --index-dir DIR [--rerank] [--device cpu]
Cases mode: eval_retrieval.py --cases FILE --index-dir DIR [--n 5] [--rerank]

Cases mode prints only fixed query text, tags and passage headings. It prints no case value.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

from cmr.rag.evaluate import _normalize_text
from cmr.rag.index import BgeM3Embedder, Embedder, RetrievedPassage, VectorIndex
from cmr.rag.retrieve import (
    RetrievalConfig,
    load_reranker,
    retrieve_for_case,
    retrieve_query,
)

KS = (1, 3, 5)


def load_gold(path: Path) -> list[dict[str, Any]]:
    """Loads a gold retrieval file (JSON list)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Gold file must hold a JSON list")
    return data


def gold_rank(item: dict[str, Any], retrieved: list[RetrievedPassage]) -> int | None:
    """Returns the 1-based rank of the first expected passage, or None."""
    ids = {str(item["expected_passage_id"])} if item.get("expected_passage_id") else set()
    ids.update(str(x) for x in item.get("expected_passage_ids") or [])
    sub = _normalize_text(str(item.get("expected_substring") or ""))
    for rank, p in enumerate(retrieved, start=1):
        if (ids and p.passage_id in ids) or (sub and sub in _normalize_text(p.text)):
            return rank
    return None


def strategy_table(
    index: VectorIndex, base: RetrievalConfig, rerank: bool, reranker_ok: bool
) -> dict[str, Callable[[str], list[RetrievedPassage]]]:
    """Returns strategy name -> function(query) giving the top 5 passages."""
    plain = base.with_changes(exclude_docs=[], drop_abbreviation_passages=False, rerank=False)
    filt = base.with_changes(rerank=False)
    top = 5

    def make(cfg: RetrievalConfig, mode: str) -> Callable[[str], list[RetrievedPassage]]:
        return lambda q: retrieve_query(q, index, cfg, mode=mode, top_k=top)

    table = {
        "dense": make(plain, "dense"),
        "dense+filters": make(filt, "dense"),
        "bm25": make(plain, "bm25"),
        "hybrid": make(plain, "hybrid"),
        "hybrid+filters": make(filt, "hybrid"),
    }
    if rerank and reranker_ok:
        table["hybrid+filters+rerank"] = make(filt.with_changes(rerank=True), "hybrid")
    return table


def run_gold(index: VectorIndex, gold: list[dict[str, Any]], cfg: RetrievalConfig, rerank: bool) -> None:
    reranker_ok = bool(rerank and load_reranker(cfg.rerank_model, cfg.rerank_device) is not None)
    if rerank and not reranker_ok:
        print("Reranker unavailable: that row is skipped.")
    table = strategy_table(index, cfg, rerank, reranker_ok)
    results: dict[str, list[int | None]] = {}
    for name, fn in table.items():
        results[name] = [gold_rank(item, fn(str(item["query"]))) for item in gold]
    n = len(gold)
    print(f"{'strategy':<26}" + "".join(f"R@{k:<6}" for k in KS) + "MRR@5")
    for name, ranks in results.items():
        recalls = [sum(1 for r in ranks if r is not None and r <= k) / n for k in KS]
        mrr = sum(1.0 / r for r in ranks if r is not None and r <= 5) / n
        print(f"{name:<26}" + "".join(f"{x:<8.3f}" for x in recalls) + f"{mrr:.3f}")
    print("\nMisses at rank 3 (question id: strategies that miss):")
    for i, item in enumerate(gold):
        bad = [name for name, ranks in results.items() if ranks[i] is None or ranks[i] > 3]
        if bad:
            print(f"  {item.get('id', f'q{i + 1}')}: {', '.join(bad)}")


def run_cases(index: VectorIndex, cases_path: Path, n: int, cfg: RetrievalConfig, rerank: bool) -> None:
    from cmr.rag.run import load_cases_jsonl

    cases = load_cases_jsonl(cases_path)[: max(0, n)]
    reranker_ok = bool(rerank and load_reranker(cfg.rerank_model, cfg.rerank_device) is not None)
    variants: dict[str, RetrievalConfig] = {
        "old: dense baseline": cfg.with_changes(
            multi_query=False, hybrid_bm25=False, rerank=False, exclude_docs=[], drop_abbreviation_passages=False
        ),
        "hybrid+filters (1 query)": cfg.with_changes(multi_query=False, rerank=False),
        "multi-query hybrid+filters": cfg.with_changes(multi_query=True, rerank=False),
    }
    if reranker_ok:
        variants["multi-query hybrid+filters+rerank"] = cfg.with_changes(multi_query=True, rerank=True)
    for i, case in enumerate(cases, start=1):
        print(f"=== case #{i} ===")
        for name, vcfg in variants.items():
            passages, trace = retrieve_for_case(case, index, vcfg)
            print(f"[{name}] reranked={trace['reranked']}")
            if name.startswith("multi-query hybrid+filters") and not name.endswith("rerank"):
                for q in trace["queries"]:
                    print(f"   query ({q['tag']}): {q['text']}")
            for p in passages:
                print(f"   {p.passage_id} | {p.doc_id} | {p.heading[:80]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, help="Gold retrieval JSON file")
    ap.add_argument("--cases", type=Path, help="De-identified cases.jsonl for the relevance view")
    ap.add_argument("--index-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None, help="configs/rag_queries.yaml by default")
    ap.add_argument("--rerank", action="store_true", help="Add the reranker row when available")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=5, help="Number of cases in --cases mode")
    args = ap.parse_args(argv)
    if bool(args.gold) == bool(args.cases):
        ap.error("give exactly one of --gold or --cases")

    cfg = RetrievalConfig.from_yaml(args.config).with_changes(rerank_device=args.device)
    embedder: Embedder = BgeM3Embedder(device=args.device)
    index = VectorIndex(args.index_dir, embedder=embedder)
    if index.count() == 0:
        print(f"Empty index in {args.index_dir}", file=sys.stderr)
        return 2
    if args.gold:
        run_gold(index, load_gold(args.gold), cfg, args.rerank)
    else:
        run_cases(index, args.cases, args.n, cfg, args.rerank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
