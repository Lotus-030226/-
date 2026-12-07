"""Builds English retrieval queries for module 5 from the structured fields of a clean module5_input.

The queries are the fixed templates of configs/rag_queries.yaml.
The input only chooses which templates run:
- the research candidate (top two)
- the abnormal findings with a high or low mark
- a pair template, when the two research scores are close
No number, id, date, age or sex enters a query. A metric in blocked_keys never selects a template.
"""
from __future__ import annotations

from typing import Any, Mapping

from cmr.rag.retrieve import CANDIDATE_CODES, RetrievalConfig

# finding template key -> (metric keys that decide it, status mark that counts)
_METRIC_RULES: dict[str, tuple[tuple[str, ...], str]] = {
    "lv_ef_low": (("lvef",), "low"),
    "lv_dilated": (("lv_edv", "lv_edvi"), "high"),
    "lv_mass_high": (("myocardial_mass", "mass_index"), "high"),
    "rv_dilated": (("rv_edv", "rv_edvi"), "high"),
    "rv_ef_low": (("rvef",), "low"),
}
# abnormal_findings code of module 4 -> finding template key
_CODE_TO_FINDING = {
    "LV_SYS_DYSFUNCTION": "lv_ef_low",
    "LV_DILATION": "lv_dilated",
    "MYO_HYPERTROPHY": "lv_mass_high",
    "RV_DILATION": "rv_dilated",
    "RV_SYS_DYSFUNCTION": "rv_ef_low",
}
_FINDING_ORDER = tuple(_METRIC_RULES)


def finding_keys(clean: Mapping[str, Any]) -> list[str]:
    """Returns the finding template keys that the input selects. Blocked metrics select nothing."""
    blocked = {str(k) for k in clean.get("blocked_keys") or []}
    chosen: set[str] = set()
    for item in [*(clean.get("metrics") or []), *(clean.get("findings") or [])]:
        if not isinstance(item, Mapping) or item.get("key") in blocked:
            continue
        for fkey, (metric_keys, status) in _METRIC_RULES.items():
            if item.get("key") in metric_keys and item.get("status") == status:
                chosen.add(fkey)
    for item in clean.get("abnormal_findings") or []:
        fkey = _CODE_TO_FINDING.get(str(item.get("code")) if isinstance(item, Mapping) else "")
        # A finding code on a blocked metric group never selects a template.
        if fkey and not blocked.intersection(_METRIC_RULES[fkey][0]):
            chosen.add(fkey)
    return [k for k in _FINDING_ORDER if k in chosen]


def _candidates(clean: Mapping[str, Any]) -> tuple[list[str], float | None]:
    cand = clean.get("research_candidate") or {}
    codes: list[str] = []
    top = cand.get("top_candidate")
    if top in CANDIDATE_CODES:
        codes.append(top)
    for code in cand.get("candidate_ranking") or []:
        if code in CANDIDATE_CODES and code not in codes:
            codes.append(code)
    codes = codes[:2]
    margin = None
    scores = cand.get("research_scores")
    if len(codes) == 2 and isinstance(scores, Mapping):
        a, b = scores.get(codes[0]), scores.get(codes[1])
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)):
            margin = float(a) - float(b)
    return codes, margin


def build_queries(clean: Mapping[str, Any], cfg: RetrievalConfig | None = None) -> list[tuple[str, str, str]]:
    """Returns (text, tag, mode) for the English queries. mode is always 'hybrid' (dense and BM25).

    Tags follow cmr.rag.retrieve: 'cand1:<CODE>', 'cand2:<CODE>', 'finding:<key>', 'pair:<A>|<B>'.
    """
    cfg = cfg or RetrievalConfig.from_yaml()
    cand_t, find_t, pair_t = cfg.candidate_queries or {}, cfg.finding_queries or {}, cfg.pair_queries or {}
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(text: Any, tag: str) -> None:
        if str(text) not in seen:
            seen.add(str(text))
            out.append((str(text), tag, "hybrid"))

    codes, margin = _candidates(clean)
    for pos, code in enumerate(codes):
        for text in cand_t.get(code, []):
            add(text, f"cand{pos + 1}:{code}")
    for key in finding_keys(clean):
        for text in find_t.get(key, []):
            add(text, f"finding:{key}")
    small = cfg.thresholds.get("small_margin", 0.2)
    if len(codes) == 2 and margin is not None and margin < small:
        a, b = codes
        for text in pair_t.get(f"{a}|{b}") or pair_t.get(f"{b}|{a}") or []:
            add(text, f"pair:{a}|{b}")
    return out
