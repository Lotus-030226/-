"""Computes evaluation metrics for RAG arms: agreement, McNemar, number consistency, citations, retrieval and ops."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

from cmr.clinical.metrics import CLASSES
from cmr.data.acdc import canonical_label
from cmr.rag.corpus import Passage, load_passages_jsonl
from cmr.rag.index import DEFAULT_EMBEDDING_MODEL, Embedder, VectorIndex, resolve_embedder
from cmr.rag.prompt import normalize_candidate_group
from cmr.rag.run import load_arms_config, load_cases_jsonl

_UNIT_SUFFIX = r"(?:%|pp|mm|cm|kg|ml|mL|g)"
_UNIT_EXPONENT_RE = re.compile(
    r"(?:/\s*m\s*(?:\^?\s*[23]|[²³])|\b(?:cm|mm|m)\s*(?:\^\s*[23]|[²³]))",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?=(?:\s*{_UNIT_SUFFIX})?(?![A-Za-z0-9_]))")
_BRACKET_ID_RE = re.compile(r"\[[A-Za-z0-9_.-]+\]")
_PASSAGE_ID_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9_]*_p\d{2,4}_c\d{2,3}\b", re.IGNORECASE)
_FALLBACK_ID_RE = re.compile(r"^\[?([A-Za-z0-9_.-]+)\]?")
_SEGMENT_REF_RE = re.compile(
    r'(?:"?segment_id"?\s*[:=]\s*\d+'
    r'|\baha\s*1[67]\b'
    r'|\b1[67]\s*-\s*segments?\b'
    r'|\b(?:aha\s+)?(?:segments?|segs?\.?)\s+\d+(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and|to)\s+|\s*[-–]\s*)\d+)*)',
    re.IGNORECASE,
)
_QUOTE_RE = re.compile(r'["\u201c]([^"\u201d]{12,240})["\u201d]')
_LINKED_RATIONALE_QUOTE_RE = re.compile(
    r'["\u201c]([^"\u201d]{12,240})["\u201d]\s*[\[(]([a-z][a-z0-9_]*_p\d{2,4}_c\d{2,3})[\])]',
    re.IGNORECASE,
)
_METRIC_KV_RE = re.compile(r"^\s*([a-z][a-z0-9_]+)\s*[:=]\s*(.+)$", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    """Normalizes text for verbatim quote matching, joining hyphenated line breaks."""
    cleaned = str(text).replace("\u00ad", "")
    cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", cleaned)
    cleaned = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", cleaned)
    lowered = cleaned.lower()
    alnum = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return re.sub(r"\s+", " ", alnum).strip()


def _decimal_places(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def _is_year_token(num_str: str) -> bool:
    if "." in num_str or num_str.startswith("-"):
        return False
    val = int(num_str)
    return 1950 <= val <= 2035


def _extract_case_metric_map(case: dict[str, Any]) -> dict[str, list[float]]:
    """Builds a per-metric numeric lookup from clinical_metrics fields sent to the prompt.

    A missing metric (value None) maps to an empty list. Then any number given for it is unsupported.
    The check never falls back to other case numbers.
    """
    metric_map: dict[str, list[float]] = {}
    for name, entry in (case.get("clinical_metrics") or {}).items():
        raw = entry.get("value") if isinstance(entry, dict) else entry
        if raw is None:
            metric_map[str(name).lower()] = []
            continue
        if isinstance(raw, bool):
            metric_map[str(name).lower()] = []
            continue
        try:
            fval = float(raw)
        except (TypeError, ValueError):
            metric_map[str(name).lower()] = []
            continue
        if math.isfinite(fval):
            metric_map[str(name).lower()] = [fval, round(fval, 2)]
        else:
            metric_map[str(name).lower()] = []
    return metric_map


def extract_case_numbers(case: dict[str, Any], *, include_classifier: bool = False) -> list[float]:
    """Collects numeric values from the prompt-exposed case fields only."""
    numbers: list[float] = []

    def add(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return
        if math.isfinite(fval):
            numbers.append(fval)
            numbers.append(round(fval, 2))

    meta = case.get("metadata") or {}
    add(meta.get("height_cm"))
    add(meta.get("weight_kg"))

    for entry in (case.get("clinical_metrics") or {}).values():
        if isinstance(entry, dict):
            add(entry.get("value"))
        else:
            add(entry)

    # Includes only the compacted AHA17 fields passed to the prompt.
    for row in case.get("aha17") or []:
        if not isinstance(row, dict):
            continue
        seg_id = row.get("segment_id")
        if seg_id == 17 or row.get("status") not in ("pass", "warn"):
            continue
        for key in (
            "thickness_ED_median_mm",
            "thickness_ES_median_mm",
            "wall_thickening_pct",
        ):
            add(row.get(key))

    if include_classifier:
        dc = case.get("disease_candidates") or case.get("classifier_candidates") or {}
        for score in (dc.get("class_scores") or {}).values():
            add(score)
            if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(float(score)):
                add(float(score) * 100.0)
        add(dc.get("top_margin"))
        if isinstance(dc.get("top_margin"), (int, float)) and not isinstance(dc.get("top_margin"), bool):
            add(float(dc["top_margin"]) * 100.0)

    return numbers


def _extract_numbers_from_text(
    text: str,
    *,
    ignore_passage_ids: Sequence[str] = (),
    skip_years: bool = True,
) -> list[tuple[str, float]]:
    cleaned = str(text)
    for pid in ignore_passage_ids:
        if pid:
            cleaned = cleaned.replace(pid, " ")
    cleaned = _BRACKET_ID_RE.sub(" ", cleaned)
    cleaned = _PASSAGE_ID_TOKEN_RE.sub(" ", cleaned)
    cleaned = _SEGMENT_REF_RE.sub(" ", cleaned)
    cleaned = _UNIT_EXPONENT_RE.sub(" ", cleaned)

    found: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(1)
        if skip_years and _is_year_token(raw):
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if math.isfinite(val):
            found.append((raw, val))
    return found


def _number_matches_any(
    raw_str: str,
    value: float,
    reference_numbers: Sequence[float],
    *,
    min_abs_tol: float = 0.05,
) -> bool:
    decimals = _decimal_places(raw_str)
    rounding_tol = 0.5 * (10.0 ** (-decimals)) + 1e-6
    tol = max(rounding_tol, min_abs_tol)
    return any(abs(value - ref) <= tol for ref in reference_numbers)


def check_number_consistency(
    parsed_report: dict[str, Any] | None,
    case: dict[str, Any],
    *,
    include_classifier: bool = False,
    ignore_passage_ids: Sequence[str] = (),
    allowed_context_texts: Sequence[str] = (),
    allowed_context_numbers: Sequence[float] = (),
    min_abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Checks every number in case_evidence, rationale, caveats, and suggested_followups against case and corpus."""
    if not isinstance(parsed_report, dict):
        return {
            "total_numbers": 0,
            "supported_numbers": 0,
            "unsupported_numbers": 0,
            "unsupported_rate": None,
            "case_evidence_total": 0,
            "case_evidence_unsupported": 0,
            "text_total": 0,
            "text_unsupported": 0,
            "unsupported_values": [],
        }

    case_numbers = extract_case_numbers(case, include_classifier=include_classifier)
    metric_map = _extract_case_metric_map(case)
    context_numbers: list[float] = [float(x) for x in allowed_context_numbers if math.isfinite(float(x))]
    for ctx in allowed_context_texts:
        for _, val in _extract_numbers_from_text(ctx, skip_years=True):
            context_numbers.append(val)
    text_refs = case_numbers + context_numbers

    ev_total = 0
    ev_unsupported = 0
    txt_total = 0
    txt_unsupported = 0
    unsupported_values: list[dict[str, Any]] = []

    candidates = parsed_report.get("candidates")
    if isinstance(candidates, list):
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                continue
            ev_list = cand.get("case_evidence")
            if isinstance(ev_list, list):
                for item in ev_list:
                    item_str = json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item)
                    kv_match = _METRIC_KV_RE.match(item_str) if isinstance(item, str) else None
                    specific_refs = metric_map.get(kv_match.group(1).lower()) if kv_match else None
                    ev_refs = specific_refs if specific_refs is not None else case_numbers
                    for raw_s, val in _extract_numbers_from_text(
                        item_str,
                        ignore_passage_ids=ignore_passage_ids,
                        skip_years=False,
                    ):
                        ev_total += 1
                        if not _number_matches_any(raw_s, val, ev_refs, min_abs_tol=min_abs_tol):
                            ev_unsupported += 1
                            unsupported_values.append(
                                {"source": f"candidates[{idx}].case_evidence", "raw": raw_s, "value": val}
                            )

            rationale = cand.get("rationale")
            if isinstance(rationale, str):
                for raw_s, val in _extract_numbers_from_text(
                    rationale,
                    ignore_passage_ids=ignore_passage_ids,
                    skip_years=True,
                ):
                    txt_total += 1
                    if not _number_matches_any(raw_s, val, text_refs, min_abs_tol=min_abs_tol):
                        txt_unsupported += 1
                        unsupported_values.append(
                            {"source": f"candidates[{idx}].rationale", "raw": raw_s, "value": val}
                        )

    for section_name in ("suggested_followups", "caveats"):
        items = parsed_report.get(section_name)
        if not isinstance(items, list):
            continue
        for idx, entry in enumerate(items):
            if not isinstance(entry, str):
                continue
            for raw_s, val in _extract_numbers_from_text(
                entry,
                ignore_passage_ids=ignore_passage_ids,
                skip_years=True,
            ):
                txt_total += 1
                if not _number_matches_any(raw_s, val, text_refs, min_abs_tol=min_abs_tol):
                    txt_unsupported += 1
                    unsupported_values.append(
                        {"source": f"{section_name}[{idx}]", "raw": raw_s, "value": val}
                    )

    total = ev_total + txt_total
    unsupported = ev_unsupported + txt_unsupported
    supported = total - unsupported
    rate = float(unsupported / total) if total > 0 else None
    return {
        "total_numbers": total,
        "supported_numbers": supported,
        "unsupported_numbers": unsupported,
        "unsupported_rate": rate,
        "case_evidence_total": ev_total,
        "case_evidence_unsupported": ev_unsupported,
        "text_total": txt_total,
        "text_unsupported": txt_unsupported,
        "unsupported_values": unsupported_values,
    }


def _parse_rag_citation_item(item: Any) -> tuple[list[str], str | None]:
    """Extracts all passage IDs (excluding ':') and an optional linked quote from a citation item."""
    if isinstance(item, dict):
        raw_ids: list[str] = []
        if isinstance(item.get("passage_ids"), list):
            raw_ids.extend(str(x).strip().strip("[]").rstrip(":") for x in item["passage_ids"] if str(x).strip())
        single = item.get("passage_id") or item.get("id")
        if single:
            s_str = str(single).strip()
            found = _PASSAGE_ID_TOKEN_RE.findall(s_str)
            if found:
                raw_ids.extend(found)
            else:
                cleaned = s_str.strip("[]").rstrip(":").strip()
                if cleaned:
                    raw_ids.append(cleaned)
        quote = item.get("quote")
        return raw_ids, (str(quote).strip() if quote else None)

    text = str(item).strip()
    if not text:
        return [], None
    quote_match = _QUOTE_RE.search(text)
    quote = quote_match.group(1).strip() if quote_match else None
    prefix = text[: quote_match.start()].strip() if quote_match else text

    pids = _PASSAGE_ID_TOKEN_RE.findall(prefix)
    if not pids:
        pids = _PASSAGE_ID_TOKEN_RE.findall(text)
    if not pids:
        fallback = _FALLBACK_ID_RE.match(prefix or text)
        if fallback:
            pids = [fallback.group(1)]
        else:
            cleaned = (prefix or text).strip("[]").rstrip(":").strip()
            pids = [cleaned] if cleaned else []
    return pids, quote


def check_rag_citations(
    parsed_report: dict[str, Any] | None,
    *,
    retrieved_passage_ids: Sequence[str],
    passage_lookup: Mapping[str, Passage],
) -> dict[str, Any]:
    """Verifies RAG citations: cited passage IDs exist in retrieved set and linked quotes occur in them."""
    if not isinstance(parsed_report, dict):
        return {
            "total_citations": 0,
            "valid_citations": 0,
            "invalid_citations": 0,
            "citation_validity_rate": None,
            "candidates_total": 0,
            "candidates_without_citations": 0,
            "uncited_candidate_rate": None,
            "details": [],
        }

    allowed_ids = set(retrieved_passage_ids)
    total = 0
    valid = 0
    candidates_total = 0
    candidates_without_citations = 0
    details: list[dict[str, Any]] = []

    candidates = parsed_report.get("candidates")
    if isinstance(candidates, list):
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                continue
            candidates_total += 1
            citations = cand.get("citations") or []
            if not isinstance(citations, list):
                citations = []

            non_empty_cites = [c for c in citations if (isinstance(c, dict) and bool(c)) or str(c).strip()]
            if not non_empty_cites:
                candidates_without_citations += 1

            valid_passages_by_id: dict[str, Passage] = {}
            for raw_item in non_empty_cites:
                pids, inline_quote = _parse_rag_citation_item(raw_item)
                if not pids:
                    total += 1
                    details.append(
                        {
                            "candidate_index": idx,
                            "citation": raw_item,
                            "passage_id": "",
                            "valid": False,
                            "reason": "passage_id_not_in_retrieved_set",
                        }
                    )
                    continue

                # For several IDs with one quote, the quote must occur in at least one cited passage.
                # Otherwise no ID of this item is valid.
                multi_quote_ok = True
                multi_quote_pid: str | None = None
                norm_multi_quote = _normalize_text(inline_quote) if (inline_quote and len(pids) > 1) else ""
                if norm_multi_quote:
                    multi_quote_ok = False
                    for cand_pid in pids:
                        cand_passage = passage_lookup.get(cand_pid) if cand_pid in allowed_ids else None
                        if cand_passage is not None and norm_multi_quote in _normalize_text(cand_passage.text):
                            multi_quote_ok = True
                            multi_quote_pid = cand_pid
                            break

                for pid in pids:
                    total += 1
                    if not pid or pid not in allowed_ids:
                        details.append(
                            {
                                "candidate_index": idx,
                                "citation": raw_item,
                                "passage_id": pid,
                                "valid": False,
                                "reason": "passage_id_not_in_retrieved_set",
                            }
                        )
                        continue
                    passage = passage_lookup.get(pid)
                    if passage is None:
                        details.append(
                            {
                                "candidate_index": idx,
                                "citation": raw_item,
                                "passage_id": pid,
                                "valid": False,
                                "reason": "passage_id_missing_from_corpus",
                            }
                        )
                        continue

                    if inline_quote and len(pids) == 1:
                        norm_quote = _normalize_text(inline_quote)
                        norm_passage = _normalize_text(passage.text)
                        if norm_quote and norm_quote not in norm_passage:
                            details.append(
                                {
                                    "candidate_index": idx,
                                    "citation": raw_item,
                                    "passage_id": pid,
                                    "valid": False,
                                    "reason": "quote_not_found_in_passage",
                                }
                            )
                            continue

                    if not multi_quote_ok:
                        details.append(
                            {
                                "candidate_index": idx,
                                "citation": raw_item,
                                "passage_id": pid,
                                "valid": False,
                                "reason": "quote_not_found_in_passage",
                            }
                        )
                        continue

                    valid += 1
                    valid_passages_by_id[pid] = passage
                    details.append(
                        {
                            "candidate_index": idx,
                            "citation": raw_item,
                            "passage_id": pid,
                            "valid": True,
                            "reason": None,
                        }
                    )

                if norm_multi_quote:
                    details.append(
                        {
                            "candidate_index": idx,
                            "citation": raw_item,
                            "passage_id": multi_quote_pid,
                            "valid": multi_quote_ok,
                            "reason": None if multi_quote_ok else "quote_not_found_in_passage",
                            "quote_check": True,
                        }
                    )

            # Checks rationale quotes only when a passage ID token next to the quote links them.
            rationale = str(cand.get("rationale") or "")
            for match in _LINKED_RATIONALE_QUOTE_RE.finditer(rationale):
                quoted = match.group(1).strip()
                linked_pid = match.group(2).strip()
                norm_q = _normalize_text(quoted)
                if len(norm_q.split()) < 3:
                    continue
                total += 1
                linked_passage = valid_passages_by_id.get(linked_pid) or (
                    passage_lookup.get(linked_pid) if linked_pid in allowed_ids else None
                )
                found = linked_passage is not None and norm_q in _normalize_text(linked_passage.text)
                if found:
                    valid += 1
                details.append(
                    {
                        "candidate_index": idx,
                        "citation": f'{linked_pid}: "{quoted}"',
                        "passage_id": linked_pid,
                        "valid": found,
                        "reason": None if found else "linked_quote_not_found_in_passage",
                    }
                )

    invalid = total - valid
    rate = float(valid / total) if total > 0 else None
    uncited_rate = float(candidates_without_citations / candidates_total) if candidates_total > 0 else None
    return {
        "total_citations": total,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "citation_validity_rate": rate,
        "candidates_total": candidates_total,
        "candidates_without_citations": candidates_without_citations,
        "uncited_candidate_rate": uncited_rate,
        "details": details,
    }


def check_non_rag_citations(
    parsed_report: dict[str, Any] | None,
    *,
    vector_index: VectorIndex | None,
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    """Matches free-text non-RAG guideline citations against the corpus above a similarity threshold."""
    if not isinstance(parsed_report, dict):
        return {
            "total_citations": 0,
            "valid_citations": 0,
            "invalid_citations": 0,
            "citation_validity_rate": None,
            "candidates_total": 0,
            "candidates_without_citations": 0,
            "uncited_candidate_rate": None,
            "details": [],
        }

    candidates_total = 0
    candidates_without_citations = 0
    total = 0
    valid = 0
    details: list[dict[str, Any]] = []
    candidates = parsed_report.get("candidates")
    if isinstance(candidates, list):
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                continue
            candidates_total += 1
            citations = cand.get("citations") or []
            if not isinstance(citations, list):
                citations = []
            non_empty = [str(raw_item).strip() for raw_item in citations if str(raw_item).strip()]
            if not non_empty:
                candidates_without_citations += 1
            if vector_index is None:
                continue
            for text in non_empty:
                total += 1
                hits = vector_index.query(text, top_k=1)
                best = hits[0] if hits else None
                ok = best is not None and best.score >= float(similarity_threshold)
                if ok:
                    valid += 1
                details.append(
                    {
                        "candidate_index": idx,
                        "citation": text,
                        "best_passage_id": best.passage_id if best else None,
                        "best_score": round(best.score, 6) if best else None,
                        "valid": ok,
                        "reason": None if ok else "below_similarity_threshold",
                    }
                )

    invalid = total - valid
    rate = float(valid / total) if total > 0 else None
    uncited_rate = float(candidates_without_citations / candidates_total) if candidates_total > 0 else None
    return {
        "total_citations": total,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "citation_validity_rate": rate,
        "candidates_total": candidates_total,
        "candidates_without_citations": candidates_without_citations,
        "uncited_candidate_rate": uncited_rate,
        "details": details,
    }


def evaluate_retrieval(
    vector_index: VectorIndex,
    gold_questions: Sequence[dict[str, Any]],
    *,
    k: int = 3,
) -> dict[str, Any]:
    """Evaluates Recall@k and MRR@k on a gold set of questions tied to corpus passages."""
    if not gold_questions:
        return {"k": int(k), "n_questions": 0, "recall_at_k": None, "mrr_at_k": None, "per_question": []}

    hits = 0
    rr_sum = 0.0
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(gold_questions):
        qid = str(item.get("id", f"q{idx + 1}"))
        query = str(item["query"])
        expected_ids: set[str] = set()
        if item.get("expected_passage_id"):
            expected_ids.add(str(item["expected_passage_id"]))
        for pid in item.get("expected_passage_ids") or []:
            expected_ids.add(str(pid))
        expected_sub = _normalize_text(str(item.get("expected_substring") or ""))

        retrieved = vector_index.query(query, top_k=int(k))
        rank: int | None = None
        for r_idx, passage in enumerate(retrieved, start=1):
            id_hit = bool(expected_ids and passage.passage_id in expected_ids)
            sub_hit = bool(expected_sub and expected_sub in _normalize_text(passage.text))
            if id_hit or sub_hit:
                rank = r_idx
                break

        hit = rank is not None
        if hit:
            hits += 1
            rr_sum += 1.0 / float(rank)
        rows.append(
            {
                "id": qid,
                "query": query,
                "hit": hit,
                "rank": rank,
                "retrieved_passage_ids": [p.passage_id for p in retrieved],
            }
        )

    n = len(gold_questions)
    return {
        "k": int(k),
        "n_questions": n,
        "recall_at_k": float(hits / n),
        "mrr_at_k": float(rr_sum / n),
        "per_question": rows,
    }


def _validate_ci_params(n_boot: int, alpha: float) -> tuple[int, float]:
    if isinstance(n_boot, bool) or int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    return int(n_boot), float(alpha)


def wilson_rate_ci(successes: int, n: int, *, alpha: float = 0.05) -> list[float] | None:
    """Computes a two-sided Wilson score confidence interval for a binomial proportion."""
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    if n <= 0:
        return None
    z = float(stats.norm.ppf(1.0 - float(alpha) / 2.0))
    p = float(successes) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return [max(0.0, float(center - half)), min(1.0, float(center + half))]


def bootstrap_rate_ci(
    indicators: Sequence[int | bool],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[float] | None:
    """Computes bootstrap percentile CI for a binary rate, using Wilson interval at 0% or 100%."""
    boot_n, alpha_f = _validate_ci_params(n_boot, alpha)
    arr = np.asarray([1.0 if x else 0.0 for x in indicators], dtype=float)
    n = len(arr)
    if n < 2:
        return None
    if float(np.std(arr)) == 0.0:
        return wilson_rate_ci(int(np.sum(arr)), n, alpha=alpha_f)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(boot_n, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha_f / 2.0, 100.0 * (1.0 - alpha_f / 2.0)])
    return [float(lo), float(hi)]


def holm_correction(p_values: Sequence[float | None]) -> list[float | None]:
    """Applies Holm-Bonferroni step-down multiple-testing correction to p-values."""
    out: list[float | None] = [None] * len(p_values)
    indexed = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adjusted = min(1.0, max(running_max, (m - rank) * p_val))
        running_max = adjusted
        out[orig_idx] = float(adjusted)
    return out


def mcnemar_test(
    correct_a: Sequence[int | bool],
    correct_b: Sequence[int | bool],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Runs exact two-sided McNemar test and paired bootstrap CI for (rate_b - rate_a)."""
    boot_n, alpha_f = _validate_ci_params(n_boot, alpha)
    arr_a = np.asarray([1 if x else 0 for x in correct_a], dtype=int)
    arr_b = np.asarray([1 if x else 0 for x in correct_b], dtype=int)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError("Paired McNemar inputs must be 1D sequences of equal length")

    n = int(len(arr_a))
    if n == 0:
        return {
            "n_paired": 0,
            "rate_a": None,
            "rate_b": None,
            "diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "n00": 0,
            "n01": 0,
            "n10": 0,
            "n11": 0,
            "chi2_cc": None,
            "p_value": None,
        }

    n11 = int(np.sum((arr_a == 1) & (arr_b == 1)))
    n10 = int(np.sum((arr_a == 1) & (arr_b == 0)))
    n01 = int(np.sum((arr_a == 0) & (arr_b == 1)))
    n00 = int(np.sum((arr_a == 0) & (arr_b == 0)))

    discordant = n01 + n10
    if discordant == 0:
        chi2_cc = 0.0
        p_val = 1.0
    else:
        chi2_cc = float(((abs(n01 - n10) - 1.0) ** 2) / discordant) if abs(n01 - n10) > 1 else 0.0
        p_val = float(stats.binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)

    rate_a = float(np.mean(arr_a))
    rate_b = float(np.mean(arr_b))
    diffs = (arr_b - arr_a).astype(float)
    ci_lo: float | None = None
    ci_hi: float | None = None
    if n >= 2:
        if np.all(diffs == 0.0):
            ci_lo, ci_hi = 0.0, 0.0
        else:
            rng = np.random.default_rng(int(seed))
            idx = rng.integers(0, n, size=(boot_n, n))
            boot = diffs[idx].mean(axis=1)
            lo_v, hi_v = np.percentile(boot, [100.0 * alpha_f / 2.0, 100.0 * (1.0 - alpha_f / 2.0)])
            ci_lo, ci_hi = float(lo_v), float(hi_v)

    return {
        "n_paired": n,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "diff": rate_b - rate_a,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "chi2_cc": chi2_cc,
        "p_value": p_val,
    }


def _extract_candidate_groups(parsed: dict[str, Any] | None) -> list[str | None]:
    if not isinstance(parsed, dict):
        return []
    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        return []
    return [
        normalize_candidate_group(c.get("name")) if isinstance(c, dict) else None
        for c in candidates[:3]
    ]


def _deduplicate_arm_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keeps the last record for each anon_id while preserving deterministic order."""
    by_id: dict[str, dict[str, Any]] = {}
    no_id: list[dict[str, Any]] = []
    for rec in records:
        anon_id = str(rec.get("anon_id") or "")
        if not anon_id:
            no_id.append(rec)
        else:
            by_id[anon_id] = rec
    return list(by_id.values()) + no_id


def evaluate_arm_records(
    records: Sequence[dict[str, Any]],
    *,
    cases_by_id: Mapping[str, dict[str, Any]],
    labels_by_id: Mapping[str, str] | None = None,
    passage_lookup: Mapping[str, Passage] | None = None,
    vector_index: VectorIndex | None = None,
    similarity_threshold: float = 0.55,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes agreement, number consistency, citation validity, and operational stats for one arm run."""
    if not records:
        raise ValueError("Cannot evaluate an empty record list")

    pairs = {
        (str(rec.get("arm", "unknown")), str(rec.get("input_level", "measurements_only")))
        for rec in records
    }
    if len(pairs) > 1:
        raise ValueError(f"Run file contains mixed (arm, input_level) entries: {sorted(pairs)}")

    effective_records = _deduplicate_arm_records(records)
    n_total = len(effective_records)

    first = effective_records[0]
    arm = str(first.get("arm", "unknown"))
    input_level = str(first.get("input_level", "measurements_only"))
    is_rag = bool(first.get("rag", False))
    include_classifier = input_level == "with_classifier"

    p_lookup = passage_lookup or {}
    if is_rag and not p_lookup:
        raise ValueError(
            f"RAG arm {arm!r} requires a non-empty passage lookup; pass --index-dir pointing to a built index."
        )

    # Extracts corpus numbers once. RAG and non-RAG arms then share the same guideline threshold allowance.
    corpus_numbers: list[float] = []
    for passage in p_lookup.values():
        for _, val in _extract_numbers_from_text(passage.text, skip_years=True):
            corpus_numbers.append(val)

    top1_hits: dict[str, int] = {}
    top3_hits: dict[str, int] = {}
    y_true: list[str] = []
    y_pred: list[str] = []
    per_class_top1: dict[str, list[int]] = {c: [] for c in CLASSES}
    per_class_top3: dict[str, list[int]] = {c: [] for c in CLASSES}

    valid_json_count = 0
    repaired_count = 0
    schema_valid_count = 0
    refusal_count = 0
    truncation_count = 0
    error_count = 0

    latencies: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []
    tot_tokens: list[int] = []
    costs: list[float] = []

    total_nums = 0
    unsupported_nums = 0
    ev_total_nums = 0
    ev_unsupported_nums = 0

    total_cites = 0
    valid_cites = 0
    total_candidates = 0
    uncited_candidates = 0

    for rec in effective_records:
        anon_id = str(rec.get("anon_id", ""))
        parsed = rec.get("parsed")
        if rec.get("error"):
            error_count += 1
        if rec.get("valid_json"):
            valid_json_count += 1
        if rec.get("repaired"):
            repaired_count += 1
        if rec.get("schema_valid"):
            schema_valid_count += 1
        if rec.get("refused"):
            refusal_count += 1
        if rec.get("truncated"):
            truncation_count += 1

        if rec.get("latency_s") is not None:
            latencies.append(float(rec["latency_s"]))
        if rec.get("input_tokens") is not None:
            in_tokens.append(int(rec["input_tokens"]))
        if rec.get("output_tokens") is not None:
            out_tokens.append(int(rec["output_tokens"]))
        if rec.get("total_tokens") is not None:
            tot_tokens.append(int(rec["total_tokens"]))
        if rec.get("estimated_cost_usd") is not None:
            costs.append(float(rec["estimated_cost_usd"]))

        groups = _extract_candidate_groups(parsed)
        top1 = groups[0] if groups else None
        if labels_by_id and anon_id in labels_by_id:
            truth = canonical_label(labels_by_id[anon_id])
            hit1 = 1 if top1 == truth else 0
            hit3 = 1 if truth in groups else 0
            top1_hits[anon_id] = hit1
            top3_hits[anon_id] = hit3
            y_true.append(truth)
            y_pred.append(top1 or "__missing__")
            per_class_top1[truth].append(hit1)
            per_class_top3[truth].append(hit3)

        case = cases_by_id.get(anon_id)
        retrieved_ids = [str(x) for x in (rec.get("retrieved_passage_ids") or [])]
        if case is not None and isinstance(parsed, dict):
            num_res = check_number_consistency(
                parsed,
                case,
                include_classifier=include_classifier,
                ignore_passage_ids=retrieved_ids,
                allowed_context_numbers=corpus_numbers,
            )
            total_nums += num_res["total_numbers"]
            unsupported_nums += num_res["unsupported_numbers"]
            ev_total_nums += num_res["case_evidence_total"]
            ev_unsupported_nums += num_res["case_evidence_unsupported"]

        if isinstance(parsed, dict):
            if is_rag:
                cite_res = check_rag_citations(
                    parsed,
                    retrieved_passage_ids=retrieved_ids,
                    passage_lookup=p_lookup,
                )
            else:
                cite_res = check_non_rag_citations(
                    parsed,
                    vector_index=vector_index,
                    similarity_threshold=similarity_threshold,
                )
            total_cites += cite_res["total_citations"]
            valid_cites += cite_res["valid_citations"]
            total_candidates += cite_res["candidates_total"]
            uncited_candidates += cite_res["candidates_without_citations"]

    top1_vals = [top1_hits[k] for k in sorted(top1_hits)]
    top3_vals = [top3_hits[k] for k in sorted(top3_hits)]
    n_labeled = len(top1_vals)

    top1_acc = float(np.mean(top1_vals)) if n_labeled > 0 else None
    top3_acc = float(np.mean(top3_vals)) if n_labeled > 0 else None
    present = [c for c in CLASSES if c in y_true]
    top1_macro_f1 = (
        float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
        if present
        else None
    )

    per_class_summary: dict[str, dict[str, Any]] = {}
    for cls in CLASSES:
        c1 = per_class_top1[cls]
        c3 = per_class_top3[cls]
        per_class_summary[cls] = {
            "n": len(c1),
            "top1_accuracy": float(np.mean(c1)) if c1 else None,
            "top3_accuracy": float(np.mean(c3)) if c3 else None,
        }

    return {
        "arm": arm,
        "input_level": input_level,
        "model": first.get("model"),
        "provider": first.get("provider"),
        "place": first.get("place"),
        "rag": is_rag,
        "n_cases": n_total,
        "n_labeled": n_labeled,
        "top1_accuracy": top1_acc,
        "top1_ci95": bootstrap_rate_ci(top1_vals, n_boot=n_boot, seed=seed) if n_labeled >= 2 else None,
        "top1_wilson_ci95": wilson_rate_ci(sum(top1_vals), n_labeled) if n_labeled >= 1 else None,
        "top3_accuracy": top3_acc,
        "top3_ci95": bootstrap_rate_ci(top3_vals, n_boot=n_boot, seed=seed) if n_labeled >= 2 else None,
        "top3_wilson_ci95": wilson_rate_ci(sum(top3_vals), n_labeled) if n_labeled >= 1 else None,
        "top1_macro_f1": top1_macro_f1,
        "per_class": per_class_summary,
        "unsupported_number_rate": float(unsupported_nums / total_nums) if total_nums > 0 else None,
        "total_numbers_checked": total_nums,
        "unsupported_numbers": unsupported_nums,
        "case_evidence_unsupported_rate": float(ev_unsupported_nums / ev_total_nums) if ev_total_nums > 0 else None,
        "citation_validity_rate": float(valid_cites / total_cites) if total_cites > 0 else None,
        "total_citations": total_cites,
        "valid_citations": valid_cites,
        "candidates_total": total_candidates,
        "candidates_without_citations": uncited_candidates,
        "uncited_candidate_rate": float(uncited_candidates / total_candidates) if total_candidates > 0 else None,
        "json_validity_rate": float(valid_json_count / n_total),
        "json_repair_rate": float(repaired_count / n_total),
        "schema_validity_rate": float(schema_valid_count / n_total),
        "refusal_rate": float(refusal_count / n_total),
        "truncation_rate": float(truncation_count / n_total),
        "error_rate": float(error_count / n_total),
        "mean_latency_s": float(np.mean(latencies)) if latencies else None,
        "median_latency_s": float(np.median(latencies)) if latencies else None,
        "total_input_tokens": sum(in_tokens) if in_tokens else None,
        "total_output_tokens": sum(out_tokens) if out_tokens else None,
        "mean_total_tokens": float(np.mean(tot_tokens)) if tot_tokens else None,
        "total_cost_usd": float(sum(costs)) if costs else None,
        "_top1_by_id": top1_hits,
        "_top3_by_id": top3_hits,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val * 100.0:.1f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def format_summary_markdown(
    arm_summaries: Sequence[dict[str, Any]],
    paired_tests: Sequence[dict[str, Any]],
    retrieval_eval: dict[str, Any] | None = None,
) -> str:
    """Formats a one-page Markdown summary table for the RAG experiment."""
    lines = [
        "# CMR RAG Experiment Summary",
        "",
        "Research candidates only; outputs are not clinical diagnoses.",
        "",
        "## Arm Summary",
        "",
        "| Arm | Input Level | RAG | n | Top-1 | Top-3 | Macro-F1 | Unsup. Num | Cite Valid | JSON Valid | Refusal | Latency (s) | Cost ($) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in arm_summaries:
        lines.append(
            f"| {row['arm']} | {row['input_level']} | {'on' if row['rag'] else 'off'} | {row['n_cases']} | "
            f"{_fmt_pct(row['top1_accuracy'])} | {_fmt_pct(row['top3_accuracy'])} | {_fmt_num(row['top1_macro_f1'])} | "
            f"{_fmt_pct(row['unsupported_number_rate'])} | {_fmt_pct(row['citation_validity_rate'])} | "
            f"{_fmt_pct(row['json_validity_rate'])} | {_fmt_pct(row['refusal_rate'])} | "
            f"{_fmt_num(row['mean_latency_s'], 2)} | {_fmt_num(row['total_cost_usd'], 4)} |"
        )
    lines.append("")

    if arm_summaries and any(r["n_labeled"] > 0 for r in arm_summaries):
        lines.extend(
            [
                "## Per-Class Top-1 Accuracy",
                "",
                "| Arm | Input Level | NOR | MINF | DCM | HCM | RV |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in arm_summaries:
            pc = row.get("per_class") or {}
            cols = " | ".join(_fmt_pct((pc.get(c) or {}).get("top1_accuracy")) for c in CLASSES)
            lines.append(f"| {row['arm']} | {row['input_level']} | {cols} |")
        lines.append("")

    if paired_tests:
        lines.extend(
            [
                "## Paired McNemar Tests (B - A)",
                "",
                "| Comparison | Input Level | Metric | n | A | B | Diff | 95% CI | McNemar p | Holm p |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pt in paired_tests:
            ci = (
                f"[{_fmt_pct(pt['ci95_low'])}, {_fmt_pct(pt['ci95_high'])}]"
                if pt["ci95_low"] is not None and pt["ci95_high"] is not None
                else ""
            )
            lines.append(
                f"| {pt['name']} ({pt['arm_a']} vs {pt['arm_b']}) | {pt['input_level']} | {pt['metric']} | "
                f"{pt['n_paired']} | {_fmt_pct(pt['rate_a'])} | {_fmt_pct(pt['rate_b'])} | "
                f"{_fmt_pct(pt['diff'])} | {ci} | {_fmt_num(pt['p_value'], 4)} | {_fmt_num(pt.get('p_value_holm'), 4)} |"
            )
        lines.append("")

    if retrieval_eval and retrieval_eval.get("n_questions", 0) > 0:
        lines.extend(
            [
                "## Retrieval Quality",
                "",
                f"- Questions: {retrieval_eval['n_questions']}",
                f"- Recall@{retrieval_eval['k']}: {_fmt_pct(retrieval_eval['recall_at_k'])}",
                f"- MRR@{retrieval_eval['k']}: {_fmt_num(retrieval_eval['mrr_at_k'])}",
                "",
            ]
        )

    return "\n".join(lines)


def _write_csv(path: Path, fieldnames: list[str], rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
    return path


def _discover_run_jsonl_files(runs_dir: Path) -> list[Path]:
    """Discovers arm JSONL files inside runs_dir and reject symlinks leaving the root."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")
    resolved_root = runs_dir.resolve()
    files: list[Path] = []
    for candidate in sorted(runs_dir.glob("*.jsonl")):
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Run file escapes runs_dir: {candidate}")
        if resolved.is_file():
            files.append(resolved)
    return files


def evaluate_experiment(
    runs_dir: Path | str,
    cases_path: Path | str,
    *,
    out_dir: Path | str,
    labels_path: Path | str | None = None,
    index_dir: Path | str | None = None,
    vector_index: VectorIndex | None = None,
    embedder: Embedder | None = None,
    gold_retrieval_path: Path | str | None = None,
    arms_config_path: Path | str | None = None,
    arms_config: dict[str, Any] | None = None,
    similarity_threshold: float = 0.55,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates all arm JSONL files in runs_dir and atomically write JSON, CSV, and Markdown reports."""
    run_files = _discover_run_jsonl_files(Path(runs_dir))
    if not run_files:
        raise FileNotFoundError(f"No arm JSONL files found in {runs_dir}")

    cases = load_cases_jsonl(cases_path)
    cases_by_id = {str(c["case_id"]): c for c in cases}

    labels_by_id: dict[str, str] | None = None
    if labels_path is not None and Path(labels_path).is_file():
        labels_by_id = json.loads(Path(labels_path).read_text(encoding="utf-8"))

    resolved_index = vector_index
    if resolved_index is None and index_dir is not None:
        idx_path = Path(index_dir)
        manifest_file = idx_path / "index_manifest.json"
        npz_file = idx_path / "index.npz"
        passages_file = idx_path / "passages.jsonl"
        emb_model = DEFAULT_EMBEDDING_MODEL
        emb_rev: str | None = None
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest.get("embedding_model"):
                emb_model = str(manifest["embedding_model"])
            emb_rev = manifest.get("embedding_revision")
        if npz_file.is_file() and passages_file.is_file():
            resolved_index = VectorIndex(
                idx_path,
                embedder=embedder or resolve_embedder(emb_model, revision=emb_rev),
            )

    passage_lookup: dict[str, Passage] = {}
    if resolved_index is not None:
        for p in resolved_index.get_all_passages():
            passage_lookup[p.passage_id] = p
    elif index_dir is not None:
        passages_file = Path(index_dir) / "passages.jsonl"
        if passages_file.is_file():
            for p in load_passages_jsonl(passages_file):
                passage_lookup[p.passage_id] = p

    arm_summaries_raw: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for rfile in run_files:
        records = [
            json.loads(line)
            for line in rfile.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            continue
        summary = evaluate_arm_records(
            records,
            cases_by_id=cases_by_id,
            labels_by_id=labels_by_id,
            passage_lookup=passage_lookup,
            vector_index=resolved_index,
            similarity_threshold=similarity_threshold,
            n_boot=n_boot,
            seed=seed,
        )
        arm_summaries_raw.append(summary)
        by_key[(summary["arm"], summary["input_level"])] = summary

    cfg = arms_config
    if cfg is None and arms_config_path is not None and Path(arms_config_path).is_file():
        cfg = load_arms_config(arms_config_path)

    configured_pairs = (cfg or {}).get("paired_comparisons") or []
    paired_results: list[dict[str, Any]] = []
    input_levels_present = sorted({s["input_level"] for s in arm_summaries_raw})

    for level in input_levels_present:
        for pair in configured_pairs:
            arm_a = str(pair["arm_a"])
            arm_b = str(pair["arm_b"])
            sa = by_key.get((arm_a, level))
            sb = by_key.get((arm_b, level))
            if sa is None or sb is None:
                continue
            for metric_name, map_key in (("top1_accuracy", "_top1_by_id"), ("top3_accuracy", "_top3_by_id")):
                shared_ids = sorted(set(sa[map_key]) & set(sb[map_key]))
                if not shared_ids:
                    continue
                res = mcnemar_test(
                    [sa[map_key][cid] for cid in shared_ids],
                    [sb[map_key][cid] for cid in shared_ids],
                    n_boot=n_boot,
                    seed=seed,
                )
                paired_results.append(
                    {
                        "name": str(pair.get("name", f"{arm_a}_vs_{arm_b}")),
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "input_level": level,
                        "metric": metric_name,
                        **res,
                    }
                )

    adjusted_p = holm_correction([pt.get("p_value") for pt in paired_results])
    for pt, p_holm in zip(paired_results, adjusted_p):
        pt["p_value_holm"] = p_holm

    retrieval_eval: dict[str, Any] | None = None
    if gold_retrieval_path is not None and resolved_index is not None:
        gpath = Path(gold_retrieval_path)
        if gpath.suffix.lower() == ".jsonl":
            gold_items = [json.loads(line) for line in gpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            gold_items = json.loads(gpath.read_text(encoding="utf-8"))
        retrieval_eval = evaluate_retrieval(resolved_index, gold_items, k=3)

    arm_summaries = [
        {k: v for k, v in s.items() if not k.startswith("_")}
        for s in arm_summaries_raw
    ]

    summary_payload = {
        "arms": arm_summaries,
        "paired_tests": paired_results,
        "retrieval": retrieval_eval,
    }

    table_fields = [
        "arm",
        "input_level",
        "model",
        "provider",
        "place",
        "rag",
        "n_cases",
        "n_labeled",
        "top1_accuracy",
        "top3_accuracy",
        "top1_macro_f1",
        "unsupported_number_rate",
        "citation_validity_rate",
        "uncited_candidate_rate",
        "json_validity_rate",
        "json_repair_rate",
        "schema_validity_rate",
        "refusal_rate",
        "truncation_rate",
        "error_rate",
        "mean_latency_s",
        "median_latency_s",
        "mean_total_tokens",
        "total_cost_usd",
    ]
    paired_fields = [
        "name",
        "arm_a",
        "arm_b",
        "input_level",
        "metric",
        "n_paired",
        "rate_a",
        "rate_b",
        "diff",
        "ci95_low",
        "ci95_high",
        "n00",
        "n01",
        "n10",
        "n11",
        "chi2_cc",
        "p_value",
        "p_value_holm",
    ]

    md = format_summary_markdown(arm_summaries, paired_results, retrieval_eval)

    dest = Path(out_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
    generated_names = ("summary.json", "summary_table.csv", "paired_tests.csv", "summary.md")
    try:
        (tmp_dir / "summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _write_csv(tmp_dir / "summary_table.csv", table_fields, arm_summaries)
        _write_csv(tmp_dir / "paired_tests.csv", paired_fields, paired_results)
        (tmp_dir / "summary.md").write_text(md, encoding="utf-8")

        if not dest.exists():
            os.replace(tmp_dir, dest)
        else:
            for fname in generated_names:
                os.replace(tmp_dir / fname, dest / fname)
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        **summary_payload,
        "out_dir": str(dest.resolve()),
        "summary_md": str((dest / "summary.md").resolve()),
    }
