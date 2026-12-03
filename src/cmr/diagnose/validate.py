"""Check an LLM draft against the measurements and the retrieved passages.

The checks reuse the helpers of cmr.rag.evaluate (citations, number matching) and cmr.rag.prompt (refusal).
A failed check never edits the draft. It only marks the draft needs_review.

Limits of these checks (they compare strings and numbers, they do not understand meaning):
- Chinese numerals such as 五十五% are not extracted, so they are not checked.
- A number is checked only against the metric name found earlier in the same clause.
- Hedging words are looked up as words. A sentence with a hedge word can still be wrong.
- "ok" only means the automatic checks found nothing. A doctor must still read the draft.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Mapping, Sequence

from cmr.rag.evaluate import (
    _BRACKET_ID_RE,
    _NUMBER_RE,
    _PASSAGE_ID_TOKEN_RE,
    _SEGMENT_REF_RE,
    _UNIT_EXPONENT_RE,
    _extract_numbers_from_text,
    _is_year_token,
    _number_matches_any,
    check_rag_citations,
    extract_case_numbers,
)
from cmr.rag.prompt import ParsedReport, detect_refusal

OK = "ok"
NEEDS_REVIEW = "needs_review"

# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------

# Wording stronger than "candidate". Each phrase is found first. Then the same clause is checked for a negation.
_STRONG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("diagnosed", re.compile(r"\bdiagnosed\b", re.IGNORECASE)),
    ("diagnosis_statement", re.compile(
        r"\bdiagnosis\s*(?:of\b|is\b|[:：]|[-–—]\s)|\bdiagnostic\s+(?:of|for)\b", re.IGNORECASE)),
    ("confirmed", re.compile(r"\bconfirm(?:ed|s)\b|\b(?:can|will|do|must)\s+confirm\b", re.IGNORECASE)),
    ("definitive", re.compile(
        r"\bdefinit(?:ive|ively|e|ely)\b|\bpathognomonic\b|\bunequivocal(?:ly)?\b|\bundoubted(?:ly)?\b"
        r"|\bcertain(?:ly)?\b|\bclearly\b|\bobvious(?:ly)?\b|\bestablish(?:es|ed)\b", re.IGNORECASE)),
    ("patient_has", re.compile(r"\bpatient(?:'s)?\s+(?:has|have|suffers|presents with)\b", re.IGNORECASE)),
    ("zh_strong", re.compile(
        r"確診|已診斷|診斷為|診斷[:：]|診斷確立|確定診斷|罹患|患有|可確定|證實|確認為|無庸置疑|毫無疑問|無疑|肯定|一定是"
        r"|確定是|就是|即為|必為|必定|明確為|確立")),
)
_EN_NEGATION = {"not", "no", "never", "cannot", "can't", "isn't", "aren't", "wasn't", "doesn't", "don't", "without"}
_EN_NOT_NEGATION_RE = re.compile(r"\b(?:no|without)\s+(?:any\s+)?(?:doubt|question|hesitation)\b", re.IGNORECASE)
_ZH_NEGATIONS = ("不是", "並非", "并非", "不構成", "不作為", "無法", "不能", "尚未", "沒有", "非臨床", "非診斷")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?<!\d)[.](?!\d)|[;!?:：。；！？,，、\n]|\b(?:but|however|although|yet|while)\b", re.IGNORECASE)

_DISEASE_CODE_RE = re.compile(r"\b(?:NOR|MINF|DCM|HCM|ARVC|ARVD|ARV)\b")  # case-sensitive: "nor" is a word
_DISEASE_NAME_RE = re.compile(
    r"dilated\s+cardiomyopathy|hypertrophic\s+cardiomyopathy|myocardial\s+infarction|arrhythmogenic"
    r"|normal\s+(?:heart|cardiac)|擴張型心肌病|擴張性心肌病|肥厚型心肌病|肥厚性心肌病|心肌梗[塞死]|右心室發育不良|正常心臟",
    re.IGNORECASE,
)
HEDGE_RE = re.compile(
    r"\bcandidates?\b|\bpossib\w*|\bmay\b|\bmight\b|\bcould\b|\bconsider\w*|\bsuggest\w*|consistent\s+with"
    r"|compatible\s+with|in\s+keeping\s+with|\bsuspect\w*|\bsuspicious\b|\bprobabl\w*|\blikely\b|\bunlikely\b"
    r"|候選|可能|考慮|疑似|提示|不排除|可疑|或許",
    re.IGNORECASE,
)


# Weak hedges describe a pattern. They excuse a disease name only when the sentence holds no strong wording.
WEAK_HEDGE_RE = re.compile(
    r"characteristic\s+of|typical\s+of|typically|\bphenotype\b|\bpattern\b|reminiscent\s+of|典型|表現為",
    re.IGNORECASE,
)
# A recommendation sentence in follow-ups or caveats may name a disease without claiming it.
_RECOMMEND_RE = re.compile(
    r"\b(?:check|correlate|consider|review|assess|obtain|evaluate|perform|repeat|exclude|rule\s+out|differentiate|"
    r"recommend\w*|follow[- ]up|compare|discuss|ask)\b|建議|請|追蹤|檢查|評估|排除|比對",
    re.IGNORECASE,
)


def _negated(text: str, start: int, words_back: int = 3, chars_back: int = 4) -> bool:
    """True if a complete negation word stands in the same clause, within a few words (or characters) before start."""
    clause = _CLAUSE_SPLIT_RE.split(text[:start])[-1]
    clause = _EN_NOT_NEGATION_RE.sub(" ", clause)
    words = re.findall(r"[A-Za-z']+", clause)[-words_back:]
    if any(w.lower() in _EN_NEGATION for w in words):
        return True
    near = clause[-chars_back:]
    return any(z in near for z in _ZH_NEGATIONS)


def _texts(data: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield (location, text) for every free-text field of a parsed draft. List items carry their index."""
    for idx, cand in enumerate(data.get("candidates") or []):
        if not isinstance(cand, dict):
            continue
        for key in ("name", "rationale"):
            if isinstance(cand.get(key), str):
                yield f"candidates[{idx}].{key}", cand[key]
        ev = cand.get("case_evidence")
        for j, item in enumerate(ev if isinstance(ev, list) else []):
            if isinstance(item, str):
                yield f"candidates[{idx}].case_evidence[{j}]", item
    for section in ("suggested_followups", "caveats"):
        items = data.get(section)
        for j, item in enumerate(items if isinstance(items, list) else []):
            if isinstance(item, str):
                yield f"{section}[{j}]", item


def find_strong_wording(data: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """Return phrases that state a disease more strongly than 'candidate'.

    Two rules apply. (1) A blacklist of strong phrases, unless a negation stands in the same clause.
    (2) A whitelist: a sentence that names a disease must also hold a hedge word (candidate, may, suggest, ...).
    """
    hits: list[dict[str, str]] = []
    if not isinstance(data, Mapping):
        return hits
    for where, text in _texts(data):
        if where.endswith(".name"):
            continue
        for code, pattern in _STRONG_PATTERNS:
            for match in pattern.finditer(text):
                if not _negated(text, match.start()):
                    hits.append({"where": where, "code": code, "phrase": match.group(0)})
        for sentence in re.split(r"(?<!\d)[.](?!\d)|[;!?。；！？\n]", text):
            dm = _DISEASE_CODE_RE.search(sentence) or _DISEASE_NAME_RE.search(sentence)
            if dm is None or HEDGE_RE.search(sentence) or _negated(sentence, dm.start(), 5, 8):
                continue
            if where.startswith(("suggested_followups", "caveats")) and _RECOMMEND_RE.search(sentence):
                continue
            if WEAK_HEDGE_RE.search(sentence) and not any(
                pat.search(sentence) and not _negated(sentence, pat.search(sentence).start()) for _, pat in _STRONG_PATTERNS
            ):
                continue
            hits.append({"where": where, "code": "unhedged_disease", "phrase": sentence.strip()[:60]})
    return hits


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

_LV = r"(?:lv|left\s*ventric\w*|左心室|左室)?[\s-]*"
_RV = r"(?:rv|right\s*ventric\w*|右心室|右室)[\s-]*"
_TERMS: tuple[tuple[str, str], ...] = (
    (r"ejection\s*fraction|ef|射出分率|射血分率|射出率|射血分數", "ef_pct"),
    (r"end[- ]diastolic\s*volume\s*index|edvi|舒張末期容積指數", "edvi_ml_m2"),
    (r"end[- ]systolic\s*volume\s*index|esvi|收縮末期容積指數", "esvi_ml_m2"),
    (r"end[- ]diastolic\s*volume|edv|舒張末期容積|舒張末期體積", "edv_ml"),
    (r"end[- ]systolic\s*volume|esv|收縮末期容積|收縮末期體積", "esv_ml"),
    (r"stroke\s*volume|sv|每搏量|心搏量|搏出量", "sv_ml"),
)
_ALIASES: list[tuple[re.Pattern[str], tuple[str, ...]]] = []
for _t, _k in _TERMS:
    _ALIASES.append((re.compile(rf"(?<![A-Za-z0-9_]){_RV}(?:{_t})(?![A-Za-z0-9_])", re.IGNORECASE), (f"rv_{_k}",)))
    _ALIASES.append((re.compile(rf"(?<![A-Za-z0-9_]){_LV}(?:{_t})(?![A-Za-z0-9_])", re.IGNORECASE), (f"lv_{_k}",)))
for _pat, _keys in (
    (r"(?:lv\s*)?mass\s*index|心肌質量指數", ("lv_mass_index_g_m2",)),
    (r"(?:lv\s*|myocardial\s*)?mass|心肌質量|心肌重量", ("lv_mass_ed_g",)),
    (r"bsa|body\s*surface\s*area|體表面積", ("bsa_m2",)),
    (r"wall\s*thickening|thickening|增厚", ("wt_segment_median_pct", "wt_segment_min_pct")),
    (r"wall\s*thickness|thickness|厚度", ("ed_local_max_mm", "ed_local_p95_mm", "ed_segment_median_mm")),
    (r"height|身高", ("height_cm",)),
    (r"weight|體重", ("weight_kg",)),
):
    _ALIASES.append((re.compile(rf"(?<![A-Za-z0-9_])(?:{_pat})(?![A-Za-z0-9_])", re.IGNORECASE), _keys))

_THRESHOLDS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p + r"\s*$", re.IGNORECASE), op)
    for p, op in (
        (r"(?:<=|≤|\bat\s+most|\bno\s+more\s+than)", "le"),
        (r"(?:>=|≥|\bat\s+least)", "ge"),
        (r"(?:<|\bbelow|\bunder|\bless\s+than|低於|小於)", "lt"),
        (r"(?:>|\babove|\bover|\bmore\s+than|\bgreater\s+than|高於|大於)", "gt"),
    )
)
_KEY_RE = re.compile(r"(?<![a-z0-9_])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![a-z0-9_])", re.IGNORECASE)
_PROB_RE = re.compile(r"probabilit|likelihood|機率|概率|可能性|confidence|score|分數", re.IGNORECASE)
_TEMPORAL_RE = re.compile(
    r"\bfrom\s*[~≈]?\s*\d|\bprior\b|\bprevious(?:ly)?\b|\bhad\s+been\b|\bimproved\b|\bworsen\w*|\bdeteriorat\w*"
    r"|\bdeclined?\b|\bbefore\b|\bearlier\b|\bformerly\b|\bused\s+to\b|之前|曾|過去|先前|以前|改善|惡化",
    re.IGNORECASE,
)
_TIME_UNIT_RE = re.compile(r"^\s*[-–]?\s*(?:years?|months?|weeks?|days?|hours?|yr|mo|年|個月|月|週|周|天|日|小時|次)", re.IGNORECASE)
_CITE_AFTER_RE = re.compile(r"^\s*(?:%|mL|ml|mm|g|pp)?\s*[\[(]\s*[A-Za-z0-9_.-]*_p\d", re.IGNORECASE)
_SUB_RE = re.compile(r"[,，()（）]|\b(?:which|that|and|but|while)\b", re.IGNORECASE)
_SEGMENT_KEYS = ("wt_segment_median_pct", "wt_segment_min_pct", "ed_local_max_mm", "ed_local_p95_mm", "ed_segment_median_mm")
_SENT_RE = re.compile(r"(?<!\d)[.](?!\d)|[;!?。；！？\n]")


def _mask_dots(text: str) -> str:
    """Keep abbreviations such as e.g. and i.e. from ending a sentence. The text length stays the same."""
    return _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + " ", text)


def _mask(pattern: re.Pattern[str], text: str) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _metric_value(metrics: Mapping[str, Any], key: str) -> float | None:
    entry = next((v for name, v in metrics.items() if str(name).lower() == key), None)
    raw = entry.get("value") if isinstance(entry, dict) else entry
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


_SEG_WORDS = {"basal", "mid", "apical", "anterior", "anteroseptal", "inferoseptal", "inferior", "inferolateral",
              "anterolateral", "septal", "lateral"}
_SEG_CLAUSE_RE = re.compile(r"\b(?:basal|mid|apical|anterior|anteroseptal|inferoseptal|inferior|inferolateral|anterolateral|"
                            r"septal|lateral|segments?)\b|thickening|thickness", re.IGNORECASE)
_SEG_KEY_RE = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*[:=]\s*$")
_ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|vs|approx|etc|cf)\.", re.IGNORECASE)


def _segment_key_check(key: str, raw: str, val: float, case: Mapping[str, Any]) -> bool | None:
    """Check `basal_anterior_wall_thickening_pct=2.65` style evidence by segment key. None: not a segment key
    or no segment values in the case. The sign must match."""
    parts = key.lower().split("_")
    if len(parts) < 3 or parts[0] not in {"basal", "mid", "apical"}:
        return -1  # type: ignore[return-value]
    rows = [r for r in (case.get("aha17") or []) if isinstance(r, dict) and r.get("segment_id") != 17]
    if not rows:
        return None
    qi = next((i for i, w in enumerate(parts) if w in ("wall", "thickening", "thickness")), None)
    if qi is None or qi < 2:
        return -1  # type: ignore[return-value]
    name = "_".join(parts[:qi])
    row = next((r for r in rows if str(r.get("segment_name") or "").lower() == name), None)
    if row is None:
        return False
    rest = "_".join(parts[qi:])
    field = ("wall_thickening_pct" if "thickening" in rest else
             "thickness_ES_median_mm" if re.search(r"(?:^|_)es(?:_|$)", rest) else "thickness_ED_median_mm")
    v = row.get(field)
    if not isinstance(v, (int, float)):
        return False
    return bool(_number_matches_any(raw, val, [float(v), round(float(v), 2)]))


def _segment_check(
    clause: str, pos: int, raw: str, val: float, case: Mapping[str, Any], vocab: set[str], keys: tuple[str, ...]
) -> bool | None:
    """Check a segment-level number (thickening or thickness of a named wall).

    True: it matches a value of the named AHA segment(s) or the case-level metric.
    None: the case holds no AHA segment values (for example removed because the orientation is unverified).
    False: segment values exist but none matches (the caller then applies the usual metric check).
    """
    rows = [r for r in (case.get("aha17") or []) if isinstance(r, dict) and r.get("segment_id") != 17]
    if not rows:
        return None
    low = clause[:pos].lower()
    tokens = {w for w in vocab if re.search(rf"(?<![a-z]){w}(?![a-z])", low)}
    chosen = [r for r in rows if tokens <= set(str(r.get("segment_name") or "").lower().split("_"))] or rows
    fields = ("wall_thickening_pct",) if ("wt_segment_median_pct" in keys or not keys) and "thickness" not in low else (
        "thickness_ED_median_mm", "thickness_ES_median_mm")
    refs = [float(r[f]) for r in chosen for f in fields if isinstance(r.get(f), (int, float))]
    refs += [round(x, 2) for x in refs]
    return True if _number_matches_any(raw, val, refs) else False


def _name_spans(clause: str, metric_keys: Sequence[str]) -> list[tuple[int, int, tuple[str, ...]]]:
    """Metric names found in one clause. At an overlap the longest name wins (so 'RV EDV' is never an LV name)."""
    found: list[tuple[int, int, tuple[str, ...]]] = []
    for rx, keys in _ALIASES:
        for m in rx.finditer(clause):
            found.append((m.start(), m.end(), keys))
    for m in _KEY_RE.finditer(clause):
        if m.group(1).lower() in metric_keys:
            found.append((m.start(), m.end(), (m.group(1).lower(),)))
    found.sort(key=lambda f: (-(f[1] - f[0]), f[0]))
    kept: list[tuple[int, int, tuple[str, ...]]] = []
    for f in found:
        if all(f[1] <= k[0] or f[0] >= k[1] for k in kept):
            kept.append(f)
    return sorted(kept)


def _relation_ok(op: str, measured: float, claimed: float, pct: bool) -> bool:
    if pct and claimed <= 1.0 < abs(measured):
        claimed *= 100.0
    tol = 0.05
    return {"lt": measured < claimed + tol, "le": measured <= claimed + tol,
            "gt": measured > claimed - tol, "ge": measured >= claimed - tol}[op]


def check_numbers(
    data: Mapping[str, Any], case: Mapping[str, Any], passages: Sequence[Any], *, include_classifier: bool = True
) -> dict[str, Any]:
    """Check every number of the draft against the metric it names.

    - A number is bound to the last metric name before it in the same clause. It must match that metric only
      (percent or fraction, rounding tolerated).
    - After a threshold word (above, <=, 低於, ...) the claimed relation must hold for the measured value,
      and the threshold must come from a retrieved passage or the case.
    - Classifier probabilities are accepted only next to a word like probability or 機率.
    - A number without a metric name is unverified, unless a citation marker follows it or a time unit.
    - A clause that talks about earlier values (from, previous, improved, 之前, ...) makes all its numbers unverified.
    Returns counts, the list of unsupported numbers and "marks": {location: [[start, end, "ok"|"unverified"], ...]}.
    """
    metrics = case.get("clinical_metrics") or {}
    metric_keys = {str(k).lower() for k in metrics}
    case_numbers = extract_case_numbers(dict(case), include_classifier=False)
    prob_numbers: list[float] = []
    dc = case.get("disease_candidates") or case.get("classifier_candidates") or {}
    if include_classifier:
        for sc in (dc.get("class_scores") or {}).values():
            if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                prob_numbers += [float(sc), float(sc) * 100.0, round(float(sc) * 100.0, 1)]
        if isinstance(dc.get("top_margin"), (int, float)):
            prob_numbers += [float(dc["top_margin"]), float(dc["top_margin"]) * 100.0]
    passage_numbers: list[float] = []
    for p in passages:
        passage_numbers.extend(v for _, v in _extract_numbers_from_text(p.text, skip_years=True))
    ids = [p.passage_id for p in passages]
    total = 0
    bad: list[dict[str, Any]] = []
    marks: dict[str, list[list[Any]]] = {}
    unverifiable: list[dict[str, Any]] = []
    rows_vocab = _SEG_WORDS | {w for r in (case.get("aha17") or []) if isinstance(r, dict)
                  for w in str(r.get("segment_name") or "").lower().split("_") if w}
    for where, text in _texts(data):
        if where.endswith(".name"):
            continue
        clean = text.replace("−", "-").replace("–", "-") if re.search(r"(?<![\w.])[−–]\d", text) else text
        clean = _mask_dots(clean)
        for pid in ids:
            clean = clean.replace(pid, " " * len(pid))
        for pat in (_BRACKET_ID_RE, _PASSAGE_ID_TOKEN_RE, _SEGMENT_REF_RE, _UNIT_EXPONENT_RE):
            clean = _mask(pat, clean)
        bounds = [0] + [m.end() for m in _SENT_RE.finditer(clean)] + [len(clean)]
        for m in _NUMBER_RE.finditer(clean):
            raw, val = m.group(1), float(m.group(1))
            if _is_year_token(raw) and "case_evidence" not in where:
                continue
            total += 1
            cs = max(b for b in bounds if b <= m.start(1))
            ce = min(b for b in bounds if b >= m.end(1))
            clause = clean[cs:ce]
            pos = m.start(1) - cs
            before, after = clause[:pos], clause[pos + len(raw):]
            ok = False
            names = [n for n in _name_spans(clause, metric_keys) if n[1] <= pos]
            threshold = next((op for rx, op in _THRESHOLDS if rx.search(before)), None)
            sub_edges = [0] + [x.end() for x in _SUB_RE.finditer(clause)] + [len(clause)]
            sub = clause[max(e for e in sub_edges if e <= pos): min(e for e in sub_edges if e >= pos + len(raw))]
            seg_names = names[-1][2] if names else ()
            if _TEMPORAL_RE.search(sub):
                ok = False
            elif _TIME_UNIT_RE.match(after):
                ok = True
            elif _PROB_RE.search(before[-30:] + " " + after[:16]):
                ok = _number_matches_any(raw, val, prob_numbers)
            elif (kc := _SEG_KEY_RE.search(before)) and (sk := _segment_key_check(kc.group(1), raw, val, case)) != -1:
                ok = sk  # True / False / None (None: segment values not in the prompt)
            elif not names and _SEG_CLAUSE_RE.search(before) and (sg := _segment_check(
                clause, pos, raw, val, case, rows_vocab, ()
            )) is not False:
                ok = sg
            elif names and set(seg_names) & set(_SEGMENT_KEYS) and _segment_check(
                clause, pos, raw, val, case, rows_vocab, seg_names
            ) is not False:
                ok = _segment_check(clause, pos, raw, val, case, rows_vocab, seg_names)  # True or None
            elif names:
                keys = names[-1][2]
                measured = [(k, _metric_value(metrics, k)) for k in keys]
                measured = [(k, v) for k, v in measured if v is not None]
                if threshold:
                    ok = bool(measured) and all(
                        _relation_ok(threshold, v, val, k.endswith("_pct")) for k, v in measured
                    ) and _number_matches_any(raw, val, passage_numbers + case_numbers)
                else:
                    refs: list[float] = []
                    for k, v in measured:
                        refs += [v, round(v, 2)] + ([v / 100.0] if k.endswith("_pct") and "." in raw and val <= 1.0 else [])
                    ok = _number_matches_any(raw, val, refs)
            elif threshold:
                ok = _number_matches_any(raw, val, passage_numbers + case_numbers)
            else:
                ok = bool(_CITE_AFTER_RE.match(after)) and _number_matches_any(raw, val, passage_numbers)
            if ok is None:
                marks.setdefault(where, []).append([m.start(1), m.end(1), "unverifiable"])
                unverifiable.append({"source": where, "raw": raw, "value": val})
                continue
            marks.setdefault(where, []).append([m.start(1), m.end(1), "ok" if ok else "unverified"])
            if not ok:
                bad.append({"source": where, "raw": raw, "value": val})
    return {
        "total_numbers": total,
        "unverifiable_numbers": len(unverifiable),
        "unverifiable_values": unverifiable,
        "supported_numbers": total - len(bad) - len(unverifiable),
        "unsupported_numbers": len(bad),
        "unsupported_values": bad,
        "marks": marks,
    }


def validate_reply(
    parsed: ParsedReport | None,
    case: Mapping[str, Any],
    passages: Sequence[Any],
    *,
    raw_text: str = "",
    include_classifier: bool = True,
) -> dict[str, Any]:
    """Validate one reply. case is the de-identified case that went into the prompt.

    Returns {"status": "ok" | "needs_review", "issues": [...], ...}. Each issue has a code and a detail.
    """
    issues: list[dict[str, Any]] = []
    data = parsed.data if parsed is not None else None
    refused = bool((parsed is not None and parsed.refused) or detect_refusal(raw_text))
    if refused:
        issues.append({"code": "refusal", "detail": "The model refused or returned an empty reply."})
    if parsed is None or not parsed.valid_json or data is None:
        issues.append({"code": "invalid_json", "detail": "; ".join(parsed.errors) if parsed else "no reply"})
    elif not parsed.schema_valid:
        issues.append({"code": "schema_invalid", "detail": "; ".join(parsed.errors)})

    passage_ids = [p.passage_id for p in passages]
    lookup = {p.passage_id: p for p in passages}
    numbers: dict[str, Any] = {}
    citations: dict[str, Any] = {}
    strong: list[dict[str, str]] = []
    if isinstance(data, dict):
        numbers = check_numbers(data, case, passages, include_classifier=include_classifier)
        if numbers["unverifiable_numbers"]:
            issues.append(
                {
                    "code": "segment_value_unverifiable",
                    "severity": "info",
                    "detail": f"segment value not in prompt ({numbers['unverifiable_numbers']} number(s))",
                }
            )
        if numbers["unsupported_numbers"]:
            issues.append(
                {
                    "code": "unsupported_number",
                    "detail": ", ".join(
                        f"{v['raw']} ({v['source']})" for v in numbers["unsupported_values"][:10]
                    ),
                }
            )
        citations = check_rag_citations(data, retrieved_passage_ids=passage_ids, passage_lookup=lookup)
        if citations["invalid_citations"]:
            bad = [d for d in citations["details"] if not d["valid"]]
            issues.append(
                {
                    "code": "invalid_citation",
                    "detail": ", ".join(f"{d['passage_id'] or '?'} ({d['reason']})" for d in bad[:10]),
                }
            )
        if passages and citations["candidates_without_citations"]:
            issues.append(
                {
                    "code": "uncited_candidate",
                    "severity": "info",
                    "detail": f"未引用指引段落：{citations['candidates_without_citations']} candidate(s) without citation",
                }
            )
        strong = find_strong_wording(data)
        if strong:
            issues.append(
                {
                    "code": "strong_wording",
                    "detail": ", ".join(f"{h['phrase']} ({h['where']})" for h in strong[:10]),
                }
            )
    return {
        "status": NEEDS_REVIEW if any(i.get("severity", "review") == "review" for i in issues) else OK,
        "issues": issues,
        "refused": refused,
        "numbers": {
            k: numbers.get(k)
            for k in ("total_numbers", "supported_numbers", "unsupported_numbers", "unsupported_values", "unverifiable_numbers", "marks")
        }
        if numbers
        else {},
        "citations": {
            k: citations.get(k)
            for k in ("total_citations", "valid_citations", "invalid_citations", "candidates_without_citations")
        }
        if citations
        else {},
        "strong_wording": strong,
    }
