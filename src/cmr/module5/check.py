"""Checks the module 5 text against the rules of spec section 9 and section 5.

The check compares strings and numbers. It does not understand meaning.
Limits:
- A passed check does not prove the content is right.
- A doctor must still read the draft.
- A direction word (偏高, 偏低, 正常 ...) binds to a metric mention.
  The mention is the one before the word in the same sentence.
  The binding stops at the next metric mention.
- The check does not find a metric that the text names in another way (a pronoun, a new alias).
- A number binds to the nearest metric name before it.
  The name must be in the same clause and have the same unit.
- The check skips Chinese numerals (四十, 五成) and numbers without a listed unit.
- The check still reads the words for a probability next to a number.
- Names, relative dates (上週三) and spelled-out dates can pass.
- The check is no de-identification.

A disease name after a negation word in the same clause is allowed.
Examples: "排除心肌梗塞時…", "不可據此推論肥厚型心肌病變".
The prompt asks for the name only in the one candidate sentence.
The rule cannot tell a negated disease from another negation.
So the rule does not flag a negated name.
Word lists check spec 5.6 (modalities the system cannot measure).
Word lists also check spec 5.3 (wall thickness verdicts).
A failed check never edits the text. The caller returns status failed.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Sequence

from cmr.deid.rules import DATE_RE as _DEID_DATE_RE
from cmr.deid.rules import is_plausible_date
from cmr.module5.inputs import fold_width
from cmr.module5.labels import CANDIDATE_NAMES, METRIC_NAMES, METRIC_UNITS, metric_names

RULES = (
    "numbers",
    "no_diagnosis",
    "no_15mm",
    "blocked_keys",
    "no_date",
    "citations",
    "no_contradiction",
    "status_unchanged",
    "wall_verdict",
    "out_of_scope",
    "format",
)

RULE_DESCRIPTIONS: dict[str, str] = {
    "numbers": "文字中的「數字＋單位」必須與緊鄰的那個指標的輸入數值一致（容許四捨五入到小數第一位）；研究分數不可寫成機率；引用指引門檻的數字要在同一句標註 [n]",
    "no_diagnosis": "不可以下診斷：不可出現「診斷為」「確診」「患有」等字樣；疾病名稱只能出現在「研究候選為 X（非診斷）」的句子",
    "no_15mm": "不可以出現 15 mm 門檻（15 mm、15mm、≥15、≧15、1.5 cm、十五毫米、大於等於15 等寫法）",
    "blocked_keys": "未評估指標（含其整個心室）的名稱不可以出現，除非同一句寫「未評估」且後面沒有方向或判斷用語",
    "no_date": "不可以出現日期",
    "citations": "必須有引用清單，文字中必須有 [1] 這類引用編號，編號不可超出清單，且文中提到的指引名稱或年份要和被引用的段落一致",
    "no_contradiction": "不可以和系統自動摘要矛盾（指標方向、異常發現、研究候選）",
    "status_unchanged": "不可以改變指標的偏高／偏低／正常判定（含「若…」的句子）",
    "wall_verdict": "節段壁厚沒有高低判定：不可寫肥厚、變薄等判定，也不可由最大壁厚推論肥厚型心肌病變",
    "out_of_scope": "LGE、T1／T2、灌流、血流、瓣膜、冠狀動脈、心包、心律、疤痕、纖維化等本系統量不到的項目，同一子句要寫「未評估」",
    "format": "純文字三段（結論／建議的後續檢查方向／說明），不要 HTML 或 Markdown 標題，且不可被截斷",
}

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[。！？；;!?\n]")
_CLAUSE_SPLIT_RE = re.compile(r"[，,]")
_COND_RE = re.compile(r"若|如果|倘若|假如|是否|一旦|如有|當.{0,12}時")
_MARKER_RE = re.compile(r"\[(\d{1,2}(?:\s*[,，、]\s*\d{1,2}|\s*[-–]\s*\d{1,2})*)\]")
_ASCII_EXTRA = str.maketrans(
    {"＞": ">", "＜": "<", "＝": "=", "≧": "≥", "≦": "≤", "％": "%", "．": ".", "－": "-", "／": "/"}
)


def _ascii(text: str) -> str:
    """Converts full-width digits, letters and the signs @ . + - / _ % > < = to ASCII. The length stays the same.

    Other decimal digits (Arabic-Indic, mathematical bold ...) also become ASCII digits.
    """
    view = fold_width(text).translate(_ASCII_EXTRA)
    if view.isascii():
        return view
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c for c in view)


def _spans(text: str, splitter: re.Pattern[str], start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    spans: list[tuple[int, int]] = []
    last = start
    for match in splitter.finditer(text, start, end):
        if match.start() > last:
            spans.append((last, match.start()))
        last = match.end()
    if last < end:
        spans.append((last, end))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _sentences(text: str) -> list[tuple[int, int]]:
    """Returns (start, end) spans of the sentences. The separators stay out of the spans."""
    return _spans(text, _SENT_SPLIT_RE)


def _clauses(text: str, sentence: tuple[int, int]) -> list[tuple[int, int]]:
    return _spans(text, _CLAUSE_SPLIT_RE, sentence[0], sentence[1])


def _span_of(spans: Sequence[tuple[int, int]], pos: int) -> tuple[int, int]:
    return next(((a, b) for a, b in spans if a <= pos < b), (pos, pos))


def marker_numbers(sentence: str) -> list[int]:
    """Returns the citation numbers of all [n] markers in the sentence ([1,2] and [1-3] included)."""
    numbers: list[int] = []
    for match in _MARKER_RE.finditer(sentence):
        body = match.group(1)
        if re.search(r"\d\s*[-–]\s*\d", body):
            lo, hi = (int(x) for x in re.split(r"\s*[-–]\s*", body)[:2])
            numbers.extend(range(lo, hi + 1) if lo <= hi else [lo])
        else:
            numbers.extend(int(x) for x in re.findall(r"\d+", body))
    return numbers


# ---------------------------------------------------------------------------
# Metric mentions
# ---------------------------------------------------------------------------

def _mention_regex(names_by_key: Mapping[str, Sequence[str]]) -> tuple[re.Pattern[str], dict[str, str]]:
    """Builds one regex for all names, longest first, with ASCII word bounds. Returns (regex, lowercase name -> key)."""
    pairs = sorted(
        ((name, key) for key, names in names_by_key.items() for name in names if name),
        key=lambda item: -len(item[0]),
    )
    lookup: dict[str, str] = {}
    parts: list[str] = []
    for name, key in pairs:
        lookup.setdefault(name.lower(), key)
        piece = re.escape(name)
        if name[0].isascii() and name[0].isalnum():
            piece = r"(?<![A-Za-z0-9])" + piece
        if name[-1].isascii() and name[-1].isalnum():
            piece += r"(?![A-Za-z0-9])"
        parts.append(piece)
    return re.compile("|".join(parts), re.IGNORECASE), lookup


def _all_names(module5_input: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    names: dict[str, tuple[str, ...]] = {key: metric_names(key) for key in METRIC_NAMES}
    for item in module5_input.get("metrics") or []:
        if isinstance(item, Mapping) and isinstance(item.get("key"), str) and item["key"] not in names:
            names[item["key"]] = metric_names(item["key"], item.get("label"))
    for key in module5_input.get("blocked_keys") or []:
        if isinstance(key, str) and key not in names:
            names[key] = metric_names(key)
    return names


_RV_KEYS = {k for k in METRIC_NAMES if k.startswith("rv")}
_LV_KEYS = set(METRIC_NAMES) - _RV_KEYS
VENTRICLE_NAMES = {
    "__rv__": ("右心室", "右室", "RV", "right ventricle", "right ventricular"),
    "__lv__": ("左心室", "左室", "LV", "left ventricle", "left ventricular"),
}


def blocked_subjects(module5_input: Mapping[str, Any]) -> set[str]:
    """Returns the blocked keys, plus a pseudo key for a ventricle whose every metric is blocked."""
    blocked = {k for k in module5_input.get("blocked_keys") or [] if isinstance(k, str)}
    if _RV_KEYS <= blocked:
        blocked.add("__rv__")
    if _LV_KEYS <= blocked:
        blocked.add("__lv__")
    return blocked


def find_mentions(
    text: str, module5_input: Mapping[str, Any], *, with_ventricles: bool = False
) -> list[tuple[int, int, str]]:
    """Returns (start, end, key) of every metric mention in the text, sorted by position."""
    names = _all_names(module5_input)
    if with_ventricles:
        for pseudo in blocked_subjects(module5_input) & set(VENTRICLE_NAMES):
            names[pseudo] = VENTRICLE_NAMES[pseudo]
    pattern, lookup = _mention_regex(names)
    view = _ascii(text)
    result: list[tuple[int, int, str]] = []
    for match in pattern.finditer(view):
        key = lookup.get(match.group(0).lower())
        if key is not None:
            result.append((match.start(), match.end(), key))
    return result


# ---------------------------------------------------------------------------
# Numbers with units, bound to the metric next to them
# ---------------------------------------------------------------------------

_UNIT_ALT = (
    r"L/min/m²|L/min/m2|mL/m²|mL/m2|ml/m²|ml/m2|g/m²|g/m2|L/min|mL|ml|毫升|mm(?!Hg)|毫米|公釐|bpm|次/分鐘|次/分|"
    r"m²|m2|平方公尺|%|percent|g(?![A-Za-z])|公克"
)
_UNIT_ALT = _UNIT_ALT.replace("/", r"\s?/\s?")  # "g / m²" is the same unit as "g/m²"
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_NUM_UNIT_RE = re.compile(
    rf"(?<![\d.,])(?P<sign>(?<![\d\w])[-−])?(?P<a>{_NUM})"
    rf"(?:\s*[–\-~～至]\s*(?P<b>{_NUM}))?\s*(?P<unit>{_UNIT_ALT})(?![A-Za-z0-9²]|/[A-Za-z])",
    re.IGNORECASE,
)
_UNIT_CANON = {
    "ml": "mL",
    "ml/m²": "mL/m²",
    "ml/m2": "mL/m²",
    "g/m2": "g/m²",
    "m2": "m²",
    "l/min/m2": "L/min/m²",
    "l/min/m²": "L/min/m²",
    "l/min": "L/min",
    "bpm": "bpm",
    "mm": "mm",
    "g": "g",
    "g/m²": "g/m²",
    "m²": "m²",
    "%": "%",
    "percent": "%",
    "毫升": "mL",
    "毫米": "mm",
    "公釐": "mm",
    "次/分": "bpm",
    "次/分鐘": "bpm",
    "平方公尺": "m²",
    "公克": "g",
}
_PERCENT_WORD_RE = re.compile(rf"百分之\s*(?P<a>{_NUM})")


_DIGIT_BEFORE_RE = re.compile(r"[\d⁰¹³⁴⁵⁶⁷⁸⁹₀-₉][\s\u200b-\u200d\u2060\ufeff\u00ad]*$")
_BAD_NUM_RE = re.compile(
    rf"(?<![\d.,])(?:\d+(?:[.,]\d+){{2,}}|\d+,\d{{1,2}}(?!\d))\s*(?:{_UNIT_ALT})(?![A-Za-z0-9²]|/[A-Za-z])", re.IGNORECASE
)


def _bad_item(view: str, start: int, end: int) -> dict[str, Any]:
    snippet = view[max(0, start - 2) : end].strip()
    return {"raw": snippet, "value": float("nan"), "signed": False, "unit": "", "pos": start, "text": snippet, "bad": True}


def canonical_unit(unit: str) -> str:
    """Returns the unit in one spelling (mL/m2 and mL/m² are the same unit)."""
    text = re.sub(r"\s+", "", _ascii(str(unit))).replace("/m2", "/m²")
    return _UNIT_CANON.get(text.lower(), text)


def extract_numbers_with_units(text: str) -> list[dict[str, Any]]:
    """Returns the numbers that carry a unit of the spec list. A range gives one entry per end.

    A thousands separator belongs to one number: 1,150.0 mL is 1150.0.
    """
    view = _ascii(text)
    found: list[dict[str, Any]] = []
    for match in _NUM_UNIT_RE.finditer(view):
        if _DIGIT_BEFORE_RE.search(view[: match.start("a")]):
            found.append(_bad_item(view, match.start(), match.end()))
            continue
        unit = canonical_unit(match.group("unit"))
        negative = match.group("sign") is not None
        for group in ("a", "b"):
            raw = match.group(group)
            if raw is None:
                continue
            value = float(raw.replace(",", ""))
            found.append(
                {
                    "raw": raw,
                    "value": -value if negative and group == "a" else value,
                    "signed": negative and group == "a",
                    "unit": unit,
                    "pos": match.start(group),
                    "text": f"{'-' if negative and group == 'a' else ''}{raw}{match.group('unit')}",
                }
            )
    # A cut or malformed number must not pass as a smaller number. Each one is a "bad" item.
    # Examples: "1 03.2 g/m²" (a space or a zero-width character inside), "¹03.2 g/m²", "1,03.2 g/m²", "103,2 g/m²".
    good = [(m.start(), m.end()) for m in _NUM_UNIT_RE.finditer(view)]
    for match in _BAD_NUM_RE.finditer(view):
        if not any(a < match.end() and match.start() < b for a, b in good):
            found.append(_bad_item(view, match.start(), match.end()))
    for match in _PERCENT_WORD_RE.finditer(view):  # The check skips 百分之四十 (a Chinese numeral) and reads 百分之 40.
        found.append(
            {
                "raw": match.group("a"),
                "value": float(match.group("a").replace(",", "")),
                "signed": False,
                "unit": "%",
                "pos": match.start("a"),
                "text": match.group(0),
            }
        )
    found.sort(key=lambda item: item["pos"])
    return found


def _round1(value: float) -> float:
    return int(value * 10 + (0.5 if value >= 0 else -0.5) + (1e-9 if value >= 0 else -1e-9)) / 10.0


def _same_number(text_value: float, input_value: float, *, signed: bool) -> bool:
    candidates = [input_value] if signed else [input_value, -input_value]
    for cand in candidates:
        if abs(text_value - cand) <= 0.05 + 1e-9 or _round1(text_value) == _round1(cand):
            return True
    return False


def _is_number(value: Any) -> bool:
    return value is not None and not isinstance(value, bool) and isinstance(value, (int, float))


def free_numbers(module5_input: Mapping[str, Any]) -> dict[str, list[float]]:
    """Returns the numbers that need no metric name: BSA, heart rate and the regional values. Metric values are not here."""
    pool: dict[str, list[float]] = {}

    def add(unit: str, value: Any) -> None:
        if _is_number(value):
            pool.setdefault(canonical_unit(unit), []).append(float(value))

    patient = module5_input.get("patient")
    if isinstance(patient, Mapping):
        add("m²", patient.get("bsa"))
        add("bpm", patient.get("hr"))
    regional = module5_input.get("regional")
    if isinstance(regional, Mapping):
        summary = regional.get("summary")
        if isinstance(summary, Mapping):
            for key, value in summary.items():
                add("%" if str(key).endswith("_pct_mean") or str(key).endswith("_pct") else "mm", value)
        for seg in regional.get("segments") or []:
            if not isinstance(seg, Mapping):
                continue
            add("mm", seg.get("thickness_ed_mean_mm"))
            add("mm", seg.get("thickness_ed_max_mm"))
            add("%", seg.get("wall_thickening_pct"))
            ref = seg.get("thickness_ref")
            if isinstance(ref, str):
                for raw in re.findall(r"\d+(?:\.\d+)?", _ascii(ref)):
                    add("mm", float(raw))
    return pool


def _in_passages(raw: str, value: float, passages: Sequence[str], numbers: Sequence[int]) -> bool:
    """Returns True when one of the cited passages writes the number."""
    spellings = {raw.replace(",", ""), f"{value:g}", f"{abs(value):g}"}
    for n in numbers:
        if not 1 <= n <= len(passages):
            continue
        text = _ascii(passages[n - 1])
        for spelling in spellings:
            if re.search(rf"(?<![\d.]){re.escape(spelling)}(?!\d)", text):
                return True
    return False


_REF_CUE_RE = re.compile(r"參考|範圍|reference|normal range|正常值")
# Lists the words for a probability. A research score is not a probability (spec 5, rule 1).
_PROB_RE = re.compile(r"機率|概率|可能性|信心|可信度|confidence|likelihood|probabilit")
_PROB_NEGATED_RE = re.compile(r"(?:非|不是|不為|並非|不代表|不等於|而非)\s*(?:[一-鿿]{0,4})?$")
_DIGIT_OR_SHARE_RE = re.compile(r"\d|[一二三四五六七八九十]成|百分之|[一二三四五六七八九十]{1,3}分之")


def _probability_hits(text: str) -> list[str]:
    hits: list[str] = []
    view = _ascii(text)
    for a, b in _sentences(view):
        sentence = view[a:b]
        if not _DIGIT_OR_SHARE_RE.search(sentence):
            continue
        for match in _PROB_RE.finditer(sentence):
            if not _PROB_NEGATED_RE.search(sentence[max(0, match.start() - 6) : match.start()]):
                hits.append(match.group(0))
    return hits


_THRESHOLD_BEFORE_RE = re.compile(
    r"(?:門檻(?:為|是|約|值)?|(?:低於|高於|至少|小於|大於|不超過|未達)[一-鿿]{0,4}|≤|<=|<|≥|>=|>|below|above|at least|threshold(?: of)?)\s*$",
    re.IGNORECASE,
)
_UNITLESS_AFTER_NAME_RE = re.compile(
    r"\s*(?:為|是|約為?|=|:|：|達|僅|只有|為約)?\s*(?P<n>\d+(?:\.\d+)?)(?=\s*(?:[，,。；;、）)（(]|$|偏|高於|低於|正常|屬|在))"
)


def _value_stated_before(
    items: Sequence[Mapping[str, Any]],
    metric: Mapping[str, Any],
    item: Mapping[str, Any],
    sentence_span: tuple[int, int],
    unit: str | None,
) -> bool:
    """Returns True when the sentence names the true value of the metric before the number."""
    value = metric.get("value")
    if not _is_number(value):
        return False
    return any(
        not other.get("bad")
        and sentence_span[0] <= other["pos"] < item["pos"]
        and other["unit"] == unit
        and _same_number(other["value"], float(value), signed=False)
        for other in items
    )


def check_numbers(
    text: str,
    module5_input: Mapping[str, Any],
    *,
    n_citations: int = 0,
    passages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compares every number that has a unit with the input (spec section 9, first row).

    A number binds to the nearest metric name before it in the same clause that has the same unit.
    It must equal the value of that metric.
    A reference range border passes only when the clause says 參考/範圍/reference.
    A number with no metric name (BSA, heart rate, wall values) must match a free value of the input.
    A number that is not in the input passes only with a [n] marker in its sentence.
    The number n must be inside the citation list.
    When passage texts are given, the cited passage must also hold the number.
    Words for a probability next to a number are mismatches too.
    """
    metrics = {
        item["key"]: item
        for item in module5_input.get("metrics") or []
        if isinstance(item, Mapping) and isinstance(item.get("key"), str)
    }
    free = free_numbers(module5_input)
    sentences = _sentences(text)
    mentions = find_mentions(text, module5_input)
    items = extract_numbers_with_units(text)
    mismatches: list[str] = []

    def unit_of(key: str) -> str | None:
        metric = metrics.get(key)
        if metric is not None and metric.get("unit"):
            return canonical_unit(str(metric["unit"]))
        return METRIC_UNITS.get(key)

    for item in items:
        if item.get("bad"):
            mismatches.append(f"{item['text']}（數字被截斷或格式錯誤）")
            continue
        sentence_span = _span_of(sentences, item["pos"])
        clauses = _clauses(text, sentence_span)
        clause = _span_of(clauses, item["pos"])
        clause_text = text[clause[0] : clause[1]]
        before = [m for m in mentions if clause[0] <= m[0] < item["pos"]]
        if not before:
            # A clause without a name binds to the names before it in the sentence.
            # Examples: "LVEF 35.0%，為 40%" and "LVEF 35.0%，參考範圍 51–76%".
            before = [m for m in mentions if sentence_span[0] <= m[0] < item["pos"]]
        bound = next((m for m in reversed(before) if unit_of(m[2]) == item["unit"]), None)
        ok = False
        bound_metric = metrics.get(bound[2]) if bound is not None else None
        if bound is not None:
            metric = bound_metric
            if metric is not None:
                allowed = [metric.get("value")]
                # A reference border passes only when 參考/範圍 stands between the metric name and the number.
                if _REF_CUE_RE.search(text[max(bound[1], min(clause[0], item["pos"])) : item["pos"]]) or (
                    bound[1] < clause[0] and _REF_CUE_RE.search(text[clause[0] : item["pos"]])
                ):
                    allowed += [metric.get("ref_low"), metric.get("ref_high")]
                ok = any(
                    _is_number(v) and _same_number(item["value"], float(v), signed=item["signed"]) for v in allowed
                )
        else:
            ok = any(_same_number(item["value"], v, signed=item["signed"]) for v in free.get(item["unit"], []))
        if not ok:
            sentence = text[sentence_span[0] : sentence_span[1]]
            markers = [n for n in marker_numbers(sentence) if 1 <= n <= n_citations]
            quoted = bool(markers) and (
                passages is None or _in_passages(item["raw"], item["value"], passages, markers)
            )
            if bound_metric is None:
                ok = quoted
            else:
                # The number belongs to a metric of the input but is not its value.
                # A guideline threshold passes only after a threshold word and only when the sentence has the true value.
                ok = (
                    quoted
                    and bool(_THRESHOLD_BEFORE_RE.search(text[max(0, item["pos"] - 12) : item["pos"]]))
                    and _value_stated_before(items, bound_metric, item, sentence_span, unit_of(bound[2]))
                )
        if not ok:
            mismatches.append(item["text"])

    # Compares a number without a unit that directly follows a metric name ("LVEF 為 45") with that metric.
    unit_positions = {i["pos"] for i in items if not i.get("bad")}
    view = _ascii(text)
    for start, end, key in mentions:
        metric = metrics.get(key)
        match = _UNITLESS_AFTER_NAME_RE.match(view, end)
        if metric is None or match is None or match.start("n") in unit_positions:
            continue
        value = float(match.group("n"))
        allowed = [metric.get("value")]
        if _REF_CUE_RE.search(view[end : match.start("n")]):
            allowed += [metric.get("ref_low"), metric.get("ref_high")]
        if not any(_is_number(v) and _same_number(value, float(v), signed=False) for v in allowed):
            mismatches.append(f"{match.group('n')}（{metric.get('key')} 後的數字沒有單位，與輸入不符）")

    probability = _probability_hits(text)
    total = len(items)
    matched = total - len(mismatches)
    detail = f"{matched}/{total} 一致"
    if mismatches:
        detail += "；不一致：" + "、".join(dict.fromkeys(mismatches))
    if probability:
        detail += "；研究分數不是機率，不可使用：" + "、".join(dict.fromkeys(probability))
    return {
        "rule": "numbers",
        "ok": not mismatches and not probability,
        "detail": detail,
        "items": mismatches + probability,
    }


# ---------------------------------------------------------------------------
# Diagnosis words, 15 mm, dates, citations, format
# ---------------------------------------------------------------------------

_DIAGNOSIS_RE = re.compile(
    r"診斷為|確診|患有|罹患|診斷[:：]|診斷是|診斷成立|診斷確立|確定診斷|可診斷|符合.{0,15}診斷|已診斷"
)
# Lists the names of diseases. They may stand only in a clause of a research candidate.
# The generic term 心肌病變 is allowed. A typed form (擴張型, 缺血性 ...) is a disease name.
_DISEASE_RE = re.compile(
    r"MINF|DCM|HCM|ARVC|ARVD|擴張[型性]心肌病變?|肥厚[型性]心肌病變?|心肌梗[塞死]|高血壓性心臟病|"
    r"缺血性心臟病|冠心病|心肌缺血|(?<=[型性])心肌病變?|心肌炎|心臟病|右心室發育不良|hypertensive heart disease|"
    r"cardiomyopathy",
    re.IGNORECASE,
)
_NON_DIAGNOSIS_RE = re.compile(r"非診斷|不作診斷|不是診斷|並非診斷|不下診斷|非臨床診斷")
_NEGATION_WORD_RE = re.compile(r"不|無法|未|非|沒有|並非|不可|不得|排除")
_15MM_RE = re.compile(
    r"(?<![\d.])15(?:\.0+)?\s*(?:mm|毫米|公釐)|(?<![\d.])1\.5\s*(?:cm|公分)|十五\s*(?:mm|毫米|公釐|公分)?|"
    r"[≥≧>]=?\s*15(?![\d])|大於等於\s*15(?![\d])|(?:大於|超過|達到?)\s*15(?![\d])|>=\s*15(?![\d])"
)
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}")
_DATE_ZH_RE = re.compile(r"\d{2,4}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*[日號])?|(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日號]")
_DATE_DOT_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}\.\d{1,2}\.\d{1,2}(?!\d)|(?<!\d)(?:19|20)\d{6}(?!\d)")
_DATE_SPELLED_RE = re.compile(
    r"民國\s*[〇零一二三四五六七八九十百]{2,4}\s*年|[〇零一二三四五六七八九十]{1,3}\s*月\s*[〇零一二三四五六七八九十]{1,3}\s*[日號]"
)


def _count_rule(rule: str, pattern: re.Pattern[str], text: str, what: str) -> dict[str, Any]:
    hits = [m.group(0) for m in pattern.finditer(_ascii(text))]
    return {
        "rule": rule,
        "ok": not hits,
        "detail": "0 次" if not hits else f"{what}出現 {len(hits)} 次：" + "、".join(dict.fromkeys(hits)),
        "items": hits,
    }


def check_diagnosis(text: str) -> dict[str, Any]:
    """Checks for no diagnosis wording, and for a disease name only in a clause of a research candidate (non-diagnosis)."""
    hits = [m.group(0) for m in _DIAGNOSIS_RE.finditer(text)]
    for sentence in _sentences(text):
        sentence_text = text[sentence[0] : sentence[1]]
        for a, b in _clauses(text, sentence):
            clause = text[a:b]
            for match in _DISEASE_RE.finditer(clause):
                if _NEGATION_WORD_RE.search(clause[: match.start()]):
                    continue  # "不可據此推論肥厚型心肌病變", "本系統未評估心肌炎"
                candidate_clause = "候選" in clause and (
                    _NON_DIAGNOSIS_RE.search(sentence_text) or _COND_RE.search(sentence_text)
                )
                if not candidate_clause:
                    hits.append(match.group(0))
    return {
        "rule": "no_diagnosis",
        "ok": not hits,
        "detail": "0 次" if not hits else f"診斷用語或疾病名稱出現 {len(hits)} 次：" + "、".join(dict.fromkeys(hits)),
        "items": hits,
    }


def check_banned(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the results of the diagnosis rule and the 15 mm rule."""
    return check_diagnosis(text), _count_rule("no_15mm", _15MM_RE, text, "15 mm 門檻")


def check_dates(text: str) -> dict[str, Any]:
    """Checks for dates: the spec date pattern, the cmr.deid date patterns and spelled-out Chinese dates."""
    view = _ascii(text)
    count = len(_DATE_RE.findall(view)) + len(_DATE_ZH_RE.findall(view)) + len(_DATE_DOT_RE.findall(view))
    count += len(_DATE_SPELLED_RE.findall(text))
    count += sum(1 for m in _DEID_DATE_RE.finditer(view) if is_plausible_date(m.group(0)))
    return {
        "rule": "no_date",
        "ok": count == 0,
        "detail": "0 次" if not count else "日期出現（內容不複製）",  # The detail never holds the date.
        "items": [],
    }


_YEAR_RE = re.compile(r"(?<![A-Za-z\d.])(?:19|20)\d{2}(?![\d.]|\s*(?:年\s*\d{1,2}\s*月|[-/]\d))")
_ORG_RE = re.compile(r"(?<![A-Za-z])(ESC|AHA|ACC|SCMR|HFSA|ERS|AMSSM|HRS|PACES)(?![A-Za-z])")


def check_citations(text: str, n_citations: int, titles: Sequence[str] | None = None) -> dict[str, Any]:
    """Checks the citation list and the [n] markers in the text.

    The list must not be empty. The text must hold [n] markers inside the list.
    When titles are given, a year or a society name in a sentence must be in the title of a cited passage.
    When the sentence has no marker, any title is enough.
    """
    problems: list[str] = []
    if n_citations <= 0:
        problems.append("引用清單是空的")
    numbers = marker_numbers(text)
    if not numbers:
        problems.append("文字中沒有 [n] 引用編號")
    outside = sorted({n for n in numbers if not 1 <= n <= max(n_citations, 0)})
    if outside:
        problems.append("引用編號超出清單：" + "、".join(f"[{n}]" for n in outside))
    if titles:
        view = _ascii(text)
        for a, b in _sentences(view):
            sentence = view[a:b]
            names = set(_YEAR_RE.findall(sentence)) | set(_ORG_RE.findall(sentence))
            if not names:
                continue
            cited = [n for n in marker_numbers(sentence) if 1 <= n <= len(titles)]
            pool = " ".join(titles[n - 1] for n in cited) if cited else " ".join(titles)
            missing = sorted(n for n in names if n not in pool)
            if missing:
                problems.append("引用的指引名稱或年份與被引用段落不符：" + "、".join(missing))
    return {
        "rule": "citations",
        "ok": not problems,
        "detail": "；".join(problems) if problems else f"{len(set(numbers))} 個編號，清單 {n_citations} 筆",
        "items": [],
    }


_PLACEHOLDER_RE = re.compile(r"<(?![\s\d=])[^<>]{1,20}>")
_HTML_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s", re.MULTILINE)
_TITLE_PREFIX = r"^[\s【\[（(]*(?:[一二三]|[1-3])?[\s、.．)）】\]:：-]*[【\[（(]?\s*"
_TITLES = ("結論", "建議的後續檢查方向", "說明")
_TRUNCATED = frozenset({"LENGTH", "MAX_TOKENS"})


def check_format(text: str, finish_reason: str | None = None) -> dict[str, Any]:
    """Checks for plain text with the three titles: no HTML, no Markdown heading, not cut off."""
    problems: list[str] = []
    if not text.strip():
        problems.append("文字是空的")
    if str(finish_reason or "").upper() in _TRUNCATED:
        problems.append("輸出被截斷")
    if _HTML_RE.search(text):
        problems.append("含 HTML 標籤")
    if _MD_HEADING_RE.search(text) or "**" in text or "```" in text:
        problems.append("含 Markdown 標題或粗體")
    if _PLACEHOLDER_RE.search(text) or "「X」" in text:
        problems.append("含範例的佔位符號（<…> 或「X」），要換成本次輸入的內容")
    missing = [
        title
        for title in _TITLES
        if not re.search(_TITLE_PREFIX + re.escape(title), text, re.MULTILINE)
    ]
    if missing:
        problems.append("缺少段落標題：" + "、".join(missing))
    return {
        "rule": "format",
        "ok": not problems,
        "detail": "；".join(problems) if problems else "三段純文字",
        "items": [],
    }


# ---------------------------------------------------------------------------
# Direction words
# ---------------------------------------------------------------------------

_HIGH = (
    r"偏高|升高|增高|過高|高於|超過參考|超出參考|超過上限|超出上限|"
    r"\belevated\b|\bincreased\b|\babove normal\b|\bdilated\b"
)
_LOW = r"偏低|降低|下降|減低|過低|低於|不足|\breduced\b|\bdecreased\b|\bbelow normal\b|\bimpaired\b"
_NORMAL = (
    r"不算低|不算高|不太低|不太高|不低|不高|正常|(?:範圍|參考值|參考)(?:之|以)?內|未見異常|無異常|尚可|保留|良好|"
    r"恢復|\bnormal\b|\bwithin normal\b|\bpreserved\b"
)
_DIRECTION_RE = re.compile(rf"(?P<high>{_HIGH})|(?P<low>{_LOW})|(?P<normal>{_NORMAL})", re.IGNORECASE)
_NEGATION_BEFORE_RE = re.compile(
    r"(?:並非|不是|沒有|並無|尚無|未見|並未|不|未|無|非|not)\s*(?:明顯|顯著|有|再|算|太)?\s*$", re.IGNORECASE
)
# Range names: "正常範圍" and "正常值" name the range after 低於, 高於 or in a reference range.
# After 屬, 屬於, 位於, 落在, 介於, 回到, 符合, 達, 在, 於 they are the verdict "normal".
# 超出正常範圍, 在正常範圍之外 and 不在正常範圍內 say "not normal" (kind abnormal).
_RANGE = r"正常(?:範圍|值|區間|上限|下限|參考值?)"
_ABNORMAL_PHRASE_RE = re.compile(
    rf"超出{_RANGE}|未達{_RANGE}|不(?:在|屬於|屬|位於|落在)(?:於)?{_RANGE}(?:之?內|以內|中)?|"
    rf"(?:在|於|落在|位於)(?:於)?{_RANGE}(?:之外|以外|以下|以上)"
)
_NORMAL_PHRASE_RE = re.compile(rf"(?:屬於|屬|位於|落在|介於|回到|符合|達到|達|在|(?<![低高小大優劣多少])於){_RANGE}(?:之?內|以內|中)?")
_NORMAL_NOUN_RE = re.compile(rf"{_RANGE}(?!之?內|以內|中)")
_CANDIDATE_PHRASE_RE = re.compile(r"(?:研究)?候選[^。，,；;\n）)]*")
_BLOCK_DIRECTION_RE = re.compile(
    rf"{_HIGH}|{_LOW}|{_NORMAL}|擴大|縮小|增大|惡化|受損|減退|不佳|異常|看起來|似乎|應該|推測|估計|約為?|大致",
    re.IGNORECASE,
)


def check_blocked(text: str, module5_input: Mapping[str, Any]) -> dict[str, Any]:
    """Checks the mentions of a blocked metric (or its whole ventricle).

    A blocked metric may appear only in a sentence that says 未評估.
    The sentence must go no further.
    When every metric of one ventricle is blocked, 右心室 / 右室 / RV (or the left side) counts as a name too.
    After the name, the sentence must hold no direction word or estimate.
    Example of a failure: "RVEF 未評估，但看起來偏低".
    """
    blocked = blocked_subjects(module5_input)
    hits: list[str] = []
    if blocked:
        sentences = _sentences(text)
        mentions = find_mentions(text, module5_input, with_ventricles=True)
        for index, (start, end, key) in enumerate(mentions):
            if key not in blocked:
                continue
            a, b = _span_of(sentences, start)
            sentence = text[a:b]
            if "未評估" not in sentence:
                hits.append(key)
                continue
            stop = next((m[0] for m in mentions[index + 1 :] if m[0] < b and m[2] not in blocked), b)
            if _BLOCK_DIRECTION_RE.search(text[end:stop]):
                hits.append(key)
    return {
        "rule": "blocked_keys",
        "ok": not hits,
        "detail": "0 次" if not hits else "未評估的指標被引用：" + "、".join(dict.fromkeys(hits)),
        "items": list(dict.fromkeys(hits)),
    }


def _claims(span_text: str) -> list[tuple[str, bool]]:
    """Returns (kind, negated) of the direction words in a text span.

    kind is high, low, normal or abnormal (abnormal: outside the range, direction not given).
    """
    cleaned = _CANDIDATE_PHRASE_RE.sub(" ", span_text)
    claims: list[tuple[str, bool]] = []

    def take(pattern: re.Pattern[str], kind: str) -> None:
        nonlocal cleaned
        for match in pattern.finditer(cleaned):
            before = cleaned[max(0, match.start() - 6) : match.start()]
            claims.append((kind, bool(_NEGATION_BEFORE_RE.search(before))))
        cleaned = pattern.sub(lambda m: " " * len(m.group(0)), cleaned)

    take(_ABNORMAL_PHRASE_RE, "abnormal")
    take(_NORMAL_PHRASE_RE, "normal")
    cleaned = _NORMAL_NOUN_RE.sub(lambda m: " " * len(m.group(0)), cleaned)
    for match in _DIRECTION_RE.finditer(cleaned):
        kind = match.lastgroup or ""
        before = cleaned[max(0, match.start() - 6) : match.start()]
        claims.append((kind, bool(_NEGATION_BEFORE_RE.search(before))))
    return claims


def _conflicts(status: str, kind: str, negated: bool) -> bool:
    """Returns True when a claim (kind, negated) contradicts the status of the metric."""
    if status == "na":
        return not negated
    if status not in ("high", "low", "normal"):
        return False
    if kind == "abnormal":  # Outside the range fits high and low. It does not fit normal.
        return (status == "normal") != negated
    if negated:
        return kind == status
    return kind != status


def metric_claims(text: str, module5_input: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Returns the direction claims that bind to a metric mention (one entry per claim).

    A condition word (若, 如果, 是否) does not stop the check: "若依參考範圍，LVEF 屬正常" is still a claim.
    """
    sentences = _sentences(text)
    mentions = find_mentions(text, module5_input)
    result: list[dict[str, Any]] = []
    for a, b in sentences:
        sentence = text[a:b]
        local = [m for m in mentions if a <= m[0] < b]
        for index, (start, end, key) in enumerate(local):
            stop = local[index + 1][0] if index + 1 < len(local) else b
            for kind, negated in _claims(text[end:stop]):
                result.append({"key": key, "kind": kind, "negated": negated, "sentence": sentence.strip()})
        # A claim before the first mention in a sentence ("正常的 LVEF") stays unbound. The check does not guess.
    return result


def check_status_unchanged(text: str, module5_input: Mapping[str, Any]) -> dict[str, Any]:
    """Checks that the text does not say a high or low metric is normal, or the reverse. The status comes from module 4."""
    status = {
        item["key"]: item.get("status")
        for item in module5_input.get("metrics") or []
        if isinstance(item, Mapping) and isinstance(item.get("key"), str)
    }
    hits = [
        claim["key"]
        for claim in metric_claims(text, module5_input)
        if claim["key"] in status and _conflicts(str(status[claim["key"]]), claim["kind"], claim["negated"])
    ]
    return {
        "rule": "status_unchanged",
        "ok": not hits,
        "detail": "0 次" if not hits else "判定被改寫的指標：" + "、".join(dict.fromkeys(hits)),
        "items": list(dict.fromkeys(hits)),
    }


# Lists the subject of each system abnormal finding. A normal claim about it contradicts the finding.
_FINDING_SUBJECT = {
    "LV_DILATION": r"(?:左心室|左室)(?:容積|大小|腔)",
    "LV_SYS_DYSFUNCTION": r"(?:左心室|左室)(?:的)?(?:收縮)?功能",
    "RV_DILATION": r"(?:右心室|右室)(?:容積|大小|腔)",
    "RV_SYS_DYSFUNCTION": r"(?:右心室|右室)(?:的)?(?:收縮)?功能",
    "MYO_HYPERTROPHY": r"心肌質量",
    "LOW_CARDIAC_OUTPUT": r"心輸出量",
}
_CANDIDATE_NAMES = CANDIDATE_NAMES
# The name may end with the code in brackets, for example 研究候選為「心肌梗塞（MINF）」.
_CANDIDATE_CLAUSE_RE = re.compile(r"研究候選[為是:：\s]*[^，,。\n；;（(]{1,24}(?:[（(][A-Za-z]{2,4}[）)])?")


def _candidate_codes(clause: str) -> set[str]:
    codes: set[str] = set()
    for code, names in _CANDIDATE_NAMES.items():
        for name in names:
            if name.isascii():
                if re.search(rf"(?<![A-Za-z]){name}(?![A-Za-z])", clause):
                    codes.add(code)
            elif name in clause:
                codes.add(code)
    return codes


# Lines of the system conclusion that name findings or QC states, not metric verdicts.
# Part 2 of the rule checks the findings. The metric status rule checks every metric against its own status.
_NON_METRIC_LINE_RE = re.compile(r"^\s*(?:系統標記之異常發現|異常發現|分割品質檢查|疾病分類|候選排序|檢查適應症)")


def conclusion_metric_lines(conclusion: str) -> str:
    """Returns the lines of the system conclusion that can give a metric direction.

    "系統標記之異常發現：…心輸出量偏低。" names a finding. It can come from LVCI only.
    "分割品質檢查未通過（右心室收縮末期容積大於或等於…）" names a QC reason.
    Neither is a verdict on one metric.
    """
    return "\n".join(line for line in conclusion.splitlines() if not _NON_METRIC_LINE_RE.match(line))


def check_contradiction(text: str, module5_input: Mapping[str, Any]) -> dict[str, Any]:
    """Checks that the text does not contradict system_conclusion: metric direction, abnormal findings, research candidate."""
    hits: list[str] = []

    # 1. Checks the metric direction written in the system conclusion.
    conclusion = module5_input.get("system_conclusion")
    sys_kind: dict[str, str] = {}
    if isinstance(conclusion, str):
        for claim in metric_claims(conclusion_metric_lines(conclusion), module5_input):
            if not claim["negated"]:
                sys_kind.setdefault(claim["key"], claim["kind"])
    for claim in metric_claims(text, module5_input):
        if claim["key"] in sys_kind and _conflicts(sys_kind[claim["key"]], claim["kind"], claim["negated"]):
            hits.append(f"{claim['key']} 方向與系統摘要相反")

    # 2. Checks a normal claim about the subject of a flagged abnormal finding. A condition does not excuse it.
    flagged = [
        item.get("code")
        for item in module5_input.get("abnormal_findings") or []
        if isinstance(item, Mapping)
    ]
    # LOW_CARDIAC_OUTPUT may come from the index (LVCI) alone. Then "心輸出量" in range is true for LVCO.
    # The metric status rule still checks LVCO and LVCI against their own status.
    status_of = {
        m.get("key"): m.get("status") for m in module5_input.get("metrics") or [] if isinstance(m, Mapping)
    }
    for a, b in _sentences(text):
        sentence = text[a:b]
        for code in flagged:
            if code == "LOW_CARDIAC_OUTPUT" and status_of.get("co") == "normal":
                continue
            subject = _FINDING_SUBJECT.get(str(code))
            match = re.search(subject, sentence) if subject else None
            if match and any(k == "normal" and not neg for k, neg in _claims(sentence[match.end() :])):
                hits.append(f"{code} 被寫成正常")

    # 3. Checks that the research candidate is one of the candidates of the system.
    candidate = module5_input.get("research_candidate")
    allowed: set[str] = set()
    if isinstance(candidate, Mapping):
        allowed = {str(c) for c in candidate.get("candidate_ranking") or []}
        if candidate.get("top_candidate"):
            allowed.add(str(candidate["top_candidate"]))
    for a, b in _sentences(text):
        sentence = text[a:b]
        if _COND_RE.search(sentence) or re.search(r"未產生|沒有|無法", sentence):
            continue
        for clause in _CANDIDATE_CLAUSE_RE.findall(sentence):
            extra = _candidate_codes(clause) - allowed
            if extra:
                hits.append("研究候選與系統不同：" + "、".join(sorted(extra)))

    hits = list(dict.fromkeys(hits))
    return {
        "rule": "no_contradiction",
        "ok": not hits,
        "detail": "0 次" if not hits else "；".join(hits),
        "items": hits,
    }


# ---------------------------------------------------------------------------
# Wall thickness (spec 5.3) and what the system cannot measure (spec 5.6)
# ---------------------------------------------------------------------------

_WALL_RE = re.compile(r"壁厚|厚度|室壁|心肌壁|wall thickness|thickness", re.IGNORECASE)
_VERDICT_RE = re.compile(
    r"肥厚(?![型性])|變薄|變厚|增厚(?!率)|偏薄|過薄|薄|異常|thicken\w*|thinn\w*|hypertroph\w*", re.IGNORECASE
)
# These words give a verdict about the wall even without the word 壁厚.
_STRONG_VERDICT_RE = re.compile(r"變薄|變厚|偏薄|過薄|心肌肥厚|室壁肥厚|左心室肥厚|左室肥厚")
_HCM_RE = re.compile(r"肥厚[型性]心肌病變?|HCM|hypertrophic cardiomyopathy", re.IGNORECASE)
_NO_VERDICT_RE = re.compile(r"未作|不作|不判定|未判定|無判定|不做|沒有判定|未評估|不評估|不可|不得|無法")


def check_wall_verdict(text: str) -> dict[str, Any]:
    """Checks for no verdict word (肥厚, 變薄 ...) about wall thickness and no hypertrophic cardiomyopathy from it."""
    hits: list[str] = []
    for sentence in _sentences(text):
        for a, b in _clauses(text, sentence):
            clause = text[a:b]
            if _NO_VERDICT_RE.search(clause):
                continue
            for match in _STRONG_VERDICT_RE.finditer(clause):
                if not _NEGATION_WORD_RE.search(clause[max(0, match.start() - 8) : match.start()]):
                    hits.append(match.group(0))
            if not _WALL_RE.search(clause):
                continue
            for match in _VERDICT_RE.finditer(clause):
                if not _NEGATION_WORD_RE.search(clause[max(0, match.start() - 8) : match.start()]):
                    hits.append(match.group(0))
        sentence_text = text[sentence[0] : sentence[1]]
        if _WALL_RE.search(sentence_text) and not _NO_VERDICT_RE.search(sentence_text):
            hits += [m.group(0) for m in _HCM_RE.finditer(sentence_text)]
    hits = list(dict.fromkeys(hits))
    return {
        "rule": "wall_verdict",
        "ok": not hits,
        "detail": "0 次" if not hits else "壁厚判定用語：" + "、".join(hits),
        "items": hits,
    }


_SCOPE_RE = re.compile(
    r"LGE|晚期釓|T1(?!\d)|T2(?!\d)|mapping|灌流|perfusion|血流|(?<![A-Za-z])flow(?![A-Za-z])|瓣膜|valv\w*|"
    r"冠狀動脈|冠狀|coronary|心包|pericardi\w*|心律|arrhythmi\w*|疤痕|scar\w*|纖維化|fibros\w*|心室瘤|血栓|流出道",
    re.IGNORECASE,
)
_NOT_ASSESSED_RE = re.compile(r"未評估|無法評估|不評估|未予評估")
_ABSENT_RE = re.compile(r"(?:沒有|缺少|未提供|不包含|未包含|無)[^，,。；;]{0,30}(?:影像|資料|序列|檢查|掃描)")


def check_out_of_scope(text: str) -> dict[str, Any]:
    """Checks that a clause about LGE, mapping, perfusion, flow, valves or coronary arteries says 未評估.

    The clause itself, or the clause right after it in the same sentence, must say it.
    The spec text reads "纖維化（需要 LGE），本系統未評估此項".
    A clause that says the data is missing is also fine.
    """
    hits: list[str] = []
    for sentence in _sentences(text):
        clauses = _clauses(text, sentence)
        for index, (a, b) in enumerate(clauses):
            clause = text[a:b]
            match = _SCOPE_RE.search(clause)
            if not match:
                continue
            following = text[clauses[index + 1][0] : clauses[index + 1][1]] if index + 1 < len(clauses) else ""
            if (
                _NOT_ASSESSED_RE.search(clause)
                or _NOT_ASSESSED_RE.search(following)
                or _ABSENT_RE.search(clause)
            ):
                continue
            hits.append(match.group(0))
    hits = list(dict.fromkeys(hits))
    return {
        "rule": "out_of_scope",
        "ok": not hits,
        "detail": "0 次" if not hits else "本系統量不到卻沒有寫未評估：" + "、".join(hits),
        "items": hits,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run_checks(
    text: str,
    module5_input: Mapping[str, Any],
    *,
    n_citations: int,
    passages: Sequence[str] | None = None,
    finish_reason: str | None = None,
    titles: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Runs all rules on one generated text and returns one result per rule, in the order of RULES.

    n_citations is the length of the citation list. passages holds the passage texts in citation order.
    When passages is given, a number that is not in the input must also be written in the cited passage.
    titles holds the citation titles in the same order.
    When titles is given, a year or society name in the text must match them.
    """
    text = text or ""
    diagnosis, fifteen = check_banned(text)
    results = {
        "numbers": check_numbers(text, module5_input, n_citations=n_citations, passages=passages),
        "no_diagnosis": diagnosis,
        "no_15mm": fifteen,
        "blocked_keys": check_blocked(text, module5_input),
        "no_date": check_dates(text),
        "citations": check_citations(text, n_citations, titles),
        "no_contradiction": check_contradiction(text, module5_input),
        "status_unchanged": check_status_unchanged(text, module5_input),
        "wall_verdict": check_wall_verdict(text),
        "out_of_scope": check_out_of_scope(text),
        "format": check_format(text, finish_reason),
    }
    return [
        {"rule": rule, "ok": bool(results[rule]["ok"]), "detail": str(results[rule]["detail"])}
        for rule in RULES
    ]


def failed_rules(results: Sequence[Mapping[str, Any]]) -> list[str]:
    """Returns the names of the rules that failed."""
    return [str(r["rule"]) for r in results if not r.get("ok")]


def retry_feedback(results: Sequence[Mapping[str, Any]]) -> str:
    """Returns the text for the retry prompt: the failed rules, with the numbers or phrases to fix.

    The detail of the date rule and of the format rule is not copied. A date never enters a prompt.
    """
    lines: list[str] = []
    for result in results:
        if result.get("ok"):
            continue
        rule = str(result["rule"])
        line = f"- {rule}：{RULE_DESCRIPTIONS.get(rule, '')}"
        if rule not in ("no_date", "format", "numbers") and result.get("detail"):
            line += f"（{result['detail']}）"
        elif rule == "numbers" and result.get("detail"):
            line += f"（{str(result['detail']).split('；', 1)[-1]}）"
        lines.append(line)
    return "\n".join(lines)
