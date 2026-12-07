"""Reads and cleans a module5_input before any text of it reaches a prompt or an embedder.

Every string that goes into a prompt passes `clean_text`.
The cmr.deid text rules replace a hit with a neutral token.
The rules cover names after labels, ID numbers, phone numbers, e-mail, URLs, addresses, and dates.
A second scan must find nothing, or the module refuses the input (DeidFailure).
The input has no exam date. The module adds none.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Any, Mapping

from cmr.deid.rules import SAFE_TOKEN_RE
from cmr.deid.text import check_string, deid_string
from cmr.deid.tokens import TokenStore

SCHEMA_VERSION = "1"
NEUTRAL_TOKEN = "［已遮蔽］"  # full-width brackets never read as a [n] citation marker
MAX_FREE_TEXT = 300  # the web page limits indication and history to 300 characters
MAX_QUERY = 600  # the retrieval query holds the indication plus a fixed template
MAX_CONCLUSION = 1500
MAX_FIELD = 200
STATUSES = ("normal", "high", "low", "na")

_MARKER_LEAK_RE = re.compile(r"RETRIEVED\s+GUIDELINE\s+PASSAGES\s*:?", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Lists date forms that the deid rules may miss. The spec pattern comes first.
_EXTRA_DATE_RES = (
    re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"),
    re.compile(r"\d{2,4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日號]"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}\.\d{1,2}\.\d{1,2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{6}(?!\d)"),
    re.compile(r"民國\s*[〇零一二三四五六七八九十百]{2,4}\s*年(?:\s*[〇零一二三四五六七八九十]{1,3}\s*月(?:\s*[〇零一二三四五六七八九十]{1,3}\s*[日號])?)?"),
    re.compile(r"[〇零一二三四五六七八九十]{1,3}\s*月\s*[〇零一二三四五六七八九十]{1,3}\s*[日號]"),
    re.compile(r"(?<!\d)\d{1,4}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*[日號])?"),
    re.compile(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日號]"),
)
# Matches a name before a title. It has no label, so the deid label rules miss it.
_TITLE_RE = re.compile(r"[一-鿿]{1,3}(?:先生|小姐|女士|醫師|主任|教授|護理師|技師)")
_TITLE_SKIP = frozenset(
    {"男", "女", "該", "本", "此", "這", "那", "老", "病人", "病患", "患者", "家屬", "主治", "住院", "值班", "門診",
     "專科", "臨床", "影像", "放射", "心臟", "轉診", "醫療", "家庭", "急診", "病房", "會診", "資深", "主責", "判讀", "報告", "審閱", "複核", "簽核", "轉介", "負責", "開單", "申請",
     "判讀醫", "請", "由", "經", "依", "供", "予", "給", "向", "與", "及", "和", "或", "的", "之", "給予", "請教", "詢問"}
)
_TITLE_SKIP_SUFFIX = ("科", "部", "院", "室")
_EN_TITLE_RE = re.compile(r"(?<![A-Za-z])(?:Dr|Prof|Mr|Mrs|Ms|Miss)\.?\s+[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?")
# Matches a Taiwan address: (county or city)(district)(road or street)(section)(lane)(alley)(number)(floor).
_ADDRESS_RE = re.compile(
    r"(?:[一-鿿]{2,3}[縣市])?(?:[一-鿿]{1,4}[區鄉鎮市])?[一-鿿0-9]{1,8}(?:路|街|大道)"
    r"(?:[一二三四五六七八九十0-9]+段)?(?:[0-9]+巷)?(?:[0-9]+弄)?[0-9]+號(?:之[0-9]+)?(?:[0-9]+樓)?(?:之[0-9]+)?"
)
# Full-width ASCII letters, digits and @ + _ map to ASCII. The cmr.deid rules fold . - / themselves.
# Full-width CJK punctuation stays. A full NFKC would rewrite "，" and "：" in the system conclusion that the checker reads.
_FOLD = {c: c - 0xFEE0 for c in range(0xFF21, 0xFF3B)}
_FOLD.update({c: c - 0xFEE0 for c in range(0xFF41, 0xFF5B)})
_FOLD.update({c: c - 0xFEE0 for c in range(0xFF10, 0xFF1A)})
_FOLD.update({0xFF20: 0x40, 0xFF0B: 0x2B, 0xFF3F: 0x5F})


def fold_width(text: str) -> str:
    """Returns text with full-width ASCII letters, digits and @ + _ as ASCII (same length)."""
    return text.translate(_FOLD)


class DeidFailure(ValueError):
    """Signals that the free text still holds personal data after the replacement, or that the input is not usable."""


def _store() -> TokenStore:
    # dry_run writes nothing to disk. The directory does not need to exist.
    return TokenStore(Path(tempfile.gettempdir()) / "cmr_module5_deid_dry_run", dry_run=True)


def _mask_titles(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        word = match.group(0)
        stem = re.sub(r"(?:先生|小姐|女士|醫師|主任|教授|護理師|技師)$", "", word)
        if any(stem.endswith(k) for k in (*_TITLE_SKIP, *_TITLE_SKIP_SUFFIX)):
            return word
        return NEUTRAL_TOKEN

    return _EN_TITLE_RE.sub(NEUTRAL_TOKEN, _TITLE_RE.sub(repl, text))


def clean_text(
    text: Any,
    *,
    field: str,
    max_len: int = MAX_FREE_TEXT,
    keep_newlines: bool = False,
) -> tuple[str, int]:
    """Returns (clean text, number of replacements). Raises DeidFailure when a hit stays.

    The code cuts the text at max_len after the replacement.
    It removes control characters and a hidden passages marker.
    The reason of a failure never contains the text itself.
    """
    if type(text) is not str:
        raise DeidFailure(f"{field}: not a plain string")
    current = fold_width(_CONTROL_RE.sub(" ", text))
    current = _MARKER_LEAK_RE.sub(" ", current)
    replaced = 0

    current, counts = deid_string(current, _store())
    replaced += sum(counts.values())
    masked = _mask_titles(current)
    replaced += int(masked != current)
    current = masked
    current, n = _ADDRESS_RE.subn(NEUTRAL_TOKEN, current)
    replaced += n
    for pattern in _EXTRA_DATE_RES:
        current, n = pattern.subn(NEUTRAL_TOKEN, current)
        replaced += n

    # The check runs while the deid tokens are still in the text. A label followed by a token is clean.
    remaining = check_string(current) or check_string(unicodedata.normalize("NFKC", current))
    if remaining:
        kinds = ",".join(sorted(remaining))
        raise DeidFailure(f"{field}: personal data remains after replacement ({kinds})")
    current = SAFE_TOKEN_RE.sub(NEUTRAL_TOKEN, current)
    if keep_newlines:
        current = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in current.splitlines())
        current = re.sub(r"\n{3,}", "\n\n", current).strip()
    else:
        current = re.sub(r"\s+", " ", current).strip()
    return current[:max_len], replaced


def _num(value: Any, where: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DeidFailure(f"{where}: not a number")
    if value != value or value in (float("inf"), float("-inf")):
        raise DeidFailure(f"{where}: not a finite number")
    return value


def _str_list(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise DeidFailure(f"{where}: not a list")
    return [clean_text(item, field=f"{where}[{i}]", max_len=MAX_FIELD)[0] for i, item in enumerate(value)]


def _metric(item: Any, where: str) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise DeidFailure(f"{where}: not an object")
    key = item.get("key")
    if type(key) is not str or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", key):
        raise DeidFailure(f"{where}.key: not a metric key")
    status = item.get("status")
    if status not in STATUSES:
        raise DeidFailure(f"{where}.status: not one of {STATUSES}")
    out: dict[str, Any] = {"key": key, "status": status}
    for name in ("label", "unit", "mark", "source", "ref_sex"):
        value = item.get(name)
        out[name] = None if value is None else clean_text(value, field=f"{where}.{name}", max_len=MAX_FIELD)[0]
    for name in ("value", "ref_low", "ref_high"):
        out[name] = _num(item.get(name), f"{where}.{name}")
    return out


def prepare_input(module5_input: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """Validates an assessable module5_input. Returns (clean copy, number of replacements).

    The copy keeps only the fields that the prompt and the check use. Missing optional fields become empty.
    Raises DeidFailure with a short reason for a bad shape or for personal data that stays.
    """
    replaced = 0

    def text(value: Any, field: str, **kw: Any) -> str:
        nonlocal replaced
        clean, n = clean_text(value, field=field, **kw)
        replaced += n
        return clean

    version = module5_input.get("schema_version")
    if version is not None and version != SCHEMA_VERSION:
        raise DeidFailure(f"schema_version {version!r} is not supported (expected {SCHEMA_VERSION!r})")

    metrics_raw = module5_input.get("metrics")
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise DeidFailure("metrics: missing or empty")
    metrics = [_metric(item, f"metrics[{i}]") for i, item in enumerate(metrics_raw)]
    findings_raw = module5_input.get("findings") or []
    if not isinstance(findings_raw, list):
        raise DeidFailure("findings: not a list")
    findings = [_metric(item, f"findings[{i}]") for i, item in enumerate(findings_raw)]

    patient_raw = module5_input.get("patient") or {}
    if not isinstance(patient_raw, Mapping):
        raise DeidFailure("patient: not an object")
    patient: dict[str, Any] = {}
    age = _num(patient_raw.get("age"), "patient.age")
    patient["age"] = int(age) if age is not None else None
    if patient["age"] is not None and patient["age"] < 18:
        raise DeidFailure("patient.age: under 18; the system is for adults only")
    sex = patient_raw.get("sex")
    patient["sex"] = sex if sex in ("男", "女") else None
    for name in ("height_cm", "weight_kg", "bsa", "hr"):
        patient[name] = _num(patient_raw.get(name), f"patient.{name}")
    bp = patient_raw.get("bp")
    # Blood pressure is user input. Only the "systolic/diastolic" form passes.
    patient["bp"] = bp if type(bp) is str and re.fullmatch(r"\d{2,3}/\d{2,3}", bp) else None
    for name in ("indication", "history"):
        value = patient_raw.get(name)
        if isinstance(value, str) and len(value.strip()) > MAX_FREE_TEXT:
            # The code refuses a longer text and does not cut it. A cut text can change the meaning.
            raise DeidFailure(f"patient.{name} 超過 {MAX_FREE_TEXT} 字（網頁上限 {MAX_FREE_TEXT} 字），請縮短後重送")
        patient[name] = text(value, f"patient.{name}") if isinstance(value, str) and value.strip() else None

    abnormal: list[dict[str, str]] = []
    for i, item in enumerate(module5_input.get("abnormal_findings") or []):
        if not isinstance(item, Mapping):
            raise DeidFailure(f"abnormal_findings[{i}]: not an object")
        abnormal.append(
            {
                "code": text(item.get("code"), f"abnormal_findings[{i}].code", max_len=MAX_FIELD),
                "label": text(item.get("label"), f"abnormal_findings[{i}].label", max_len=MAX_FIELD),
            }
        )

    blocked_keys = _str_list(module5_input.get("blocked_keys"), "blocked_keys")
    reasons_raw = module5_input.get("blocked_reasons") or {}
    if not isinstance(reasons_raw, Mapping):
        raise DeidFailure("blocked_reasons: not an object")
    blocked_reasons = {
        text(k, "blocked_reasons.key", max_len=MAX_FIELD): text(v, "blocked_reasons.value", max_len=MAX_FIELD)
        for k, v in reasons_raw.items()
    }

    regional_raw = module5_input.get("regional")
    regional: dict[str, Any] | None = None
    if isinstance(regional_raw, Mapping) and not regional_raw.get("qc_blocked"):
        summary_raw = regional_raw.get("summary") or {}
        summary = {
            name: _num(summary_raw.get(name), f"regional.summary.{name}")
            for name in (
                "wall_thickness_ed_mean_mm",
                "wall_thickness_ed_max_mm",
                "wall_thickness_es_mean_mm",
                "wall_thickening_pct_mean",
            )
        }
        regional = {"summary": summary, "segments": deepcopy(regional_raw.get("segments") or [])}
    elif regional_raw is not None and not isinstance(regional_raw, Mapping):
        raise DeidFailure("regional: not an object")

    candidate_raw = module5_input.get("research_candidate") or {}
    if not isinstance(candidate_raw, Mapping):
        raise DeidFailure("research_candidate: not an object")
    top = candidate_raw.get("top_candidate")
    candidate = {
        "top_candidate": top if top in ("NOR", "MINF", "DCM", "HCM", "RV") else None,
        "top_candidate_zh": (
            text(candidate_raw.get("top_candidate_zh"), "research_candidate.top_candidate_zh", max_len=MAX_FIELD)
            if candidate_raw.get("top_candidate_zh")
            else None
        ),
        "candidate_ranking": [c for c in candidate_raw.get("candidate_ranking") or [] if isinstance(c, str)][:5],
        "candidate_ranking_zh": _str_list(candidate_raw.get("candidate_ranking_zh"), "candidate_ranking_zh"),
        # Picks a pair query (score gap). The value never reaches a prompt or a query.
        "research_scores": {
            k: float(v)
            for k, v in (candidate_raw.get("research_scores") or {}).items()
            if k in ("NOR", "MINF", "DCM", "HCM", "RV") and isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if isinstance(candidate_raw.get("research_scores"), Mapping)
        else {},
    }

    conclusion = module5_input.get("system_conclusion")
    if type(conclusion) is not str or not conclusion.strip():
        raise DeidFailure("system_conclusion: missing")
    query = module5_input.get("retrieval_query")
    if type(query) is not str or not query.strip():
        raise DeidFailure("retrieval_query: missing")

    clean: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "assessable": True,
        "blocked_keys": blocked_keys,
        "blocked_reasons": blocked_reasons,
        "patient": patient,
        "metrics": metrics,
        "findings": findings,
        "abnormal_findings": abnormal,
        "system_conclusion": text(conclusion, "system_conclusion", max_len=MAX_CONCLUSION, keep_newlines=True),
        "regional": regional,
        "research_candidate": candidate,
        "limitations": _str_list(module5_input.get("limitations"), "limitations"),
        "retrieval_query": text(query, "retrieval_query", max_len=MAX_QUERY),
    }
    return clean, replaced
