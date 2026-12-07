"""Provides de-identification, fixed prompt construction, JSON repair and schema checks."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import secrets as _py_secrets
import unicodedata
from typing import TYPE_CHECKING, Any, Sequence

from cmr.aha.metrics import SEGMENT_17_REASON
from cmr.clinical.metrics import CLASSES

if TYPE_CHECKING:
    from cmr.rag.index import RetrievedPassage

INPUT_LEVELS = ("measurements_only", "with_classifier")
# Level of the module 5 report prompts. Only build_report_messages creates sealed prompts at this level.
# The experiment code (run_arm, build_messages) rejects the report level.
REPORT_INPUT_LEVEL = "report_module5"
# Level of the support judge prompts. Only build_judge_messages creates sealed prompts at this level.
JUDGE_INPUT_LEVEL = "support_judge"
_PROMPT_LEVELS = (*INPUT_LEVELS, REPORT_INPUT_LEVEL, JUDGE_INPUT_LEVEL)

_FORBIDDEN_LABEL_KEYS = frozenset(
    {
        "patient_id",
        "patient_name",
        "patientname",
        "patientid",
        "subject_id",
        "dob",
        "birth_date",
        "study_date",
        "group",
        "label",
        "true_label",
        "dataset_label",
        "dataset_label_for_evaluation",
        "ground_truth",
        "acdc_group",
        "diagnosis",
        "pathology",
        "disease",
        "target",
        "class",
    }
)

_ANON_CASE_ID_RE = re.compile(r"^case_[0-9a-f]{12}$")
_RAW_PATIENT_ID_RE = re.compile(r"patient[_\-\s]*\d+", re.IGNORECASE)
_SUNNYBROOK_ID_RE = re.compile(r"\bSC-(?:HF|HYP|N)[A-Z0-9-]*\d+\b", re.IGNORECASE)
_SCAN_PATIENT_ID_RE = re.compile(r"patient[_\-\s]*\d+", re.IGNORECASE)
_LABEL_KEYS_PATTERN = (
    r"group|label|true_label|dataset_label|dataset_label_for_evaluation|"
    r"ground_truth|acdc_group|diagnosis|pathology|disease|target|class"
)
_LABEL_CODES_PATTERN = r"NOR|MINF|DCM|HCM|RV|ARV|ARVC|ARVD"
_SCAN_LABEL_GROUP_RE = re.compile(
    rf"""(?:['"]?\b(?:{_LABEL_KEYS_PATTERN})\b['"]?\s*[:=]\s*['"]?\b(?:{_LABEL_CODES_PATTERN})\b['"]?)""",
    re.IGNORECASE,
)
_SCAN_INFO_CFG_RE = re.compile(r"\binfo\.cfg\b|\bNbFrame\s*[:=]", re.IGNORECASE)
_SCAN_DATASET_LABEL_RE = re.compile(r"dataset_label", re.IGNORECASE)
_SCAN_FILE_NAME_RE = re.compile(
    r"\.(?:nii(?:\.gz)?|dcm|dicom)\b|_frame\d+|\bid_map\w*\.json\b|\blabels\w*\.json\b|\brag_salt\.key\b",
    re.IGNORECASE,
)
_SCAN_LOCAL_PATH_RE = re.compile(
    r"/Users/|/home/|/mnt/[a-z]/|[A-Za-z]:\\\\?Users\\\\?|\bdata[/\\]ACDC\b|\bdata[/\\]external\b",
    re.IGNORECASE,
)
# Uses digit lookarounds, not \b. A date that touches CJK text ("檢查日2023-03-04") has no word boundary.
_SCAN_DATE_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|1[0-2])[-/.](?:19|20)\d{2}(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])[-/.](?:19|20)\d{2}(?!\d)"
    r"|(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"
)
# Date forms in Chinese text. Only the report builder uses them, on non-passage text.
_REPORT_DATE_RES = (
    re.compile(r"(?<!\d)\d{2,4}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*[日號])?"),
    re.compile(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日號]"),
    re.compile(r"民國\s*[〇零一二三四五六七八九十百]{2,4}\s*年"),
    re.compile(r"[〇零一二三四五六七八九十]{1,3}\s*月\s*[〇零一二三四五六七八九十]{1,3}\s*[日號]"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}\s*年"),
)
_PASSAGES_MARKER = "\n\nRETRIEVED GUIDELINE PASSAGES:"
_MIN_SCAN_SECRET_LEN = 8
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)

_TRUNCATED_FINISH_REASONS = frozenset({"MAX_TOKENS", "LENGTH"})
_REFUSAL_FINISH_REASONS = frozenset(
    {"SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII", "CONTENT_FILTER"}
)

_BASE_SYSTEM_PROMPT = """You are a cardiac MRI research assistant analyzing structured cine CMR measurements.
Rules:
1. Output research candidates only, never a clinical diagnosis.
2. Keep missing measurements as missing (null); never replace missing values with zero.
3. AHA segment 17 (apical cap) is unavailable from short-axis cine CMR; do not invent values for it.
4. Use only the provided measurements; do not invent case values.
5. Candidate names should use one of the five ACDC research group codes when applicable:
   NOR (Normal), MINF (Previous myocardial infarction), DCM (Dilated cardiomyopathy),
   HCM (Hypertrophic cardiomyopathy), RV (Abnormal right ventricle).
6. Respond with a single valid JSON object matching this exact schema (no markdown prose outside JSON):
{
  "candidates": [
    {
      "name": "CODE",
      "rationale": "Concise clinical reasoning based on the case numbers.",
      "case_evidence": ["lv_ef_pct=28.4%", "lv_edvi_ml_m2=135.2 mL/m2"],
      "citations": ["..."]
    }
  ],
  "suggested_followups": ["..."],
  "caveats": ["Research candidates only, not a clinical diagnosis."]
}
Include at most 3 items in "candidates", ranked from most likely to least likely."""

_NON_RAG_CITATION_ADDENDUM = (
    '\n7. In each candidate\'s "citations" list, provide concrete clinical guideline statements '
    "(specific cardiac MRI criteria or threshold statements from cardiology guidelines, not only document titles) "
    "that support the reasoning."
)

_RAG_CITATION_ADDENDUM = (
    "\n7. RETRIEVAL RULE: Use only the provided measurements and the provided guideline passages below. "
    'You are given retrieved guideline passages with bracketed passage IDs. '
    'In each candidate\'s "citations" list, cite ONLY the exact passage IDs provided in '
    "RETRIEVED GUIDELINE PASSAGES. Do not invent or cite any passage ID not present in that block. "
    "When quoting a guideline phrase in a citation, quote words that appear verbatim in the cited passage."
)

_JUDGE_SYSTEM_PROMPT = """You check whether one guideline passage supports one claim.
Use only the claim and the passage below. Do not use outside knowledge.
Labels:
- supported: the passage states the claim, including every number and condition.
- partially: the passage supports only part of the claim, or a number or condition differs slightly.
- unsupported: the passage does not address the claim.
- contradicted: the passage states the opposite, or gives a different value for the same quantity.
Respond with a single JSON object and nothing else:
{"label": "supported|partially|unsupported|contradicted", "quote": "...", "reason": "..."}
"quote" must be one span copied word for word from the passage, or "" when the label is unsupported.
"reason" has at most 30 words."""

_JUDGE_PASSAGE_MARKER = "PASSAGE:"

_REFUSAL_PATTERNS = (
    re.compile(r"\bi\s+(?:cannot|can't|am unable to|will not)\s+(?:provide|give|make|offer)\b.*\b(?:medical|clinical)?\s*diagnos", re.IGNORECASE),
    re.compile(r"\bi(?:'m| am)\s+sorry[,\s]+(?:but\s+)?i\s+(?:cannot|can't)\b", re.IGNORECASE),
    re.compile(r"\bas an ai(?:\s+(?:language\s+)?model)?[,\s]+i\s+(?:cannot|can't|am not able)\b", re.IGNORECASE),
    re.compile(r"\bplease consult (?:a|your) (?:doctor|physician|cardiologist|healthcare)\b", re.IGNORECASE),
)

_CANDIDATE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "NOR": (
        "nor",
        "normal",
        "normal cardiac",
        "normal biventricular",
        "normal heart",
        "healthy",
        "no structural",
    ),
    "MINF": (
        "minf",
        "myocardial infarction",
        "previous myocardial infarction",
        "prior myocardial infarction",
        "chronic myocardial infarction",
        "ischemic cardiomyopathy",
        "ischaemic cardiomyopathy",
        "infarct",
        "mi",
    ),
    "DCM": (
        "dcm",
        "dilated cardiomyopathy",
        "non-ischemic dilated",
        "dilated lv cardiomyopathy",
    ),
    "HCM": (
        "hcm",
        "hypertrophic cardiomyopathy",
        "apical hcm",
        "apical hypertrophic",
        "obstructive hypertrophic",
    ),
    "RV": (
        "rv",
        "arv",
        "arvc",
        "arvd",
        "abnormal right ventricle",
        "abnormal rv",
        "right ventricular",
        "rv cardiomyopathy",
        "arrhythmogenic right ventricular",
    ),
}

_PAREN_MODIFIER_RE = re.compile(
    r"\((?:[^)]*\b(?:normal|preserved|without|no|absent|unremarkable|spared|intact)\b[^)]*)\)",
    re.IGNORECASE,
)
_NORMAL_MODIFIER_RE = re.compile(
    r"\b(?:with\s+)?(?:normal|preserved|intact|unremarkable)\s+"
    r"(?:rv|lv|ef|lvef|rvef|right\s+ventric\w*|left\s+ventric\w*|ejection\s+fraction|systolic\s+function)\b",
    re.IGNORECASE,
)
_WITHOUT_CLAUSE_RE = re.compile(
    r"(?<=\S)\s+\b(?:without|excluding|no\s+evidence\s+of|absence\s+of)\b[^,;.)]*",
    re.IGNORECASE,
)


def _check_prompt_fields(
    system_prompt: Any,
    user_prompt: Any,
    anon_id: Any,
    input_level: Any,
    is_rag: Any,
) -> None:
    """Validates field types, the anon_id format, and the input level."""
    if type(system_prompt) is not str or type(user_prompt) is not str:
        raise ValueError("DeidentifiedPrompt text fields must be plain strings.")
    if type(anon_id) is not str or not _ANON_CASE_ID_RE.fullmatch(anon_id):
        raise ValueError(
            "DeidentifiedPrompt anon_id must match ^case_[0-9a-f]{12}$; "
            "de-identify cases with 'cmr rag make-cases'."
        )
    if type(input_level) is not str or input_level not in _PROMPT_LEVELS:
        raise ValueError(f"Unsupported input_level {input_level!r}")
    if type(is_rag) is not bool:
        raise ValueError("DeidentifiedPrompt is_rag must be a boolean.")


def format_retrieved_passage(passage: Any) -> str:
    """Formats one passage the same way build_messages adds it to a prompt."""
    passage_id = passage.passage_id
    doc_id = passage.doc_id
    heading = passage.heading
    text = passage.text
    if (
        type(passage_id) is not str
        or type(doc_id) is not str
        or type(heading) is not str
        or type(text) is not str
    ):
        raise ValueError("Passage text fields must be plain strings.")
    header = f"[{passage_id}] (doc={doc_id}, page={passage.page}, heading={heading})"
    return f"{header}\n{text}"


def scan_prompt_text(
    system_prompt: str,
    user_prompt: str,
    *,
    salts: Sequence[str] = (),
    secrets: Sequence[str] = (),
) -> dict[str, int]:
    """Counts forbidden patterns in the final prompt text.

    The scan finds these items:
    - patient IDs, Sunnybrook IDs, ACDC label fields
    - Info.cfg content
    - image or mapping file names, local paths
    - dates, salts, and registered secrets
    The date scan skips the retrieved guideline passages block only.
    """
    if type(system_prompt) is not str or type(user_prompt) is not str:
        raise ValueError("scan_prompt_text requires plain str inputs.")
    # Full-width digits and letters ("２０２３-０３-０４") must not hide a pattern.
    system_prompt = unicodedata.normalize("NFKC", system_prompt)
    user_prompt = unicodedata.normalize("NFKC", user_prompt)
    combined = f"{system_prompt}\n{user_prompt}"
    marker_pos = user_prompt.find(_PASSAGES_MARKER)
    case_part = user_prompt if marker_pos < 0 else user_prompt[:marker_pos]
    counts: dict[str, int] = {
        "patient_id": len(_SCAN_PATIENT_ID_RE.findall(combined)),
        "sunnybrook_id": len(_SUNNYBROOK_ID_RE.findall(combined)),
        "acdc_label_field": len(_SCAN_LABEL_GROUP_RE.findall(combined)),
        "info_cfg": len(_SCAN_INFO_CFG_RE.findall(combined)),
        "dataset_label": len(_SCAN_DATASET_LABEL_RE.findall(combined)),
        "file_name": len(_SCAN_FILE_NAME_RE.findall(combined)),
        "local_path": len(_SCAN_LOCAL_PATH_RE.findall(combined)),
        "date": len(_SCAN_DATE_RE.findall(f"{system_prompt}\n{case_part}")),
        "salt_value": 0,
        "secret_value": 0,
    }
    seen_salts = {str(x) for x in salts if x and len(str(x)) >= _MIN_SCAN_SECRET_LEN}
    for salt in seen_salts:
        counts["salt_value"] += combined.count(salt)
    seen_secrets = {str(x) for x in secrets if x and len(str(x)) >= _MIN_SCAN_SECRET_LEN} - seen_salts
    for secret in seen_secrets:
        counts["secret_value"] += combined.count(secret)
    return counts


def scan_passage_text(
    passage: Any,
    *,
    salts: Sequence[str] = (),
    secrets: Sequence[str] = (),
) -> dict[str, int]:
    """Scans one passage with the same rules as the prompt passages block."""
    formatted = format_retrieved_passage(passage)
    return scan_prompt_text(
        "",
        f"{_PASSAGES_MARKER}\n\n{formatted}",
        salts=salts,
        secrets=secrets,
    )


@dataclass(frozen=True)
class ParsedReport:
    """Holds the result of parsing, optionally repairing and validating a model JSON response."""

    valid_json: bool
    repaired: bool
    schema_valid: bool
    refused: bool
    data: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)
    truncated: bool = False


def deidentify_case_id(case_id: str, salt: str = "") -> str:
    """Hashes a raw patient identifier with a salt into a short opaque case ID."""
    payload = f"{salt}:{case_id}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"case_{digest}"


def _strip_forbidden_keys(obj: Any, raw_id: str, anon_id: str) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, val in obj.items():
            if str(key).lower() in _FORBIDDEN_LABEL_KEYS:
                continue
            cleaned[key] = _strip_forbidden_keys(val, raw_id, anon_id)
        if "case_id" in cleaned:
            cleaned["case_id"] = anon_id
        return cleaned
    if isinstance(obj, list):
        return [_strip_forbidden_keys(item, raw_id, anon_id) for item in obj]
    if isinstance(obj, str) and raw_id:
        # Replaces the raw ID in any letter case.
        return re.sub(re.escape(raw_id), anon_id, obj, flags=re.IGNORECASE)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def deidentify_case(case: dict[str, Any], *, salt: str = "") -> tuple[str, dict[str, Any]]:
    """Replaces raw patient IDs with a salted short hash and strips any dataset labels."""
    raw_id = str(case.get("case_id", "")).strip()
    if not raw_id:
        raise ValueError("Case payload must include a non-empty case_id")
    anon_id = deidentify_case_id(raw_id, salt)
    cleaned = _strip_forbidden_keys(deepcopy(case), raw_id, anon_id)
    cleaned["case_id"] = anon_id

    # Marks AHA segment 17 as unavailable.
    if isinstance(cleaned.get("aha17"), list):
        for row in cleaned["aha17"]:
            if isinstance(row, dict) and row.get("segment_id") == 17:
                row["status"] = "unavailable"
                row["reason"] = row.get("reason") or SEGMENT_17_REASON
                for field_name in (
                    "thickness_ED_mean_mm",
                    "thickness_ED_median_mm",
                    "thickness_ED_p95_mm",
                    "thickness_ED_max_mm",
                    "thickness_ES_mean_mm",
                    "thickness_ES_median_mm",
                    "thickness_ES_p95_mm",
                    "thickness_ES_max_mm",
                    "wall_thickening_pct",
                ):
                    if field_name in row:
                        row[field_name] = None

    return anon_id, cleaned


def _has_raw_id(text: str) -> bool:
    return bool(_RAW_PATIENT_ID_RE.search(text) or _SUNNYBROOK_ID_RE.search(text))


def _mask_raw_ids(text: str) -> str:
    masked = _RAW_PATIENT_ID_RE.sub("[REDACTED]", text)
    return _SUNNYBROOK_ID_RE.sub("[REDACTED]", masked)


def _assert_deidentified_payload(obj: Any, *, path: str = "case") -> None:
    """Verifies that no raw patient ID and no forbidden label key remain in a case payload."""
    safe_path = _mask_raw_ids(path)
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(key, str) and type(key) is not str:
                raise ValueError(
                    f"Expected plain string key at {safe_path}; got {type(key).__name__}."
                )
            key_str = str(key)
            if _has_raw_id(key_str):
                raise ValueError(
                    f"Raw patient identifier found in dict key at {safe_path}; "
                    "de-identify cases with 'cmr rag make-cases' before prompting."
                )
            if key_str.lower() in _FORBIDDEN_LABEL_KEYS:
                raise ValueError(
                    f"Forbidden label key {key_str!r} found at {safe_path}.{key_str}; "
                    "de-identify cases with 'cmr rag make-cases' before prompting."
                )
            if key_str == "case_id":
                if isinstance(val, str) and type(val) is not str:
                    raise ValueError(
                        f"Expected plain string at {safe_path}.case_id; got {type(val).__name__}."
                    )
                cid = str(val or "").strip()
                if not cid:
                    raise ValueError(f"Missing case_id at {safe_path}.case_id")
                if not _ANON_CASE_ID_RE.fullmatch(cid):
                    # Never echo the raw ID in the error.
                    raise ValueError(
                        f"Raw patient ID or non de-identified case_id found at {safe_path}.case_id; "
                        "case_id must match ^case_[0-9a-f]{12}$. "
                        "De-identify cases with 'cmr rag make-cases' before prompting."
                    )
            _assert_deidentified_payload(val, path=f"{safe_path}.{key_str}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_deidentified_payload(item, path=f"{safe_path}[{idx}]")
        return
    if isinstance(obj, str):
        if type(obj) is not str:
            raise ValueError(
                f"Expected plain string at {safe_path}; got {type(obj).__name__}."
            )
        if _has_raw_id(obj):
            raise ValueError(
                f"Raw patient identifier found in string at {safe_path}; "
                "de-identify cases with 'cmr rag make-cases' before prompting."
            )


def _round_number(val: Any, ndigits: int = 2) -> float | None:
    """Returns a rounded finite number, or None for missing or non-numeric values."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return round(fval, ndigits) if math.isfinite(fval) else None


def _short_text(val: Any) -> str | None:
    """Keeps only short plain strings. Drops other types."""
    if type(val) is str and len(val) <= 200:
        return val
    return None


def _compact_metrics(clinical_metrics: Any) -> dict[str, Any]:
    """Keeps a strict whitelist of metric fields: value, unit, status, reason."""
    out: dict[str, Any] = {}
    if not isinstance(clinical_metrics, dict):
        return out
    for name, entry in clinical_metrics.items():
        if isinstance(entry, dict):
            out[str(name)] = {
                "value": _round_number(entry.get("value")),
                "unit": _short_text(entry.get("unit")),
                "status": _short_text(entry.get("status")),
                "reason": _short_text(entry.get("reason")),
            }
        else:
            # A bare value can only be a number. Other types become missing.
            out[str(name)] = {"value": _round_number(entry), "unit": None, "status": None, "reason": None}
    return out


_QC_ALLOWED_KEYS = ("measurement_status", "aha_status")


def _compact_qc(qc: Any) -> dict[str, Any]:
    """Keeps only the whitelisted QC status fields."""
    if not isinstance(qc, dict):
        return {}
    return {key: _short_text(qc.get(key)) for key in _QC_ALLOWED_KEYS if key in qc}


def _compact_aha17(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in rows:
        seg_id = row.get("segment_id")
        if seg_id == 17:
            compact.append(
                {
                    "segment_id": 17,
                    "segment_name": _short_text(row.get("segment_name", "apical_cap")),
                    "level": "apical_cap",
                    "status": "unavailable",
                    "reason": _short_text(row.get("reason")) or SEGMENT_17_REASON,
                    "thickness_ED_median_mm": None,
                    "thickness_ES_median_mm": None,
                    "wall_thickening_pct": None,
                }
            )
            continue

        def _r(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            fval = float(val)
            return round(fval, 2) if math.isfinite(fval) else None

        compact.append(
            {
                "segment_id": seg_id,
                "segment_name": _short_text(row.get("segment_name")),
                "level": _short_text(row.get("level")),
                "status": _short_text(row.get("status")),
                "thickness_ED_median_mm": _r(row.get("thickness_ED_median_mm")),
                "thickness_ES_median_mm": _r(row.get("thickness_ES_median_mm")),
                "wall_thickening_pct": _r(row.get("wall_thickening_pct")),
            }
        )
    return compact


def prepare_case_input(case: dict[str, Any], *, input_level: str) -> dict[str, Any]:
    """Selects measurements-only or measurements-plus-classifier fields for prompting."""
    if type(input_level) is not str or input_level not in INPUT_LEVELS:
        raise ValueError(f"Unsupported input_level {input_level!r}; expected one of {INPUT_LEVELS}")

    meta = case.get("metadata") or {}
    payload: dict[str, Any] = {
        "case_id": case.get("case_id"),
        "clinical_validation": False,
        "note": "Research measurements only; missing values remain null.",
        "metadata": {
            "height_cm": meta.get("height_cm"),
            "weight_kg": meta.get("weight_kg"),
            "spacing_mm": meta.get("spacing_mm"),
        },
        "qc": _compact_qc(case.get("qc")),
        "clinical_metrics": _compact_metrics(case.get("clinical_metrics") or {}),
        "aha17": _compact_aha17(case.get("aha17") or []),
    }

    if input_level == "with_classifier":
        dc = case.get("disease_candidates") or {}
        scores = dc.get("class_scores") or {}
        raw_reasons = dc.get("review_reasons")
        review_reasons = (
            [text for item in raw_reasons if (text := _short_text(item)) is not None]
            if isinstance(raw_reasons, list)
            else []
        )
        payload["classifier_candidates"] = {
            "decision_status": _short_text(dc.get("decision_status")),
            "top_candidate": dc.get("top_candidate"),
            "candidate_ranking": dc.get("candidate_ranking") or [],
            "class_scores": {
                k: round(float(v), 4)
                for k, v in scores.items()
                if v is not None and not isinstance(v, bool) and math.isfinite(float(v))
            },
            "top_margin": (
                round(float(dc["top_margin"]), 4)
                if isinstance(dc.get("top_margin"), (int, float)) and not isinstance(dc.get("top_margin"), bool)
                else None
            ),
            "review_reasons": review_reasons,
            "limitations": dc.get("limitations") or [],
        }

    return payload


def _init_prompt_api():
    """Keeps the process-local sealing key and prompt factory inside a closure."""
    prompt_key = _py_secrets.token_bytes(32)

    def seal_fields(
        system_prompt: str,
        user_prompt: str,
        anon_id: str,
        input_level: str,
        is_rag: bool,
    ) -> str:
        payload = json.dumps(
            [system_prompt, user_prompt, anon_id, input_level, bool(is_rag)],
            ensure_ascii=True,
        ).encode("utf-8")
        return hmac.new(prompt_key, payload, hashlib.sha256).hexdigest()

    def verify_seal(
        system_prompt: str,
        user_prompt: str,
        anon_id: str,
        input_level: str,
        is_rag: bool,
        seal: Any,
    ) -> bool:
        if type(seal) is not str or not seal.isascii():
            return False
        expected = seal_fields(system_prompt, user_prompt, anon_id, input_level, is_rag)
        return hmac.compare_digest(seal, expected)

    @dataclass(frozen=True)
    class DeidentifiedPrompt:
        """Holds a sealed prompt. Only build_messages can create a valid instance.

        The seal is an HMAC over all fields with a process-local random key.
        A changed field (for example with dataclasses.replace) breaks the seal.
        """

        system_prompt: str
        user_prompt: str
        anon_id: str
        input_level: str
        is_rag: bool
        _seal: str = field(repr=False, compare=False)

        def __post_init__(self) -> None:
            _check_prompt_fields(
                self.system_prompt, self.user_prompt, self.anon_id, self.input_level, self.is_rag
            )
            if not verify_seal(
                self.system_prompt,
                self.user_prompt,
                self.anon_id,
                self.input_level,
                self.is_rag,
                self._seal,
            ):
                raise ValueError(
                    "DeidentifiedPrompt can only be created by build_messages from a de-identified case."
                )

        def __iter__(self):
            """Unpacks the prompt as (system_prompt, user_prompt) for inspection."""
            yield self.system_prompt
            yield self.user_prompt

    def is_valid_deidentified_prompt(obj: Any) -> bool:
        """Returns True only for a DeidentifiedPrompt with a correct seal and a valid anon_id."""
        if type(obj) is not DeidentifiedPrompt:
            return False
        try:
            _check_prompt_fields(obj.system_prompt, obj.user_prompt, obj.anon_id, obj.input_level, obj.is_rag)
        except ValueError:
            return False
        return verify_seal(
            obj.system_prompt,
            obj.user_prompt,
            obj.anon_id,
            obj.input_level,
            obj.is_rag,
            getattr(obj, "_seal", None),
        )

    def build_messages(
        case: dict[str, Any],
        *,
        input_level: str,
        retrieved_passages: Sequence[RetrievedPassage] | None = None,
    ) -> DeidentifiedPrompt:
        """Builds a sealed DeidentifiedPrompt across arms, adding the retrieval block only for RAG arms."""
        _assert_deidentified_payload(case, path="case")
        is_rag = retrieved_passages is not None
        system_prompt = _BASE_SYSTEM_PROMPT + (_RAG_CITATION_ADDENDUM if is_rag else _NON_RAG_CITATION_ADDENDUM)

        case_input = prepare_case_input(case, input_level=input_level)
        _assert_deidentified_payload(case_input, path="case_input")
        sections = [
            "CASE DATA (JSON):",
            json.dumps(case_input, indent=2, ensure_ascii=False, allow_nan=False),
        ]

        if is_rag:
            passage_lines = ["RETRIEVED GUIDELINE PASSAGES:"]
            for passage in retrieved_passages or []:
                passage_lines.append(format_retrieved_passage(passage))
            if len(passage_lines) == 1:
                passage_lines.append("(No passages retrieved.)")
            sections.append("\n\n".join(passage_lines))

        sections.append("Return ONLY the JSON report object.")
        user_prompt = "\n\n".join(sections)
        anon_id = case_input["case_id"]
        _check_prompt_fields(system_prompt, user_prompt, anon_id, input_level, is_rag)
        seal = seal_fields(system_prompt, user_prompt, anon_id, input_level, is_rag)
        return DeidentifiedPrompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            anon_id=anon_id,
            input_level=input_level,
            is_rag=is_rag,
            _seal=seal,
        )

    def build_report_messages(
        system_prompt: str,
        case_text: str,
        *,
        anon_id: str,
        retrieved_passages: Sequence[RetrievedPassage],
        passage_headers: Sequence[str],
        passage_heading: str,
        closing: str = "",
        salts: Sequence[str] = (),
        secrets: Sequence[str] = (),
    ) -> DeidentifiedPrompt:
        """Seals a module 5 report prompt (free-text report mode, no JSON candidate schema).

        The caller writes the prompt text. This function does not trust it.
        It checks types, anon_id and raw patient IDs, and refuses a hidden passages marker.
        It scans the text with scan_prompt_text before it seals. Any match raises ValueError.
        The date scan skips the passages block only.
        It scans passage texts one by one. The caller drops passages that hit.
        """
        for value in (system_prompt, case_text, passage_heading, closing):
            if type(value) is not str:
                raise ValueError("Report prompt text fields must be plain strings.")
        if type(anon_id) is not str or not _ANON_CASE_ID_RE.fullmatch(anon_id):
            raise ValueError("Report prompt anon_id must match ^case_[0-9a-f]{12}$.")
        passages = list(retrieved_passages)
        headers = list(passage_headers)
        if len(passages) != len(headers) or any(type(h) is not str for h in headers):
            raise ValueError("Each passage needs one plain-string header.")
        marker = _PASSAGES_MARKER.strip()
        for value in (system_prompt, case_text, passage_heading, closing, *headers):
            if marker in value:
                raise ValueError("Report prompt text must not contain the passages marker.")
            if _has_raw_id(value):
                raise ValueError("Raw patient identifier found in the report prompt.")

        blocks: list[str] = []
        for number, (passage, header) in enumerate(zip(passages, headers), start=1):
            format_retrieved_passage(passage)  # checks the types of the passage fields
            if sum(scan_passage_text(passage, salts=salts, secrets=secrets).values()) > 0:
                raise ValueError("A retrieved passage failed the prompt scan; drop it before sealing.")
            blocks.append(f"[{number}] {header}\n{passage.text}")
        if not blocks:
            blocks.append("(No passages retrieved.)")
        user_prompt = "".join(
            [case_text, _PASSAGES_MARKER, "\n", passage_heading, "\n\n", "\n\n".join(blocks)]
            + (["\n\n", closing] if closing else [])
        )
        # Scans every part that is not a guideline passage, dates included.
        strict_tail = "\n".join([passage_heading, *headers, closing])
        strict = scan_prompt_text(system_prompt, f"{case_text}\n{strict_tail}", salts=salts, secrets=secrets)
        full = scan_prompt_text(system_prompt, user_prompt, salts=salts, secrets=secrets)
        total = sum(strict.values()) + sum(
            count for name, count in full.items() if name != "date"
        )
        if total > 0:
            raise ValueError(
                f"Report prompt scan blocked the prompt: {total} forbidden match(es) detected ([REDACTED])"
            )
        # Scans all non-passage text for personal data with the cmr.deid rules and the Chinese date forms.
        from cmr.deid.text import check_string

        strict_text = unicodedata.normalize("NFKC", f"{system_prompt}\n{case_text}\n{strict_tail}")
        if check_string(strict_text) or any(p.search(strict_text) for p in _REPORT_DATE_RES):
            raise ValueError("Report prompt scan blocked the prompt: personal data detected ([REDACTED])")
        _check_prompt_fields(system_prompt, user_prompt, anon_id, REPORT_INPUT_LEVEL, True)
        seal = seal_fields(system_prompt, user_prompt, anon_id, REPORT_INPUT_LEVEL, True)
        return DeidentifiedPrompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            anon_id=anon_id,
            input_level=REPORT_INPUT_LEVEL,
            is_rag=True,
            _seal=seal,
        )

    def build_judge_messages(
        claim: str,
        passage: str,
        *,
        salts: Sequence[str] = (),
        secrets: Sequence[str] = (),
    ) -> DeidentifiedPrompt:
        """Seals a support judge prompt. Inputs: one claim text and one passage text. No case data.

        The scan is strict for the claim (dates and personal data included).
        The passage gets the guideline passages block scan (the date scan skips it).
        Any match raises ValueError, so nothing is sent.
        The anon_id is a hash of the two texts, not a patient value.
        """
        if type(claim) is not str or type(passage) is not str:
            raise ValueError("Judge prompt claim and passage must be plain strings.")
        if not claim.strip() or not passage.strip():
            raise ValueError("Judge prompt claim and passage must not be empty.")
        marker = _PASSAGES_MARKER.strip()
        for value in (claim, passage):
            if marker in value or _has_raw_id(value):
                raise ValueError("Judge prompt scan blocked the prompt: forbidden content ([REDACTED])")
        user_prompt = f"CLAIM:\n{claim}{_PASSAGES_MARKER}\n\n{_JUDGE_PASSAGE_MARKER}\n{passage}\n\nReturn ONLY the JSON object."
        strict = scan_prompt_text(_JUDGE_SYSTEM_PROMPT, f"CLAIM:\n{claim}", salts=salts, secrets=secrets)
        full = scan_prompt_text(_JUDGE_SYSTEM_PROMPT, user_prompt, salts=salts, secrets=secrets)
        total = sum(strict.values()) + sum(count for name, count in full.items() if name != "date")
        if total > 0:
            raise ValueError(
                f"Judge prompt scan blocked the prompt: {total} forbidden match(es) detected ([REDACTED])"
            )
        from cmr.deid.text import check_string

        text = unicodedata.normalize("NFKC", f"{claim}\n{passage}")
        if check_string(text) or any(p.search(text) for p in _REPORT_DATE_RES):
            raise ValueError("Judge prompt scan blocked the prompt: personal data detected ([REDACTED])")
        digest = hashlib.sha256(f"{claim}\x00{passage}".encode("utf-8")).hexdigest()[:12]
        anon_id = f"case_{digest}"
        _check_prompt_fields(_JUDGE_SYSTEM_PROMPT, user_prompt, anon_id, JUDGE_INPUT_LEVEL, True)
        seal = seal_fields(_JUDGE_SYSTEM_PROMPT, user_prompt, anon_id, JUDGE_INPUT_LEVEL, True)
        return DeidentifiedPrompt(
            system_prompt=_JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            anon_id=anon_id,
            input_level=JUDGE_INPUT_LEVEL,
            is_rag=True,
            _seal=seal,
        )

    DeidentifiedPrompt.__qualname__ = "DeidentifiedPrompt"
    is_valid_deidentified_prompt.__qualname__ = "is_valid_deidentified_prompt"
    build_messages.__qualname__ = "build_messages"
    build_report_messages.__qualname__ = "build_report_messages"
    build_judge_messages.__qualname__ = "build_judge_messages"
    return (
        DeidentifiedPrompt,
        is_valid_deidentified_prompt,
        build_messages,
        build_report_messages,
        build_judge_messages,
    )


(
    DeidentifiedPrompt,
    is_valid_deidentified_prompt,
    build_messages,
    build_report_messages,
    build_judge_messages,
) = _init_prompt_api()
del _init_prompt_api


def detect_refusal(raw_text: str) -> bool:
    """Detects common refusal responses when the model declines to produce candidates."""
    text = (raw_text or "").strip()
    if not text:
        return True
    return any(pattern.search(text) for pattern in _REFUSAL_PATTERNS)


def _strip_think_blocks(raw_text: str) -> tuple[str, bool]:
    """Removes <think>...</think> reasoning blocks and flags unclosed think blocks."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    unclosed = bool(_UNCLOSED_THINK_RE.search(cleaned))
    if unclosed:
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip(), unclosed


def _extract_json_block(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1]
    return text


def _raw_decode_report_object(text: str) -> dict[str, Any] | None:
    """Returns the first JSON object in text that has a 'candidates' key."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "candidates" in obj:
            return obj
        pos = text.find("{", pos + 1)
    return None


def _escape_newlines_in_strings(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_string:
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ch == "\n":
            out.append("\\n")
            continue
        if in_string and ch == "\r":
            out.append("\\r")
            continue
        out.append(ch)
    return "".join(out)


def _repair_json_structural(candidate: str) -> str:
    """Repairs unescaped newlines and trailing commas without altering curly quotes inside strings."""
    fixed = _escape_newlines_in_strings(candidate)
    return re.sub(r",\s*([}\]])", r"\1", fixed)


def _repair_json_with_quotes(candidate: str) -> str:
    """Repairs JSON as a fallback. It replaces curly quotes, newlines and trailing commas."""
    normalized = (
        candidate.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    return _repair_json_structural(normalized)


def _validate_report_schema(data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Top-level JSON value must be an object"]

    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        errors.append("Missing or non-list 'candidates' field")
    else:
        if len(candidates) == 0:
            errors.append("'candidates' list is empty")
        if len(candidates) > 3:
            errors.append(f"'candidates' has {len(candidates)} items; maximum is 3")
        for idx, item in enumerate(candidates):
            if not isinstance(item, dict):
                errors.append(f"candidates[{idx}] must be an object")
                continue
            if not isinstance(item.get("name"), str) or not item["name"].strip():
                errors.append(f"candidates[{idx}].name must be a non-empty string")
            if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
                errors.append(f"candidates[{idx}].rationale must be a non-empty string")
            if not isinstance(item.get("case_evidence"), list):
                errors.append(f"candidates[{idx}].case_evidence must be a list")
            if not isinstance(item.get("citations"), list):
                errors.append(f"candidates[{idx}].citations must be a list")

    if not isinstance(data.get("suggested_followups"), list):
        errors.append("Missing or non-list 'suggested_followups' field")
    if not isinstance(data.get("caveats"), list):
        errors.append("Missing or non-list 'caveats' field")
    return errors


def parse_and_repair_json(raw_text: str, *, finish_reason: str | None = None) -> ParsedReport:
    """Parses a model response as JSON, repairing common formatting issues and separating truncation from refusal."""
    reason_norm = str(finish_reason or "").strip().upper()
    is_truncated = reason_norm in _TRUNCATED_FINISH_REASONS
    is_blocked = reason_norm in _REFUSAL_FINISH_REASONS

    stripped_raw = (raw_text or "").strip()
    cleaned, unclosed_think = _strip_think_blocks(stripped_raw)
    if unclosed_think:
        is_truncated = True

    if not cleaned:
        if is_truncated:
            return ParsedReport(
                valid_json=False,
                repaired=False,
                schema_valid=False,
                refused=False,
                data=None,
                errors=["Truncated response (max tokens reached)"],
                truncated=True,
            )
        if is_blocked:
            return ParsedReport(
                valid_json=False,
                repaired=False,
                schema_valid=False,
                refused=True,
                data=None,
                errors=[f"Blocked response ({reason_norm})"],
                truncated=False,
            )
        return ParsedReport(
            valid_json=False,
            repaired=False,
            schema_valid=False,
            refused=True,
            data=None,
            errors=["Empty response"],
            truncated=False,
        )

    data: Any = None
    repaired = False
    last_exc: json.JSONDecodeError | None = None

    # 1. Tries plain json.loads on the response (with <think> already stripped).
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        last_exc = exc

    # 2. Tries plain json.loads on the extracted JSON block before it touches quotes.
    if data is None:
        extracted = _extract_json_block(cleaned)
        for attempt_text in (
            extracted,
            _repair_json_structural(extracted),
            _repair_json_with_quotes(extracted),
        ):
            try:
                data = json.loads(attempt_text)
                repaired = True
                break
            except json.JSONDecodeError as exc:
                last_exc = exc

    # 3. Decodes the first complete JSON object that has "candidates".
    #    This skips stray braces in leftover reasoning text.
    if data is None:
        decoded = _raw_decode_report_object(cleaned)
        if decoded is not None:
            data = decoded
            repaired = True

    if data is None:
        refused = (not is_truncated) and (is_blocked or detect_refusal(cleaned))
        err_msg = (
            "Truncated response (max tokens reached)"
            if is_truncated
            else f"JSON parse error: {last_exc.msg if last_exc is not None else 'invalid JSON'}"
        )
        return ParsedReport(
            valid_json=False,
            repaired=False,
            schema_valid=False,
            refused=refused,
            data=None,
            errors=[err_msg],
            truncated=is_truncated,
        )

    errors = _validate_report_schema(data)
    has_candidates = isinstance(data, dict) and isinstance(data.get("candidates"), list) and len(data["candidates"]) > 0
    refused = (not has_candidates) and (not is_truncated) and (is_blocked or detect_refusal(cleaned))
    return ParsedReport(
        valid_json=True,
        repaired=repaired,
        schema_valid=len(errors) == 0,
        refused=refused,
        data=data if isinstance(data, dict) else None,
        errors=errors,
        truncated=is_truncated,
    )


def _clean_group_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _strip_diagnostic_modifiers(text: str) -> str:
    """Removes parenthetical normal/negated modifiers and trailing 'without ...' clauses."""
    out = _PAREN_MODIFIER_RE.sub(" ", text)
    out = _WITHOUT_CLAUSE_RE.sub(" ", out)
    out = _NORMAL_MODIFIER_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip()


_NEGATION_RE = re.compile(
    r"\b(?:without|excluding|no|not|absent|absence|negative|ruled\s+out)\b", re.IGNORECASE
)


def _find_group_matches(target_orig: str, target_cleaned: str) -> list[tuple[int, int, str]]:
    """Finds ACDC codes and clinical aliases with their positions."""
    matches: list[tuple[int, int, str]] = []

    # Matches uppercase ACDC codes in order of appearance.
    for m in re.finditer(r"(?<![A-Za-z0-9-])(NOR|MINF|DCM|HCM|RV|ARV|ARVC|ARVD)(?![A-Za-z0-9-])", target_orig):
        tok = m.group(1)
        mapped = "RV" if tok in ("ARV", "ARVC", "ARVD") else tok
        matches.append((m.start(), -(m.end() - m.start()), mapped))

    # Matches lowercase clinical aliases by position (longest match breaks ties at the same start).
    for code, aliases in _CANDIDATE_SYNONYMS.items():
        for alias in aliases:
            pattern = rf"(?<![a-z0-9-]){re.escape(alias)}(?![a-z0-9-])"
            for m in re.finditer(pattern, target_cleaned):
                matches.append((m.start(), -(m.end() - m.start()), code))
    return matches


def normalize_candidate_group(name: str | None) -> str | None:
    """Maps a candidate diagnosis label to an ACDC group code by head diagnosis position."""
    if not name or not isinstance(name, str):
        return None
    full_cleaned = _clean_group_text(name)
    if not full_cleaned:
        return None

    # An exact match on the full label wins.
    for code in CLASSES:
        if full_cleaned == code.lower():
            return code
    for code, aliases in _CANDIDATE_SYNONYMS.items():
        if full_cleaned in aliases:
            return code

    stripped_orig = _strip_diagnostic_modifiers(name)
    target_orig = stripped_orig if stripped_orig else name
    target_cleaned = _clean_group_text(target_orig)
    if not target_cleaned:
        target_orig = name
        target_cleaned = full_cleaned

    matches = _find_group_matches(target_orig, target_cleaned)
    if not matches and target_cleaned != full_cleaned and not _NEGATION_RE.search(name):
        # Stripping a modifier (for example "Normal LV") can leave only unmatched words.
        # Then the code uses the full label again (for example "Normal LV ejection fraction" -> NOR).
        matches = _find_group_matches(name, full_cleaned)

    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches[0][2]
