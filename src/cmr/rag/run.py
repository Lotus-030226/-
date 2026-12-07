"""Prepares cases and runs arms for the CMR RAG report-generation experiment."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import secrets as py_secrets
import tempfile
import time
from typing import Any, Sequence

import yaml

from cmr.clinical.metrics import CLASSES
from cmr.data.acdc import discover_patients, read_patient_group
from cmr.paths import PROJECT_ROOT, validate_safe_name
from cmr.rag.clients import (
    LLMClient,
    LLMClientError,
    build_client_for_arm,
    get_registered_salts,
    get_registered_secrets,
    load_rag_env,
    mask_registered_secrets,
    provider_secret_env_names,
    redact_secrets,
    register_salt_secret,
)
from cmr.rag.index import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    RetrievedPassage,
    VectorIndex,
    build_query_from_case,
    resolve_embedder,
)
from cmr.rag.prompt import (
    INPUT_LEVELS,
    build_messages,
    deidentify_case,
    parse_and_repair_json,
    scan_passage_text,
)

logger = logging.getLogger("cmr.rag")

DEFAULT_ARMS_CONFIG = PROJECT_ROOT / "configs" / "rag_arms.yaml"
SALT_FILE_NAME = "rag_salt.key"
MIN_SALT_LENGTH = 8
_ANON_CASE_ID_RE = re.compile(r"^case_[0-9a-f]{12}$")
RETRIEVAL_MODES = ("v1", "hybrid")
HYBRID_DIR_SUFFIX = "_hybrid"
_SUBFOLDER_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")


def _atomic_write_text(path: Path, text: str) -> None:
    """Writes UTF-8 text atomically using a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_rag_flag(arm_name: str, arm_cfg: dict[str, Any]) -> bool:
    """Requires arm_cfg['rag'] to be a real boolean. Rejects string or numeric values."""
    raw_rag = arm_cfg.get("rag", False)
    if not isinstance(raw_rag, bool):
        raise ValueError(
            f"Arm {arm_name!r} field 'rag' must be a boolean, got {type(raw_rag).__name__}: {raw_rag!r}"
        )
    return raw_rag


def _validate_subfolder(arm_name: str, subfolder: Any) -> str | None:
    """Validates an optional model repository subfolder path without traversal."""
    if subfolder is None:
        return None
    if not isinstance(subfolder, str):
        raise ValueError(f"Arm {arm_name!r} field 'subfolder' must be a string or null")
    cleaned = subfolder.strip()
    if not cleaned:
        raise ValueError(f"Arm {arm_name!r} field 'subfolder' cannot be empty")
    if ".." in Path(cleaned).parts or not _SUBFOLDER_RE.fullmatch(cleaned):
        raise ValueError(f"Arm {arm_name!r} has invalid 'subfolder' value: {subfolder!r}")
    return cleaned


def _resolve_retrieval_mode(
    arm_name: str,
    explicit: str | None,
    arm_cfg: dict[str, Any],
    defaults_cfg: dict[str, Any],
) -> str:
    """Picks the retrieval strategy: argument, then arm config, then defaults, then v1."""
    raw = explicit if explicit is not None else arm_cfg.get("retrieval", defaults_cfg.get("retrieval", "v1"))
    if raw not in RETRIEVAL_MODES:
        raise ValueError(f"Arm {arm_name!r} retrieval must be one of {RETRIEVAL_MODES}, got {raw!r}")
    return str(raw)


def hybrid_out_dir(out_dir: Path | str) -> Path:
    """Returns the run folder for hybrid retrieval: same name plus the _hybrid suffix."""
    path = Path(out_dir)
    if path.name.endswith(HYBRID_DIR_SUFFIX):
        return path
    return path.with_name(path.name + HYBRID_DIR_SUFFIX)


def load_arms_config(path: Path | str | None = None) -> dict[str, Any]:
    """Loads configs/rag_arms.yaml and validates top-level sections and arm flags."""
    cfg_path = Path(path) if path is not None else DEFAULT_ARMS_CONFIG
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("arms"), dict):
        raise ValueError(f"Invalid RAG arms config in {cfg_path}: expected top-level 'arms' mapping")
    for arm_name, arm_cfg in data["arms"].items():
        if not isinstance(arm_cfg, dict):
            raise ValueError(f"Invalid arm entry {arm_name!r} in {cfg_path}: expected mapping")
        _validate_rag_flag(str(arm_name), arm_cfg)
        _validate_subfolder(str(arm_name), arm_cfg.get("subfolder"))
    return data


def _discover_case_json_files(cases_dir: Path) -> list[Path]:
    """Discovers case JSON files inside cases_dir and refuses symlinks that escape the root."""
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"Cases directory not found: {cases_dir}")
    resolved_root = cases_dir.resolve()

    for entry in sorted(cases_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        resolved_entry = entry.resolve()
        if not resolved_entry.is_relative_to(resolved_root):
            raise ValueError(f"Case entry escapes cases_dir: {entry}")

    direct: list[Path] = []
    for candidate in sorted(cases_dir.glob("*/case.json")):
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Case file escapes cases_dir: {candidate}")
        if resolved.is_file():
            direct.append(resolved)
    if direct:
        return direct

    flat: list[Path] = []
    for candidate in sorted(cases_dir.glob("*.json")):
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Case file escapes cases_dir: {candidate}")
        if resolved.is_file():
            flat.append(resolved)
    return flat


def _load_or_create_local_salt(salt_file: Path) -> str:
    """Reads a persisted local random salt, or creates one once with 0600 permissions."""
    if salt_file.is_file():
        existing = salt_file.read_text(encoding="utf-8").strip()
        if existing:
            register_salt_secret(existing)
            return existing
    salt_file.parent.mkdir(parents=True, exist_ok=True)
    generated = py_secrets.token_hex(32)
    _atomic_write_text(salt_file, generated + "\n")
    try:
        os.chmod(salt_file, 0o600)
    except OSError:
        pass
    register_salt_secret(generated)
    return generated


def _select_stratified(
    items: list[tuple[str, dict[str, Any], str | None]],
    *,
    limit: int,
    seed: int = 42,
) -> list[tuple[str, dict[str, Any], str | None]]:
    """Selects up to limit items evenly across ACDC disease groups in deterministic order."""
    if limit >= len(items):
        return items
    by_class: dict[str, list[tuple[str, dict[str, Any], str | None]]] = {c: [] for c in CLASSES}
    unknown: list[tuple[str, dict[str, Any], str | None]] = []
    for item in items:
        lbl = item[2]
        if lbl in by_class:
            by_class[lbl].append(item)
        else:
            unknown.append(item)

    ordered_classes = list(CLASSES)
    shift = int(seed) % len(ordered_classes)
    ordered_classes = ordered_classes[shift:] + ordered_classes[:shift]

    selected: list[tuple[str, dict[str, Any], str | None]] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for cls in ordered_classes:
            bucket = by_class[cls]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    for item in unknown:
        if len(selected) >= limit:
            break
        selected.append(item)
    return selected


def make_cases(
    *,
    out_dir: Path | str,
    cases_dir: Path | str | None = None,
    acdc_dir: Path | str | None = None,
    split: str = "testing",
    checkpoint_path: Path | str | None = None,
    classifier_path: Path | str | None = None,
    patients: Sequence[str] | None = None,
    limit: int | None = None,
    stratified: bool = False,
    seed: int = 42,
    salt: str | None = None,
    salt_file: Path | str | None = None,
    device: str | None = None,
    config: dict[str, Any] | None = None,
    use_dotenv: bool = True,
) -> dict[str, Any]:
    """Builds de-identified cases.jsonl and local evaluation labels.json atomically."""
    if cases_dir is None and acdc_dir is None:
        raise ValueError("Provide either --cases-dir or --acdc-dir")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    resolved_salt = salt
    if resolved_salt is None:
        env = load_rag_env(use_dotenv=use_dotenv)
        resolved_salt = env.get("CMR_RAG_SALT")
    if not resolved_salt:
        local_salt_path = Path(salt_file) if salt_file is not None else (dest / SALT_FILE_NAME)
        resolved_salt = _load_or_create_local_salt(local_salt_path)
    else:
        if len(resolved_salt) < MIN_SALT_LENGTH:
            raise ValueError(f"CMR_RAG_SALT must have at least {MIN_SALT_LENGTH} characters")
        register_salt_secret(resolved_salt)

    # Builds an optional ground-truth label lookup from ACDC Info.cfg. It stays local, never in cases.jsonl.
    group_by_patient: dict[str, str] = {}
    if acdc_dir is not None:
        cohorts = discover_patients(acdc_dir, splits=(split,))
        for pdir in cohorts.get(split, []):
            grp = read_patient_group(pdir)
            if grp is not None:
                group_by_patient[pdir.name] = grp

    raw_items: list[tuple[str, dict[str, Any], str | None]] = []
    wanted = set(patients) if patients else None

    if cases_dir is not None:
        src_files = _discover_case_json_files(Path(cases_dir))
        if not src_files:
            raise FileNotFoundError(f"No case.json files found under {cases_dir}")
        for fpath in src_files:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            raw_id = str(payload.get("case_id") or fpath.parent.name).strip()
            if not str(payload.get("case_id") or "").strip():
                payload["case_id"] = raw_id
            if wanted is not None and raw_id not in wanted:
                continue
            raw_items.append((raw_id, payload, group_by_patient.get(raw_id)))
    else:
        assert acdc_dir is not None
        if checkpoint_path is None:
            raise ValueError("--checkpoint is required when generating cases directly from --acdc-dir")
        from cmr.pipeline import predict_case
        from cmr.utils.device import get_device_config

        cohorts = discover_patients(acdc_dir, splits=(split,))
        patient_dirs = cohorts.get(split, [])
        if wanted is not None:
            patient_dirs = [p for p in patient_dirs if p.name in wanted]
        if not patient_dirs:
            raise ValueError(f"No patients found in {Path(acdc_dir) / split}")

        if limit is not None and stratified:
            prelim = [(p.name, {"_dir": p}, group_by_patient.get(p.name)) for p in patient_dirs]
            chosen = _select_stratified(prelim, limit=limit, seed=seed)
            patient_dirs = [item[1]["_dir"] for item in chosen]
        elif limit is not None:
            patient_dirs = patient_dirs[:limit]

        device_cfg = get_device_config(device)
        # Raw predictions hold raw patient IDs. The code writes them to a temporary folder
        # outside out_dir and removes the folder at the end, also on error.
        with tempfile.TemporaryDirectory(prefix="cmr_rag_predict_") as tmp_pred:
            pred_root = Path(tmp_pred)
            for pdir in patient_dirs:
                payload = predict_case(
                    pdir,
                    checkpoint_path=checkpoint_path,
                    classifier_path=classifier_path,
                    acdc_dir=acdc_dir,
                    out_dir=pred_root / pdir.name,
                    device_cfg=device_cfg,
                    config=config,
                )
                if not str(payload.get("case_id") or "").strip():
                    payload["case_id"] = pdir.name
                raw_items.append((pdir.name, payload, group_by_patient.get(pdir.name)))

    raw_items.sort(key=lambda item: item[0])
    if limit is not None and len(raw_items) > limit:
        if stratified:
            raw_items = _select_stratified(raw_items, limit=limit, seed=seed)
        else:
            raw_items = raw_items[:limit]

    cases_path = dest / "cases.jsonl"
    labels_path = dest / "labels.json"
    id_map_path = dest / "id_map.json"

    labels: dict[str, str] = {}
    id_map: dict[str, str] = {}
    case_lines: list[str] = []
    for raw_id, payload, grp in raw_items:
        anon_id, clean_case = deidentify_case(payload, salt=resolved_salt)
        id_map[anon_id] = raw_id
        if grp is not None:
            labels[anon_id] = grp
        case_lines.append(json.dumps(clean_case, ensure_ascii=False, allow_nan=False))

    cases_text = ("\n".join(case_lines) + "\n") if case_lines else ""
    _atomic_write_text(cases_path, cases_text)
    _atomic_write_text(id_map_path, json.dumps(id_map, indent=2, ensure_ascii=False) + "\n")
    if labels:
        _atomic_write_text(labels_path, json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    else:
        labels_path.unlink(missing_ok=True)

    return {
        "out_dir": str(dest.resolve()),
        "cases_path": str(cases_path.resolve()),
        "labels_path": str(labels_path.resolve()) if labels else None,
        "id_map_path": str(id_map_path.resolve()),
        "n_cases": len(raw_items),
        "n_labels": len(labels),
    }


def register_local_salt_for_cases(cases_path: Path | str) -> bool:
    """Registers the rag_salt.key next to cases.jsonl for log masking and the pre-send scan.

    make-cases writes this file when CMR_RAG_SALT is not set.
    Returns True when the function finds and registers a salt.
    """
    salt_path = Path(cases_path).parent / SALT_FILE_NAME
    if not salt_path.is_file():
        return False
    value = salt_path.read_text(encoding="utf-8").strip()
    if not value:
        return False
    register_salt_secret(value)
    return True


def load_cases_jsonl(cases_path: Path | str) -> list[dict[str, Any]]:
    """Loads de-identified cases from a cases.jsonl file created by make-cases.

    Every case_id must match ^case_[0-9a-f]{12}$. Raw IDs of any dataset are refused.
    """
    path = Path(cases_path)
    if path.is_dir():
        raise ValueError(
            f"Expected a de-identified cases.jsonl file from 'cmr rag make-cases', "
            f"got a directory: {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Cases file not found: {path}")
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object on line {lineno} of {path}")
            cid = str(item.get("case_id") or "").strip()
            if not _ANON_CASE_ID_RE.fullmatch(cid):
                # Never echo the ID. It can be a raw patient ID.
                raise ValueError(
                    f"Line {lineno} of {path} has a case_id that is not de-identified "
                    "(expected ^case_[0-9a-f]{12}$); run 'cmr rag make-cases' first."
                )
            cases.append(item)
    return cases


def _has_classifier_output(case: dict[str, Any]) -> bool:
    """Returns True when the case holds real classifier scores."""
    dc = case.get("disease_candidates")
    if not isinstance(dc, dict):
        return False
    reasons = dc.get("review_reasons") or []
    if isinstance(reasons, list) and "CLASSIFIER_NOT_PROVIDED" in reasons:
        return False
    scores = dc.get("class_scores")
    return isinstance(scores, dict) and any(v is not None for v in scores.values())


def _mask_json_value(obj: Any, secrets: Sequence[str], *, min_len: int = 8) -> tuple[Any, bool]:
    """Recursively masks registered secret values of at least min_len chars in parsed JSON data."""
    if isinstance(obj, str):
        return mask_registered_secrets(obj, secrets, min_len=min_len)
    if isinstance(obj, list):
        changed = False
        out_list: list[Any] = []
        for item in obj:
            masked_item, item_changed = _mask_json_value(item, secrets, min_len=min_len)
            changed = changed or item_changed
            out_list.append(masked_item)
        return out_list, changed
    if isinstance(obj, dict):
        changed = False
        out_dict: dict[Any, Any] = {}
        for k, v in obj.items():
            mk, k_changed = mask_registered_secrets(k, secrets, min_len=min_len) if isinstance(k, str) else (k, False)
            mv, v_changed = _mask_json_value(v, secrets, min_len=min_len)
            changed = changed or k_changed or v_changed
            out_dict[mk] = mv
        return out_dict, changed
    return obj, False


def _estimate_cost_usd(
    arm_cfg: dict[str, Any],
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    raw_in = arm_cfg.get("input_cost_per_1m_usd")
    raw_out = arm_cfg.get("output_cost_per_1m_usd")
    if raw_in is None or raw_out is None:
        return None
    in_rate = float(raw_in)
    out_rate = float(raw_out)
    if in_rate == 0.0 and out_rate == 0.0:
        return 0.0
    if input_tokens is None and output_tokens is None:
        return None
    in_cost = (input_tokens or 0) * in_rate / 1_000_000.0
    out_cost = (output_tokens or 0) * out_rate / 1_000_000.0
    return float(in_cost + out_cost)


def _read_resume_records(jsonl_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Parses existing run JSONL, dropping a damaged last line and reporting completed anon IDs."""
    if not jsonl_path.is_file():
        return [], set()
    text = jsonl_path.read_text(encoding="utf-8", errors="replace")
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    parsed_rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if idx == len(raw_lines) - 1:
                logger.warning("Dropping damaged last line from %s before resume", jsonl_path.name)
                continue
            logger.warning("Dropping malformed line %d from %s before resume", idx + 1, jsonl_path.name)
            continue
        if isinstance(rec, dict):
            parsed_rows.append(rec)

    completed: set[str] = {
        str(rec["anon_id"])
        for rec in parsed_rows
        if rec.get("anon_id") and not rec.get("error")
    }
    return parsed_rows, completed


def _clean_resume_file(jsonl_path: Path, *, rerun_ids: set[str]) -> set[str]:
    """Rewrites jsonl_path without damaged lines or stale error rows for completed/rerun IDs."""
    rows, completed = _read_resume_records(jsonl_path)
    if not jsonl_path.is_file():
        return completed

    # Keeps the latest valid row per anon_id. Drops earlier error rows and error rows that will rerun.
    latest_by_id: dict[str, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for rec in rows:
        anon_id = str(rec.get("anon_id") or "")
        if not anon_id:
            passthrough.append(rec)
            continue
        is_error = bool(rec.get("error"))
        if is_error and (anon_id in completed or anon_id in rerun_ids):
            continue
        prev = latest_by_id.get(anon_id)
        if prev is not None and not prev.get("error") and is_error:
            continue
        latest_by_id[anon_id] = rec

    cleaned = list(latest_by_id.values()) + passthrough
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cleaned)
    _atomic_write_text(jsonl_path, content)
    return completed


def run_arm(
    arm_name: str,
    cases_path: Path | str,
    *,
    out_dir: Path | str,
    arms_config_path: Path | str | None = None,
    arms_config: dict[str, Any] | None = None,
    input_level: str = "measurements_only",
    index_dir: Path | str | None = None,
    vector_index: VectorIndex | None = None,
    embedder: Embedder | None = None,
    client: LLMClient | None = None,
    top_k: int | None = None,
    limit: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
    use_dotenv: bool = True,
    retrieval: str | None = None,
    retrieval_config: Any | None = None,
    reranker: Any | None = None,
) -> dict[str, Any]:
    """Runs one configured experiment arm over de-identified cases and appends results to JSONL.

    retrieval is "v1" (default, single-query path) or "hybrid" (cmr.rag.retrieve.retrieve_for_case).
    Hybrid runs write to a sibling folder named <out_dir>_hybrid, so v1 results stay untouched.
    """
    if input_level not in INPUT_LEVELS:
        raise ValueError(f"Unsupported input_level {input_level!r}; expected one of {INPUT_LEVELS}")

    cfg = arms_config if arms_config is not None else load_arms_config(arms_config_path)
    arms_map = cfg.get("arms") or {}
    if arm_name not in arms_map:
        raise KeyError(f"Unknown arm {arm_name!r}; available: {sorted(arms_map)}")

    arm_cfg = arms_map[arm_name]
    defaults_cfg = cfg.get("defaults") or {}
    providers_cfg = cfg.get("providers") or {}

    use_rag = _validate_rag_flag(arm_name, arm_cfg)
    subfolder = _validate_subfolder(arm_name, arm_cfg.get("subfolder"))
    resolved_top_k = int(top_k if top_k is not None else defaults_cfg.get("top_k", 4))
    temperature = float(arm_cfg.get("temperature", defaults_cfg.get("temperature", 0.0)))
    max_tokens = int(arm_cfg.get("max_tokens", defaults_cfg.get("max_tokens", 1024)))
    model_id = str(arm_cfg["model"])
    retrieval_mode = _resolve_retrieval_mode(arm_name, retrieval, arm_cfg, defaults_cfg)
    hybrid = retrieval_mode == "hybrid" and use_rag
    retrieval_cfg = None
    if hybrid:
        from cmr.rag.retrieve import RetrievalConfig, load_reranker

        retrieval_cfg = retrieval_config if retrieval_config is not None else RetrievalConfig.from_yaml()
        retrieval_cfg = retrieval_cfg.with_changes(top_k=resolved_top_k)
        if retrieval_cfg.rerank and reranker is None:
            reranker = load_reranker(retrieval_cfg.rerank_model, retrieval_cfg.rerank_device)

    # Registers the local salt and all key values before any log or send.
    register_local_salt_for_cases(cases_path)
    if env is not None:
        if env.get("CMR_RAG_SALT"):
            register_salt_secret(env["CMR_RAG_SALT"])
    else:
        load_rag_env(use_dotenv=use_dotenv, extra_secret_keys=provider_secret_env_names(providers_cfg))

    cases = load_cases_jsonl(cases_path)
    if limit is not None:
        cases = cases[: max(0, int(limit))]

    if input_level == "with_classifier" and cases and not any(_has_classifier_output(c) for c in cases):
        raise ValueError(
            "input_level 'with_classifier' needs classifier output, but no case has it "
            "(CLASSIFIER_NOT_PROVIDED). Run make-cases with --classifier or use measurements_only."
        )

    safe_arm = validate_safe_name(arm_name, "arm name")
    dest_dir = hybrid_out_dir(out_dir) if hybrid else Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = dest_dir / f"{safe_arm}_{input_level}.jsonl"

    if resume and out_jsonl.is_file():
        _, completed = _read_resume_records(out_jsonl)
    else:
        completed = set()

    if dry_run:
        pending = [c for c in cases if str(c.get("case_id")) not in completed]
        return {
            "arm": arm_name,
            "input_level": input_level,
            "model": model_id,
            "subfolder": subfolder,
            "provider": arm_cfg.get("provider"),
            "rag": use_rag,
            **({"retrieval": "hybrid"} if hybrid else {}),
            "dry_run": True,
            "n_total": len(cases),
            "n_pending": len(pending),
            "output_path": str(out_jsonl.resolve()),
        }

    index_obj = vector_index
    if use_rag and index_obj is None:
        if index_dir is None:
            raise ValueError(f"Arm {arm_name!r} uses RAG and requires --index-dir")
        idx_path = Path(index_dir)
        manifest_file = idx_path / "index_manifest.json"
        if not manifest_file.is_file():
            raise ValueError(
                f"RAG index manifest missing at {manifest_file}; run 'cmr rag build-index' first"
            )
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        emb_model = str(manifest.get("embedding_model") or defaults_cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
        emb_rev = manifest.get("embedding_revision") or defaults_cfg.get("embedding_revision")
        resolved_embedder = embedder or resolve_embedder(emb_model, revision=emb_rev)
        index_obj = VectorIndex(idx_path, embedder=resolved_embedder)
        expected_n = manifest.get("n_passages")
        if index_obj.count() == 0:
            raise ValueError(f"RAG vector index at {index_dir} is empty; run 'cmr rag build-index' first")
        if expected_n is not None and int(expected_n) != index_obj.count():
            raise ValueError(
                f"RAG vector index count ({index_obj.count()}) does not match manifest ({expected_n})"
            )

    owns_client = client is None
    llm_client = client or build_client_for_arm(
        arm_cfg,
        providers_cfg,
        defaults_cfg,
        env=env,
        use_dotenv=use_dotenv,
    )

    if resume and out_jsonl.is_file():
        case_ids = {str(c.get("case_id", "")) for c in cases}
        completed = _clean_resume_file(out_jsonl, rerun_ids=case_ids - completed)
        mode = "a"
    else:
        mode = "w"

    n_written = 0
    n_skipped = 0
    n_errors = 0

    try:
        with out_jsonl.open(mode, encoding="utf-8") as handle:
            for case in cases:
                anon_id = str(case.get("case_id", ""))
                if resume and anon_id in completed:
                    n_skipped += 1
                    continue

                query_text: str | None = None
                trace: dict[str, Any] | None = None
                retrieved: list[RetrievedPassage] | None = None
                dropped_passage_ids: list[str] = []
                if use_rag:
                    assert index_obj is not None
                    if hybrid:
                        from cmr.rag.retrieve import retrieve_for_case

                        raw_retrieved, trace = retrieve_for_case(
                            case, index_obj, retrieval_cfg, reranker=reranker
                        )
                    else:
                        query_text = build_query_from_case(case)
                        raw_retrieved = index_obj.query(query_text, top_k=resolved_top_k)
                    salts = get_registered_salts()
                    scan_secrets = get_registered_secrets()
                    retrieved = []
                    for passage in raw_retrieved:
                        counts = scan_passage_text(passage, salts=salts, secrets=scan_secrets)
                        hit_total = sum(counts.values())
                        if hit_total > 0:
                            dropped_passage_ids.append(passage.passage_id)
                            logger.warning(
                                "Dropped retrieved passage %s for case %s: prompt scan found %d match(es)",
                                passage.passage_id,
                                anon_id,
                                hit_total,
                            )
                        else:
                            retrieved.append(passage)

                prompt = build_messages(
                    case,
                    input_level=input_level,
                    retrieved_passages=retrieved,
                )

                record: dict[str, Any] = {
                    "arm": arm_name,
                    "input_level": input_level,
                    "model": model_id,
                    "subfolder": subfolder,
                    "provider": str(arm_cfg.get("provider", "")),
                    "place": str(arm_cfg.get("place", "")),
                    "revision": arm_cfg.get("revision"),
                    "rag": use_rag,
                    "temperature": temperature,
                    "anon_id": anon_id,
                    "query": query_text,
                    "retrieved_passage_ids": [p.passage_id for p in retrieved] if retrieved is not None else [],
                    "dropped_passage_ids": dropped_passage_ids,
                    "retrieved_passages": [
                        {
                            "passage_id": p.passage_id,
                            "doc_id": p.doc_id,
                            "page": p.page,
                            "heading": p.heading,
                            "score": round(p.score, 6),
                        }
                        for p in (retrieved or [])
                    ],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }

                secrets = (*get_registered_secrets(), *get_registered_salts())
                try:
                    resp = llm_client.generate(
                        prompt,
                        model=model_id,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    parsed = parse_and_repair_json(resp.text, finish_reason=resp.finish_reason)
                    safe_raw, raw_redacted = mask_registered_secrets(resp.text, secrets, min_len=8)
                    safe_parsed, parsed_redacted = _mask_json_value(parsed.data, secrets, min_len=8)
                    safe_errors, errors_redacted = _mask_json_value(parsed.errors, secrets, min_len=8)
                    was_redacted = raw_redacted or parsed_redacted or errors_redacted
                    cost = _estimate_cost_usd(arm_cfg, resp.input_tokens, resp.output_tokens)
                    record.update(
                        {
                            "raw_response": safe_raw,
                            "parsed": safe_parsed,
                            "valid_json": parsed.valid_json,
                            "repaired": parsed.repaired,
                            "schema_valid": parsed.schema_valid,
                            "refused": parsed.refused,
                            "truncated": parsed.truncated,
                            "parse_errors": safe_errors,
                            "redacted": was_redacted,
                            "finish_reason": resp.finish_reason,
                            "latency_s": round(resp.latency_s, 6),
                            "input_tokens": resp.input_tokens,
                            "output_tokens": resp.output_tokens,
                            "total_tokens": resp.total_tokens,
                            "estimated_cost_usd": cost,
                            "error": None,
                        }
                    )
                except LLMClientError as exc:
                    n_errors += 1
                    raw_err = str(exc)
                    safe_err = redact_secrets(raw_err, secrets)
                    logger.error("Arm %s case %s failed: %s", arm_name, anon_id, safe_err)
                    record.update(
                        {
                            "raw_response": "",
                            "parsed": None,
                            "valid_json": False,
                            "repaired": False,
                            "schema_valid": False,
                            "refused": False,
                            "truncated": False,
                            "parse_errors": [],
                            "redacted": safe_err != raw_err,
                            "finish_reason": None,
                            "latency_s": None,
                            "input_tokens": None,
                            "output_tokens": None,
                            "total_tokens": None,
                            "estimated_cost_usd": None,
                            "error": safe_err,
                        }
                    )

                if hybrid:
                    # The trace holds fixed template queries only. It replaces the single query text.
                    del record["query"]
                    record["retrieval"] = "hybrid"
                    record["queries"] = (trace or {}).get("queries", [])
                    record["retrieval_trace"] = {k: v for k, v in (trace or {}).items() if k != "queries"}

                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                n_written += 1
    finally:
        if owns_client and hasattr(llm_client, "close"):
            llm_client.close()

    return {
        "arm": arm_name,
        "input_level": input_level,
        "model": model_id,
        "subfolder": subfolder,
        "provider": arm_cfg.get("provider"),
        "rag": use_rag,
        **({"retrieval": "hybrid"} if hybrid else {}),
        "dry_run": False,
        "n_written": n_written,
        "n_skipped": n_skipped,
        "n_errors": n_errors,
        "output_path": str(out_jsonl.resolve()),
    }
