"""Tests regressions of the second important review (choke point, masking, evaluator). No network."""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from cmr.paths import PROJECT_ROOT
from cmr.rag import clients as rag_clients
from cmr.rag.clients import (
    get_registered_salts,
    get_registered_secrets,
    load_rag_env,
    provider_secret_env_names,
    redact_secrets,
)
from cmr.rag.corpus import Passage
from cmr.rag.evaluate import check_number_consistency, check_rag_citations
from cmr.rag.index import RetrievedPassage
from cmr.rag.prompt import (
    DeidentifiedPrompt,
    build_messages,
    deidentify_case,
    is_valid_deidentified_prompt,
    normalize_candidate_group,
    parse_and_repair_json,
    prepare_case_input,
    scan_prompt_text,
)
from cmr.rag.run import _read_resume_records, load_cases_jsonl, make_cases, run_arm

ANON_ID = "case_0123456789ab"


def _case(case_id: str = ANON_ID, **extra: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "case_id": case_id,
        "metadata": {"height_cm": 170.0, "weight_kg": 70.0, "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "pass", "aha_status": "pass"},
        "clinical_metrics": {
            "lv_ef_pct": {"value": 28.4, "unit": "%", "status": "pass", "reason": None},
            "ed_local_p95_mm": {"value": None, "unit": "mm", "status": "unavailable", "reason": "missing"},
        },
        "aha17": [],
        "disease_candidates": {
            "decision_status": "review_required",
            "top_candidate": "DCM",
            "candidate_ranking": ["DCM", "NOR"],
            "class_scores": {"DCM": 0.8, "NOR": 0.2},
            "top_margin": 0.6,
            "review_reasons": [],
            "limitations": [],
        },
    }
    case.update(extra)
    return case


def _passage(text: str) -> RetrievedPassage:
    return RetrievedPassage(
        passage_id="doc_p001_c00",
        doc_id="doc",
        source_file="doc.txt",
        page=1,
        heading="Test",
        text=text,
        score=0.9,
    )


def _scan_total(prompt: DeidentifiedPrompt, **kwargs: Any) -> int:
    return sum(scan_prompt_text(prompt.system_prompt, prompt.user_prompt, **kwargs).values())


# --- Choke point: case id format -------------------------------------------------------------


@pytest.mark.parametrize("bad_id", ["SC-HF-I-01", "subj001", "case_patient101", "case_0123", "CASE_0123456789AB"])
def test_build_messages_rejects_any_non_deidentified_case_id(bad_id: str) -> None:
    with pytest.raises(ValueError, match="case_id"):
        build_messages(_case(bad_id), input_level="measurements_only")


def test_load_cases_jsonl_rejects_sunnybrook_style_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(_case("SC-HF-I-01")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not de-identified") as exc_info:
        load_cases_jsonl(path)
    assert "SC-HF-I-01" not in str(exc_info.value)

    path.write_text(json.dumps(_case()) + "\n", encoding="utf-8")
    assert load_cases_jsonl(path)[0]["case_id"] == ANON_ID


def test_sunnybrook_id_inside_string_is_rejected() -> None:
    case = _case()
    case["clinical_metrics"]["lv_ef_pct"]["reason"] = "copied from SC-HF-I-01"
    with pytest.raises(ValueError, match="Raw patient identifier"):
        build_messages(case, input_level="measurements_only")


# --- Choke point: sealed prompt ---------------------------------------------------------------


def test_deidentified_prompt_cannot_be_forged_or_modified() -> None:
    prompt = build_messages(_case(), input_level="measurements_only")
    assert is_valid_deidentified_prompt(prompt)

    with pytest.raises(ValueError, match="build_messages"):
        dataclasses.replace(prompt, user_prompt=prompt.user_prompt + "\npatient101 leaked")
    with pytest.raises(ValueError):
        dataclasses.replace(prompt, anon_id="SC-HF-I-01")
    with pytest.raises(ValueError, match="build_messages"):
        DeidentifiedPrompt(
            system_prompt="sys",
            user_prompt="user",
            anon_id=ANON_ID,
            input_level="measurements_only",
            is_rag=False,
            _seal="0" * 64,
        )

    # A direct change on the frozen object breaks the seal check at send time.
    tampered = build_messages(_case(), input_level="measurements_only")
    object.__setattr__(tampered, "user_prompt", "changed text")
    assert not is_valid_deidentified_prompt(tampered)


def test_clients_reject_tampered_prompt() -> None:
    httpx = pytest.importorskip("httpx")
    sent: list[str] = []

    def handler(request: Any) -> Any:
        sent.append(str(request.url))
        return httpx.Response(200, json={})

    tampered = build_messages(_case(), input_level="measurements_only")
    object.__setattr__(tampered, "user_prompt", "raw text")
    with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        client = rag_clients.OpenAICompatClient(base_url="http://127.0.0.1:9999/v1", max_retries=0, http_client=hc)
        with pytest.raises(ValueError, match="DeidentifiedPrompt"):
            client.generate(tampered, model="m")
    assert sent == []


# --- Choke point: pre-send scan ---------------------------------------------------------------


@pytest.mark.parametrize(
    "leak",
    [
        "Group: ARV",
        "Group: ARVC",
        "{'Group': 'DCM'}",
        "{'group': 'MINF'}",
        "NbFrame: 30",
        "img_frame01.nii.gz",
        "scan.dcm",
        "volume.nii",
        "see id_map.json",
        "see labels.json",
        "/home/someone/data/x",
        "/home/someone/x",
        "data/ACDC/testing",
        "SC-HF-I-01",
        "SC-N-02",
    ],
)
def test_presend_scan_catches_labels_files_paths_and_ids(leak: str) -> None:
    prompt = build_messages(_case(), input_level="measurements_only", retrieved_passages=[_passage(leak)])
    assert _scan_total(prompt) > 0


@pytest.mark.parametrize("date_text", ["2024-03-15", "2024/03/15", "15.03.2024", "03/15/2024", "20240315"])
def test_presend_scan_catches_dates_in_case_data(date_text: str) -> None:
    case = _case()
    case["clinical_metrics"]["lv_ef_pct"]["reason"] = f"scan {date_text}"
    prompt = build_messages(case, input_level="measurements_only")
    counts = scan_prompt_text(prompt.system_prompt, prompt.user_prompt)
    assert counts["date"] > 0


def test_presend_scan_ignores_dates_in_guideline_passages_and_clean_prompt() -> None:
    clean = build_messages(_case(), input_level="with_classifier")
    assert _scan_total(clean) == 0
    rag = build_messages(_case(), input_level="measurements_only", retrieved_passages=[_passage("Published 2023-08-25.")])
    assert scan_prompt_text(rag.system_prompt, rag.user_prompt)["date"] == 0


def test_presend_scan_catches_registered_api_key_and_blocks_send() -> None:
    httpx = pytest.importorskip("httpx")
    api_key = "AIzaSy-REGISTERED-KEY-445566"
    sent: list[str] = []

    def handler(request: Any) -> Any:
        sent.append(str(request.url))
        return httpx.Response(200, json={})

    prompt = build_messages(
        _case(), input_level="measurements_only", retrieved_passages=[_passage(f"token {api_key} here")]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        client = rag_clients.GeminiClient(api_key=api_key, base_url="https://fake.local/v1beta", max_retries=0, http_client=hc)
        with pytest.raises(ValueError, match="forbidden match") as exc_info:
            client.generate(prompt, model="gemma-4-26b-a4b-it")
    assert api_key not in str(exc_info.value)
    assert sent == []


# --- prepare_case_input whitelist and case-insensitive replacement ---------------------------


def test_prepare_case_input_whitelists_qc_and_metrics() -> None:
    case = _case(
        qc={"measurement_status": "pass", "aha_status": "warn", "notes": "free text", "source_path": "x"},
    )
    case["clinical_metrics"]["odd_metric"] = "free text value"
    case["clinical_metrics"]["bare_number"] = 12.345
    case["clinical_metrics"]["nested"] = {"value": 1.0, "unit": "%", "extra": {"path": "x"}}
    payload = prepare_case_input(case, input_level="measurements_only")
    assert payload["qc"] == {"measurement_status": "pass", "aha_status": "warn"}
    assert payload["clinical_metrics"]["odd_metric"]["value"] is None
    assert payload["clinical_metrics"]["bare_number"]["value"] == 12.35
    assert set(payload["clinical_metrics"]["nested"]) == {"value", "unit", "status", "reason"}


def test_deidentify_replaces_raw_id_in_any_case() -> None:
    raw = _case("patient101")
    raw["clinical_metrics"]["lv_ef_pct"]["reason"] = "PATIENT101 and Patient101 notes"
    anon_id, clean = deidentify_case(raw, salt="salt-value-123")
    text = json.dumps(clean).lower()
    assert "patient101" not in text
    assert anon_id in clean["clinical_metrics"]["lv_ef_pct"]["reason"]


# --- Salt file, custom key env, log masking ---------------------------------------------------


def test_run_arm_registers_local_salt_file_from_make_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CMR_RAG_SALT", raising=False)
    src = tmp_path / "raw" / "patient101"
    src.mkdir(parents=True)
    (src / "case.json").write_text(json.dumps(_case("patient101")), encoding="utf-8")
    out = tmp_path / "cases"
    make_cases(out_dir=out, cases_dir=tmp_path / "raw", use_dotenv=False)
    salt = (out / "rag_salt.key").read_text(encoding="utf-8").strip()

    # Simulates a new process. Nothing is registered.
    rag_clients._REGISTERED_SALTS.clear()
    rag_clients._REDACT_FILTER._secrets.clear()
    cfg = {
        "defaults": {},
        "providers": {"gemini": {"api_key_env": "MY_CUSTOM_GEMINI_KEY"}},
        "arms": {"A": {"provider": "gemini", "model": "gemma-4-26b-a4b-it", "rag": False}},
    }
    monkeypatch.setenv("MY_CUSTOM_GEMINI_KEY", "custom-key-value-778899")
    run_arm("A", out / "cases.jsonl", out_dir=tmp_path / "runs", arms_config=cfg, dry_run=True, use_dotenv=False)
    assert salt in get_registered_salts()
    assert "custom-key-value-778899" in get_registered_secrets()
    assert salt not in redact_secrets(f"salt={salt}")

    prompt = build_messages(
        load_cases_jsonl(out / "cases.jsonl")[0],
        input_level="measurements_only",
        retrieved_passages=[_passage(f"leak {salt}")],
    )
    counts = scan_prompt_text(prompt.system_prompt, prompt.user_prompt, salts=get_registered_salts())
    assert counts["salt_value"] == 1


def test_custom_api_key_env_is_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    providers = {"gemini": {"api_key_env": "ALT_GEMINI_KEY"}, "omlx": {"api_key_env": "bad name;"}}
    assert provider_secret_env_names(providers) == ("ALT_GEMINI_KEY",)
    monkeypatch.setenv("ALT_GEMINI_KEY", "alt-gemini-secret-0001")
    values = load_rag_env(use_dotenv=False, extra_secret_keys=provider_secret_env_names(providers))
    assert values["ALT_GEMINI_KEY"] == "alt-gemini-secret-0001"
    assert "alt-gemini-secret-0001" not in redact_secrets("key alt-gemini-secret-0001")


def test_make_cases_rejects_short_custom_salt(tmp_path: Path) -> None:
    src = tmp_path / "raw" / "patient101"
    src.mkdir(parents=True)
    (src / "case.json").write_text(json.dumps(_case("patient101")), encoding="utf-8")
    with pytest.raises(ValueError, match="at least 8"):
        make_cases(out_dir=tmp_path / "out", cases_dir=tmp_path / "raw", salt="short", use_dotenv=False)


@pytest.mark.parametrize("param", ["apikey", "api-key", "api_key", "key", "token", "access_token"])
def test_redact_masks_query_parameters(param: str) -> None:
    text = f"GET https://host/v1/models?{param}=UNREGISTERED-VALUE-123&x=1"
    masked = redact_secrets(text)
    assert "UNREGISTERED-VALUE-123" not in masked
    assert "x=1" in masked


def test_log_filter_masks_final_message_and_keeps_numeric_format(caplog: pytest.LogCaptureFixture) -> None:
    np = pytest.importorskip("numpy")
    rag_logger = logging.getLogger("cmr.rag")
    with caplog.at_level(logging.INFO, logger="cmr.rag"):
        # The header name is in msg and the value is in args.
        rag_logger.error("Header x-goog-api-key: %s", "UNREGISTERED-SPLIT-SECRET-1")
        rag_logger.error("URL %s?%s", "https://host/v1", "token=SPLIT-TOKEN-VALUE-2")
        rag_logger.info("latency %.2f s for %d calls", np.float64(1.2345), np.int64(3))
    text = caplog.text
    assert "UNREGISTERED-SPLIT-SECRET-1" not in text
    assert "SPLIT-TOKEN-VALUE-2" not in text
    assert "latency 1.23 s for 3 calls" in text


def test_request_json_masks_every_httpx_error_class() -> None:
    httpx = pytest.importorskip("httpx")
    secret = "sk-local-error-class-secret-01"

    def make_handler(exc: Exception) -> Any:
        def handler(request: Any) -> Any:
            raise exc

        return handler

    errors = [
        httpx.CookieConflict(f"cookie conflict {secret}"),
        httpx.StreamConsumed(),
        httpx.ResponseNotRead(),
        RuntimeError(f"unexpected {secret}"),
    ]
    for exc in errors:
        with httpx.Client(transport=httpx.MockTransport(make_handler(exc))) as hc:
            client = rag_clients.OpenAICompatClient(
                base_url="http://127.0.0.1:9999/v1", api_key=secret, max_retries=0, http_client=hc
            )
            with pytest.raises(rag_clients.LLMClientError) as exc_info:
                client.list_models()
        assert secret not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


# --- make_cases from --acdc-dir leaves no raw files -------------------------------------------


def test_make_cases_from_acdc_dir_leaves_no_raw_case_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cmr.pipeline as pipeline_mod
    import cmr.rag.run as run_mod

    acdc = tmp_path / "ACDC"
    pdir = acdc / "testing" / "patient101"
    pdir.mkdir(parents=True)
    used_dirs: list[Path] = []

    def fake_predict_case(case_ref: Any, *, out_dir: Any, **_: Any) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = _case("patient101")
        (out / "case.json").write_text(json.dumps(payload), encoding="utf-8")
        used_dirs.append(out)
        return payload

    monkeypatch.setattr(run_mod, "discover_patients", lambda *_a, **_k: {"testing": [pdir]})
    monkeypatch.setattr(run_mod, "read_patient_group", lambda _p: "DCM")
    monkeypatch.setattr(pipeline_mod, "predict_case", fake_predict_case)

    out_dir = tmp_path / "cases_out"
    res = make_cases(
        out_dir=out_dir, acdc_dir=acdc, checkpoint_path="fake.pt", device="cpu", salt="test-salt-123456", use_dotenv=False
    )
    assert res["n_cases"] == 1
    assert used_dirs and not used_dirs[0].exists()
    assert not used_dirs[0].is_relative_to(out_dir)
    assert not (out_dir / "predicted").exists()
    files = sorted(p.name for p in out_dir.rglob("*") if p.is_file())
    assert files == ["cases.jsonl", "id_map.json", "labels.json"]
    assert "patient101" not in (out_dir / "cases.jsonl").read_text(encoding="utf-8")


def test_rsyncignore_excludes_local_secret_and_mapping_files() -> None:
    lines = set((PROJECT_ROOT / ".rsyncignore").read_text(encoding="utf-8").splitlines())
    for pattern in ("*.key", "*id_map*.json", "*labels*.json", "*.jsonl"):
        assert pattern in lines


# --- Gemini thought parts and token counts -----------------------------------------------------


def test_gemini_skips_thought_parts_and_counts_thought_tokens() -> None:
    httpx = pytest.importorskip("httpx")
    answer = {"candidates": [{"name": "DCM", "rationale": "r", "case_evidence": [], "citations": []}],
              "suggested_followups": [], "caveats": []}

    def handler(request: Any) -> Any:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Thinking about {lv_ef} and } braces"},
                                {"text": json.dumps(answer)},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 30,
                    "thoughtsTokenCount": 200,
                    "totalTokenCount": 330,
                },
            },
        )

    prompt = build_messages(_case(), input_level="measurements_only")
    with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        client = rag_clients.GeminiClient(api_key="AIzaSy-THOUGHT-TEST-01", base_url="https://fake.local/v1beta",
                                          max_retries=0, min_interval_s=0.0, http_client=hc)
        resp = client.generate(prompt, model="gemini-4-carbon")
    assert "Thinking" not in resp.text
    assert json.loads(resp.text) == answer
    assert resp.output_tokens == 230
    assert parse_and_repair_json(resp.text).schema_valid


def test_parse_skips_stray_braces_before_report_object() -> None:
    raw = 'Reasoning with {braces} first. ' + json.dumps(
        {"candidates": [{"name": "NOR", "rationale": "r", "case_evidence": [], "citations": []}],
         "suggested_followups": [], "caveats": []}
    )
    parsed = parse_and_repair_json(raw)
    assert parsed.valid_json and parsed.schema_valid


def test_token_cap_is_shared_except_for_thinking_ablation_arms() -> None:
    """Checks that main arms share one 4096 cap and no thinking. Only ablation arms with thinking on get a larger cap."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "rag_arms.yaml").read_text(encoding="utf-8"))
    assert cfg["defaults"]["max_tokens"] == 4096
    assert cfg["defaults"]["omlx_enable_thinking"] is False
    for name, arm in cfg["arms"].items():
        if arm.get("enable_thinking"):
            assert name.endswith("-think") and arm["provider"] == "omlx" and arm["max_tokens"] >= 4096, name
        else:
            assert arm.get("max_tokens", 4096) == 4096, name


# --- Evaluator ----------------------------------------------------------------------------------


@pytest.mark.parametrize("evidence", ["ed_local_p95_mm=0.0 mm", "ed_local_p95_mm=28.4 mm", "ed_local_p95_mm: 70"])
def test_missing_metric_never_matches_other_case_numbers(evidence: str) -> None:
    report = {"candidates": [{"name": "DCM", "rationale": "", "case_evidence": [evidence], "citations": []}]}
    res = check_number_consistency(report, _case())
    assert res["case_evidence_total"] == 1
    assert res["case_evidence_unsupported"] == 1


def test_multi_id_citation_with_fake_quote_is_invalid() -> None:
    p1 = Passage(passage_id="doc_p001_c00", doc_id="doc", source_file="doc.pdf", page=1, heading="h",
                 chunk_index=0, token_count=10, text="Left ventricular ejection fraction below forty percent.")
    p2 = Passage(passage_id="doc_p002_c00", doc_id="doc", source_file="doc.pdf", page=2, heading="h",
                 chunk_index=0, token_count=10, text="Right ventricular dilation supports the RV group.")
    lookup = {p1.passage_id: p1, p2.passage_id: p2}
    ids = [p1.passage_id, p2.passage_id]

    fake = {"candidates": [{"name": "DCM", "rationale": "", "case_evidence": [],
                            "citations": ['doc_p001_c00, doc_p002_c00: "completely invented guideline quote"']}]}
    res = check_rag_citations(fake, retrieved_passage_ids=ids, passage_lookup=lookup)
    assert res["valid_citations"] == 0
    assert res["total_citations"] == 2

    real = {"candidates": [{"name": "DCM", "rationale": "", "case_evidence": [],
                            "citations": ['doc_p001_c00, doc_p002_c00: "ejection fraction below forty percent"']}]}
    res_real = check_rag_citations(real, retrieved_passage_ids=ids, passage_lookup=lookup)
    assert res_real["valid_citations"] == 2
    assert res_real["total_citations"] == 2


def test_normalize_candidate_group_falls_back_to_full_label() -> None:
    assert normalize_candidate_group("Normal LV ejection fraction") == "NOR"
    assert normalize_candidate_group("Normal LV systolic function and volumes") == "NOR"
    assert normalize_candidate_group("DCM (normal RV)") == "DCM"
    assert normalize_candidate_group("HCM with normal EF") == "HCM"


def test_read_resume_records_tolerates_cut_utf8(tmp_path: Path) -> None:
    path = tmp_path / "A_measurements_only.jsonl"
    good = json.dumps({"anon_id": ANON_ID, "error": None}, ensure_ascii=False) + "\n"
    path.write_bytes(good.encode("utf-8") + '{"anon_id": "case_x", "note": "é'.encode("utf-8")[:-1])
    rows, completed = _read_resume_records(path)
    assert completed == {ANON_ID}
    assert len(rows) == 1


def test_with_classifier_level_fails_without_classifier_output(tmp_path: Path) -> None:
    case = _case()
    case["disease_candidates"] = {"class_scores": {}, "review_reasons": ["CLASSIFIER_NOT_PROVIDED"]}
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    cfg = {"defaults": {}, "providers": {}, "arms": {"A": {"provider": "gemini", "model": "m", "rag": False}}}
    with pytest.raises(ValueError, match="classifier output"):
        run_arm("A", path, out_dir=tmp_path / "runs", arms_config=cfg, input_level="with_classifier",
                dry_run=True, use_dotenv=False)
    res = run_arm("A", path, out_dir=tmp_path / "runs", arms_config=cfg, input_level="measurements_only",
                  dry_run=True, use_dotenv=False)
    assert res["n_total"] == 1
