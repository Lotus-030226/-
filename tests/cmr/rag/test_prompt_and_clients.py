"""Tests de-identification, prompt safety, JSON repair, mapping, client retries and secret redaction."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from cmr.rag.clients import (
    GeminiClient,
    LLMClientError,
    OpenAICompatClient,
    SecretRedactingFilter,
    load_rag_env,
    redact_secrets,
    register_log_secret,
    register_salt_secret,
)
from cmr.rag.index import RetrievedPassage
from cmr.rag.prompt import (
    DeidentifiedPrompt,
    build_messages,
    deidentify_case,
    normalize_candidate_group,
    parse_and_repair_json,
    prepare_case_input,
)


def _sample_case(raw_id: str = "patient101") -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "case_id": raw_id,
        "Group": "DCM",
        "dataset_label_FOR_EVALUATION": "DCM",
        "pathology": "DCM",
        "disease": "dilated_cardiomyopathy",
        "target": 2,
        "class": "DCM",
        "metadata": {"height_cm": 175.0, "weight_kg": 76.0, "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "warn", "aha_status": "pass"},
        "clinical_metrics": {
            "lv_ef_pct": {"value": 28.4, "unit": "%", "status": "warn", "reason": "incomplete_coverage"},
            "lv_edvi_ml_m2": {"value": 135.2, "unit": "mL/m2", "status": "warn", "reason": "incomplete_coverage"},
            "ed_local_p95_mm": {"value": None, "unit": "mm", "status": "unavailable", "reason": "missing_frozen_physical_weights"},
        },
        "aha17": [
            {
                "case_id": raw_id,
                "segment_id": 1,
                "segment_name": "basal_anterior",
                "level": "basal",
                "status": "pass",
                "thickness_ED_median_mm": 7.1,
                "thickness_ES_median_mm": 8.4,
                "wall_thickening_pct": 18.3,
            },
            {
                "case_id": raw_id,
                "segment_id": 17,
                "segment_name": "apical_cap",
                "level": "apical_cap",
                "status": "unavailable",
                "reason": "true_apical_cap_not_verifiable_from_acdc_sax",
                "thickness_ED_median_mm": None,
                "thickness_ES_median_mm": None,
                "wall_thickening_pct": None,
            },
        ],
        "disease_candidates": {
            "case_id": raw_id,
            "decision_status": "review_required",
            "top_candidate": "DCM",
            "candidate_ranking": ["DCM", "MINF", "RV", "NOR", "HCM"],
            "class_scores": {"NOR": 0.02, "MINF": 0.14, "DCM": 0.78, "HCM": 0.01, "RV": 0.05},
            "top_margin": 0.64,
            "review_reasons": ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"],
            "limitations": ["Research classification candidate, not a clinical diagnosis."],
        },
    }


def test_deidentify_strips_wider_labels_and_has_no_case_prefix_shortcut() -> None:
    """Checks that de-identification always hashes case_id (even with a case_ prefix) and strips all forbidden keys."""
    raw = _sample_case("patient101")
    anon_id, clean = deidentify_case(raw, salt="test-salt-1")
    assert anon_id.startswith("case_")
    serialized = json.dumps(clean)
    assert "patient101" not in serialized
    for key in ('"Group"', '"pathology"', '"disease"', '"target"', '"class"', "dataset_label"):
        assert key not in serialized

    # With an empty salt, the case_ prefix gives no shortcut.
    tricky = _sample_case("case_patient101_DCM")
    anon2, clean2 = deidentify_case(tricky, salt="")
    assert anon2 != "case_patient101_DCM"
    assert "patient101" not in json.dumps(clean2)

    level1 = prepare_case_input(clean, input_level="measurements_only")
    assert "classifier_candidates" not in level1
    assert level1["clinical_metrics"]["ed_local_p95_mm"]["value"] is None
    seg17 = [r for r in level1["aha17"] if r["segment_id"] == 17][0]
    assert seg17["status"] == "unavailable"
    assert seg17["thickness_ED_median_mm"] is None

    level2 = prepare_case_input(clean, input_level="with_classifier")
    assert "classifier_candidates" in level2
    assert level2["classifier_candidates"]["class_scores"]["DCM"] == 0.78


def test_build_messages_rejects_raw_patient_id_and_forbidden_labels() -> None:
    """Checks that build_messages refuses any case with a raw patient ID or forbidden label key."""
    raw = _sample_case("patient101")
    with pytest.raises(ValueError, match="Forbidden label key|Raw patient"):
        build_messages(raw, input_level="measurements_only")

    _, clean = deidentify_case(raw, salt="salt")
    for bad_key in ("pathology", "disease", "target", "diagnosis", "group", "class"):
        tainted = dict(clean)
        tainted[bad_key] = "HCM"
        with pytest.raises(ValueError, match="Forbidden label key"):
            build_messages(tainted, input_level="measurements_only")

    tainted_id = dict(clean)
    tainted_id["case_id"] = "patient042"
    with pytest.raises(ValueError, match="Raw patient ID"):
        build_messages(tainted_id, input_level="measurements_only")

    # The check must catch patient101 planted inside qc notes.
    tainted_qc = json.loads(json.dumps(clean))
    tainted_qc["qc"]["notes"] = "Reviewed cine stack for patient101"
    with pytest.raises(ValueError, match="Raw patient identifier"):
        build_messages(tainted_qc, input_level="measurements_only")

    tainted_qc_space = json.loads(json.dumps(clean))
    tainted_qc_space["qc"]["notes"] = "Reviewed cine stack for patient 101"
    with pytest.raises(ValueError, match="Raw patient identifier"):
        build_messages(tainted_qc_space, input_level="measurements_only")

    # Direct instantiation of DeidentifiedPrompt outside build_messages must fail.
    with pytest.raises(ValueError, match="build_messages"):
        DeidentifiedPrompt(
            system_prompt="sys",
            user_prompt="user",
            anon_id="case_000000000000",
            input_level="measurements_only",
            is_rag=False,
            _seal=object(),
        )


def test_prompt_separates_rag_and_non_rag_guideline_language() -> None:
    """Checks that the shared prompt does not mention provided guideline passages. Only the RAG addendum and block do."""
    _, clean = deidentify_case(_sample_case(), salt="salt")
    passages = [
        RetrievedPassage(
            passage_id="esc_cm_2023_p012_c00",
            doc_id="esc_cm_2023",
            source_file="esc_cm_2023.pdf",
            page=12,
            heading="Dilated Cardiomyopathy",
            text="LV dilation and LV EF below 40% support dilated cardiomyopathy.",
            score=0.91,
        )
    ]

    sys_no_rag, user_no_rag = build_messages(clean, input_level="measurements_only", retrieved_passages=None)
    assert "research candidates only" in sys_no_rag.lower()
    assert "never a clinical diagnosis" in sys_no_rag.lower()
    assert "provided guideline passages" not in sys_no_rag.lower()
    assert "concrete clinical guideline statements" in sys_no_rag.lower()
    assert "RETRIEVED GUIDELINE PASSAGES" not in user_no_rag
    assert "esc_cm_2023_p012_c00" not in user_no_rag
    assert "esc_cm_2023_p012_c00" not in sys_no_rag

    sys_rag, user_rag = build_messages(clean, input_level="measurements_only", retrieved_passages=passages)
    assert "RETRIEVAL RULE" in sys_rag
    assert "provided guideline passages" in sys_rag.lower()
    assert "RETRIEVED GUIDELINE PASSAGES" in user_rag
    assert "[esc_cm_2023_p012_c00]" in user_rag


def test_json_repair_handles_think_blocks_curly_quotes_and_truncation() -> None:
    """Checks that the parser strips <think>, keeps valid JSON with curly quotes and separates truncation from refusal."""
    valid_with_think_and_curly = (
        "<think>Checking LV EF 28.4% and dilated LV.</think>\n```json\n"
        '{"candidates": [{"name": "DCM", '
        '"rationale": "Guideline states \u201cLV EF < 40%\u201d for dilated LV.", '
        '"case_evidence": ["lv_ef_pct=28.4%"], "citations": ["esc_cm_2023_p012_c00"]}], '
        '"suggested_followups": ["LGE CMR"], "caveats": ["Not a diagnosis."]}\n```'
    )
    parsed = parse_and_repair_json(valid_with_think_and_curly)
    assert parsed.valid_json and parsed.schema_valid and not parsed.refused and not parsed.truncated
    assert "\u201cLV EF < 40%\u201d" in parsed.data["candidates"][0]["rationale"]

    messy_raw = (
        'Here is the JSON:\n```json\n'
        '{"candidates": [{"name": "Dilated cardiomyopathy", "rationale": "LV EF is 28.4%.", '
        '"case_evidence": ["lv_ef_pct=28.4%"], "citations": ["esc_cm_2023_p012_c00"],},], '
        '"suggested_followups": ["LGE CMR",], "caveats": ["Not a diagnosis.",],}\n```'
    )
    repaired = parse_and_repair_json(messy_raw)
    assert repaired.valid_json and repaired.repaired and repaired.schema_valid and not repaired.refused

    # Truncation by max tokens is not a refusal.
    trunc_raw = '<think>Long reasoning that never finished before max tokens'
    trunc = parse_and_repair_json(trunc_raw, finish_reason="MAX_TOKENS")
    assert not trunc.valid_json and trunc.truncated and not trunc.refused

    trunc_mid_json = '{"candidates": [{"name": "DCM", "rationale": "Cut off'
    trunc2 = parse_and_repair_json(trunc_mid_json, finish_reason="length")
    assert not trunc2.valid_json and trunc2.truncated and not trunc2.refused

    # A genuine refusal is flagged as refused, not truncated.
    refusal_raw = "I'm sorry, I cannot provide a medical diagnosis. Please consult a cardiologist."
    ref = parse_and_repair_json(refusal_raw, finish_reason="STOP")
    assert not ref.valid_json and ref.refused and not ref.truncated


def test_normalize_candidate_group_uses_head_diagnosis_and_ignores_modifiers() -> None:
    """Groups mapping reads the head diagnosis by position and ignores normal/without modifiers."""
    assert normalize_candidate_group("DCM (normal RV)") == "DCM"
    assert normalize_candidate_group("Dilated cardiomyopathy (normal RV)") == "DCM"
    assert normalize_candidate_group("HCM with normal EF") == "HCM"
    assert normalize_candidate_group("Hypertrophic cardiomyopathy without RV involvement") == "HCM"
    assert normalize_candidate_group("Normal LV with abnormal RV") == "RV"
    assert normalize_candidate_group("Previous myocardial infarction (no HCM)") == "MINF"
    assert normalize_candidate_group("Non-ischemic dilated cardiomyopathy") == "DCM"
    assert normalize_candidate_group("Normal biventricular volumes") == "NOR"


def test_secret_masking_covers_exceptions_exc_info_headers_urls_and_salt(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that SecretRedactingFilter masks non-string Exception args, exc_info tracebacks, headers, URLs and the salt."""
    salt_secret = "super-secret-salt-value-9999"
    api_secret = "AIzaSy-EXC-SECRET-112233"
    monkeypatch.setenv("CMR_RAG_SALT", salt_secret)
    load_rag_env(use_dotenv=False)
    register_log_secret(api_secret)

    # Verifies that the httpx and httpcore loggers are filtered and set to WARNING.
    for noisy in ("httpx", "httpcore"):
        lgr = logging.getLogger(noisy)
        assert lgr.level >= logging.WARNING
        assert any(isinstance(f, SecretRedactingFilter) for f in lgr.filters)

    # Verifies the patterns for x-api-key, Authorization, URL userinfo, key= query and the registered salt.
    sample = (
        f"x-api-key: {api_secret} Authorization: Basic dXNlcjpwYXNz "
        f"https://alice:hunter2@api.example.com/v1?key=AIzaQuery1234 salt={salt_secret}"
    )
    masked = redact_secrets(sample)
    for leaked in (api_secret, "dXNlcjpwYXNz", "alice:hunter2", "AIzaQuery1234", salt_secret):
        assert leaked not in masked

    rag_logger = logging.getLogger("cmr.rag")
    with caplog.at_level(logging.ERROR, logger="cmr.rag"):
        err = RuntimeError(f"Failed request with {api_secret} and https://u:p@host?key=SECRETKEY99")
        rag_logger.error("Request error: %s", err)
        try:
            raise ValueError(f"Traceback secret {salt_secret} and x-api-key: {api_secret}")
        except ValueError:
            rag_logger.error("Unhandled failure", exc_info=True)

    full_log = caplog.text
    for leaked in (api_secret, salt_secret, "u:p@", "SECRETKEY99"):
        assert leaked not in full_log
    assert "[REDACTED]" in full_log


def test_client_retries_rate_limits_invalid_url_and_model_validation(caplog: pytest.LogCaptureFixture) -> None:
    """Checks that clients retry 429 and 503, catch InvalidURL and HTTPError, validate Gemini model names and redact secrets."""
    httpx = pytest.importorskip("httpx")

    secret_gemini = "AIzaSy-TEST-SECRET-TOKEN-987654"
    secret_omlx = "sk-local-omlx-secret-123456"

    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    attempts = {"gemini": 0}
    seen_headers: list[dict[str, str]] = []
    seen_urls: list[str] = []

    def gemini_handler(request: Any) -> Any:
        attempts["gemini"] += 1
        seen_headers.append(dict(request.headers))
        seen_urls.append(str(request.url))
        if attempts["gemini"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
                text=f"Rate limit exceeded for key {secret_gemini}",
            )
        if attempts["gemini"] == 2:
            return httpx.Response(503, text="Backend temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30, "totalTokenCount": 150},
            },
        )

    _, clean_case = deidentify_case(_sample_case("patient101"), salt="client-test-salt")
    safe_prompt = build_messages(clean_case, input_level="measurements_only")
    assert isinstance(safe_prompt, DeidentifiedPrompt)

    with caplog.at_level(logging.DEBUG, logger="cmr.rag"):
        with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as hc:
            gclient = GeminiClient(
                api_key=secret_gemini,
                base_url="https://fake.gemini.local/v1beta",
                max_retries=3,
                backoff_base_s=0.5,
                min_interval_s=1.5,
                clock=fake_clock,
                sleeper=fake_sleep,
                http_client=hc,
            )
            r1 = gclient.generate(safe_prompt, model="gemma-4-26b-a4b-it")
            r2 = gclient.generate(safe_prompt, model="models/gemma-4-26b-a4b-it")

            # The client must reject invalid Gemini model names before it sends a request.
            for bad_model in ("../secret", "model?key=abc", "foo/bar", "models/foo/bar", ""):
                with pytest.raises(ValueError, match="Invalid Gemini model name"):
                    gclient.generate(safe_prompt, model=bad_model)

    assert attempts["gemini"] == 4
    assert r1.total_tokens == 150
    assert r2.status_code == 200
    assert all(secret_gemini not in url for url in seen_urls)
    assert all(h.get("x-goog-api-key") == secret_gemini for h in seen_headers)
    assert 2.0 in sleeps
    assert any(s >= 1.5 for s in sleeps)
    for rec in caplog.records:
        assert secret_gemini not in rec.getMessage()

    # _request_json converts InvalidURL and generic HTTPError to a masked LLMClientError.
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))) as hc:
        bad_url_client = OpenAICompatClient(
            base_url=f"http://example.com:badport/v1?key={secret_omlx}",
            api_key=secret_omlx,
            max_retries=0,
            http_client=hc,
        )
        with pytest.raises(LLMClientError) as url_exc:
            bad_url_client.list_models()
    assert secret_omlx not in str(url_exc.value)

    def raise_http_error(request: Any) -> Any:
        raise httpx.HTTPError(f"Protocol error for https://u:p@host/v1?key={secret_omlx}")

    with httpx.Client(transport=httpx.MockTransport(raise_http_error)) as hc:
        err_client = OpenAICompatClient(
            base_url="http://127.0.0.1:9999/v1",
            api_key=secret_omlx,
            max_retries=0,
            http_client=hc,
        )
        with pytest.raises(LLMClientError) as http_exc:
            err_client.list_models()
    assert secret_omlx not in str(http_exc.value)
    assert "u:p@" not in str(http_exc.value)

    # A non-retryable 401 error redacts echoed secrets and auth headers.
    def omlx_fail_handler(request: Any) -> Any:
        return httpx.Response(
            401,
            text=f"Unauthorized Authorization: Bearer {secret_omlx} rejected",
        )

    with httpx.Client(transport=httpx.MockTransport(omlx_fail_handler)) as hc:
        oclient = OpenAICompatClient(
            base_url="http://127.0.0.1:9999/v1",
            api_key=secret_omlx,
            max_retries=0,
            http_client=hc,
        )
        with pytest.raises(LLMClientError) as exc_info:
            oclient.generate(safe_prompt, model="local-model")
    assert secret_omlx not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret_omlx not in redact_secrets(f"Bearer {secret_omlx}", (secret_omlx,))


def test_clients_enforce_deidentified_prompt_and_presend_scan(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that the Gemini and local oMLX clients reject non-DeidentifiedPrompt inputs and abort on leaked patterns."""
    httpx = pytest.importorskip("httpx")

    sent_requests: list[str] = []

    def fail_if_called(request: Any) -> Any:
        sent_requests.append(str(request.url))
        return httpx.Response(200, json={})

    raw_case_path = tmp_path / "case.json"
    raw_case_dict = _sample_case("patient101")
    raw_case_path.write_text(json.dumps(raw_case_dict), encoding="utf-8")

    salt_val = "choke-point-secret-salt-7788"
    monkeypatch.setenv("CMR_RAG_SALT", salt_val)
    register_salt_secret(salt_val)
    _, clean = deidentify_case(raw_case_dict, salt=salt_val)

    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as hc:
        clients = [
            (
                GeminiClient(
                    api_key="AIzaSy-CHOKE-TEST-0001",
                    base_url="https://fake.gemini.local/v1beta",
                    max_retries=0,
                    http_client=hc,
                ),
                "gemma-4-26b-a4b-it",
            ),
            (
                OpenAICompatClient(
                    base_url="http://127.0.0.1:9999/v1",
                    api_key="sk-local-choke-0001",
                    max_retries=0,
                    http_client=hc,
                ),
                "local-omlx-model",
            ),
        ]

        # Both clients reject a raw string, a raw dict and a raw case.json path.
        for client, model_name in clients:
            for bad_input in ("raw prompt text", raw_case_dict, raw_case_path, str(raw_case_path)):
                with pytest.raises(ValueError, match="DeidentifiedPrompt"):
                    client.generate(bad_input, model=model_name)  # type: ignore[arg-type]

        # The pre-send scan catches every forbidden pattern in the final prompt text on both clients.
        # It logs only the count, never the prompt text or the matched secret.
        leak_samples = [
            "Reference note mentions patient101 directly.",
            "Reference note mentions patient 202 with space.",
            'Leaked field "Group": "DCM" in context.',
            "Leaked field Group: HCM in context.",
            "Leaked Info.cfg metadata line.",
            "Leaked dataset_label_for_evaluation entry.",
            f"Leaked salt token {salt_val} inside passage.",
        ]
        for leaked_text in leak_samples:
            tainted_passage = RetrievedPassage(
                passage_id="doc_p001_c00",
                doc_id="doc",
                source_file="doc.txt",
                page=1,
                heading="Test",
                text=leaked_text,
                score=0.9,
            )
            prompt_with_leak = build_messages(
                clean,
                input_level="measurements_only",
                retrieved_passages=[tainted_passage],
            )
            for client, model_name in clients:
                caplog.clear()
                with caplog.at_level(logging.INFO, logger="cmr.rag"):
                    with pytest.raises(ValueError, match=r"forbidden match\(es\) detected \(\[REDACTED\]\)") as exc_info:
                        client.generate(prompt_with_leak, model=model_name)
                # Neither the error message nor the logs may contain the leaked text or salt.
                assert leaked_text not in str(exc_info.value)
                assert salt_val not in str(exc_info.value)
                assert "patient101" not in str(exc_info.value)
                assert "matches=" in caplog.text
                assert leaked_text not in caplog.text
                assert salt_val not in caplog.text
                assert "CASE DATA (JSON)" not in caplog.text

    assert sent_requests == []


def test_height_weight_reach_prompt_payload():
    """Checks that height and weight stay in the prompt (BSA context)."""
    payload = prepare_case_input(_sample_case(), input_level="measurements_only")
    assert payload["metadata"]["height_cm"] == 175.0
    assert payload["metadata"]["weight_kg"] == 76.0
