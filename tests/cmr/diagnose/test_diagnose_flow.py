"""Tests for cmr diagnose: full run, quality gate, offline mode, privacy, input checks."""
from __future__ import annotations

import json
import zipfile

import pytest

from cmr.cli import main
from cmr.diagnose import DiagnoseInputError, run_diagnose
from conftest import FakeClient, FAKE_ID, FAKE_NAME, StubClassifier, StubPredictor, factory_for, good_reply, make_index

CFG = {"input": {}, "postproc": "lcc3d", "arm": "D", "input_level": "with_classifier", "top_k": 2, "retry": 1,
       "max_tokens": 512, "timeout_s": 5, "require_doctor_review": True, "min_retrieval_score": 0.0}
FILES = {"case.json", "clinical_metrics.csv", "disease_candidates.csv", "aha17.png", "mask_overlay.png",
         "mask.nii.gz", "run_log.json", "report.json", "report.html", "volume_curve.png", "montage_ed_es.png"}


@pytest.fixture(autouse=True)
def _header_orientation(monkeypatch):
    """The synthetic header decides the mirror. Skip the model-based rotation search of the stub."""
    monkeypatch.setattr("cmr.pipeline.choose_orientation", lambda *a, **k: ((False, False, False), []))


def _run(study, out, *, arm="D", client=None, predictor=None, **kw):
    return run_diagnose(
        study, out, height_cm=170, weight_kg=70, arm=arm, predictor=predictor or StubPredictor(),
        classifier_obj=StubClassifier(), config=CFG, vector_index=make_index(),
        client_factory=factory_for(client) if client else None, device="cpu", **{"orientation_guard": "auto", **kw},
    )


def test_full_run_writes_all_files(study, tmp_path):
    client = FakeClient(lambda p: good_reply())
    out = tmp_path / "out"
    report = _run(study, out, client=client)
    assert {f.name for f in out.iterdir()} == FILES
    assert report["status"] == "complete" and report["case_id"].startswith("case-")
    assert report["ai_draft"]["validation"]["status"] == "ok"
    assert [p["passage_id"] for p in report["retrieval"]["passages"]]
    log = json.loads((out / "run_log.json").read_text())
    assert [s["step"] for s in log["steps"]][:3] == ["input_check", "cine_load", "postproc"]
    assert len(client.prompts) == 1 and client.prompts[0].is_rag
    html = (out / "report.html").read_text()
    assert "AI 草稿" in html and "簽核" in html and "http://" not in html and "https://" not in html
    assert report["clinical_metrics"]["lv_ef_pct"]["value"] > 30


def test_gate_stops_llm_on_bad_case(study, tmp_path):
    client = FakeClient(lambda p: good_reply())
    out = tmp_path / "bad"
    report = _run(study, out, client=client, predictor=StubPredictor(empty=True))
    assert report["status"] == "not_reliable" and not client.prompts
    assert any(r.startswith(("QC_", "PHASE_")) for r in report["reasons"])
    assert report["ai_draft"]["status"] == "skipped" and "disease_candidates.csv" not in {f.name for f in out.iterdir()}
    assert "NOR" not in json.dumps(json.loads((out / "case.json").read_text())["disease_candidates"])
    assert report["disease_candidates"]["decision_status"] == "withheld"


def test_arm_none_runs_offline(study, tmp_path):
    out = tmp_path / "none"
    report = _run(study, out, arm="none")
    assert report["status"] == "no_ai_draft" and report["reasons"] == ["ARM_NONE"]
    assert report["retrieval"]["passages"]
    assert "未產生 AI 草稿" in (out / "report.html").read_text()


@pytest.mark.parametrize("reply, code", [
    (good_reply(extra_number=" LVEF is 12.3%."), "unsupported_number"),
    (good_reply(passage_id="fake_p999_c01"), "invalid_citation"),
])
def test_validator_flags_wrong_number_and_fake_citation(study, tmp_path, reply, code):
    out = tmp_path / "v"
    report = _run(study, out, client=FakeClient(lambda p: reply))
    assert report["status"] == "needs_review"
    assert code in {i["code"] for i in report["ai_draft"]["validation"]["issues"]}
    assert report["ai_draft"]["raw_response"] == reply  # raw reply kept in report.json only
    assert reply not in (out / "report.html").read_text()


def test_no_identifying_text_in_outputs(study, tmp_path):
    out = tmp_path / "priv"
    client = FakeClient(lambda p: good_reply())
    _run(study, out, client=client)
    import gzip
    for f in out.iterdir():
        raw = f.read_bytes()
        raw = gzip.decompress(raw) if f.suffix == ".gz" else raw
        text = raw.decode("latin-1")
        for word in (FAKE_NAME, "Zzyzx", FAKE_ID, "19700101", "FakeHospitalName", "patient_study_x", "sax_series"):
            assert word not in text, f"{word} in {f.name}"
    for p in client.prompts:
        assert "patient_study_x" not in p.user_prompt and "case-" not in p.user_prompt


def test_input_checks(tmp_path):
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(DiagnoseInputError, match="UNSUPPORTED_FILE_TYPE"):
        run_diagnose(tmp_path / "x.txt", tmp_path / "o", config=CFG)
    with pytest.raises(DiagnoseInputError, match="INPUT_NOT_FOUND"):
        run_diagnose(tmp_path / "nope", tmp_path / "o", config=CFG)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.dcm", b"x")
    with pytest.raises(DiagnoseInputError, match="UNSAFE_PATH"):
        run_diagnose(bad, tmp_path / "o", config=CFG)
    cfg = {**CFG, "input": {"max_files": 1}}
    d = tmp_path / "dir"
    d.mkdir()
    (d / "a").write_text("1")
    (d / "b").write_text("2")
    with pytest.raises(DiagnoseInputError, match="TOO_MANY_FILES"):
        run_diagnose(d, tmp_path / "o", config=cfg)
    assert not (tmp_path / "o").exists()


def test_cli_parser_accepts_diagnose():
    from cmr.cli import build_parser

    ns = build_parser().parse_args(["diagnose", "in", "--out", "o", "--arm", "none", "--height-cm", "170", "--no-postproc"])
    assert ns.command == "diagnose" and ns.arm == "none" and ns.no_postproc


def test_unverified_orientation_hides_segments_and_needs_review(study, tmp_path):
    client = FakeClient(lambda p: good_reply())
    out = tmp_path / "unv"
    report = _run(study, out, client=client, orientation_guard="off")
    assert report["status"] == "needs_review" and "aha_orientation_unverified" in report["reasons"]
    prompt = client.prompts[0].user_prompt
    assert "basal_" not in prompt and "segment_name" not in prompt and "lv_ef_pct" in prompt
    assert "節段位置未驗證" in (out / "report.html").read_text()


def test_verified_orientation_keeps_segments(study, tmp_path):
    client = FakeClient(lambda p: good_reply())
    report = _run(study, tmp_path / "ver", client=client)
    assert report["status"] == "complete" and "segment_name" in client.prompts[0].user_prompt


def test_nifti_file_name_never_reaches_outputs(tmp_path, capsys):
    import nibabel as nib
    import numpy as np

    data = np.zeros((64, 64, 6, 10), dtype=np.float32)
    for t in range(10):
        data[..., t] = t
    img = nib.Nifti1Image(data, np.diag([1.5, 1.5, 8.0, 1.0]))
    img.header.set_xyzt_units("mm")
    f = tmp_path / "A123456789.nii.gz"
    nib.save(img, str(f))
    out = tmp_path / "nif"
    report = run_diagnose(f, out, height_cm=170, weight_kg=70, arm="none", predictor=StubPredictor(),
                          classifier_obj=StubClassifier(), config=CFG, vector_index=make_index(), device="cpu")
    assert report["case_id"].startswith("case-")
    import gzip
    for p in out.iterdir():
        raw = p.read_bytes()
        raw = gzip.decompress(raw) if p.suffix == ".gz" else raw
        assert b"A123456789" not in raw, p.name
    assert "A123456789" not in capsys.readouterr().out


def test_weak_passages_are_dropped_and_llm_runs_without_them(study, tmp_path):
    client = FakeClient(lambda p: good_reply().replace('"doc1_p001_c01"', ""))
    cfg = {**CFG, "min_retrieval_score": 0.999, "retrieval": "dense"}  # the cosine threshold is a dense-mode rule
    out = tmp_path / "weak"
    report = run_diagnose(study, out, height_cm=170, weight_kg=70, arm="D", predictor=StubPredictor(),
                          classifier_obj=StubClassifier(), config=cfg, vector_index=make_index(),
                          client_factory=factory_for(client), device="cpu")
    assert report["retrieval"]["passages"] == [] and report["retrieval"]["note"] == "NO_PASSAGE_ABOVE_THRESHOLD"
    assert "(No passages retrieved.)" in client.prompts[0].user_prompt
    assert "沒有相似度達門檻" in (out / "report.html").read_text()


def test_llm_exception_gives_error_report(study, tmp_path):
    def boom(*a):
        raise RuntimeError("secret detail")

    out = tmp_path / "boom"
    report = run_diagnose(study, out, height_cm=170, weight_kg=70, arm="D", predictor=StubPredictor(),
                          classifier_obj=StubClassifier(), config=CFG, vector_index=make_index(),
                          client_factory=boom, device="cpu")
    assert report["status"] == "error" and report["reasons"] == ["LLM_RuntimeError"]
    assert "secret detail" not in (out / "report.json").read_text() and (out / "report.html").is_file()
    assert any(s["step"] == "llm" and s["status"] == "error" for s in json.loads((out / "run_log.json").read_text())["steps"])


def test_out_path_is_a_file(study, tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(DiagnoseInputError, match="OUT_PATH_NOT_DIRECTORY"):
        run_diagnose(study, f, config=CFG)


def test_no_classifier_note_and_non_dict_candidates(study, tmp_path):
    from cmr.diagnose.report_html import render_report_html

    out = tmp_path / "nc"
    report = run_diagnose(study, out, height_cm=170, weight_kg=70, arm="D", predictor=StubPredictor(), config=CFG,
                          vector_index=make_index(), client_factory=factory_for(FakeClient(lambda p: good_reply())),
                          device="cpu")
    assert report["ai_draft"]["input_level"] == "measurements_only"
    assert "沒有分類器輸出" in (out / "report.html").read_text()
    report["ai_draft"]["parsed"] = {"candidates": ["oops <b>x</b>", 5], "caveats": "str"}
    html = render_report_html(report, {})
    assert "oops &lt;b&gt;" in html


@pytest.mark.parametrize("status, code", [("complete", 0), ("no_ai_draft", 0), ("not_reliable", 3), ("needs_review", 4), ("error", 4)])
def test_cli_exit_codes(tmp_path, monkeypatch, status, code):
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr("cmr.diagnose.run_diagnose", lambda *a, **k: {"case_id": "case-x", "status": status})
    assert main(["diagnose", str(tmp_path), "--out", str(tmp_path / "o"), "--checkpoint", str(ck), "--arm", "none"]) == code


def test_gate_failure_keeps_orientation_warning(study, tmp_path):
    out = tmp_path / "gate_unv"
    report = _run(study, out, client=FakeClient(lambda p: good_reply()), predictor=StubPredictor(empty=True),
                  orientation_guard="off")
    assert report["status"] == "not_reliable" and report["aha_orientation_unverified"] is True
    assert "aha_orientation_unverified" in report["reasons"]
    assert "節段位置未驗證" in (out / "report.html").read_text()


def test_acdc_folder_name_must_be_a_patient_id(tmp_path):
    d = tmp_path / "Smith_John"
    d.mkdir()
    (d / "Info.cfg").write_text("ED: 1\nES: 2\n")
    with pytest.raises(DiagnoseInputError, match="ACDC_FOLDER_NAME_NOT_PATIENT_ID"):
        run_diagnose(d, tmp_path / "o", config=CFG)
    assert not (tmp_path / "o").exists()


def test_html_marks_checked_numbers_and_names_passages(study, tmp_path):
    out = tmp_path / "marks"
    reply = good_reply(extra_number=" EDV is 999 mL.")
    _run(study, out, client=FakeClient(lambda p: reply))
    html = (out / "report.html").read_text()
    assert 'class="n-unv"' in html and 'class="n-ok"' in html and "未核對的數字" in html
    assert "參考指引段落（一般背景，未確認與本病人相關）" in html and "Reference values" in html


def _run_cfg(study, out, cfg):
    client = FakeClient(lambda p: good_reply())
    report = run_diagnose(study, out, height_cm=170, weight_kg=70, arm="D", predictor=StubPredictor(),
                          classifier_obj=StubClassifier(), config=cfg, vector_index=make_index(),
                          client_factory=factory_for(client), device="cpu")
    return report, client


def test_default_retrieval_is_hybrid_and_the_trace_has_tags_and_ids_only(study, tmp_path):
    report, client = _run_cfg(study, tmp_path / "hyb", CFG)  # CFG has no "retrieval" key: default
    r = report["retrieval"]
    assert r["mode"] == "hybrid" and r["query_tags"][0] == "baseline"
    assert any(t.startswith("cand1:NOR") for t in r["query_tags"])
    assert r["passage_ids"] and set(r["passage_ids"]) <= {"doc1_p001_c01", "doc1_p002_c01"}
    assert r["min_score"] is None
    assert report["ai_draft"]["status"] == "ok" and len(client.prompts) == 1
    assert "queries" not in r  # query texts of the templates are not stored, only tags


def test_dense_retrieval_keeps_the_old_behaviour(study, tmp_path):
    report, _ = _run_cfg(study, tmp_path / "dense", {**CFG, "retrieval": "dense"})
    r = report["retrieval"]
    assert r["mode"] == "dense" and r["query_tags"] == ["baseline"] and r["min_score"] == 0.0
    assert [p["passage_id"] for p in r["passages"]] == r["passage_ids"]
