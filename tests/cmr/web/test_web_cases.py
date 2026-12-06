"""Cases API: upload, job progress, report files, module 5 call, path traversal, identity, queue, demo."""
from __future__ import annotations

import io
import json
from pathlib import Path
import re
import threading

import pytest

# A valid intake form. Identity values are unusual strings, so a leak is easy to find.
FORM = {
    "id": "MRN-998877", "name": "王小明", "sex": "男", "birthdate": "1970-01-01", "bp": "128/80", "hr": "72",
    "indication": "胸痛評估", "history": "高血壓",
}
IDENTITY_VALUES = ("MRN-998877", "王小明", "1970-01-01", "19700101", "1970/01/01")
KEY = "omlx-secret-key-0123456789"
GEMINI = {"mode": "gemini", "gemini": {"model": "g-model", "api_key": "gemini-key-0123456789"}, "acknowledge_cloud": True}
STEPS_ALL = ["input_check", "cine_load", "postproc", "predict", "figures", "quality_gate", "retrieve", "write_report",
             "report_draft", "module5", "report_final"]


def _upload(client, fname="scan.nii.gz", data=b"fake-nifti", **form):
    files = [(io.BytesIO(data), fname)] if isinstance(fname, str) else [(io.BytesIO(data), n) for n in fname]
    return client.post("/api/v1/cases", data={**FORM, **form, "files": files}, content_type="multipart/form-data")


def _wait(client, case_id):
    app_runner = client.application.extensions["cmr_runner"]
    assert app_runner.wait_idle(20)
    return client.get(f"/api/v1/cases/{case_id}").get_json()


def test_upload_runs_the_job_and_serves_the_report(client, fake_diag, tmp_path):
    r = _upload(client, height_cm="172", weight_kg="68")
    assert r.status_code == 202
    case_id = r.get_json()["case_id"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{22}", case_id)
    job = _wait(client, case_id)
    assert job["status"] == "done" and job["report_status"] == "no_ai_draft" and job["progress"] == 1.0
    assert [s["step"] for s in job["steps"]] == STEPS_ALL
    assert job["module5_status"] == "skipped" and job["pdf"] is True
    assert job["llm"] == {"mode": "none", "model": None}
    call = fake_diag.calls[0]
    assert call["arm"] == "none" and call["height_cm"] == 172.0 and call["weight_kg"] == 68.0
    assert fake_diag.seen_input == [["upload.nii.gz"]]
    cdir = tmp_path / "cases" / case_id
    assert not (cdir / "input").exists() and (cdir / "report" / "report.json").is_file()
    for name in ("report.html", "report.json", "report.md", "report.pdf", "aha17.png", "montage_ed_es.png"):
        assert name in job["files"]
    rj = client.get(f"/api/v1/cases/{case_id}/report.json").get_json()
    assert rj["patient_view"]["name"] == "王小明" and rj["patient_view"]["age"] >= 55
    assert rj["module5_output"]["status"] == "skipped" and "不使用 AI" in rj["module5_output"]["note"]
    assert sorted(rj["figures"]) == ["aha17", "mask_overlay", "montage_ed_es", "volume_curve"]
    assert rj["exam"]["ed_frame"] == 1 and rj["exam"]["es_frame"] == 10
    html = client.get(f"/api/v1/cases/{case_id}/report.html")
    text = html.get_data(as_text=True)
    assert html.status_code == 200 and "sandbox" in html.headers["Content-Security-Policy"]
    assert "結論與建議（大型語言模型）未產生" in text and "data:image/png;base64," in text
    for sec in ("檢查資訊", "檢查方法", "影像發現", "結論", "免責"):
        assert sec in text
    assert client.get(f"/api/v1/cases/{case_id}/aha17.png").mimetype == "image/png"
    dl = client.get(f"/api/v1/cases/{case_id}/report.pdf?download=1")
    assert "attachment" in dl.headers["Content-Disposition"] and case_id[:8] in dl.headers["Content-Disposition"]


@pytest.mark.parametrize("path", [
    "/api/v1/cases/..%2F..%2Fsettings",
    "/api/v1/cases/{cid}/..%2Fjob.json",
    "/api/v1/cases/{cid}/job.json",
    "/api/v1/cases/{cid}/case.json",
    "/api/v1/cases/{cid}/mask.nii.gz",
    "/api/v1/cases/{cid}/%2E%2E%2F%2E%2E%2Fsettings%2Fsettings.json",
    "/api/v1/cases/{cid}/out%2Freport.json",
    "/api/v1/cases/aaaaaaaaaaaaaaaaaaaaaa/report.json",
    "/api/v1/cases/short/report.json",
])
def test_output_path_traversal_is_refused(client, path):
    cid = _upload(client).get_json()["case_id"]
    _wait(client, cid)
    assert client.get(path.format(cid=cid)).status_code == 404


@pytest.mark.parametrize("name", ["../../evil.nii.gz", "/etc/evil.nii.gz", "..\\..\\evil.zip", "a/../../b.nii"])
def test_upload_names_never_reach_the_disk(client, fake_diag, tmp_path, name):
    r = _upload(client, fname=name)
    assert r.status_code == 202
    _wait(client, r.get_json()["case_id"])
    assert not (tmp_path / "evil.nii.gz").exists() and not (tmp_path / "cases" / "evil.nii.gz").exists()
    assert fake_diag.seen_input[0][0].startswith("upload.")


def test_many_dicom_files_get_fixed_names(client, fake_diag):
    r = _upload(client, fname=["IM_0001_王小明.dcm", "IM_0002_王小明.dcm", "DICOMFILE"])
    assert r.status_code == 202
    _wait(client, r.get_json()["case_id"])
    assert fake_diag.seen_input == [["00001.dcm", "00002.dcm", "00003.dcm"]]


@pytest.mark.parametrize("files,form,code,field,key", [
    ("notes.txt", {}, "UNSUPPORTED_FILE_TYPE", None, None),
    (["a.nii.gz", "b.dcm"], {}, "UNSUPPORTED_FILE_TYPE", None, None),
    ("scan.nii.gz", {"height_cm": "500"}, "BAD_INPUT", "height_cm", "height_bad"),
    ("scan.nii.gz", {"weight_kg": "abc"}, "BAD_INPUT", "weight_kg", "weight_bad"),
    ("scan.nii.gz", {"birthdate": "2015-01-01"}, "BAD_INPUT", "birthdate", "age_min"),
    ("scan.nii.gz", {"indication": "王小明 胸痛"}, "BAD_INPUT", "indication", "identity_in_text"),
])
def test_bad_input_is_refused(client, tmp_path, files, form, code, field, key):
    r = _upload(client, fname=files, **form)
    body = r.get_json()["error"]
    assert r.status_code == 400 and body["code"] == code
    if field:
        assert body["fields"][field]["key"] == key
        assert "王小明" not in json.dumps(body, ensure_ascii=False)
    assert not any((tmp_path / "cases").glob("*/job.json"))


def test_no_files_and_too_large(client):
    r = client.post("/api/v1/cases", data=dict(FORM), content_type="multipart/form-data")
    assert r.status_code == 400
    r = _upload(client, data=b"x" * (3 << 20))
    assert r.status_code == 413 and r.get_json()["error"]["code"] == "INPUT_TOO_LARGE"


PASSAGES = [
    ("p1", "esc_cardiomyopathies_2023", 12, "Imaging", "LVEF below 40% is a threshold for severe systolic dysfunction."),
    ("p2", "scmr_reporting_2022", 5, "Report content", "The report lists volumes, ejection fraction and mass."),
    ("p3", "scmr_reference_values_2020", 20, "Reference ranges", "Reference ranges depend on age and sex."),
]


def _index(path: Path) -> Path:
    from cmr.rag.corpus import Passage
    from cmr.rag.index import HashingEmbedder, VectorIndex

    index = VectorIndex(path, embedder=HashingEmbedder())
    index.upsert_passages([Passage(passage_id=f"{d}_{p}", doc_id=d, source_file=f"{d}.pdf", page=pg, heading=h,
                                   chunk_index=0, token_count=len(t.split()), text=t) for p, d, pg, h, t in PASSAGES])
    (path / "index_manifest.json").write_text(
        json.dumps({"embedding_model": "hashing-offline", "embedding_revision": None, "n_passages": len(PASSAGES)}),
        encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", ["omlx", "gemini"])
def test_identity_reaches_only_the_report_outputs(mode, make_app, tmp_path, caplog):
    """Real module 5 with a recording client: no identity in the prompt, logs, job.json, out/ or any path."""
    from cmr.module5 import generate as real_generate
    from cmr.rag.clients import LLMResponse

    prompts: list[str] = []

    class Recorder:
        provider = mode

        def generate(self, prompt, *, model, temperature=0.0, max_tokens=1024):
            prompts.append(prompt.system_prompt + "\n" + prompt.user_prompt)
            return LLMResponse(text="結論\n短文。", model=model, provider="omlx", latency_s=0.01, input_tokens=None,
                               output_tokens=None, total_tokens=None, finish_reason="stop", status_code=200)

        def close(self):
            pass

    index = _index(tmp_path / "index")

    def gen(module5_input, **kw):
        kw["index_dir"] = index
        kw["client_factory"] = lambda arm, providers, defaults: Recorder()
        return real_generate(module5_input, **kw)

    caplog.set_level("DEBUG")
    client = make_app(generate_fn=gen).test_client()
    body = GEMINI if mode == "gemini" else {"mode": "omlx", "omlx": {"base_url": "http://127.0.0.1:8000/v1", "model": "m-local"}}
    assert client.put("/api/v1/settings", json=body).status_code == 200
    r = _upload(client, fname="王小明_MRN-998877.nii.gz", cloud_consent="1")
    cid = r.get_json()["case_id"]
    job = _wait(client, cid)
    assert job["status"] == "done" and job["module5_status"] in ("done", "failed")
    assert prompts, "module 5 must call the client"
    assert "胸痛評估" in prompts[0]  # the free text goes with consent (cloud) or always (local)
    cdir = tmp_path / "cases" / cid
    outside = json.dumps(job, ensure_ascii=False) + caplog.text + "\n".join(prompts)
    for f in cdir.rglob("*"):
        outside += str(f.relative_to(tmp_path))
        if f.is_file() and "report" not in f.relative_to(cdir).parts[:1]:
            outside += f.read_text(encoding="utf-8", errors="ignore")
    for value in IDENTITY_VALUES:
        assert value not in outside, value
    report_text = (cdir / "report" / "report.html").read_text(encoding="utf-8")
    assert "王小明" in report_text and "MRN-998877" in report_text and "1970-01-01" in report_text


def test_pages_load_with_strict_csp(client):
    for path in ("/", "/settings", f"/result?case={'a' * 22}"):
        r = client.get(path)
        assert r.status_code == 200 and "script-src 'self'" in r.headers["Content-Security-Policy"]
    assert client.get("/healthz").get_json() == {"ok": True}


def test_queue_of_one(client, fake_diag):
    fake_diag.gate = threading.Event()
    first = _upload(client)
    assert first.status_code == 202
    runner = client.application.extensions["cmr_runner"]
    for _ in range(200):  # wait until the worker takes the first job
        if runner.get(first.get_json()["case_id"])["status"] == "running":
            break
        threading.Event().wait(0.01)
    second = _upload(client)
    third = _upload(client)
    assert second.status_code == 202
    assert third.status_code == 429 and third.get_json()["error"]["code"] == "QUEUE_FULL"
    fake_diag.gate.set()
    assert runner.wait_idle(20)


def test_local_mode_calls_module5_with_a_web_arm_and_no_key_in_files(make_app, fake_diag, tmp_path):
    seen: dict = {}

    def gen(module5_input, **kw):
        seen.update(kw)
        seen["arms_text"] = Path(kw["config_path"]).read_text(encoding="utf-8")
        seen["input"] = module5_input
        return {"status": "done", "note": "", "text": "結論\n測試文字。", "citations": [{"source": "scmr", "page": 5}],
                "model": "m-local", "prompt": "x", "checks": []}

    client = make_app(generate_fn=gen).test_client()
    body = {"mode": "omlx", "omlx": {"base_url": "http://127.0.0.1:8000/v1", "model": "m-local", "api_key": KEY}}
    assert client.put("/api/v1/settings", json=body).status_code == 200
    cid = _upload(client).get_json()["case_id"]
    job = _wait(client, cid)
    assert job["llm"] == {"mode": "omlx", "model": "m-local"} and job["module5_status"] == "done"
    assert fake_diag.calls[0]["arm"] == "none"  # the pipeline itself never calls an LLM
    assert seen["arm"] == "web-omlx" and seen["retrieval"] == "hybrid" and callable(seen["client_factory"])
    assert "web-omlx" in seen["arms_text"] and "m-local" in seen["arms_text"] and KEY not in seen["arms_text"]
    patient = seen["input"]["patient"]
    assert patient["bp"] == "128/80" and "name" not in patient and "id" not in patient
    assert not (tmp_path / "cases" / cid / "work").exists()
    html = (tmp_path / "cases" / cid / "report" / "report.html").read_text(encoding="utf-8")
    assert "測試文字" in html
    for f in (tmp_path / "cases").rglob("*"):
        if f.is_file():
            assert KEY not in f.read_text(encoding="utf-8", errors="ignore")


def _recording_gen(seen: list):
    def gen(module5_input, **kw):
        seen.append({"input": module5_input, **kw, "arms_text": Path(kw["config_path"]).read_text(encoding="utf-8")})
        return {"status": "done", "note": "", "text": "結論\n測試文字。", "citations": [{"source": "scmr", "page": 5}],
                "model": "g-model（Gemini API 雲端）", "prompt": "x", "checks": []}
    return gen


def _gemini_client(make_app, seen):
    client = make_app(generate_fn=_recording_gen(seen)).test_client()
    assert client.put("/api/v1/settings", json=GEMINI).status_code == 200
    return client


def test_gemini_mode_sends_free_text_only_with_consent_and_allow_cloud(make_app, tmp_path):
    seen: list = []
    client = _gemini_client(make_app, seen)
    cid = _upload(client, cloud_consent="1").get_json()["case_id"]
    job = _wait(client, cid)
    assert job["status"] == "done" and job["module5_status"] == "done"
    call = seen[0]
    assert call["allow_cloud"] is True and call["arm"] == "web-gemini"
    assert "gemini_api" in call["arms_text"] and "gemini-key" not in call["arms_text"]
    patient = call["input"]["patient"]
    assert patient["indication"] == "胸痛評估" and patient["history"] == "高血壓"
    assert "name" not in patient and "id" not in patient and "birthdate" not in patient
    assert not (tmp_path / "cases" / cid / "work").exists()


def test_gemini_mode_without_consent_drops_the_free_text(make_app):
    seen: list = []
    client = _gemini_client(make_app, seen)
    cid = _upload(client).get_json()["case_id"]
    assert _wait(client, cid)["module5_status"] == "done"
    patient = seen[0]["input"]["patient"]
    assert patient["indication"] is None and patient["history"] is None and seen[0]["allow_cloud"] is True
    rj = client.get(f"/api/v1/cases/{cid}/report.json").get_json()
    assert "未勾選同意" in rj["module5_output"]["note"]


@pytest.mark.parametrize("field, text, reason", [
    ("indication", "王小明胸痛", "name"),
    ("history", "2023-05-02 於台大醫院心導管", "date"),
    ("history", "聯絡電話 0912-345-678", "phone"),
    ("indication", "chart A123456789", "id"),
])
def test_gemini_scan_blocks_identity_with_an_inline_error(make_app, field, text, reason):
    seen: list = []
    client = _gemini_client(make_app, seen)
    r = _upload(client, cloud_consent="1", **{field: text})
    assert r.status_code == 400
    err = r.get_json()["error"]["fields"][field]
    assert err["key"] in ("free_text_identity", "identity_in_text")
    if err["key"] == "free_text_identity":
        assert reason in err["reasons"]
    assert text not in r.get_data(as_text=True) and not seen


def test_gemini_year_needs_the_user_to_see_the_warning(make_app):
    seen: list = []
    client = _gemini_client(make_app, seen)
    r = _upload(client, cloud_consent="1", history="2018 年冠狀動脈繞道手術")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "CONFIRM_YEAR"
    assert r.get_json()["error"]["fields"]["history"]["key"] == "free_text_year"
    r = _upload(client, cloud_consent="1", year_ack="1", history="2018 年冠狀動脈繞道手術")
    assert r.status_code == 202
    _wait(client, r.get_json()["case_id"])
    assert seen[0]["input"]["patient"]["history"] == "2018 年冠狀動脈繞道手術"


def test_local_mode_keeps_the_current_free_text_rule(make_app):
    seen: list = []
    client = make_app(generate_fn=_recording_gen(seen)).test_client()
    client.put("/api/v1/settings", json={"mode": "ollama", "ollama": {"base_url": "http://127.0.0.1:11434", "model": "q"}})
    r = _upload(client, cloud_consent="1", history="2023-05-02 於台大醫院心導管")
    assert r.status_code == 202
    _wait(client, r.get_json()["case_id"])
    assert "allow_cloud" not in seen[0] and seen[0]["input"]["patient"]["history"].startswith("2023")


def test_run_module5_scans_again_before_the_cloud_send():
    from cmr.web.compose import run_module5

    called = []
    m5_in = {"assessable": True, "patient": {"indication": "0912-345-678 胸痛", "history": None}}
    llm = {"mode": "gemini", "arm_name": "web-gemini", "client_factory": object()}
    out = run_module5(m5_in, llm, generate_fn=lambda *a, **k: called.append(1), arms_file=None, index_dir=None,
                      intake={"name": "王小明", "birthdate": "1970-01-01", "id": "X1"}, cloud_consent=True)
    assert out["status"] == "skipped" and "身分資訊" in out["note"] and "檢查適應症" in out["note"] and not called


def test_failed_module5_still_writes_the_report(make_app):
    client = make_app(generate_fn=lambda *a, **k: {"status": "failed", "note": "檢查未通過", "text": None,
                                                    "citations": [], "model": "m", "prompt": None, "checks": []}).test_client()
    client.put("/api/v1/settings", json={"mode": "ollama", "ollama": {"base_url": "http://127.0.0.1:11434", "model": "q"}})
    cid = _upload(client).get_json()["case_id"]
    job = _wait(client, cid)
    assert job["status"] == "done" and job["module5_status"] == "failed"
    html = client.get(f"/api/v1/cases/{cid}/report.html").get_data(as_text=True)
    assert "檢查未通過" in html


def test_demo_button_follows_the_acdc_mount(make_app, tmp_path, fake_diag):
    c = make_app().test_client()
    assert c.get("/api/v1/demo").get_json() == {"available": False}
    assert c.post("/api/v1/cases", data={**FORM, "demo": "1"}).status_code == 404
    pdir = tmp_path / "ACDC" / "training" / "patient001"
    pdir.mkdir(parents=True)
    (pdir / "Info.cfg").write_text("ED: 1\nHeight: 184.0\nWeight: 95.0\n", encoding="utf-8")
    c = make_app().test_client()
    assert c.get("/api/v1/demo").get_json() == {"available": True, "case": "patient001", "height_cm": 184.0, "weight_kg": 95.0}
    r = c.post("/api/v1/cases", data={**FORM, "demo": "1"})
    assert r.status_code == 202
    assert c.application.extensions["cmr_runner"].wait_idle(20)
    assert fake_diag.calls[-1]["input"] == pdir
    assert pdir.is_dir()  # the demo folder is read, never deleted


@pytest.mark.parametrize("exc,code", [("BAD_ZIP", "BAD_ZIP"), ("/secret/path/王小明 not found", "DiagnoseInputError")])
def test_failed_run_keeps_a_fixed_code(client, fake_diag, tmp_path, exc, code):
    from cmr.diagnose.flow import DiagnoseInputError

    fake_diag.raise_exc = DiagnoseInputError(exc)
    cid = _upload(client).get_json()["case_id"]
    job = _wait(client, cid)
    assert job["status"] == "failed" and job["error"] == code
    assert not (tmp_path / "cases" / cid / "input").exists()


def test_step_listener_gets_each_step_and_cannot_stop_the_run():
    from cmr.diagnose.flow import _StepLog

    seen: list[dict] = []
    log = _StepLog(seen.append)
    log.add("input_check", "ok", 0.1)
    log.run("predict", lambda: None)
    assert [s["step"] for s in seen] == ["input_check", "predict"]
    broken = _StepLog(lambda item: 1 / 0)
    broken.add("input_check", "ok", 0.1)  # no exception
    assert broken.steps[0]["step"] == "input_check"


@pytest.mark.parametrize("setting, expected", [(None, 300.0), (120, 120.0)])
def test_web_passes_the_deadline_to_module5(make_app, setting, expected):
    seen: list = []
    client = make_app(generate_fn=_recording_gen(seen)).test_client()
    body = {"mode": "ollama", "ollama": {"base_url": "http://127.0.0.1:11434", "model": "q"}}
    if setting is not None:
        body["advanced"] = {"llm_deadline_s": setting}
    assert client.put("/api/v1/settings", json=body).status_code == 200
    cid = _upload(client).get_json()["case_id"]
    job = _wait(client, cid)
    assert seen[0]["deadline_s"] == expected and job["deadline_s"] == expected
    assert "allow_cloud" not in seen[0]


@pytest.mark.parametrize("setting, expected", [(None, 2048), (4096, 4096)])
def test_web_passes_max_tokens_to_module5(make_app, setting, expected):
    seen: list = []
    client = make_app(generate_fn=_recording_gen(seen)).test_client()
    body = {"mode": "ollama", "ollama": {"base_url": "http://127.0.0.1:11434", "model": "q"}}
    if setting is not None:
        body["advanced"] = {"llm_max_tokens": setting}
    assert client.put("/api/v1/settings", json=body).status_code == 200
    _wait(client, _upload(client).get_json()["case_id"])
    assert seen[0]["max_tokens"] == expected


def test_report_shows_the_module5_text_as_headed_parts_and_a_list(make_app):
    text = ("結論\n針對胸悶評估，左心室射出分率 LVEF 為 22.4 %（參考範圍 51–76%），偏低；左心室心肌質量 LVM 為 178.0 g"
            "（參考範圍 57–152），偏高；左心室舒張末期容積 LVEDV 為 296.0 mL（參考範圍 83–207），偏高。\n說明\n本結果非診斷。")
    seen: list = []
    client = make_app(generate_fn=lambda inp, **kw: {"status": "done", "note": "", "text": text, "citations": [],
                                                    "model": "m", "prompt": "x", "checks": []}).test_client()
    assert client.put("/api/v1/settings", json={"mode": "ollama", "ollama": {"base_url": "http://127.0.0.1:11434", "model": "q"}}).status_code == 200
    cid = _upload(client).get_json()["case_id"]
    _wait(client, cid)
    html = client.get(f"/api/v1/cases/{cid}/report.html").get_data(as_text=True)
    assert html.count('<li>左心室') == 3 and '<h4 class="m5h">結論</h4>' in html
    md = client.get(f"/api/v1/cases/{cid}/report.md").get_data(as_text=True)
    assert "> - 左心室射出分率 LVEF 為 22.4 %" in md
    blocks = client.get(f"/api/v1/cases/{cid}/report.json").get_json()["module5_output"]["text_blocks"]
    assert [b["type"] for b in blocks] == ["h", "p", "ul", "h", "p"]
