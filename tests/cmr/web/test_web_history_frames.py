"""Case list (record number, date, status), delete, restart, and the DICOM ED/ES frame picker. Synthetic data only."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from cmr.web.inspect import InspectError, inspect_dicom

FORM = {"id": "REC-4411", "name": "測試甲", "sex": "女", "birthdate": "1975-03-02", "bp": "120/80", "hr": "70"}
APEX = np.array([1.0, -1.0, -1.0]) / np.sqrt(3.0)
N_SLICES, N_PHASES, SIZE = 6, 10, 32


def _post(client, files=None, **form):
    data = {**FORM, **form}
    if files is not None:
        data["files"] = files
    return client.post("/api/v1/cases", data=data, content_type="multipart/form-data")


def _nifti_case(client, **form):
    r = _post(client, [(io.BytesIO(b"fake"), "scan.nii.gz")], **form)
    assert r.status_code == 202, r.get_json()
    cid = r.get_json()["case_id"]
    assert client.application.extensions["cmr_runner"].wait_idle(20)
    return cid


# ---- case list ---------------------------------------------------------------------------------------------

def test_case_list_shows_record_date_status_only_and_survives_a_restart(make_app):
    client = make_app().test_client()
    first = _nifti_case(client, id="REC-0001")
    second = _nifti_case(client, id="REC-0002")
    rows = client.get("/api/v1/cases").get_json()["cases"]
    assert [r["case_id"] for r in rows][:2] in ([second, first], [first, second])
    assert {tuple(sorted(r)) for r in rows} == {("case_id", "created_at", "record", "status")}
    assert {r["record"] for r in rows} == {"REC-0001", "REC-0002"} and {r["status"] for r in rows} == {"done"}
    text = json.dumps(rows, ensure_ascii=False)
    assert "測試甲" not in text and "1975" not in text.replace(rows[0]["created_at"], "")
    # Newest first.
    dates = [r["created_at"] for r in rows]
    assert dates == sorted(dates, reverse=True)
    # Searches by record number.
    found = client.get("/api/v1/cases?q=0002").get_json()["cases"]
    assert [r["case_id"] for r in found] == [second]
    assert client.get("/api/v1/cases?q=nothing").get_json()["cases"] == []
    # A new app (restart) lists the same cases and serves the stored report without a new run.
    again = make_app().test_client()
    assert {r["case_id"] for r in again.get("/api/v1/cases").get_json()["cases"]} == {first, second}
    rj = again.get(f"/api/v1/cases/{first}/report.json").get_json()
    assert rj["patient_view"]["id"] == "REC-0001" and rj["patient_view"]["name"] == "測試甲"


def test_delete_one_and_all(make_app, tmp_path, fake_diag):
    import threading

    client = make_app().test_client()
    a = _nifti_case(client, id="REC-A")
    b = _nifti_case(client, id="REC-B")
    assert client.delete(f"/api/v1/cases/{a}").get_json() == {"deleted": True}
    assert not (tmp_path / "cases" / a).exists()
    assert client.get(f"/api/v1/cases/{a}").status_code == 404
    assert client.delete(f"/api/v1/cases/{a}").status_code == 404
    assert client.delete("/api/v1/cases/..%2F..%2Fsettings").status_code == 404
    # A running case cannot be deleted.
    fake_diag.gate = threading.Event()
    r = _post(client, [(io.BytesIO(b"fake"), "scan.nii.gz")], id="REC-RUN")
    run_id = r.get_json()["case_id"]
    assert client.delete(f"/api/v1/cases/{run_id}").status_code == 409
    # The delete-all action needs the confirm word and keeps the running case.
    assert client.delete("/api/v1/cases", json={}).status_code == 400
    out = client.delete("/api/v1/cases", json={"confirm": "all"}).get_json()
    assert out == {"deleted": 1, "skipped": 1} and not (tmp_path / "cases" / b).exists()
    fake_diag.gate.set()
    assert client.application.extensions["cmr_runner"].wait_idle(20)
    assert [r["case_id"] for r in client.get("/api/v1/cases").get_json()["cases"]] == [run_id]


def test_record_file_holds_only_the_record_number(make_app, tmp_path):
    client = make_app().test_client()
    cid = _nifti_case(client)
    rec = json.loads((tmp_path / "cases" / cid / "report" / "record.json").read_text(encoding="utf-8"))
    assert rec == {"id": "REC-4411"}
    job = (tmp_path / "cases" / cid / "job.json").read_text(encoding="utf-8")
    assert "REC-4411" not in job and "測試甲" not in job


# ---- DICOM frame picker --------------------------------------------------------------------------------------

def _write_series(folder: Path, *, study: str, uid: str, number: int) -> None:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    n = -APEX
    row = np.cross(n, [0.0, 0.0, 1.0])
    row /= np.linalg.norm(row)
    col = np.cross(n, row)
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(N_SLICES):
        for p in range(N_PHASES):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            path = folder / f"IM_{s}_{p}.dcm"
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
            ds.Modality, ds.PatientName, ds.PatientID = "MR", "Zzyzx^Fake", "ID-FAKE-1"
            ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.SeriesNumber = uid, study, number
            ds.SeriesDescription = "CINESAX"
            ds.InstanceNumber = s * 100 + p + 1
            ds.ImagePositionPatient = list(8.0 * s * n)
            ds.ImageOrientationPatient = [*row, *col]
            ds.PixelSpacing = [1.5, 1.5]
            ds.TriggerTime = 40.0 * p
            img = np.full((SIZE, SIZE), s * 10 + p, dtype=np.uint16)
            ds.Rows, ds.Columns = img.shape
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit, ds.PixelRepresentation = 15, 0
            ds.PixelData = img.tobytes()
            ds.save_as(str(path), enforce_file_format=True)
    assert pydicom


def _study_zip(tmp_path: Path, n_series: int = 1) -> bytes:
    pytest.importorskip("pydicom")
    from pydicom.uid import generate_uid

    root = tmp_path / "study"
    study = generate_uid()
    for i in range(n_series):
        _write_series(root / f"series{i}", study=study, uid=generate_uid(), number=3 + i)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(root.rglob("*.dcm")):
            zf.write(f, f.relative_to(root).as_posix())
    return buf.getvalue()


def _upload(client, data: bytes, name: str = "張三_study.zip"):
    return client.post("/api/v1/uploads", data={"files": [(io.BytesIO(data), name)]}, content_type="multipart/form-data")


def test_dicom_upload_is_inspected_and_the_user_frames_reach_the_pipeline(make_app, tmp_path, fake_diag):
    client = make_app().test_client()
    r = _upload(client, _study_zip(tmp_path))
    assert r.status_code == 201, r.get_json()
    d = r.get_json()
    assert d["chosen"].startswith("s-") and d["series"] == [{"id": d["chosen"], "phases": N_PHASES, "slices": N_SLICES}]
    fr = d["frames"]
    assert fr["n_phases"] == N_PHASES and fr["n_slices"] == N_SLICES and len(fr["thumbs"]) == N_PHASES
    assert fr["thumbs"][0].startswith("data:image/png;base64,")
    assert fr["auto"] is None and fr["auto_note"] == "NO_MODEL"  # the test resources have no model
    text = r.get_data(as_text=True)
    assert "Zzyzx" not in text and "ID-FAKE" not in text and "張三" not in text and "1.2." not in text
    staged = list((tmp_path / "uploads").rglob("*"))
    assert not any("張三" in str(p) for p in staged)

    uid = d["upload_id"]
    base = {"upload_id": uid, "series_uid": d["chosen"]}
    # Inline errors: the same frame, out of range, missing series.
    for extra, field, key in (({"ed_frame": "3", "es_frame": "3"}, "es_frame", "frame_same"),
                              ({"ed_frame": "0", "es_frame": "4"}, "ed_frame", "frame_range"),
                              ({"ed_frame": "1", "es_frame": "11"}, "es_frame", "frame_range")):
        r = _post(client, **base, **extra)
        assert r.status_code == 400 and r.get_json()["error"]["fields"][field]["key"] == key
    r = _post(client, upload_id=uid, series_uid="s-000000", ed_frame="1", es_frame="4")
    assert r.get_json()["error"]["fields"]["series_uid"]["key"] == "series_required"
    # A good choice runs the case with the chosen series and frames (1-based).
    r = _post(client, **base, ed_frame="2", es_frame="5")
    assert r.status_code == 202, r.get_json()
    cid = r.get_json()["case_id"]
    assert client.application.extensions["cmr_runner"].wait_idle(20)
    call = fake_diag.calls[-1]
    assert call["series_uid"] == d["chosen"] and call["ed_frame"] == 2 and call["es_frame"] == 5
    assert call["input"].name == "upload.zip"
    assert not (tmp_path / "uploads" / uid).exists()
    job = client.get(f"/api/v1/cases/{cid}").get_json()
    assert job["input_kind"] == "dicom" and job["frames"]["ed_frame"] == 2 and job["frames"]["es_frame"] == 5 and job["frames"]["source"] == "user"
    rj = client.get(f"/api/v1/cases/{cid}/report.json").get_json()
    assert rj["exam"]["frame_source"] == "user"
    html = client.get(f"/api/v1/cases/{cid}/report.html").get_data(as_text=True)
    assert "ED / ES 幀" in html and "使用者選擇" in html
    # The upload is used once.
    assert _post(client, **base, ed_frame="2", es_frame="5").status_code == 404


def test_two_series_need_a_pick(make_app, tmp_path):
    client = make_app().test_client()
    d = _upload(client, _study_zip(tmp_path, n_series=2)).get_json()
    assert d["chosen"] is None and d["frames"] is None and len(d["series"]) == 2
    pick = d["series"][1]["id"]
    out = client.get(f"/api/v1/uploads/{d['upload_id']}?series={pick}").get_json()
    assert out["chosen"] == pick and out["frames"]["n_phases"] == N_PHASES
    assert client.get(f"/api/v1/uploads/{d['upload_id']}?series=s-zzzzzz").status_code == 400
    assert client.get("/api/v1/uploads/short?series=" + pick).status_code == 404


def test_upload_errors(make_app, tmp_path):
    client = make_app().test_client()
    r = _upload(client, b"not a zip at all", name="x.zip")
    assert r.status_code == 400 and r.get_json()["error"]["key"].startswith("inspect_")
    r = _upload(client, b"x", name="scan.nii.gz")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
    assert not any((tmp_path / "uploads").iterdir()) if (tmp_path / "uploads").exists() else True


def test_nifti_still_runs_without_a_frame_choice(make_app, fake_diag):
    client = make_app().test_client()
    cid = _nifti_case(client)
    assert "ed_frame" not in fake_diag.calls[-1] and "series_uid" not in fake_diag.calls[-1]
    rj = client.get(f"/api/v1/cases/{cid}/report.json").get_json()
    assert rj["exam"]["frame_source"] == "auto"


def test_inspect_uses_the_auto_choice(tmp_path):
    zpath = tmp_path / "s.zip"
    zpath.write_bytes(_study_zip(tmp_path))
    seen = []

    def auto(vol, series):
        seen.append(vol.data.shape)
        return {"ed": 1, "es": 4, "reliable": True}

    out = inspect_dicom(zpath, auto_fn=auto)
    assert out["frames"]["auto"] == {"ed": 1, "es": 4, "reliable": True} and seen == [(SIZE, SIZE, N_SLICES, N_PHASES)]
    broken = inspect_dicom(zpath, auto_fn=lambda v, s: 1 / 0)
    assert broken["frames"]["auto"] is None and broken["frames"]["auto_note"] == "AUTO_FAILED"
    with pytest.raises(InspectError):
        inspect_dicom(zpath, series="s-000000")
