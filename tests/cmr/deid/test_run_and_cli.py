"""Tests cmr deid end to end: run, check, dry-run, fail-closed, and quarantine."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from cmr.cli import main as cli_main
from cmr.deid.rules import IMAGE_REVIEW_PIXEL_TEXT, SECOND_SCAN_HIT_REASON
import cmr.deid.run as deid_run_mod
from cmr.deid.run import check_paths, run_deid


def _assert_marker_absent_everywhere(root: Path, marker: str, log_text: str) -> None:
    """Asserts that the marker never appears in any output path, file bytes, or logs."""
    marker_bytes = marker.encode("utf-8")
    assert marker not in log_text
    for path in root.rglob("*"):
        assert marker not in path.name
        assert marker not in str(path.relative_to(root))
        if path.is_file():
            raw = path.read_bytes()
            assert marker_bytes not in raw
            assert marker not in raw.decode("latin-1", errors="ignore")


def test_end_to_end_text_nifti_dry_run_and_corrupt_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runs CLI without optional extras on text, CSV, JSON, NIfTI, and corrupt inputs."""
    marker = "ZQXMARKER7741"
    in_dir = tmp_path / f"case_{marker}"
    sub_dir = in_dir / f"folder_{marker}"
    sub_dir.mkdir(parents=True)

    dict_file = tmp_path / "names.txt"
    dict_file.write_text(f"Alice {marker}\n王小明\n", encoding="utf-8")

    # Creates text, CSV, and JSON files with the same fake patient ID and name.
    (sub_dir / f"note_{marker}.txt").write_text(
        f"姓名: 王小明\nName: Alice {marker}\nMRN: 88776655\nEmail: a.{marker}@example.org\nDate: 2026-04-05\n",
        encoding="utf-8",
    )
    (sub_dir / f"table_{marker}.csv").write_text(
        f"Name,PatientID,Phone,LVEF\nAlice {marker},88776655,0912-345-678,61.25\n",
        encoding="utf-8",
    )
    (sub_dir / f"meta_{marker}.json").write_text(
        json.dumps({"patient_name": f"Alice {marker}", "mrn": "88776655", "score": 0.91}),
        encoding="utf-8",
    )

    # Creates a synthetic NIfTI with a marker in the header.
    nii_img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    nii_img.header["descrip"] = f"NIfTI {marker}".encode("utf-8")
    nib.save(nii_img, str(sub_dir / f"vol_{marker}.nii.gz"))

    # Checks that corrupt JSON and corrupt NIfTI fail closed.
    (sub_dir / f"broken_{marker}.json").write_text("{not valid json", encoding="utf-8")
    (sub_dir / f"broken_{marker}.nii.gz").write_bytes(b"corrupt nifti bytes")

    out_dir = tmp_path / "out_core"
    priv_dir = tmp_path / "priv_core"

    # Checks that the dry-run writes nothing.
    dry_code = cli_main(
        [
            "deid",
            "run",
            str(in_dir),
            "--out",
            str(out_dir),
            "--dict",
            str(dict_file),
            "--private-dir",
            str(priv_dir),
            "--dry-run",
        ]
    )
    dry_cap = capsys.readouterr()
    # Checks that two corrupt inputs fail, so the exit code is 1.
    assert dry_code == 1
    assert not out_dir.exists()
    assert not priv_dir.exists()
    assert marker not in dry_cap.out + dry_cap.err

    # Runs for real.
    orig_txt = (sub_dir / f"note_{marker}.txt").read_text(encoding="utf-8")
    run_code = cli_main(
        [
            "deid",
            "run",
            str(in_dir),
            "--out",
            str(out_dir),
            "--dict",
            str(dict_file),
            "--private-dir",
            str(priv_dir),
        ]
    )
    run_cap = capsys.readouterr()
    assert run_code == 1

    # Originals are unchanged.
    assert (sub_dir / f"note_{marker}.txt").read_text(encoding="utf-8") == orig_txt

    # Reports exists, records failed files, and holds zero original values.
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["processed"] == 4
    assert report["summary"]["failed"] == 2
    assert len(report["failed"]) == 2
    assert not (out_dir / "id_map.json").exists()
    assert not (out_dir / "salt.key").exists()
    assert (priv_dir / "id_map.json").is_file()
    assert (priv_dir / "salt.key").is_file()

    # Checks that the same fake patient ID gets the same token in text, CSV, and JSON.
    id_map = json.loads((priv_dir / "id_map.json").read_text(encoding="utf-8"))
    id_tokens = [tok for tok, orig in id_map.items() if orig == "88776655"]
    assert len(id_tokens) == 1
    patient_tok = id_tokens[0]
    txt_files = list(out_dir.rglob("*.txt"))
    csv_files = list(out_dir.rglob("*.csv"))
    json_files = [p for p in out_dir.rglob("*.json") if p.name != "report.json"]
    assert len(txt_files) == 1 and len(csv_files) == 1 and len(json_files) == 1
    assert patient_tok in txt_files[0].read_text(encoding="utf-8")
    assert patient_tok in csv_files[0].read_text(encoding="utf-8")
    assert patient_tok in json_files[0].read_text(encoding="utf-8")

    # Checks that the marker never appears in the output folder or logs.
    _assert_marker_absent_everywhere(out_dir, marker, run_cap.out + run_cap.err)

    # Checks on output returns exit code 0 with zero hits.
    chk_code = cli_main(["deid", "check", str(out_dir), "--dict", str(dict_file)])
    chk_cap = capsys.readouterr()
    assert chk_code == 0
    assert json.loads(chk_cap.out)["files_with_hits"] == 0
    assert marker not in chk_cap.out + chk_cap.err

    # Checks on raw input returns exit code 1.
    raw_code = cli_main(["deid", "check", str(in_dir), "--dict", str(dict_file)])
    raw_cap = capsys.readouterr()
    assert raw_code == 1
    assert json.loads(raw_cap.out)["files_with_hits"] > 0
    assert marker not in raw_cap.out + raw_cap.err


def test_end_to_end_with_dicom_and_images(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Runs full pipeline with synthetic DICOM, PNG, JPEG, corrupt DICOM, and bad image."""
    pytest.importorskip("pydicom")
    Image = pytest.importorskip("PIL.Image")
    PngInfo = pytest.importorskip("PIL.PngImagePlugin").PngInfo
    from .test_dicom import _make_synthetic_dicom

    marker = "FULLMARKER9910"
    in_dir = tmp_path / f"intake_{marker}"
    in_dir.mkdir()

    dict_file = tmp_path / "names.txt"
    dict_file.write_text(f"Jane {marker}\n", encoding="utf-8")

    # Creates a synthetic DICOM and a CSV with the same patient ID and name.
    _make_synthetic_dicom(
        in_dir / f"scan_{marker}.dcm",
        patient_name=f"Jane {marker}",
        patient_id="77665544",
        marker=marker,
    )
    (in_dir / f"list_{marker}.csv").write_text(
        f"Name,PatientID,Email\nJane {marker},77665544,jane.{marker}@example.org\n",
        encoding="utf-8",
    )

    # Creates a synthetic PNG with a text chunk and a JPEG with EXIF.
    png_meta = PngInfo()
    png_meta.add_text("Comment", f"PNG {marker}")
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(
        in_dir / f"photo_{marker}.png",
        format="PNG",
        pnginfo=png_meta,
    )
    jpg_img = Image.new("RGB", (8, 8), color=(4, 5, 6))
    exif = jpg_img.getexif()
    exif[270] = f"EXIF {marker}"
    jpg_img.save(in_dir / f"photo_{marker}.jpg", format="JPEG", exif=exif.tobytes())

    # Checks that a corrupt DICOM and an unreadable image fail closed.
    (in_dir / f"corrupt_{marker}.dcm").write_bytes(b"not a valid dicom file")
    (in_dir / f"corrupt_{marker}.png").write_bytes(b"not a valid png image")

    out_dir = tmp_path / "out_full"
    priv_dir = tmp_path / "priv_full"

    # Captures only log records of the tool, not of the fixture code above.
    caplog.clear()
    caplog.set_level(logging.DEBUG)

    # Checks that a dry-run with DICOM and images writes nothing, not even the output folder.
    dry_code = cli_main(
        ["deid", "run", str(in_dir), "--out", str(out_dir), "--private-dir", str(priv_dir), "--dry-run"]
    )
    assert dry_code == 1
    assert not out_dir.exists()
    assert not priv_dir.exists()
    capsys.readouterr()

    code = cli_main(
        [
            "deid",
            "run",
            str(in_dir),
            "--out",
            str(out_dir),
            "--dict",
            str(dict_file),
            "--private-dir",
            str(priv_dir),
        ]
    )
    cap = capsys.readouterr()
    assert code == 1

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["processed"] == 4
    assert report["summary"]["failed"] == 2
    failed_errors = {item["error"] for item in report["failed"]}
    assert failed_errors == {"corrupt_dicom", "unreadable_image"}

    # Checks that the output holds only the 1 valid DICOM and 2 valid images.
    dcm_outputs = list(out_dir.rglob("*.dcm"))
    png_outputs = list(out_dir.rglob("*.png"))
    jpg_outputs = list(out_dir.rglob("*.jpg"))
    assert len(dcm_outputs) == 1
    assert len(png_outputs) == 1
    assert len(jpg_outputs) == 1

    # Images carry "pixel text not checked" in report.json by default.
    assert any(
        IMAGE_REVIEW_PIXEL_TEXT in item["reasons"] for item in report["needs_review"]
    )

    # Checks that the same patient token appears in DICOM and CSV.
    import pydicom

    ds_out = pydicom.dcmread(str(dcm_outputs[0]))
    csv_out = list(out_dir.rglob("*.csv"))[0].read_text(encoding="utf-8")
    assert str(ds_out.PatientID) in csv_out
    assert str(ds_out.PatientName) in csv_out

    # Checks that the marker is absent from the output folder, printed output, and log records.
    _assert_marker_absent_everywhere(out_dir, marker, cap.out + cap.err + caplog.text)

    # Second-pass CLI check passes cleanly.
    chk_code, chk_summary = check_paths([out_dir], dict_path=dict_file)
    assert chk_code == 0
    assert chk_summary["files_with_hits"] == 0

    # Checks that --assume-clean-pixels silences the image line in the report summary only.
    out_clean = tmp_path / "out_clean_pixels"
    code2, report2 = run_deid(
        [in_dir / f"photo_{marker}.png"],
        out_clean,
        assume_clean_pixels=True,
        private_dir=priv_dir,
    )
    assert code2 == 0
    rep2_dict = report2.to_dict()
    assert rep2_dict["needs_review"] == []
    assert rep2_dict["summary"]["needs_review"] == 0


def test_second_scan_hit_quarantines_file_and_returns_exit_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moves any file with a remaining second-scan hit to needs_review/ and returns 1."""
    in_file = tmp_path / "sample.txt"
    in_file.write_text("Clean note without hits.\n", encoding="utf-8")

    def _leaky_text(src: Path, dst: Path | None, tokens, **kwargs) -> dict[str, int]:
        if dst is not None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("Leaked email: leak@example.org\n", encoding="utf-8")
        return {}

    monkeypatch.setattr(deid_run_mod, "deid_text_file", _leaky_text)

    out_dir = tmp_path / "out_quarantine"
    priv_dir = tmp_path / "priv_quarantine"
    code, report = run_deid([in_file], out_dir, private_dir=priv_dir)

    assert code == 1
    rep = report.to_dict()
    assert rep["summary"]["quarantined"] == 1
    quarantined_files = list((out_dir / "needs_review").glob("*.txt"))
    assert len(quarantined_files) == 1
    assert rep["files"][0]["output_relpath"].startswith("needs_review/")
    assert SECOND_SCAN_HIT_REASON in rep["files"][0]["review_reasons"]
    assert rep["files"][0]["second_scan_counts"]["n_email"] == 1


def test_cli_missing_input_path_exits_with_code_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Returns exit code 2 and no traceback when an input path does not exist."""
    code = cli_main(["deid", "check", str(tmp_path / "missing_input")])
    cap = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in cap.err


def _cli_run(in_path: Path, out_dir: Path, priv_dir: Path) -> int:
    return cli_main(["deid", "run", str(in_path), "--out", str(out_dir), "--private-dir", str(priv_dir)])


def test_symlinks_outside_root_are_failed_not_followed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Checks that the run skips links to files and folders outside the input root."""
    marker = "LINKMARKER5521"
    outside = tmp_path / f"outside_{marker}"
    outside.mkdir()
    (outside / "secret.txt").write_text(f"Name: Outside {marker}\n", encoding="utf-8")
    in_dir = tmp_path / f"in_{marker}"
    in_dir.mkdir()
    (in_dir / "ok.txt").write_text("Clean note.\n", encoding="utf-8")
    (in_dir / "link_file.txt").symlink_to(outside / "secret.txt")
    (in_dir / "link_dir").symlink_to(outside, target_is_directory=True)

    out_dir = tmp_path / "out"
    code = _cli_run(in_dir, out_dir, tmp_path / "priv")
    cap = capsys.readouterr()
    assert code == 1
    assert "Traceback" not in cap.err
    assert marker not in cap.out + cap.err
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["processed"] == 1
    assert sorted(item["error"] for item in report["failed"]) == ["symlink_skipped", "symlink_skipped"]
    _assert_marker_absent_everywhere(out_dir, marker, cap.out + cap.err)

    chk_code, summary = check_paths([in_dir])
    assert chk_code == 1
    assert summary["counts_by_type"].get("symlink_skipped") == 2


@pytest.mark.parametrize("where", ["equal", "inside", "above"])
def test_out_overlapping_input_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    """Checks that --out equal to, inside, or above an input exits 2 and writes nothing."""
    in_dir = tmp_path / "data" / "in"
    in_dir.mkdir(parents=True)
    (in_dir / "note.txt").write_text("Name: Keep Original\n", encoding="utf-8")
    (in_dir / "report.json").write_text('{"original": true}\n', encoding="utf-8")
    before = {p: p.read_bytes() for p in in_dir.rglob("*") if p.is_file()}
    out_dir = {"equal": in_dir, "inside": in_dir / "out", "above": tmp_path / "data"}[where]

    code = _cli_run(in_dir, out_dir, tmp_path / "priv")
    cap = capsys.readouterr()
    assert code == 2
    assert "out_overlaps_input" in cap.err
    assert {p: p.read_bytes() for p in in_dir.rglob("*") if p.is_file()} == before
    assert not (in_dir / "out").exists()
    assert not (tmp_path / "priv").exists()


@pytest.mark.parametrize("where", ["out", "input"])
def test_private_dir_inside_out_or_input_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    """Checks that id_map.json never goes into the output or input folder."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "note.txt").write_text("Name: Some Person\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    priv_dir = (out_dir if where == "out" else in_dir) / "_private"

    code = _cli_run(in_dir, out_dir, priv_dir)
    cap = capsys.readouterr()
    assert code == 2
    assert f"private_dir_overlaps_{where}" in cap.err
    assert not priv_dir.exists()
    assert not out_dir.exists()


def test_failed_file_gives_nonzero_exit_code(tmp_path: Path) -> None:
    """Checks that one failed file makes the run exit code non-zero."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "ok.txt").write_text("Clean note.\n", encoding="utf-8")
    (in_dir / "bad.json").write_text("{broken", encoding="utf-8")
    code, report = run_deid([in_dir], tmp_path / "out", private_dir=tmp_path / "priv")
    assert code == 1
    assert report.to_dict()["summary"]["failed"] == 1


def test_cli_hides_unexpected_exception_text(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that the CLI prints a fixed code, not the exception text or a traceback."""
    marker = "EXCMARKER1177"

    def _boom(*args, **kwargs):
        raise ValueError(f"/Users/{marker}/patient")

    monkeypatch.setattr(deid_run_mod, "run_deid", _boom)
    in_file = tmp_path / "x.txt"
    in_file.write_text("x\n", encoding="utf-8")
    code = _cli_run(in_file, tmp_path / "out", tmp_path / "priv")
    cap = capsys.readouterr()
    assert code == 2
    assert "internal_error" in cap.err
    assert marker not in cap.out + cap.err
    assert "Traceback" not in cap.err


def test_run_uses_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a full run works when every socket call raises."""
    import socket

    def _no_network(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "note.txt").write_text("Name: Net Person\nURL: https://example.org/a\n", encoding="utf-8")
    (in_dir / "t.csv").write_text("name,mrn\nNet Person,12345678\n", encoding="utf-8")
    (in_dir / "m.json").write_text(json.dumps({"email": "a@example.org"}), encoding="utf-8")
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), str(in_dir / "v.nii.gz"))
    expected = 4
    try:
        import pydicom  # noqa: F401
        from PIL import Image

        from .test_dicom import _make_synthetic_dicom

        _make_synthetic_dicom(in_dir / "s.dcm")
        Image.new("RGB", (4, 4)).save(in_dir / "p.png")
        expected += 2
    except ImportError:
        pass

    code, report = run_deid([in_dir], tmp_path / "out", private_dir=tmp_path / "priv")
    rep = report.to_dict()
    assert rep["summary"]["failed"] == 0
    assert rep["summary"]["processed"] == expected
    assert code == 0




@pytest.mark.parametrize("case", ["input_in_private", "out_in_private", "private_is_input"])
def test_private_dir_may_not_contain_input_or_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    """Checks that id_map.json is not an input and out is not in the private folder."""
    priv = tmp_path / "priv"
    seed = tmp_path / "seed.txt"
    seed.write_text("Name: Seed Person\n", encoding="utf-8")
    run_deid([seed], tmp_path / "first_out", private_dir=priv)
    assert (priv / "id_map.json").is_file()

    if case == "input_in_private":
        args = [str(priv / "id_map.json"), "--out", str(tmp_path / "out")]
    elif case == "out_in_private":
        args = [str(seed), "--out", str(priv / "out")]
    else:
        args = [str(priv), "--out", str(tmp_path / "out")]
    code = cli_main(["deid", "run", *args, "--private-dir", str(priv)])
    cap = capsys.readouterr()
    assert code == 2
    assert "private_dir_overlaps_" in cap.err
    assert not (tmp_path / "out").exists()
    assert not (priv / "out").exists()


def test_top_level_symlink_is_not_followed(tmp_path: Path) -> None:
    """Checks that a symbolic link given on the command line is not read."""
    marker = "TOPLINK4410"
    outside = tmp_path / "outside.txt"
    outside.write_text(f"Name: Top {marker}\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(outside)
    out_dir = tmp_path / "out"
    code, report = run_deid([link], out_dir, private_dir=tmp_path / "priv")
    assert code == 1
    assert report.to_dict()["failed"][0]["error"] == "symlink_skipped"
    assert not list(out_dir.rglob("*.txt"))


def test_dict_inside_out_and_non_empty_out_are_refused(tmp_path: Path) -> None:
    """Checks that the dictionary is not in out and that out is empty."""
    from cmr.deid.run import DeidUsageError

    in_file = tmp_path / "in.txt"
    in_file.write_text("Name: Some One\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    old_report = out_dir / "report.json"
    old_report.write_text('{"old": true}\n', encoding="utf-8")
    dict_file = out_dir / "names.txt"
    dict_file.write_text("Some One\n", encoding="utf-8")

    with pytest.raises(DeidUsageError) as info:
        run_deid([in_file], out_dir, dict_path=dict_file, private_dir=tmp_path / "priv")
    assert info.value.code == "dict_inside_out"
    dict_file.unlink()
    with pytest.raises(DeidUsageError) as info:
        run_deid([in_file], out_dir, private_dir=tmp_path / "priv")
    assert info.value.code == "out_not_empty"
    assert old_report.read_text(encoding="utf-8") == '{"old": true}\n'


def test_cli_deid_does_not_read_env_and_uses_run_default_private_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Checks that cmr deid calls neither get_paths() nor load_config()."""
    import cmr.cli as cli_mod

    def _forbidden(*args, **kwargs):
        raise AssertionError(".env or config read")

    monkeypatch.setattr(cli_mod, "get_paths", _forbidden)
    monkeypatch.setattr(cli_mod, "load_config", _forbidden)
    monkeypatch.setattr(deid_run_mod, "PROJECT_ROOT", tmp_path / "root")
    in_file = tmp_path / "in.txt"
    in_file.write_text("Name: Env Person\n", encoding="utf-8")
    code = cli_main(["deid", "run", str(in_file), "--out", str(tmp_path / "out")])
    capsys.readouterr()
    assert code == 0
    assert (tmp_path / "root" / "data" / "intake" / "_private" / "id_map.json").is_file()
    assert cli_main(["deid", "check", str(tmp_path / "out")]) == 0




def test_names_found_in_one_file_are_replaced_in_every_file(tmp_path: Path) -> None:
    """Checks that a name after a label in a.txt is also replaced in b.txt and c.csv."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "a.txt").write_text("姓名：王小明\n", encoding="utf-8")
    (in_dir / "b.txt").write_text("王小明今日回診\n", encoding="utf-8")
    (in_dir / "c.csv").write_text("note\nJane Roe called\n", encoding="utf-8")
    (in_dir / "d.json").write_text(json.dumps({"pt_name": "Jane Roe"}), encoding="utf-8")
    out_dir = tmp_path / "out"
    code, report = run_deid([in_dir], out_dir, private_dir=tmp_path / "priv")
    assert code == 0
    for path in out_dir.rglob("*"):
        if path.is_file():
            body = path.read_text(encoding="utf-8")
            assert "王小明" not in body and "Jane Roe" not in body
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["names_checked_by"] == "batch_labels_only"
    # Checks that the tool writes the batch name list nowhere.
    priv_map = (tmp_path / "priv" / "id_map.json").read_text(encoding="utf-8")
    assert "batch" not in priv_map


def test_dicom_patient_name_parts_are_checked_in_kept_text(tmp_path: Path) -> None:
    """Checks that a DICOM PatientName in kept text (SequenceName) is not passed as clean."""
    pytest.importorskip("pydicom")
    from .test_dicom import _make_synthetic_dicom

    def _sequence_name(ds) -> None:
        ds.SequenceName = "WANG XIAOMING"

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _make_synthetic_dicom(in_dir / "s.dcm", patient_name="WANG^XIAOMING", mutate=_sequence_name)
    (in_dir / "note.txt").write_text("Xiaoming came back.\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    code, report = run_deid([in_dir], out_dir, private_dir=tmp_path / "priv")
    rep = report.to_dict()
    assert code == 1
    assert rep["summary"]["quarantined"] == 1
    assert "Xiaoming" not in next(out_dir.rglob("*.txt")).read_text(encoding="utf-8")


def test_standalone_check_states_its_name_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checks that a check without --dict says that names are only partly checked."""
    in_file = tmp_path / "x.txt"
    in_file.write_text("Clean note.\n", encoding="utf-8")
    code = cli_main(["deid", "check", str(in_file)])
    cap = capsys.readouterr()
    assert code == 0
    assert json.loads(cap.out)["names_checked_by"] == "batch_labels_only"
    assert "0 hits do not prove" in cap.err


def test_csv_yes_cell_does_not_quarantine_dicom(tmp_path: Path) -> None:
    """Checks that a name-column value "yes" is not a batch name."""
    pytest.importorskip("pydicom")
    from .test_dicom import _make_synthetic_dicom

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _make_synthetic_dicom(in_dir / "s.dcm")
    (in_dir / "t.csv").write_text("name,consent\nyes,yes\n", encoding="utf-8")
    code, report = run_deid([in_dir], tmp_path / "out", private_dir=tmp_path / "priv")
    assert report.to_dict()["summary"]["quarantined"] == 0
    assert code == 0
