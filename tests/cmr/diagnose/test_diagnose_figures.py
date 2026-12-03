"""Tests for the two QC figures: volume curve and ED/ES slice montage. Synthetic input, no network."""
from __future__ import annotations

import json
import struct

import nibabel as nib
import numpy as np
import pytest

from cmr.diagnose.figures import structure_volumes_ml
from cmr.diagnose.flow import run_diagnose
from conftest import StubClassifier, StubPredictor, make_index
from test_diagnose_flow import CFG, _run

MAX_BYTES = 1_500_000


@pytest.fixture(autouse=True)
def _header_orientation(monkeypatch):
    monkeypatch.setattr("cmr.pipeline.choose_orientation", lambda *a, **k: ((False, False, False), []))


def _png_ok(path):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and 0 < len(raw) < MAX_BYTES
    w, h = struct.unpack(">II", raw[16:24])
    return w, h


def test_dicom_like_case_writes_both_figures(study, tmp_path):
    out = tmp_path / "o"
    report = _run(study, out, arm="none")
    w1, _ = _png_ok(out / "volume_curve.png")
    w2, _ = _png_ok(out / "montage_ed_es.png")
    assert w2 == 12 * 90 and w1 > 0
    assert report["figures"]["volume_curve"] == "volume_curve.png"
    assert report["figures"]["montage_ed_es"] == "montage_ed_es.png"
    saved = json.loads((out / "report.json").read_text())
    assert "volume_curve" in saved["figures"] and "montage_ed_es" in saved["figures"]
    html = (out / "report.html").read_text()
    assert "心室容積曲線與分割檢查圖" in html and "容積曲線來自自動分割，未經驗證" in html
    assert html.count("data:image/png;base64,") >= 4
    assert 'alt="左心室與右心室容積' in html and "品質檢查未通過，圖僅供檢查分割" not in html
    assert "case-" in html and "patient_study_x" not in html


def test_empty_masks_do_not_crash_and_html_warns(study, tmp_path):
    out = tmp_path / "bad"
    report = _run(study, out, arm="none", predictor=StubPredictor(empty=True))
    assert report["status"] == "not_reliable"
    _png_ok(out / "montage_ed_es.png")
    _png_ok(out / "volume_curve.png")
    html = (out / "report.html").read_text()
    assert "心室容積曲線與分割檢查圖" in html and "品質檢查未通過，圖僅供檢查分割" in html
    assert "最高候選" not in html


def test_partly_empty_slices_do_not_crash(tmp_path):
    from cmr.diagnose.figures import plot_slice_montage, plot_volume_curve

    rng = np.random.default_rng(0)
    img = rng.random((40, 40, 11, 1)).astype(np.float32)
    mask = np.zeros((40, 40, 11), dtype=np.uint8)
    mask[10:20, 10:20, 3:6] = 3
    mask[8:22, 8:22, 4] = 2
    plot_slice_montage(tmp_path / "m.png", ed_image=img[..., 0], ed_mask=mask, es_image=img[..., 0],
                       es_mask=np.zeros_like(mask), spacing_mm=(1.5, 1.5, 8.0), ed_phase=1, es_phase=2)
    _png_ok(tmp_path / "m.png")
    plot_slice_montage(tmp_path / "m1.png", ed_image=img[..., 0], ed_mask=np.zeros_like(mask))
    _png_ok(tmp_path / "m1.png")
    plot_volume_curve(tmp_path / "v.png", phases=[1, 2, 3], lv_ml=[float("nan")] * 3, rv_ml=[float("nan")] * 3,
                      ed_phase=1, es_phase=2)
    _png_ok(tmp_path / "v.png")
    vols = structure_volumes_ml(np.stack([mask, np.zeros_like(mask)], axis=3), (1.0, 1.0, 10.0), 3)
    assert vols[0] > 0 and np.isnan(vols[1])


def _make_acdc(root):
    pdir = root / "patient101"
    pdir.mkdir(parents=True)
    (pdir / "Info.cfg").write_text("ED: 1\nES: 5\nGroup: NOR\nHeight: 170.0\nNbFrame: 10\nWeight: 70.0\n")
    for frame, val in ((1, 0.0), (5, 4.0)):
        arr = np.full((64, 64, 4), val, dtype=np.float32)
        img = nib.Nifti1Image(arr, np.diag([-1.0, -1.0, 1.0, 1.0]))
        img.set_qform(None, code=0)
        img.set_sform(np.diag([-1.0, -1.0, 1.0, 1.0]), code=2)
        img.header.set_zooms((1.5, 1.5, 8.0))
        img.header.set_xyzt_units("unknown")
        nib.save(img, str(pdir / f"patient101_frame{frame:02d}.nii.gz"))
    return pdir


def test_acdc_two_phase_draws_points_and_caption(tmp_path):
    pdir = _make_acdc(tmp_path)
    out = tmp_path / "acdc_out"
    report = run_diagnose(
        pdir, out, height_cm=170, weight_kg=70, arm="none", predictor=StubPredictor(), classifier_obj=StubClassifier(),
        config=CFG, vector_index=make_index(), device="cpu",
    )
    _png_ok(out / "volume_curve.png")
    _png_ok(out / "montage_ed_es.png")
    assert {"volume_curve", "montage_ed_es"} <= set(report["figures"])
    # The caption text is drawn inside the figure: check it through the plotting call itself.
    import matplotlib.pyplot as plt
    from cmr.diagnose import figures as figmod

    seen = []
    orig = plt.Axes.text

    def spy(self, x, y, s, *a, **k):
        seen.append(s)
        return orig(self, x, y, s, *a, **k)

    plt.Axes.text = spy
    try:
        figmod.plot_volume_curve(tmp_path / "v2.png", phases=[1, 5], lv_ml=[120.0, 50.0], ed_phase=1, es_phase=5,
                                 bsa_m2=1.8, two_phase=True)
    finally:
        plt.Axes.text = orig
    assert figmod.TWO_PHASE_NOTE == "僅有 ED 與 ES 兩個時相" and figmod.TWO_PHASE_NOTE in seen
