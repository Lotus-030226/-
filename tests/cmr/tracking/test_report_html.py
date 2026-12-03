from __future__ import annotations

from pathlib import Path

import mlflow
import pytest

from cmr.tracking.report_html import build_report, group_stats, ladder_rows, rank_marks
from cmr.tracking.store import ensure_local_store_dirs, local_store_paths, sqlite_uri_for_path


def test_rank_marks_and_ladder_rows() -> None:
    assert rank_marks([0.5, 0.9, None, 0.8]) == (1, 3)
    runs = {n: {"metrics": {"m": v}, "tags": {}} for n, v in (("a", 0.90), ("b", 0.93), ("c", 0.931))}
    rows = ladder_rows(runs, [{"id": "R0", "run": "a"}, {"id": "R1", "run": "b"}, {"id": "R2", "run": "c"}, {"id": "R3", "run": "missing"}], "m", noise=0.006)
    assert [r["beyond"] for r in rows] == [None, True, False, None]
    assert rows[3]["value"] is None


def test_group_stats() -> None:
    runs = {"x": {"metrics": {"m": 0.9}}, "y": {"metrics": {"m": 0.92}}}
    st = group_stats(runs, ["x", "y", "none"], "m")
    assert st["n"] == 2 and st["mean"] == pytest.approx(0.91) and st["sd"] == pytest.approx(0.0141421, rel=1e-3)


def test_build_report_from_real_store(tmp_path: Path) -> None:
    root = tmp_path / "t"
    db, _ = ensure_local_store_dirs(root) and local_store_paths(root)
    mlflow.set_tracking_uri(sqlite_uri_for_path(db))
    mlflow.set_experiment("exp")
    for name, val in (("r0", 0.90), ("r1", 0.92)):
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("my.step", f"step {name}")
            mlflow.log_metric("best/score", val)
            for s, v in enumerate([0.5, val]):
                mlflow.log_metric("val/score", v, step=s)
    cfg = {"title": "T <x>", "step_tag": "my.step", "experiments": ["exp"], "primary_metric": "best/score", "noise": 0.006,
           "ladder": [{"id": "R0", "run": "r0"}, {"id": "R1", "run": "r1"}],
           "groups": [{"label": "G", "runs": ["r0", "r1"]}], "curve_metric": "val/score", "curve_runs": ["r0", "r1"]}
    page = build_report(cfg, local_root=root)
    assert "T &lt;x&gt;" in page and "<b>0.9200</b>" in page and "<u>0.9000</u>" in page
    assert "+0.0200" in page and "<polyline" in page and "step r1" in page
