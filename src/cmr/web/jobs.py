"""Case jobs of the web app: one worker thread, one job at a time, a queue of one.

Folder of one case: <cases_dir>/<case_id>/
  job.json   status, step list, LLM mode and model (no key, no file name, no identity)
  input/     the saved upload (deleted after the run)
  out/       the run_diagnose output folder (kept; no identity)
  report/    the final report: report.html, report.md, report.json, report.pdf
             Also record.json (the record number only, for the case list).
             These are the only files with identity.

The intake fields (identity included) stay in process memory until the report is written.
Uploads that wait for the ED/ES choice stay in <cases_dir>/../uploads/<upload_id>/ (no identity) for UPLOAD_TTL_S.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import tempfile
import threading
import time
from typing import Any, Callable

import yaml

from cmr.web.compose import compose_case

logger = logging.getLogger("cmr.web")

CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{22}$")
UPLOAD_TTL_S = 3600.0  # an inspected upload that is not submitted is deleted after this time
RECORD_FILE = "record.json"
# Steps in order: run_diagnose (pipeline only, no LLM), then the report steps of the web app.
STEPS = ("input_check", "cine_load", "postproc", "predict", "figures", "quality_gate", "retrieve", "write_report",
         "report_draft", "module5", "report_final")
PIPELINE_FILES = {
    "aha17.png": "image/png",
    "mask_overlay.png": "image/png",
    "volume_curve.png": "image/png",
    "montage_ed_es.png": "image/png",
}
REPORT_FILES = {
    "report.html": "text/html; charset=utf-8",
    "report.json": "application/json",
    "report.md": "text/markdown; charset=utf-8",
    "report.pdf": "application/pdf",
}
RESULT_FILES = {**REPORT_FILES, **PIPELINE_FILES}


class QueueFullError(RuntimeError):
    """A job runs and one more waits. The user must try again later."""


class CaseBusyError(RuntimeError):
    """The case is queued or running. It cannot be deleted."""


def new_case_id() -> str:
    """Returns a random case id (128 bits, URL safe, 22 characters)."""
    return secrets.token_urlsafe(16)


def valid_case_id(case_id: str) -> bool:
    return bool(CASE_ID_RE.fullmatch(case_id or ""))


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".job-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class JobRunner:
    """Runs run_diagnose for queued cases in one background thread.

    diagnose_fn has the signature of cmr.diagnose.run_diagnose. resources() returns the keyword
    arguments that stay the same for each run (checkpoint, classifier, cached predictor and index).
    """

    def __init__(
        self,
        cases_dir: Path | str,
        *,
        diagnose_fn: Callable[..., dict[str, Any]],
        resources: Callable[[bool], dict[str, Any]],
        llm_setup: Callable[[], dict[str, Any]],
        generate_fn: Callable[..., dict[str, Any]] | None = None,
        index_dir: Path | None = None,
        infer_lock: threading.Lock | None = None,
    ) -> None:
        self.cases_dir = Path(cases_dir)
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.cases_dir.parent / "uploads"
        self.infer_lock = infer_lock or threading.Lock()  # one model user at a time (MPS): job runs and inspect
        self._diagnose = diagnose_fn
        self._resources = resources
        self._llm_setup = llm_setup
        self._queue: queue.Queue[str] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._inputs: dict[str, Path] = {}
        self._intake: dict[str, dict[str, Any]] = {}
        self._frames: dict[str, dict[str, Any]] = {}
        self._generate = generate_fn
        self._index_dir = index_dir
        self._mark_interrupted()
        self.cleanup_uploads(max_age_s=0.0)
        self._thread = threading.Thread(target=self._loop, name="cmr-web-jobs", daemon=True)
        self._thread.start()

    # ---- storage -------------------------------------------------------

    def case_dir(self, case_id: str) -> Path:
        if not valid_case_id(case_id):
            raise ValueError("bad case id")
        path = (self.cases_dir / case_id).resolve()
        if path.parent != self.cases_dir.resolve():
            raise ValueError("bad case id")
        return path

    def _save(self, job: dict[str, Any]) -> None:
        _write_json_atomic(self.case_dir(job["case_id"]) / "job.json", job)

    def _mark_interrupted(self) -> None:
        """Jobs left in queued or running state by an old process cannot finish. Mark them failed."""
        for jf in self.cases_dir.glob("*/job.json"):
            try:
                job = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if job.get("status") in ("queued", "running") and valid_case_id(str(job.get("case_id"))):
                job.update(status="failed", error="INTERRUPTED", finished_at=_now())
                self._save(job)
                shutil.rmtree(jf.parent / "input", ignore_errors=True)

    def get(self, case_id: str) -> dict[str, Any] | None:
        with self._lock:
            if case_id in self._jobs:
                return json.loads(json.dumps(self._jobs[case_id]))
        try:
            path = self.case_dir(case_id) / "job.json"
        except ValueError:
            return None
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def result_file(self, case_id: str, name: str) -> Path | None:
        """Returns the path of an allowed result file, or None. Only names in RESULT_FILES are served."""
        if name not in RESULT_FILES:
            return None
        try:
            path = self.case_dir(case_id) / ("report" if name in REPORT_FILES else "out") / name
        except ValueError:
            return None
        return path if path.is_file() and not path.is_symlink() else None

    # ---- submit and run ------------------------------------------------

    def new_case(self) -> tuple[str, Path]:
        """Creates a case folder and returns (case_id, input folder)."""
        case_id = new_case_id()
        cdir = self.case_dir(case_id)
        (cdir / "input").mkdir(parents=True)
        return case_id, cdir / "input"

    def discard(self, case_id: str) -> None:
        shutil.rmtree(self.case_dir(case_id), ignore_errors=True)

    # ---- uploads waiting for the ED/ES choice ---------------------------

    def new_upload(self) -> tuple[str, Path]:
        """Creates a staging folder for an upload and returns (upload_id, folder)."""
        self.cleanup_uploads()
        upload_id = new_case_id()
        path = self.upload_dir(upload_id)
        path.mkdir(parents=True)
        return upload_id, path

    def upload_dir(self, upload_id: str) -> Path:
        if not valid_case_id(upload_id):
            raise ValueError("bad upload id")
        path = (self.uploads_dir / upload_id).resolve()
        if path.parent != self.uploads_dir.resolve():
            raise ValueError("bad upload id")
        return path

    def cleanup_uploads(self, max_age_s: float = UPLOAD_TTL_S) -> None:
        """Deletes staged uploads older than max_age_s (all of them at start-up)."""
        if not self.uploads_dir.is_dir():
            return
        limit = time.time() - max_age_s
        for path in self.uploads_dir.iterdir():
            try:
                if path.is_dir() and not path.is_symlink() and path.stat().st_mtime <= limit:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue

    # ---- case list and delete ---------------------------------------------

    def _record(self, case_id: str) -> str | None:
        path = self.case_dir(case_id) / "report" / RECORD_FILE
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return str(rec.get("id")) if isinstance(rec, dict) and rec.get("id") else None

    def list_cases(self, query: str = "") -> list[dict[str, Any]]:
        """Returns the stored cases, newest first: case_id, record number, exam date and time, status.

        query keeps the cases whose record number contains it (case-insensitive). No other identity is read.
        """
        q = query.strip().lower()
        out: list[dict[str, Any]] = []
        for jf in self.cases_dir.glob("*/job.json"):
            case_id = jf.parent.name
            if not valid_case_id(case_id):
                continue
            job = self.get(case_id)
            if not job:
                continue
            record = self._record(case_id)
            if q and (record is None or q not in record.lower()):
                continue
            out.append({"case_id": case_id, "record": record, "created_at": job.get("created_at"),
                        "status": job.get("status")})
        out.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return out

    def delete_case(self, case_id: str) -> None:
        """Deletes one case folder. Raises CaseBusyError when it is queued or running, KeyError when it is missing."""
        job = self.get(case_id)
        if job is None:
            raise KeyError(case_id)
        with self._lock:
            live = self._jobs.get(case_id)
            if (live or job).get("status") in ("queued", "running"):
                raise CaseBusyError("CASE_BUSY")
            self._jobs.pop(case_id, None)
            shutil.rmtree(self.case_dir(case_id), ignore_errors=True)

    def delete_all(self) -> dict[str, int]:
        """Deletes every case that is not queued or running. Returns the counts."""
        deleted = skipped = 0
        for row in self.list_cases():
            try:
                self.delete_case(row["case_id"])
                deleted += 1
            except (CaseBusyError, KeyError):
                skipped += 1
        return {"deleted": deleted, "skipped": skipped}

    def submit(self, case_id: str, input_path: Path, *, input_kind: str, intake: dict[str, Any],
               frames: dict[str, Any] | None = None) -> dict[str, Any]:
        """Queues one case. The intake dict (identity included) stays in memory only.

        frames is the user's DICOM choice: series_uid (hash label), ed_frame and es_frame (1-based), auto (the
        automatic choice shown to the user, or None). Only the record number goes to report/record.json.
        """
        llm = self._llm_setup()
        frames = dict(frames or {})
        job = {
            "case_id": case_id, "status": "queued", "input_kind": input_kind, "created_at": _now(),
            "started_at": None, "finished_at": None, "seconds": None,
            "llm": {"mode": llm["mode"], "model": llm.get("model")},
            "deadline_s": llm.get("deadline_s"), "module5_started_at": None,
            "frames": {k: frames.get(k) for k in ("ed_frame", "es_frame", "source")} if frames else None,
            "steps": [], "expected_steps": list(STEPS), "report_status": None, "module5_status": None,
            "pdf": None, "error": None,
        }
        with self._lock:
            try:
                self._queue.put_nowait(case_id)
            except queue.Full:
                raise QueueFullError("QUEUE_FULL") from None
            rdir = self.case_dir(case_id) / "report"
            rdir.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(rdir / RECORD_FILE, {"id": str(intake.get("id") or "")})
            self._jobs[case_id] = job
            self._save(job)
            self._inputs[case_id] = input_path
            self._intake[case_id] = dict(intake)
            self._frames[case_id] = frames
        return job

    def _update(self, case_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs[case_id]
            job.update(changes)
            self._save(job)

    def _add_step(self, case_id: str, item: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[case_id]
            job["steps"].append({k: item[k] for k in ("step", "status", "seconds", "detail") if k in item})
            if item.get("step") == "report_draft":
                job["module5_started_at"] = _now()  # module 5 starts now; the page shows a note when it is slow
            self._save(job)

    def _loop(self) -> None:
        while True:
            case_id = self._queue.get()
            try:
                self._run_one(case_id)
            except Exception:  # noqa: BLE001 - the worker must keep running
                logger.error("job worker error (%s)", case_id)
            finally:
                self._queue.task_done()

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Waits until no job runs or waits (tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                busy = any(j["status"] in ("queued", "running") for j in self._jobs.values())
            if not busy:
                return True
            time.sleep(0.02)
        return False

    def _run_one(self, case_id: str) -> None:
        with self._lock:
            input_path = self._inputs.pop(case_id)
            intake = self._intake.pop(case_id)
            frames = self._frames.pop(case_id, {}) or {}
            job = self._jobs[case_id]
        cdir = self.case_dir(case_id)
        t0 = time.perf_counter()
        self._update(case_id, status="running", started_at=_now())
        work = cdir / "work"
        try:
            kwargs = dict(self._resources(False))
            config = dict(kwargs.pop("config"))
            step = lambda item: self._add_step(case_id, item)  # noqa: E731
            # The pipeline runs without an LLM. It makes every number and every figure.
            picked = {k: frames[k] for k in ("series_uid", "ed_frame", "es_frame") if frames.get(k) is not None}
            with self.infer_lock:
                report = self._diagnose(
                    input_path, cdir / "out", height_cm=intake.get("height_cm"), weight_kg=intake.get("weight_kg"),
                    arm="none", config=config, on_step=step, **picked, **kwargs,
                )
            llm = self._llm_setup()
            job["llm"] = {"mode": llm["mode"], "model": llm.get("model")}
            job["deadline_s"] = llm.get("deadline_s")
            arms_file = None
            if llm["mode"] != "none":
                work.mkdir(exist_ok=True)
                arms = dict(llm["arms"])
                arms["arms"] = {**(arms.get("arms") or {}), llm["arm_name"]: llm["arm"]}
                arms_file = work / "arms.yaml"
                arms_file.write_text(yaml.safe_dump(arms, allow_unicode=True, sort_keys=False), encoding="utf-8")
            summary = compose_case(cdir / "out", cdir / "report", intake, llm, demo=job["input_kind"] == "demo",
                                   generate_fn=self._generate, arms_file=arms_file, index_dir=self._index_dir,
                                   on_step=step, frames=frames)
            self._update(case_id, status="done", report_status=report.get("status"),
                         module5_status=summary["module5_status"], pdf=summary["pdf"],
                         finished_at=_now(), seconds=round(time.perf_counter() - t0, 1))
        except Exception as exc:  # noqa: BLE001 - keep a fixed code or the class name only, never a path
            msg = str(exc)
            code = msg if re.fullmatch(r"[A-Z][A-Z0-9_]{2,40}", msg) else type(exc).__name__
            self._update(case_id, status="failed", error=code, finished_at=_now(),
                         seconds=round(time.perf_counter() - t0, 1))
        finally:
            intake.clear()
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(cdir / "input", ignore_errors=True)


def progress(job: dict[str, Any]) -> float:
    """Returns the share of expected steps that ended (0 to 1)."""
    if job.get("status") == "done":
        return 1.0
    expected = job.get("expected_steps") or list(STEPS)
    done = {s["step"] for s in job.get("steps") or []}
    return round(min(len(done & set(expected)) / max(len(expected), 1), 0.99), 3)
